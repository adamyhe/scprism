"""Time ``run_prism``'s three phases separately, per backend and device.

``benchmark_backends.py`` reports two aggregates -- ``sampler`` (initial
inference) and ``workflow`` (the whole call) -- so subtracting them bundles the
reference-update M-step together with the final-theta pass. This script
measures the three phases directly instead. It reports, per spec:

    initial inference | reference update (M-step) | final theta

The phases are exactly ``run_prism``'s own -- this calls the same
``_initial_posteriors``, ``update_reference`` and ``_run_final_inference`` in
the same order with the same arguments -- so the rows sum to a real
``run_prism`` call rather than to a re-implementation of one.

Device timing is synchronized at every phase boundary via each spec's
``synchronize`` hook. Without that, an async CUDA queue would charge the
E-step's kernels to whichever later phase happened to block, which is the class
of error this script exists to remove.

The open question it is meant to answer: **on a discrete GPU, where does the
rest of the call go?** On a P100, 0.576 s of a 0.968 s call is reference-update
plus final theta, the M-step explains at most half of that, and final theta has
never been profiled on a GPU. Run this there before choosing a runtime target.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.backend_runtime import (  # noqa: E402
    BackendSpec,
    available_deconvolution_backends,
    filter_backend_specs,
    parse_csv_values,
    parse_variants,
    resolve_thread_config,
    thread_context,
    warm_up_devices,
)
from benchmarks.benchmark_backends import (  # noqa: E402
    _build_prism_and_options,
    resolve_data_dir,
)
from scprism.run_prism import _initial_posteriors, _run_final_inference  # noqa: E402
from scprism.types import Prism  # noqa: E402
from scprism.update_reference import update_reference  # noqa: E402

PHASES = ("initial inference", "reference update", "final theta")


@dataclass
class PhaseTiming:
    method: str
    backend: str
    device: str
    acceleration: str
    seconds: dict[str, float]

    @property
    def total(self) -> float:
        return sum(self.seconds.values())


def _sync(fn: Callable[[], None] | None) -> None:
    if fn is not None:
        fn()


def _one_cycle(
    spec: BackendSpec,
    prism: Prism,
    inference_options: dict[str, object],
    optimization_options: dict[str, object],
    n_jobs: int,
) -> dict[str, float]:
    """Run one full run_prism cycle, timing each phase with device syncs."""
    backend = spec.factory()
    seconds: dict[str, float] = {}

    _sync(spec.synchronize)
    start = time.perf_counter()
    _, jp_ct = _initial_posteriors(
        prism,
        backend,
        spec.method,
        inference_options,
        n_jobs=n_jobs,
        progress=False,
        keep_cell_state_z=False,
    )
    _sync(spec.synchronize)
    seconds["initial inference"] = time.perf_counter() - start

    start = time.perf_counter()
    psi = update_reference(
        Z=jp_ct.Z,
        Z_gt=jp_ct.Z_gt,
        Z_ng_mal=jp_ct.Z_ng_mal,
        phi_prime=prism.phi_cell_type,
        map=prism.map,
        key=prism.key,
        optimization_options=dict(optimization_options, n_jobs=n_jobs),
        sample_names=prism.sample_names,
    )
    seconds["reference update"] = time.perf_counter() - start

    _sync(spec.synchronize)
    start = time.perf_counter()
    _run_final_inference(
        reference=psi,
        mixture=prism.mixture,
        sample_names=prism.sample_names,
        inference_options=inference_options,
        backend=backend,
        n_jobs=n_jobs,
        progress=False,
    )
    _sync(spec.synchronize)
    seconds["final theta"] = time.perf_counter() - start
    return seconds


def _measure(
    spec: BackendSpec,
    prism: Prism,
    optimization_options: dict[str, object],
    n_jobs: int,
    repeats: int,
    warmup: bool,
) -> PhaseTiming:
    backend = spec.factory()
    inference_options = dict(backend.normalize_options({}))

    if warmup:
        # The first cycle pays Numba JIT compilation and each backend's own
        # first-call device transfers. Both are one-time and would otherwise
        # land entirely on "initial inference", which is the row most likely to
        # be misread as a bottleneck.
        _one_cycle(spec, prism, inference_options, optimization_options, n_jobs)

    runs = [
        _one_cycle(spec, prism, inference_options, optimization_options, n_jobs)
        for _ in range(repeats)
    ]
    return PhaseTiming(
        method=spec.method,
        backend=spec.backend,
        device=spec.device,
        acceleration=spec.acceleration,
        seconds={p: statistics.median(r[p] for r in runs) for p in PHASES},
    )


def _render(timings: list[PhaseTiming]) -> str:
    header = (
        "| method | backend | device | acceleration | "
        "initial inference | reference update (M-step) | final theta | total |"
    )
    sep = "| --- " * 8 + "|"
    lines = [header, sep]
    for t in timings:
        cells = [t.method, t.backend, t.device, t.acceleration]
        for phase in PHASES:
            v = t.seconds[phase]
            cells.append(f"{v:.3f} ({100 * v / t.total:.1f}%)")
        cells.append(f"{t.total:.3f}")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sample_group = parser.add_mutually_exclusive_group()
    sample_group.add_argument(
        "--quick", action="store_true", help="Use two samples for a fast run."
    )
    sample_group.add_argument(
        "--full", action="store_true", help="Use all GBM samples (the real workload)."
    )
    source_group = parser.add_mutually_exclusive_group()
    source_group.add_argument(
        "--generated",
        action="store_true",
        help="Use server-generated GBM fixtures under tests/generated/gbm.",
    )
    source_group.add_argument("--data-dir", type=Path, help="Override the GBM fixture directory.")
    parser.add_argument("--backends", help="Comma-separated backend names to include.")
    parser.add_argument("--devices", help="Comma-separated devices to include (cpu,cuda,mps).")
    parser.add_argument(
        "--variants",
        help="Comma-separated variants to include (exact,poisson,instaprism).",
    )
    parser.add_argument("--n-jobs", type=int, default=None, help="Worker count for both phases.")
    parser.add_argument(
        "--parallelism",
        default="samples",
        help="Thread policy, as in benchmark_backends.py (default: samples).",
    )
    parser.add_argument("--repeats", type=int, default=3, help="Timed repeats (default 3).")
    parser.add_argument(
        "--no-warmup",
        action="store_true",
        help="Skip the untimed warm-up cycle. Reported timings then include JIT compilation.",
    )
    args = parser.parse_args(argv)

    prism, _, optimization_options = _build_prism_and_options(
        quick=args.quick, full=args.full, data_dir=args.data_dir, generated=args.generated
    )
    specs, _ = available_deconvolution_backends()
    specs = filter_backend_specs(
        specs,
        backend_names=parse_csv_values(args.backends),
        devices=parse_csv_values(args.devices),
        variants=parse_variants(args.variants),
    )
    if not specs:
        print("No backends matched the requested filters.", file=sys.stderr)
        return 1

    config = resolve_thread_config(parallelism=args.parallelism, n_jobs=args.n_jobs)
    n_jobs = config.sample_n_jobs

    data_dir = resolve_data_dir(args.data_dir, args.generated)
    print(f"Fixture: {data_dir}")
    print(f"X: {prism.mixture.shape}  phi_cs: {prism.phi_cell_state.phi.shape}")
    print(f"n_jobs={n_jobs}  repeats={args.repeats}  warmup={not args.no_warmup}\n")

    with thread_context(config):
        warm_up_devices(specs)
        timings = [
            _measure(
                spec,
                prism,
                optimization_options,
                n_jobs,
                args.repeats,
                warmup=not args.no_warmup,
            )
            for spec in specs
        ]

    print(_render(timings))
    return 0


if __name__ == "__main__":  # pragma: no cover - script entry point
    raise SystemExit(main())
