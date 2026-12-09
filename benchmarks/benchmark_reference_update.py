"""Benchmark the reference-update M-step (optimize_psi / rcgminu) in isolation.

The reference-update step (``update_reference`` -> ``optimize_psi`` ->
per-cell-type ``rcgminu`` calls, parallelized across cell types via joblib)
is a per-cell-type, control-flow-heavy nonlinear conjugate-gradient optimizer
with a branchy line search -- a poor GPU/Torch batching target, but a
plausible Numba JIT target. Existing benchmarks (``benchmark_backends.py``)
only report combined "sampler" (E-step only) vs "workflow" (E-step +
reference update + final theta) timings, which bundle the M-step in with
everything else. This script isolates just the M-step cost so we know
whether optimizing it (e.g. with Numba) is worth pursuing before doing the
work.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.benchmark_backends import _build_prism_and_options, resolve_data_dir  # noqa: E402
from scprism.run_prism import _initial_posteriors  # noqa: E402
from scprism.sampler.instaprism_backend import InstaPrismBackend  # noqa: E402
from scprism.sampler.numpy_backend import NumpyGibbsBackend  # noqa: E402
from scprism.types import JointPost  # noqa: E402
from scprism.update_reference import update_reference  # noqa: E402

FIXTURE_METHODS = ("instaprism", "bayesprism")


def _run_e_step(
    prism,
    gibbs_control: dict[str, object],
    method: str = "instaprism",
    n_jobs: int = 1,
) -> tuple[float, JointPost]:
    """Build the ``(N, G, T)`` Z that ``update_reference`` consumes.

    This is setup, not the thing being measured -- the M-step's cost is
    fixed by gene and cell-type count, which is the finding this script
    exists to report -- so it defaults to the cheapest realistic producer
    rather than the most faithful one.

    It used to run a serial NumPy *Gibbs* pass at ``n_jobs=1``, which at
    ``--full`` is minutes of untimed work before the first M-step number
    appears, and materializes the ``(N, G, K_state)`` cell-state Z (1.6 GB
    on the GBM reference at K=73) purely to sum it back down to cell types.
    ``--fixture-method bayesprism`` still does exactly that, for
    reproducing Tier 5's original E-step-vs-M-step ratio; the default now
    takes the deterministic InstaPrism path instead.

    Delegates to ``run_prism``'s own ``_initial_posteriors`` with
    ``keep_cell_state_z=False`` so the cell-state block is never built.
    """
    if method == "bayesprism":
        backend = NumpyGibbsBackend()
        options: dict[str, object] = dict(gibbs_control)
    else:
        backend = InstaPrismBackend()
        options = dict(backend.normalize_options({}))
    start = time.perf_counter()
    _, jp_ct = _initial_posteriors(
        prism,
        backend,
        method,
        options,
        n_jobs=n_jobs,
        progress=False,
        keep_cell_state_z=False,
    )
    return time.perf_counter() - start, jp_ct


def _time_reference_update(
    prism,
    jp_ct: JointPost,
    optimization_options: dict[str, object],
    n_jobs: int,
    repeats: int,
) -> list[float]:
    times: list[float] = []
    for _ in range(repeats):
        opts = dict(optimization_options, n_jobs=n_jobs)
        start = time.perf_counter()
        update_reference(
            Z=jp_ct.Z,
            Z_gt=jp_ct.Z_gt,
            Z_ng_mal=jp_ct.Z_ng_mal,
            phi_prime=prism.phi_cell_type,
            map=prism.map,
            key=prism.key,
            optimization_options=opts,
            sample_names=prism.sample_names,
        )
        times.append(time.perf_counter() - start)
    return times


def _rcgminu_iteration_stats(
    prism,
    jp_ct: JointPost,
    optimization_options: dict[str, object],
) -> list[int]:
    """Instrument a single serial (n_jobs=1) pass to report per-cell-type iteration counts.

    Monkeypatches ``map_optim.rcgminu`` for the duration of one call. That
    generic, dict-returning function is only reached via ``optimize_psi``'s
    verbose-tracing path (any nonzero ``trace``) rather than the default batched
    Numba kernel, so ``trace=1`` is forced for this one call to make the
    monkeypatch observe real iteration counts. This also only observes real
    counts when joblib runs sequentially in-process, which is exactly what
    happens at ``n_jobs=1`` (joblib does not spawn a subprocess in that
    case), so this is called with ``n_jobs=1`` only.
    """
    import scprism.optimization.map_optim as map_optim_module

    real_rcgminu = map_optim_module.rcgminu
    gradient_evals: list[int] = []

    def _instrumented(*args, **kwargs):
        result = real_rcgminu(*args, **kwargs)
        gradient_evals.append(int(result["counts"][1]))
        return result

    map_optim_module.rcgminu = _instrumented
    try:
        # trace=1 is forced above only so the monkeypatch sees real counts; it
        # also makes rcgminu print a line per CG iteration, which is 500+ lines
        # of noise per cell type ahead of the table. The counts this collects
        # are reported by the caller instead.
        with contextlib.redirect_stdout(io.StringIO()):
            update_reference(
                Z=jp_ct.Z,
                Z_gt=jp_ct.Z_gt,
                Z_ng_mal=jp_ct.Z_ng_mal,
                phi_prime=prism.phi_cell_type,
                map=prism.map,
                key=prism.key,
                optimization_options=dict(optimization_options, n_jobs=1, trace=1),
                sample_names=prism.sample_names,
            )
    finally:
        map_optim_module.rcgminu = real_rcgminu
    return gradient_evals


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sample_group = parser.add_mutually_exclusive_group()
    sample_group.add_argument(
        "--quick", action="store_true", help="Use two samples and a short chain for a fast run."
    )
    sample_group.add_argument(
        "--full", action="store_true", help="Use all GBM samples and the fixture Gibbs control."
    )
    source_group = parser.add_mutually_exclusive_group()
    source_group.add_argument(
        "--generated",
        action="store_true",
        help="Use server-generated GBM fixtures under tests/generated/gbm.",
    )
    source_group.add_argument("--data-dir", type=Path, help="Override the GBM fixture directory.")
    parser.add_argument(
        "--repeats", type=int, default=3, help="Number of timed repeats of the M-step (default 3)."
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=os.cpu_count() or 1,
        help="n_jobs for the parallel (cell-type-level) M-step timing (default: cpu count).",
    )
    parser.add_argument(
        "--fixture-method",
        choices=FIXTURE_METHODS,
        default="instaprism",
        help=(
            "How to build the Z that the M-step consumes. This is untimed setup, not "
            "the measurement. Default instaprism (fast, and what run_prism actually "
            "feeds update_reference); bayesprism reproduces Tier 5's original serial "
            "Gibbs setup and is minutes slower at --full."
        ),
    )
    args = parser.parse_args(argv)

    prism, gibbs_control, optimization_options = _build_prism_and_options(
        quick=args.quick,
        full=args.full,
        data_dir=args.data_dir,
        generated=args.generated,
    )
    fixture_dir = resolve_data_dir(args.data_dir, args.generated)
    T, G = prism.phi_cell_type.phi.shape

    print(f"Fixture: {fixture_dir} ({prism.mixture.shape[0]} samples, {G} genes, {T} cell types)")
    print(
        f"Building the M-step's input Z via {args.fixture_method} (setup, n_jobs={args.n_jobs})..."
    )
    e_step_seconds, jp_ct = _run_e_step(
        prism, gibbs_control, method=args.fixture_method, n_jobs=args.n_jobs
    )

    print(f"Timing update_reference (M-step) at n_jobs=1, {args.repeats} repeats...")
    serial_times = _time_reference_update(prism, jp_ct, optimization_options, 1, args.repeats)

    print(f"Timing update_reference (M-step) at n_jobs={args.n_jobs}, {args.repeats} repeats...")
    parallel_times = _time_reference_update(
        prism, jp_ct, optimization_options, args.n_jobs, args.repeats
    )

    print("Collecting per-cell-type rcgminu gradient-eval counts (n_jobs=1)...")
    gradient_evals = _rcgminu_iteration_stats(prism, jp_ct, optimization_options)

    m_step_mean = statistics.mean(serial_times)
    fraction = m_step_mean / (e_step_seconds + m_step_mean)

    print()
    print("| step | n_jobs | mean seconds | min seconds | max seconds |")
    print("| --- | --- | --- | --- | --- |")
    print(
        f"| E-step ({args.fixture_method}, untimed setup) | {args.n_jobs} | "
        f"{e_step_seconds:.3f} | {e_step_seconds:.3f} | {e_step_seconds:.3f} |"
    )
    print(
        f"| M-step (update_reference) | 1 | {statistics.mean(serial_times):.3f} | "
        f"{min(serial_times):.3f} | {max(serial_times):.3f} |"
    )
    print(
        f"| M-step (update_reference) | {args.n_jobs} | {statistics.mean(parallel_times):.3f} | "
        f"{min(parallel_times):.3f} | {max(parallel_times):.3f} |"
    )
    print()
    print(
        f"M-step is {fraction:.1%} of (E-step + M-step) wall-clock at n_jobs=1 "
        f"(E-step via {args.fixture_method})."
    )
    print(
        f"n_jobs=1 -> {args.n_jobs} speedup on the M-step: "
        f"{statistics.mean(serial_times) / statistics.mean(parallel_times):.2f}x "
        f"(across {T} cell types; diminishing beyond cell-type count)."
    )
    print()
    print(
        f"rcgminu gradient-eval counts per cell type (n_jobs=1, T={len(gradient_evals)}): "
        f"{sorted(gradient_evals)}"
    )
    print(
        f"  mean={statistics.mean(gradient_evals):.1f}  "
        f"median={statistics.median(gradient_evals):.1f}  "
        f"max={max(gradient_evals)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
