"""Benchmark tumor embedding conditional EM on GBM fixtures."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from scprism import progress as progress_mod
from scprism.embedding import learn_embedding
from scprism.preprocessing import norm_to_one
from scprism.run_prism import run_prism
from scprism.types import EmbeddingResult, RefTumor, SCPrism

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.backend_runtime import (  # noqa: E402
    ALL_VARIANTS,
    Acceleration,
    BackendName,
    BenchmarkSkip,
    Device,
    ThreadConfig,
    Variant,
    available_embedding_backends,
    filter_backend_specs,
    filter_skips,
    parse_csv_values,
    parse_variants,
    resolve_thread_config,
    thread_context,
    warm_up_devices,
)
from benchmarks.benchmark_backends import (  # noqa: E402
    _build_prism_and_options,
    max_abs_delta,
    resolve_data_dir,
    skips_to_jsonable,
)

DEFAULT_CYCLE = 3
DEFAULT_N_PROGRAMS = 3


@dataclass(frozen=True)
class EmbeddingTiming:
    backend: str
    device: Device
    variant: Variant
    seconds: float
    eta: np.ndarray
    omega: np.ndarray
    tumor_mass_error: float
    elbo_finite: bool | None
    method: str = "bayesprism"
    acceleration: Acceleration = "cpu"


@dataclass(frozen=True)
class EmbeddingBenchmarkRow:
    workload: str
    method: str
    backend: str
    device: Device
    acceleration: Acceleration
    variant: Variant
    seconds: float
    speedup_vs_exact: float | None
    max_omega_delta_vs_exact: float | None
    max_eta_delta_vs_exact: float | None
    tumor_mass_error: float
    elbo_finite: bool | None


def _filter_embedding_backends(
    backend_names: Sequence[BackendName] | Sequence[str] | None = None,
    devices: Sequence[Device] | Sequence[str] | None = None,
    variants: Sequence[Variant] | None = None,
):
    specs, _ = available_embedding_backends()
    return filter_backend_specs(specs, backend_names, devices, variants)


def embedding_skips(
    backend_names: Sequence[BackendName] | Sequence[str] | None = None,
    devices: Sequence[Device] | Sequence[str] | None = None,
    variants: Sequence[Variant] | None = None,
) -> list[BenchmarkSkip]:
    _, skips = available_embedding_backends()
    return filter_skips(skips, backend_names, devices, variants, workload="embedding")


def _time_embedding(fn: Callable[[], EmbeddingResult]) -> tuple[float, EmbeddingResult]:
    start = time.perf_counter()
    result = fn()
    return time.perf_counter() - start, result


def _eta_prior_from_psi_mal(reference: RefTumor, n_programs: int) -> np.ndarray:
    if n_programs <= 0:
        raise ValueError("n_programs must be positive")
    n_profiles = reference.psi_mal.shape[0]
    if n_profiles == 0:
        raise ValueError("reference_update.psi_mal must contain at least one profile")
    idx = np.rint(np.linspace(0, n_profiles - 1, n_programs)).astype(int)
    return norm_to_one(reference.psi_mal[idx], reference.pseudo_min)


def build_tumor_result(
    quick: bool = False,
    full: bool = False,
    data_dir: Path | None = None,
    generated: bool = False,
    progress: bool = False,
    n_jobs: int = 1,
) -> tuple[SCPrism, dict[str, object]]:
    prism, control, optimization_options = _build_prism_and_options(
        quick=quick, full=full, data_dir=data_dir, generated=generated
    )
    # Fixture setup, not a benchmarked variant: `learn_embedding` needs a
    # RefTumor (psi_mal/psi_env), which only exists after run_prism's
    # reference-update step, and `_tumor_mass_error` needs posterior_theta_f,
    # hence update_gibbs=True.
    #
    # This used exact Gibbs on the numpy backend, which is what a `--variants`
    # list not containing `exact` would lead you to believe is not running: it
    # ignores `variants` entirely, because it is a fixture rather than a
    # measured row. At --full on a Titan Xp that pass took ~70 minutes (the
    # `numpy`/`exact` embedding row in results_TitanXp_old.md is 4235 s) to
    # produce inputs that InstaPrism produces in seconds. Nothing here needs the
    # reference to come from Gibbs -- it needs a *valid* tumor-mode reference and
    # a final theta.
    #
    # Consequence worth knowing when reading the tables: eta_prior derives from
    # this reference's psi_mal, so the embedding inputs change with it. Numbers
    # from this fixture are a fresh baseline and are not comparable row-for-row
    # against results files generated with the Gibbs fixture.
    #
    # Deterministic methods reject Gibbs-only options (chain_length, burn_in,
    # allocation_sampler), so the Gibbs `control` cannot be forwarded here; the
    # variant loop below builds its own deterministic control the same way. The
    # Gibbs control is still what gets returned, since the `exact`/`poisson`
    # variants are timed with it.
    result = run_prism(
        prism,
        update_gibbs=True,
        inference_options={"alpha": control["alpha"]},
        optimization_options=optimization_options,
        method="instaprism",
        backend="numpy",
        n_jobs=n_jobs,
        progress=progress,
    )
    if not isinstance(result.reference_update, RefTumor):
        raise ValueError("tumor embedding benchmark requires tumor-mode GBM fixtures")
    return result, control


def _tumor_mass_error(result: EmbeddingResult, scp_result: SCPrism) -> float:
    if scp_result.posterior_theta_f is None:
        raise ValueError("tumor embedding benchmark requires final theta")
    reference = scp_result.reference_update
    if not isinstance(reference, RefTumor):
        raise ValueError("tumor embedding benchmark requires RefTumor reference_update")
    theta_names = list(scp_result.posterior_theta_f.cell_names)
    env_idxs = [theta_names.index(name) for name in reference.cell_names]
    tumor_mass = 1.0 - scp_result.posterior_theta_f.theta[:, env_idxs].sum(axis=1)
    return float(np.max(np.abs(result.omega.sum(axis=1) - tumor_mass)))


def run_embedding_benchmarks(
    quick: bool = False,
    full: bool = False,
    data_dir: Path | None = None,
    generated: bool = False,
    cycle: int = DEFAULT_CYCLE,
    n_programs: int = DEFAULT_N_PROGRAMS,
    compute_elbo: bool = False,
    backend_names: Sequence[BackendName] | Sequence[str] | None = None,
    devices: Sequence[Device] | Sequence[str] | None = None,
    variants: Sequence[Variant] | None = None,
    progress: bool = False,
    thread_config: ThreadConfig | None = None,
    deterministic_max_iter: int | None = None,
) -> list[EmbeddingTiming]:
    config = thread_config or resolve_thread_config()
    timings: list[EmbeddingTiming] = []

    with thread_context(config):
        scp_result, base_control = build_tumor_result(
            quick=quick,
            full=full,
            data_dir=data_dir,
            generated=generated,
            progress=progress,
            n_jobs=config.sample_n_jobs,
        )
        reference = scp_result.reference_update
        assert isinstance(reference, RefTumor)
        eta_prior = _eta_prior_from_psi_mal(reference, n_programs)
        optimization_options = scp_result.control_param["optimization_options"]

        filtered_specs = _filter_embedding_backends(backend_names, devices, variants)
        # Before the first timed call, so no single spec is charged for CUDA/MPS
        # startup -- see warm_up_devices for the measurement that motivated it.
        warm_up_devices(filtered_specs)
        total = sum(len(spec.variants) for spec in filtered_specs)
        tasks = ((spec, variant) for spec in filtered_specs for variant in spec.variants)
        for spec, variant in progress_mod.iter_progress(
            tasks, enabled=progress, total=total, desc="embedding benchmarks"
        ):
            if variant == "instaprism":
                control = {"alpha": base_control["alpha"]}
                if deterministic_max_iter is not None:
                    control["max_iter"] = deterministic_max_iter
                elif variant == "instaprism":
                    k_total = eta_prior.shape[0] + reference.psi_env.shape[0]
                    control["max_iter"] = max(100, 2 * k_total)
            else:
                control = {**base_control, "allocation_sampler": variant}
            api_backend = f"torch_{spec.device}" if spec.backend.startswith("torch") else "numpy"

            emb_method = "fixed_point" if spec.method == "instaprism" else "gibbs"

            def _run() -> EmbeddingResult:
                return learn_embedding(
                    scp_result,
                    eta_prior=eta_prior,
                    cycle=cycle,
                    inference_options=control,
                    optimization_options=optimization_options,
                    compute_elbo=compute_elbo,
                    method=emb_method,
                    backend=api_backend,
                    n_jobs=config.sample_n_jobs,
                    progress=progress,
                )

            seconds, result = _time_embedding(_run)
            timings.append(
                EmbeddingTiming(
                    backend=spec.backend,
                    device=spec.device,
                    variant=variant,
                    seconds=seconds,
                    eta=result.eta,
                    omega=result.omega,
                    tumor_mass_error=_tumor_mass_error(result, scp_result),
                    elbo_finite=(
                        None if result.elbo is None else bool(np.isfinite(result.elbo).all())
                    ),
                    method=spec.method,
                    acceleration=spec.acceleration,
                )
            )
    return timings


def summarize_embedding_results(
    timings: Sequence[EmbeddingTiming],
) -> list[EmbeddingBenchmarkRow]:
    exact = next(
        (
            timing
            for timing in timings
            if timing.backend == "numpy" and timing.device == "n/a" and timing.variant == "exact"
        ),
        None,
    )
    rows: list[EmbeddingBenchmarkRow] = []
    for timing in timings:
        speedup = None if exact is None else exact.seconds / timing.seconds
        omega_delta = None if exact is None else max_abs_delta(timing.omega, exact.omega)
        eta_delta = None if exact is None else max_abs_delta(timing.eta, exact.eta)
        rows.append(
            EmbeddingBenchmarkRow(
                workload="embedding",
                method=timing.method,
                backend=timing.backend,
                device=timing.device,
                acceleration=timing.acceleration,
                variant=timing.variant,
                seconds=timing.seconds,
                speedup_vs_exact=speedup,
                max_omega_delta_vs_exact=omega_delta,
                max_eta_delta_vs_exact=eta_delta,
                tumor_mass_error=timing.tumor_mass_error,
                elbo_finite=timing.elbo_finite,
            )
        )
    return rows


def _format_float(value: float | None) -> str:
    if value is None or math.isnan(value):
        return "n/a"
    if value == 0.0:
        return "0"
    if abs(value) < 0.001:
        return f"{value:.3e}"
    return f"{value:.3f}"


def _format_bool(value: bool | None) -> str:
    if value is None:
        return "n/a"
    return "yes" if value else "no"


def format_markdown_table(rows: Sequence[EmbeddingBenchmarkRow]) -> str:
    headers = [
        "workload",
        "method",
        "backend",
        "device",
        "acceleration",
        "variant",
        "seconds",
        "speedup vs exact",
        "max omega delta vs exact",
        "max eta delta vs exact",
        "tumor mass error",
        "ELBO finite",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        values = [
            row.workload,
            row.method,
            row.backend,
            row.device,
            row.acceleration,
            row.variant,
            _format_float(row.seconds),
            _format_float(row.speedup_vs_exact),
            _format_float(row.max_omega_delta_vs_exact),
            _format_float(row.max_eta_delta_vs_exact),
            _format_float(row.tumor_mass_error),
            _format_bool(row.elbo_finite),
        ]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def rows_to_jsonable(rows: Sequence[EmbeddingBenchmarkRow]) -> list[dict[str, object]]:
    return [asdict(row) for row in rows]


def _array_key(*parts: str) -> str:
    raw = "__".join(parts)
    return re.sub(r"[^0-9A-Za-z_]+", "_", raw)


def save_outputs_npz(
    path: Path,
    timings: Sequence[EmbeddingTiming],
    rows: Sequence[EmbeddingBenchmarkRow],
    metadata: dict[str, object],
) -> None:
    """Save embedding benchmark output arrays plus a self-describing manifest."""
    arrays: dict[str, np.ndarray] = {}
    outputs: list[dict[str, object]] = []

    for i, timing in enumerate(timings):
        base = (str(i), timing.backend, timing.device, timing.variant)
        eta_key = _array_key("eta", *base)
        omega_key = _array_key("omega", *base)
        arrays[eta_key] = timing.eta
        arrays[omega_key] = timing.omega
        outputs.append(
            {
                "kind": "embedding",
                "eta_array_key": eta_key,
                "omega_array_key": omega_key,
                "backend": timing.backend,
                "method": timing.method,
                "device": timing.device,
                "variant": timing.variant,
                "seconds": timing.seconds,
                "eta_shape": list(timing.eta.shape),
                "eta_dtype": str(timing.eta.dtype),
                "omega_shape": list(timing.omega.shape),
                "omega_dtype": str(timing.omega.dtype),
                "tumor_mass_error": timing.tumor_mass_error,
                "elbo_finite": timing.elbo_finite,
            }
        )

    manifest = {
        "schema_version": 1,
        "benchmark": "embedding",
        "metadata": metadata,
        "rows": rows_to_jsonable(rows),
        "outputs": outputs,
    }
    arrays["manifest_json"] = np.array(json.dumps(manifest, indent=2))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sample_group = parser.add_mutually_exclusive_group()
    sample_group.add_argument(
        "--quick",
        action="store_true",
        help="Use two samples and a short chain for a fast smoke run.",
    )
    sample_group.add_argument(
        "--full",
        action="store_true",
        help="Use all GBM samples and the fixture/equivalence Gibbs control.",
    )
    source_group = parser.add_mutually_exclusive_group()
    source_group.add_argument(
        "--generated",
        action="store_true",
        help="Use server-generated GBM fixtures under tests/generated/gbm.",
    )
    source_group.add_argument(
        "--data-dir",
        type=Path,
        help="Override the GBM fixture directory.",
    )
    parser.add_argument("--cycle", type=int, default=DEFAULT_CYCLE)
    parser.add_argument("--n-programs", type=int, default=DEFAULT_N_PROGRAMS)
    parser.add_argument(
        "--compute-elbo",
        action="store_true",
        help="Compute embedding ELBO diagnostics during EM.",
    )
    parser.add_argument(
        "--backends",
        help="Comma-separated backends: numpy,torch,instaprism,torch_instaprism.",
    )
    parser.add_argument(
        "--devices",
        help="Comma-separated devices to benchmark: n/a,cpu,cuda,mps.",
    )
    parser.add_argument(
        "--variants",
        help="Comma-separated variants: exact,poisson,instaprism.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        help="Optional path for machine-readable benchmark results.",
    )
    parser.add_argument(
        "--npz-out",
        type=Path,
        help="Optional path for raw benchmark output arrays and manifest in a single .npz.",
    )
    parser.add_argument(
        "--parallelism",
        choices=("serial", "samples", "torch", "native"),
        default="serial",
        help=(
            "Threading preset: serial caps samples/BLAS/Torch to 1; samples uses "
            "sample-level n_jobs; torch uses Torch CPU threads; native leaves "
            "library thread pools uncapped."
        ),
    )
    parser.add_argument("--n-jobs", type=int, help="Override sample-level n_jobs.")
    parser.add_argument(
        "--max-iter",
        type=int,
        help="Override max_iter for deterministic methods.",
    )
    parser.add_argument("--blas-threads", type=int, help="Override BLAS/OpenMP thread cap.")
    parser.add_argument("--torch-threads", type=int, help="Override Torch intra-op threads.")
    parser.add_argument(
        "--torch-interop-threads",
        type=int,
        help="Override Torch inter-op threads when PyTorch allows it.",
    )
    parser.add_argument("--progress", action="store_true", help="Show progress bars.")
    args = parser.parse_args(list(argv) if argv is not None else None)

    backend_names = parse_csv_values(args.backends)
    devices = parse_csv_values(args.devices)
    variants = parse_variants(args.variants)
    unknown_variants = sorted(set(variants or ALL_VARIANTS) - set(ALL_VARIANTS))
    if unknown_variants:
        raise ValueError(f"unknown variant(s): {', '.join(unknown_variants)}")
    thread_config = resolve_thread_config(
        parallelism=args.parallelism,
        n_jobs=args.n_jobs,
        blas_threads=args.blas_threads,
        torch_threads=args.torch_threads,
        torch_interop_threads=args.torch_interop_threads,
    )
    skips = embedding_skips(backend_names, devices, variants)

    timings = run_embedding_benchmarks(
        quick=args.quick,
        full=args.full,
        data_dir=args.data_dir,
        generated=args.generated,
        cycle=args.cycle,
        n_programs=args.n_programs,
        compute_elbo=args.compute_elbo,
        backend_names=backend_names,
        devices=devices,
        variants=variants,
        progress=args.progress,
        thread_config=thread_config,
        deterministic_max_iter=args.max_iter,
    )
    rows = summarize_embedding_results(timings)
    print(format_markdown_table(rows))

    metadata = {
        "fixture_dir": str(resolve_data_dir(args.data_dir, args.generated)),
        "cycle": args.cycle,
        "n_programs": args.n_programs,
        "parallelism": thread_config.parallelism,
        "sample_n_jobs": thread_config.sample_n_jobs,
        "blas_threads": thread_config.blas_threads,
        "torch_threads": thread_config.torch_threads,
        "torch_interop_threads": thread_config.torch_interop_threads,
        "cpu_count": thread_config.cpu_count,
        "threadpoolctl_available": thread_config.threadpoolctl_available,
        "deterministic_max_iter": args.max_iter,
        "skips": skips_to_jsonable(skips),
    }

    if args.json_out is not None:
        payload = {
            "metadata": metadata,
            "rows": rows_to_jsonable(rows),
        }
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n")

    if args.npz_out is not None:
        save_outputs_npz(args.npz_out, timings, rows, metadata)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
