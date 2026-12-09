"""Benchmark deconvolution backend runtimes on GBM fixtures."""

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
from scprism.run_prism import _initial_posteriors, run_prism
from scprism.sampler.protocol import SamplerBackend
from scprism.types import Prism, RefPhi

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.backend_runtime import (  # noqa: E402
    Acceleration,
    BackendName,
    BenchmarkSkip,
    Device,
    ThreadConfig,
    Variant,
    Workload,
    available_deconvolution_backends,
    filter_backend_specs,
    filter_skips,
    parse_csv_values,
    parse_variants,
    resolve_thread_config,
    thread_context,
    warm_up_devices,
)

Mode = Workload

DATA = ROOT / "tests" / "data" / "gbm"
GENERATED_DATA = ROOT / "tests" / "generated" / "gbm"
N_SUBSAMPLE = 5
FAST_CHAIN_LENGTH = 500
FAST_BURN_IN = 200
FAST_THINNING = 2


@dataclass(frozen=True)
class RunTiming:
    backend: str
    device: Device
    workload: Mode
    variant: Variant
    seconds: float
    theta: np.ndarray
    method: str = "bayesprism"
    acceleration: Acceleration = "cpu"
    # theta_cv is only populated for workflow-mode runs: run_prism's final
    # theta pass computes it directly at cell-type resolution. Sampler-mode
    # runs merge cell states to cell types via merge_k, which zeros theta_cv
    # rather than recomputing it (see joint_post.merge_k), so it's left None
    # there instead of plotting a meaningless all-zero comparison.
    theta_cv: np.ndarray | None = None
    cell_names: tuple[str, ...] = ()


@dataclass(frozen=True)
class BenchmarkRow:
    method: str
    backend: str
    device: Device
    acceleration: Acceleration
    workload: Mode
    variant: Variant
    seconds: float
    speedup_vs_exact: float | None
    max_theta_delta_vs_exact: float | None
    max_theta_delta_vs_r: float | None


@dataclass(frozen=True)
class BenchmarkMetadata:
    fixture_dir: str
    sample_count: int
    gene_count: int
    cell_state_count: int
    chain_length: int
    burn_in: int
    thinning: int
    parallelism: str
    sample_n_jobs: int
    blas_threads: int | None
    torch_threads: int | None
    torch_interop_threads: int | None
    cpu_count: int
    threadpoolctl_available: bool
    skips: list[dict[str, object]]
    deterministic_max_iter: int | None = None


def resolve_data_dir(
    data_dir: Path | None = None,
    generated: bool = False,
) -> Path:
    return data_dir if data_dir is not None else (GENERATED_DATA if generated else DATA)


def _load_csv(
    data_dir: Path,
    name: str,
) -> tuple[np.ndarray, tuple[str, ...], tuple[str, ...]]:
    import pandas as pd

    df = pd.read_csv(data_dir / name, index_col=0)
    return df.to_numpy(dtype=np.float64), tuple(df.index), tuple(df.columns)


def _load_map(data_dir: Path, name: str = "gbm_map.csv.gz") -> dict[str, tuple[str, ...]]:
    import pandas as pd

    df = pd.read_csv(data_dir / name)
    map_: dict[str, list[str]] = {}
    for _, row in df.iterrows():
        cell_type = str(row["cell_type"])
        cell_state = str(row["cell_state"])
        map_.setdefault(cell_type, []).append(cell_state)
    return {cell_type: tuple(states) for cell_type, states in map_.items()}


def _load_ctrl(data_dir: Path) -> dict[str, object]:
    import pandas as pd

    df = pd.read_csv(data_dir / "gbm_ctrl.csv.gz")
    row = df.iloc[0]
    return {
        "chain_length": int(row["chain_length"]),
        "burn_in": int(row["burn_in"]),
        "thinning": int(row["thinning"]),
        "alpha": float(row["alpha"]),
        "seed": int(row["seed"]),
        "sigma": float(row["sigma"]),
        "optimizer": str(row["optimizer"]),
    }


def _build_prism_and_options(
    quick: bool,
    full: bool,
    data_dir: Path | None = None,
    generated: bool = False,
) -> tuple[Prism, dict[str, object], dict[str, object]]:
    fixture_dir = resolve_data_dir(data_dir, generated)
    if not fixture_dir.exists():
        raise FileNotFoundError(f"GBM fixture directory not found: {fixture_dir}")

    phi_cs, cs_names, gene_names = _load_csv(fixture_dir, "gbm_phi_cs.csv.gz")
    phi_ct, ct_names, _ = _load_csv(fixture_dir, "gbm_phi_ct.csv.gz")
    mixture_full, sample_names_full, _ = _load_csv(fixture_dir, "gbm_mixture.csv.gz")
    ctrl_d = _load_ctrl(fixture_dir)
    map_ = _load_map(fixture_dir)

    key = (fixture_dir / "gbm_key.txt").read_text().strip()
    pseudo_min = float((fixture_dir / "gbm_pseudo_min.txt").read_text().strip())
    if full:
        n_samples = mixture_full.shape[0]
    elif quick:
        n_samples = 2
    else:
        n_samples = N_SUBSAMPLE

    prism = Prism(
        phi_cell_state=RefPhi(
            phi=phi_cs,
            cell_names=cs_names,
            gene_names=gene_names,
            pseudo_min=pseudo_min,
        ),
        phi_cell_type=RefPhi(
            phi=phi_ct,
            cell_names=ct_names,
            gene_names=gene_names,
            pseudo_min=pseudo_min,
        ),
        map=map_,
        key=key,
        mixture=mixture_full[:n_samples],
        sample_names=sample_names_full[:n_samples],
    )
    if quick:
        gibbs = dict(
            chain_length=40,
            burn_in=20,
            thinning=2,
            alpha=float(ctrl_d["alpha"]),
            seed=int(ctrl_d["seed"]),
        )
    elif full:
        gibbs = dict(
            chain_length=int(ctrl_d["chain_length"]),
            burn_in=int(ctrl_d["burn_in"]),
            thinning=int(ctrl_d["thinning"]),
            alpha=float(ctrl_d["alpha"]),
            seed=int(ctrl_d["seed"]),
        )
    else:
        gibbs = dict(
            chain_length=FAST_CHAIN_LENGTH,
            burn_in=FAST_BURN_IN,
            thinning=FAST_THINNING,
            alpha=float(ctrl_d["alpha"]),
            seed=int(ctrl_d["seed"]),
        )
    opt = dict(sigma=float(ctrl_d["sigma"]), optimizer=str(ctrl_d["optimizer"]), n_jobs=1)
    return prism, gibbs, opt


@dataclass(frozen=True)
class _RunOutput:
    theta: np.ndarray
    theta_cv: np.ndarray | None = None
    cell_names: tuple[str, ...] = ()


def _time_call(
    fn: Callable[[], _RunOutput],
    synchronize: Callable[[], None] | None,
) -> tuple[float, _RunOutput]:
    if synchronize is not None:
        synchronize()
    start = time.perf_counter()
    output = fn()
    if synchronize is not None:
        synchronize()
    return time.perf_counter() - start, output


def _run_sampler(
    backend: SamplerBackend,
    prism: Prism,
    control: dict[str, object],
    method: str,
    n_jobs: int,
) -> _RunOutput:
    """Time the initial-inference step exactly as ``run_prism`` performs it.

    Delegates to ``run_prism``'s own ``_initial_posteriors`` rather than calling
    ``run_all_joint`` directly, so this mode cannot drift away from the library
    it is supposed to be measuring. It did drift: ``run_all_joint`` builds the
    ``(N, G, K_state)`` cell-state Z and ships it to the host, which
    ``run_prism`` stopped doing for InstaPrism. The two modes then
    measured different work, and on a discrete GPU ``workflow`` came out *faster*
    than ``sampler`` despite also doing the reference update and the final theta
    pass -- 3.012 s against 0.933 s on a Titan Xp -- because the return leg it
    skips outweighs everything it adds. The sampler row was timing a path
    nothing takes by default.

    Gibbs is unaffected: ``_initial_posteriors`` routes it through
    ``run_all_joint`` (or the merged Triton kernel), which is what ``run_prism``
    does too.

    With both modes on the same inference step, ``workflow - sampler`` isolates
    the reference-update and final-theta cost, which is what the pair is for.
    Reported theta is unchanged on InstaPrism and Gibbs, since merging theta
    never needed Z.
    """
    # Raw control, not normalized: every backend normalizes internally, and
    # ``run_prism`` only pre-normalizes because it reads the result itself.
    _, jp_type = _initial_posteriors(
        prism,
        backend,
        method,
        control,
        n_jobs=n_jobs,
        progress=False,
        keep_cell_state_z=False,
    )
    return _RunOutput(theta=jp_type.theta)


def _run_workflow(
    method: str,
    backend: str,
    device: str,
    prism: Prism,
    control: dict[str, object],
    optimization_options: dict[str, object],
    progress: bool,
    n_jobs: int,
) -> _RunOutput:
    api_backend = f"torch_{device}" if backend.startswith("torch") else "numpy"
    result = run_prism(
        prism,
        update_gibbs=True,
        inference_options=control,
        optimization_options=optimization_options,
        method=method,
        backend=api_backend,
        n_jobs=n_jobs,
        progress=progress,
    )
    assert result.posterior_theta_f is not None
    return _RunOutput(
        theta=result.posterior_theta_f.theta,
        theta_cv=result.posterior_theta_f.theta_cv,
        cell_names=result.posterior_theta_f.cell_names,
    )


def run_benchmarks(
    modes: Sequence[Mode],
    quick: bool = False,
    full: bool = False,
    data_dir: Path | None = None,
    generated: bool = False,
    backend_names: Sequence[BackendName] | Sequence[str] | None = None,
    devices: Sequence[Device] | Sequence[str] | None = None,
    variants: Sequence[Variant] | None = None,
    progress: bool = False,
    thread_config: ThreadConfig | None = None,
    deterministic_max_iter: int | None = None,
    on_timing: Callable[[list[RunTiming]], None] | None = None,
) -> list[RunTiming]:
    """Time every selected (backend, mode, variant) and return the timings.

    ``on_timing``, if given, is called with the timings so far after each one
    is recorded, so a caller can save results as they arrive instead of losing
    every finished row when a later one crashes the process.
    """
    config = thread_config or resolve_thread_config()
    prism, base_control, optimization_options = _build_prism_and_options(
        quick=quick, full=full, data_dir=data_dir, generated=generated
    )
    timings: list[RunTiming] = []

    specs, _ = available_deconvolution_backends()
    filtered_specs = filter_backend_specs(specs, backend_names, devices, variants)
    # Before the first timed call, so no single spec is charged for CUDA/MPS
    # startup -- see warm_up_devices for the measurement that motivated it.
    warm_up_devices(filtered_specs)
    total = sum(len(spec.variants) * len(modes) for spec in filtered_specs)
    tasks = (
        (spec, mode, variant)
        for spec in filtered_specs
        for mode in modes
        for variant in spec.variants
    )
    with thread_context(config):
        for spec, mode, variant in progress_mod.iter_progress(
            tasks, enabled=progress, total=total, desc="backend benchmarks"
        ):
            if variant == "instaprism":
                control = {"alpha": base_control["alpha"]}
                if deterministic_max_iter is not None:
                    control["max_iter"] = deterministic_max_iter
                elif variant == "instaprism":
                    control["max_iter"] = max(100, 2 * prism.phi_cell_state.phi.shape[0])
            else:
                control = {**base_control, "allocation_sampler": variant}
            optimization_options = {
                **optimization_options,
                "n_jobs": config.sample_n_jobs,
            }
            backend = spec.factory()

            def _run() -> _RunOutput:
                if mode == "sampler":
                    return _run_sampler(
                        backend, prism, control, spec.method, n_jobs=config.sample_n_jobs
                    )
                return _run_workflow(
                    spec.method,
                    spec.backend,
                    spec.device,
                    prism,
                    control,
                    optimization_options,
                    progress,
                    config.sample_n_jobs,
                )

            seconds, output = _time_call(_run, spec.synchronize)
            timings.append(
                RunTiming(
                    backend=spec.backend,
                    device=spec.device,
                    workload=mode,
                    variant=variant,
                    seconds=seconds,
                    theta=output.theta,
                    method=spec.method,
                    acceleration=spec.acceleration,
                    theta_cv=output.theta_cv,
                    cell_names=output.cell_names,
                )
            )
            if on_timing is not None:
                on_timing(timings)
    return timings


def max_abs_delta(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.max(np.abs(left - right)))


def summarize_results(
    timings: Sequence[RunTiming],
    r_theta_by_mode: dict[Mode, np.ndarray | None] | None = None,
) -> list[BenchmarkRow]:
    r_theta_by_mode = r_theta_by_mode or {}
    exact_by_mode = {
        timing.workload: timing
        for timing in timings
        if timing.backend == "numpy" and timing.device == "n/a" and timing.variant == "exact"
    }
    rows: list[BenchmarkRow] = []
    for timing in timings:
        exact = exact_by_mode.get(timing.workload)
        speedup = None if exact is None else exact.seconds / timing.seconds
        delta_exact = None if exact is None else max_abs_delta(timing.theta, exact.theta)
        r_theta = r_theta_by_mode.get(timing.workload)
        delta_r = None if r_theta is None else max_abs_delta(timing.theta, r_theta)
        rows.append(
            BenchmarkRow(
                method=timing.method,
                backend=timing.backend,
                device=timing.device,
                acceleration=timing.acceleration,
                workload=timing.workload,
                variant=timing.variant,
                seconds=timing.seconds,
                speedup_vs_exact=speedup,
                max_theta_delta_vs_exact=delta_exact,
                max_theta_delta_vs_r=delta_r,
            )
        )
    return rows


def plot_uncertainty_comparison(timings: Sequence[RunTiming], output_path: Path) -> None:
    """Plot theta_cv (coefficient of variation) per cell type across methods.

    Compares Gibbs's empirical (Monte Carlo) uncertainty across variants for the
    same fixture. Only workflow-mode runs carry a real theta_cv (see
    ``RunTiming.theta_cv``); InstaPrism has no uncertainty estimate and is
    skipped since its theta_cv is always NaN.
    """
    try:
        import matplotlib

        matplotlib.use("Agg")  # this only ever saves to file, never displays
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "plot_uncertainty_comparison requires matplotlib. "
            "Install with: python -m pip install matplotlib"
        ) from exc

    usable = [
        t
        for t in timings
        if t.workload == "workflow" and t.theta_cv is not None and not np.isnan(t.theta_cv).all()
    ]
    if not usable:
        print("No workflow-mode runs with usable theta_cv; skipping uncertainty plot.")
        return

    cell_names = usable[0].cell_names
    K = len(cell_names)
    labels = [f"{t.method}:{t.variant}\n{t.backend}/{t.device}" for t in usable]

    ncols = min(K, 4)
    nrows = math.ceil(K / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3 * nrows), squeeze=False)
    for k in range(nrows * ncols):
        ax = axes[k // ncols][k % ncols]
        if k >= K:
            ax.axis("off")
            continue
        data = [t.theta_cv[:, k] for t in usable]  # type: ignore[index]
        ax.boxplot(data, tick_labels=labels)
        ax.set_title(cell_names[k])
        ax.set_ylabel("theta_cv")
        ax.tick_params(axis="x", labelrotation=45, labelsize=8)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Wrote uncertainty comparison plot to {output_path}")


def _format_float(value: float | None) -> str:
    if value is None or math.isnan(value):
        return "n/a"
    if value == 0.0:
        return "0"
    if abs(value) < 0.001:
        return f"{value:.3e}"
    return f"{value:.3f}"


def format_markdown_table(rows: Sequence[BenchmarkRow]) -> str:
    headers = [
        "workload",
        "method",
        "backend",
        "device",
        "acceleration",
        "variant",
        "seconds",
        "speedup vs exact",
        "max theta delta vs exact",
        "max theta delta vs R",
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
            _format_float(row.max_theta_delta_vs_exact),
            _format_float(row.max_theta_delta_vs_r),
        ]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def rows_to_jsonable(rows: Sequence[BenchmarkRow]) -> list[dict[str, object]]:
    return [asdict(row) for row in rows]


def _array_key(*parts: str) -> str:
    raw = "__".join(parts)
    return re.sub(r"[^0-9A-Za-z_]+", "_", raw)


def save_outputs_npz(
    path: Path,
    timings: Sequence[RunTiming],
    rows: Sequence[BenchmarkRow],
    metadata: BenchmarkMetadata,
    r_theta_by_mode: dict[Mode, np.ndarray | None],
) -> None:
    """Save benchmark output arrays plus a self-describing manifest."""
    arrays: dict[str, np.ndarray] = {}
    outputs: list[dict[str, object]] = []

    for i, timing in enumerate(timings):
        key = _array_key(
            "theta",
            str(i),
            timing.method,
            timing.workload,
            timing.backend,
            timing.device,
            timing.variant,
        )
        arrays[key] = timing.theta
        outputs.append(
            {
                "kind": "theta",
                "array_key": key,
                "backend": timing.backend,
                "method": timing.method,
                "device": timing.device,
                "acceleration": timing.acceleration,
                "workload": timing.workload,
                "variant": timing.variant,
                "seconds": timing.seconds,
                "shape": list(timing.theta.shape),
                "dtype": str(timing.theta.dtype),
            }
        )

    references: list[dict[str, object]] = []
    for mode, theta in r_theta_by_mode.items():
        if theta is None:
            continue
        key = _array_key("r_theta", mode)
        arrays[key] = theta
        references.append(
            {
                "kind": "r_theta",
                "array_key": key,
                "workload": mode,
                "shape": list(theta.shape),
                "dtype": str(theta.dtype),
            }
        )

    manifest = {
        "schema_version": 1,
        "benchmark": "deconvolution",
        "metadata": asdict(metadata),
        "rows": rows_to_jsonable(rows),
        "outputs": outputs,
        "references": references,
    }
    arrays["manifest_json"] = np.array(json.dumps(manifest, indent=2))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def skips_to_jsonable(skips: Sequence[BenchmarkSkip]) -> list[dict[str, object]]:
    return [asdict(skip) for skip in skips]


def benchmark_metadata(
    quick: bool,
    full: bool,
    data_dir: Path | None = None,
    generated: bool = False,
    skips: Sequence[BenchmarkSkip] = (),
    thread_config: ThreadConfig | None = None,
    deterministic_max_iter: int | None = None,
) -> BenchmarkMetadata:
    config = thread_config or resolve_thread_config()
    prism, control, _ = _build_prism_and_options(
        quick=quick, full=full, data_dir=data_dir, generated=generated
    )
    return BenchmarkMetadata(
        fixture_dir=str(resolve_data_dir(data_dir, generated)),
        sample_count=prism.mixture.shape[0],
        gene_count=prism.mixture.shape[1],
        cell_state_count=prism.phi_cell_state.phi.shape[0],
        chain_length=int(control["chain_length"]),
        burn_in=int(control["burn_in"]),
        thinning=int(control["thinning"]),
        parallelism=config.parallelism,
        sample_n_jobs=config.sample_n_jobs,
        blas_threads=config.blas_threads,
        torch_threads=config.torch_threads,
        torch_interop_threads=config.torch_interop_threads,
        cpu_count=config.cpu_count,
        threadpoolctl_available=config.threadpoolctl_available,
        skips=skips_to_jsonable(skips),
        deterministic_max_iter=deterministic_max_iter,
    )


def _load_r_theta_by_mode(
    quick: bool,
    full: bool,
    data_dir: Path | None = None,
    generated: bool = False,
) -> dict[Mode, np.ndarray | None]:
    fixture_dir = resolve_data_dir(data_dir, generated)
    theta_final = None
    theta_ini = None
    if (fixture_dir / "gbm_theta_final.csv.gz").exists():
        theta_final, _, _ = _load_csv(fixture_dir, "gbm_theta_final.csv.gz")
    if (fixture_dir / "gbm_theta_ini_ct.csv.gz").exists():
        theta_ini, _, _ = _load_csv(fixture_dir, "gbm_theta_ini_ct.csv.gz")
    reference_shape = (
        theta_final.shape[0]
        if theta_final is not None
        else (theta_ini.shape[0] if theta_ini is not None else 0)
    )
    if full:
        n_samples = reference_shape
    elif quick:
        n_samples = 2
    else:
        n_samples = N_SUBSAMPLE
    return {
        "sampler": None if theta_ini is None else theta_ini[:n_samples],
        "workflow": None if theta_final is None else theta_final[:n_samples],
    }


def _parse_modes(value: str) -> list[Mode]:
    if value == "all":
        return ["sampler", "workflow"]
    if value == "sampler" or value == "workflow":
        return [value]
    raise ValueError(f"unknown benchmark mode: {value}")


def _apply_accelerated_defaults(
    backends: list[str] | None,
    devices: list[str] | None,
    variants: list[Variant] | None,
) -> tuple[list[str], list[str], list[Variant]]:
    """Preset for exact Gibbs plus deterministic CPU/GPU accelerated methods."""
    resolved_backends = backends or [
        "numpy",
        "torch",
        "instaprism",
        "torch_instaprism",
    ]
    resolved_devices = devices or ["n/a", "cuda"]
    resolved_variants = variants or ["exact", "instaprism"]
    return resolved_backends, resolved_devices, resolved_variants


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("all", "sampler", "workflow"),
        default="all",
        help="Benchmark sampler-only, workflow, or both modes.",
    )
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
        help="Use server-generated GBM fixtures under tests/generated/gbm."
        "Defaults to using the bundled files under tests/data.",
    )
    source_group.add_argument(
        "--data-dir",
        type=Path,
        help="Override the GBM fixture directory.",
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
        "--accelerated",
        action="store_true",
        help=(
            "Benchmark the accelerated exact/InstaPrism preset: "
            "NumPy exact baseline, Numba-backed InstaPrism CPU path, and "
            "Torch CUDA paths when available."
        ),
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
        "--uncertainty-plot",
        type=Path,
        help=(
            "Optional path to save a PNG comparing theta_cv (uncertainty) across "
            "methods per cell type, for workflow-mode runs. Requires matplotlib "
            "(pip install matplotlib)."
        ),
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

    modes = _parse_modes(args.mode)
    backend_names = parse_csv_values(args.backends)
    devices = parse_csv_values(args.devices)
    variants = parse_variants(args.variants)
    if args.accelerated:
        backend_names, devices, variants = _apply_accelerated_defaults(
            backend_names, devices, variants
        )
    thread_config = resolve_thread_config(
        parallelism=args.parallelism,
        n_jobs=args.n_jobs,
        blas_threads=args.blas_threads,
        torch_threads=args.torch_threads,
        torch_interop_threads=args.torch_interop_threads,
    )
    _, skip_candidates = available_deconvolution_backends()
    skips = filter_skips(skip_candidates, backend_names, devices, variants)
    r_theta_by_mode = _load_r_theta_by_mode(
        quick=args.quick,
        full=args.full,
        data_dir=args.data_dir,
        generated=args.generated,
    )
    metadata: BenchmarkMetadata | None = None
    if args.json_out is not None or args.npz_out is not None:
        metadata = benchmark_metadata(
            quick=args.quick,
            full=args.full,
            data_dir=args.data_dir,
            generated=args.generated,
            skips=skips,
            thread_config=thread_config,
            deterministic_max_iter=args.max_iter,
        )

    def _write_json(rows: list[BenchmarkRow], complete: bool) -> None:
        assert args.json_out is not None and metadata is not None
        payload = {
            "metadata": asdict(metadata),
            "complete": complete,
            "rows": rows_to_jsonable(rows),
        }
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.json_out.with_name(args.json_out.name + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2) + "\n")
        tmp.replace(args.json_out)  # never leave a half-written file behind

    def _on_timing(so_far: list[RunTiming]) -> None:
        # Report and save each row as it finishes, so a crash later in the
        # run (seen intermittently at full GBM scale) cannot take the rows
        # already timed with it.
        rows = summarize_results(so_far, r_theta_by_mode)
        print(f"[done] {format_markdown_table(rows[-1:]).splitlines()[-1]}", flush=True)
        if args.json_out is not None:
            _write_json(rows, complete=False)

    timings = run_benchmarks(
        modes=modes,
        quick=args.quick,
        full=args.full,
        data_dir=args.data_dir,
        generated=args.generated,
        backend_names=backend_names,
        devices=devices,
        variants=variants,
        progress=args.progress,
        thread_config=thread_config,
        deterministic_max_iter=args.max_iter,
        on_timing=_on_timing,
    )
    rows = summarize_results(timings, r_theta_by_mode)
    print(format_markdown_table(rows))

    if args.uncertainty_plot is not None:
        plot_uncertainty_comparison(timings, args.uncertainty_plot)

    if args.json_out is not None:
        _write_json(rows, complete=True)

    if args.npz_out is not None:
        assert metadata is not None
        save_outputs_npz(args.npz_out, timings, rows, metadata, r_theta_by_mode)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
