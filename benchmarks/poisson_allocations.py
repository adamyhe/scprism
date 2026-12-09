"""Benchmark exact vs Poisson Gibbs allocation on GBM fixtures."""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from scprism.joint_post import merge_k
from scprism.run_prism import run_prism
from scprism.sampler.numpy_backend import NumpyGibbsBackend
from scprism.sampler.protocol import SamplerBackend
from scprism.types import JointPost, Prism, RefPhi

ROOT = Path(__file__).resolve().parents[1]
Mode = Literal["sampler", "workflow"]
Allocation = Literal["exact", "poisson"]
ALLOCATIONS: tuple[Allocation, ...] = ("exact", "poisson")

DATA = ROOT / "tests" / "data" / "gbm"
N_SUBSAMPLE = 5
FAST_CHAIN_LENGTH = 500
FAST_BURN_IN = 200
FAST_THINNING = 2


@dataclass(frozen=True)
class RunTiming:
    backend: str
    mode: Mode
    allocation_sampler: Allocation
    seconds: float
    theta: np.ndarray


@dataclass(frozen=True)
class BenchmarkRow:
    backend: str
    mode: Mode
    allocation_sampler: Allocation
    seconds: float
    speedup_vs_exact: float | None
    max_theta_delta_vs_exact: float | None
    max_theta_delta_vs_r: float | None


@dataclass(frozen=True)
class BackendSpec:
    name: str
    factory: Callable[[], SamplerBackend]
    synchronize: Callable[[], None] | None = None


def _load_csv(name: str) -> tuple[np.ndarray, tuple[str, ...], tuple[str, ...]]:
    import pandas as pd

    df = pd.read_csv(DATA / name, index_col=0)
    return df.to_numpy(dtype=np.float64), tuple(df.index), tuple(df.columns)


def _load_map(name: str = "gbm_map.csv.gz") -> dict[str, tuple[str, ...]]:
    import pandas as pd

    df = pd.read_csv(DATA / name)
    map_: dict[str, list[str]] = {}
    for _, row in df.iterrows():
        cell_type = str(row["cell_type"])
        cell_state = str(row["cell_state"])
        map_.setdefault(cell_type, []).append(cell_state)
    return {cell_type: tuple(states) for cell_type, states in map_.items()}


def _load_ctrl() -> dict[str, object]:
    import pandas as pd

    df = pd.read_csv(DATA / "gbm_ctrl.csv.gz")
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
) -> tuple[Prism, dict[str, object], dict[str, object]]:
    if not DATA.exists():
        raise FileNotFoundError(f"GBM fixture directory not found: {DATA}")

    phi_cs, cs_names, gene_names = _load_csv("gbm_phi_cs.csv.gz")
    phi_ct, ct_names, _ = _load_csv("gbm_phi_ct.csv.gz")
    mixture_full, sample_names_full, _ = _load_csv("gbm_mixture.csv.gz")
    ctrl_d = _load_ctrl()
    map_ = _load_map()

    key = (DATA / "gbm_key.txt").read_text().strip()
    pseudo_min = float((DATA / "gbm_pseudo_min.txt").read_text().strip())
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


def _available_backends() -> list[BackendSpec]:
    specs: list[BackendSpec] = [
        BackendSpec("numpy", NumpyGibbsBackend),
    ]
    try:
        import torch

        from scprism.sampler.torch_backend import TorchGibbsBackend
    except ImportError:
        return specs

    specs.append(
        BackendSpec(
            "torch_cpu",
            lambda: TorchGibbsBackend(device="cpu", dtype=torch.float64, compile=False),
        )
    )
    if torch.cuda.is_available():
        specs.append(
            BackendSpec(
                "torch_cuda",
                lambda: TorchGibbsBackend(device="cuda", dtype=torch.float32, compile=False),
                synchronize=torch.cuda.synchronize,
            )
        )
    return specs


def _time_call(
    fn: Callable[[], np.ndarray],
    synchronize: Callable[[], None] | None,
) -> tuple[float, np.ndarray]:
    if synchronize is not None:
        synchronize()
    start = time.perf_counter()
    theta = fn()
    if synchronize is not None:
        synchronize()
    return time.perf_counter() - start, theta


def _run_sampler(
    backend: SamplerBackend,
    prism: Prism,
    control: dict[str, object],
    n_jobs: int,
) -> np.ndarray:
    Z, theta, theta_cv, elbo = backend.run_all_joint(
        prism.mixture,
        prism.phi_cell_state.phi,
        control,
        n_jobs=n_jobs,
    )
    jp_state = JointPost(
        Z=Z,
        theta=theta,
        theta_cv=theta_cv,
        constant=elbo,
        sample_names=prism.sample_names,
        gene_names=prism.gene_names,
        cell_names=prism.phi_cell_state.cell_names,
    )
    return merge_k(jp_state, prism.map).theta


def _run_workflow(
    backend_name: str,
    prism: Prism,
    control: dict[str, object],
    optimization_options: dict[str, object],
) -> np.ndarray:
    api_backend = backend_name if backend_name.startswith("torch") else "numpy"
    result = run_prism(
        prism,
        update_gibbs=True,
        inference_options=control,
        optimization_options=optimization_options,
        method="bayesprism",
        backend=api_backend,
        n_jobs=1,
    )
    assert result.posterior_theta_f is not None
    return result.posterior_theta_f.theta


def run_benchmarks(
    modes: Sequence[Mode],
    quick: bool = False,
    full: bool = False,
) -> list[RunTiming]:
    prism, base_control, optimization_options = _build_prism_and_options(quick=quick, full=full)
    timings: list[RunTiming] = []

    for spec in _available_backends():
        for mode in modes:
            for allocation in ALLOCATIONS:
                control = {**base_control, "allocation_sampler": allocation}
                backend = spec.factory()

                def _run() -> np.ndarray:
                    if mode == "sampler":
                        return _run_sampler(backend, prism, control, n_jobs=1)
                    return _run_workflow(spec.name, prism, control, optimization_options)

                seconds, theta = _time_call(_run, spec.synchronize)
                timings.append(
                    RunTiming(
                        backend=spec.name,
                        mode=mode,
                        allocation_sampler=allocation,
                        seconds=seconds,
                        theta=theta,
                    )
                )
    return timings


def max_abs_delta(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.max(np.abs(left - right)))


def summarize_results(
    timings: Sequence[RunTiming],
    r_theta_by_mode: dict[Mode, np.ndarray | None] | None = None,
) -> list[BenchmarkRow]:
    r_theta_by_mode = r_theta_by_mode or {}
    exact_by_key = {
        (timing.backend, timing.mode): timing
        for timing in timings
        if timing.allocation_sampler == "exact"
    }
    rows: list[BenchmarkRow] = []
    for timing in timings:
        exact = exact_by_key.get((timing.backend, timing.mode))
        speedup = None if exact is None else exact.seconds / timing.seconds
        delta_exact = None if exact is None else max_abs_delta(timing.theta, exact.theta)
        r_theta = r_theta_by_mode.get(timing.mode)
        delta_r = None if r_theta is None else max_abs_delta(timing.theta, r_theta)
        rows.append(
            BenchmarkRow(
                backend=timing.backend,
                mode=timing.mode,
                allocation_sampler=timing.allocation_sampler,
                seconds=timing.seconds,
                speedup_vs_exact=speedup,
                max_theta_delta_vs_exact=delta_exact,
                max_theta_delta_vs_r=delta_r,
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


def format_markdown_table(rows: Sequence[BenchmarkRow]) -> str:
    headers = [
        "backend",
        "mode",
        "allocation",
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
            row.backend,
            row.mode,
            row.allocation_sampler,
            _format_float(row.seconds),
            _format_float(row.speedup_vs_exact),
            _format_float(row.max_theta_delta_vs_exact),
            _format_float(row.max_theta_delta_vs_r),
        ]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def rows_to_jsonable(rows: Sequence[BenchmarkRow]) -> list[dict[str, object]]:
    return [asdict(row) for row in rows]


def _load_r_theta_by_mode(quick: bool, full: bool) -> dict[Mode, np.ndarray | None]:
    theta_final, _, _ = _load_csv("gbm_theta_final.csv.gz")
    theta_ini, _, _ = _load_csv("gbm_theta_ini_ct.csv.gz")
    if full:
        n_samples = theta_final.shape[0]
    elif quick:
        n_samples = 2
    else:
        n_samples = N_SUBSAMPLE
    return {
        "sampler": theta_ini[:n_samples],
        "workflow": theta_final[:n_samples],
    }


def _parse_modes(value: str) -> list[Mode]:
    if value == "all":
        return ["sampler", "workflow"]
    if value == "sampler" or value == "workflow":
        return [value]
    raise ValueError(f"unknown benchmark mode: {value}")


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
    parser.add_argument(
        "--json-out",
        type=Path,
        help="Optional path for machine-readable benchmark results.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    modes = _parse_modes(args.mode)
    timings = run_benchmarks(modes=modes, quick=args.quick, full=args.full)
    rows = summarize_results(timings, _load_r_theta_by_mode(quick=args.quick, full=args.full))
    print(format_markdown_table(rows))

    if args.json_out is not None:
        args.json_out.write_text(json.dumps(rows_to_jsonable(rows), indent=2) + "\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
