"""B1: Head-to-head TCGA-GBM deconvolution, phase breakdown, memory, and R accuracy.

Runs each backend configuration in an isolated subprocess so host RSS
(``ru_maxrss``) and GPU peak VRAM are uncontaminated across backends, and CPU
NumPy/Numba runs never load PyTorch shared libraries.

Outputs:
  - ``b1_gbm_deconv.json``: metadata + per-config timing, phase breakdown,
    memory, and accuracy metrics against R BayesPrism & R InstaPrism.
  - ``b1_gbm_deconv_arrays.npz``: raw posterior arrays for scatter/uncertainty
    figures in ``scprism-paper``.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np

from benchmarks.paper.common import (
    DEFAULT_GBM_DIR,
    REPO_ROOT,
    accuracy_metrics,
    collect_system_metadata,
    current_rss_mb,
    load_gbm_fixture,
    peak_gpu_vram_mb,
    peak_rss_mb,
    reset_gpu_peak,
    summarize_times,
    sync_device,
    write_json_atomic,
)


def _make_backend_obj(method: str, backend: str, use_triton: bool | None):
    if method == "bayesprism":
        if backend == "numpy":
            from scprism.sampler.numpy_backend import NumpyGibbsBackend

            return NumpyGibbsBackend()
        from scprism.sampler.torch_backend import TorchGibbsBackend

        dev = None if backend == "torch" else backend.removeprefix("torch_")
        return TorchGibbsBackend(device=dev, use_triton=use_triton)
    if method == "instaprism":
        if backend == "numpy":
            from scprism.sampler.instaprism_backend import InstaPrismBackend

            return InstaPrismBackend()
        from scprism.sampler.torch_backend import TorchInstaPrismBackend

        dev = None if backend == "torch" else backend.removeprefix("torch_")
        return TorchInstaPrismBackend(device=dev, use_triton=use_triton)
    raise ValueError(f"Unknown method={method!r}")


def _run_worker(spec: dict[str, Any], out_json: Path, out_npz: Path | None) -> None:
    """Execute one isolated benchmark configuration inside a clean subprocess."""
    from scprism.optimization.map_optim import normalize_optimization_options
    from scprism.run_prism import (
        _initial_posteriors,
        _method_options,
        _normalize_backend_options,
        _run_final_inference,
    )
    from scprism.update_reference import update_reference

    data_dir = Path(spec["data_dir"])
    n_samples = spec.get("n_samples")
    method = str(spec["method"])
    backend = str(spec["backend"])
    variant = str(spec["variant"])
    n_jobs = int(spec["n_jobs"])
    repeats = int(spec["repeats"])
    warmup = bool(spec.get("warmup", True))
    use_triton = spec.get("use_triton", None)
    max_iter_opt = int(spec.get("opt_max_iter", 500))
    chain_override = spec.get("chain_override")

    prism, r_refs, gibbs_ctrl, opt_ctrl = load_gbm_fixture(data_dir, n_samples=n_samples)
    opt_ctrl = dict(opt_ctrl, max_iter=max_iter_opt, n_jobs=n_jobs)
    norm_opt = normalize_optimization_options(opt_ctrl)
    norm_opt["n_jobs"] = n_jobs

    backend_obj = _make_backend_obj(method, backend, use_triton)
    if method == "bayesprism":
        inf_raw = dict(gibbs_ctrl)
        if chain_override is not None:
            inf_raw.update(chain_override)
        inf_raw["allocation_sampler"] = variant
    else:
        inf_raw = dict(_method_options("instaprism", None, prism.phi_cell_state.phi.shape[0]) or {})
    norm_inf = _normalize_backend_options(backend_obj, inf_raw)
    if prism.phi_cell_state.pseudo_min == 0.0:
        norm_inf = dict(norm_inf)
        norm_inf["alpha"] = max(1.0, float(norm_inf["alpha"]))

    def _run_once():
        sync_device(backend)
        t0 = time.perf_counter()
        jp_cs, jp_ct = _initial_posteriors(
            prism,
            backend_obj,
            method,
            norm_inf,
            n_jobs=n_jobs,
            progress=False,
            keep_cell_state_z=False,
        )
        sync_device(backend)
        t1 = time.perf_counter()
        psi = update_reference(
            Z=jp_ct.Z,
            Z_gt=jp_ct.Z_gt,
            Z_ng_mal=jp_ct.Z_ng_mal,
            phi_prime=prism.phi_cell_type,
            map=prism.map,
            key=prism.key,
            optimization_options=norm_opt,
            sample_names=prism.sample_names,
            progress=False,
        )
        sync_device(backend)
        t2 = time.perf_counter()
        theta_f = _run_final_inference(
            reference=psi,
            mixture=prism.mixture,
            sample_names=prism.sample_names,
            inference_options=norm_inf,
            backend=backend_obj,
            n_jobs=n_jobs,
            progress=False,
        )
        sync_device(backend)
        t3 = time.perf_counter()
        return (t1 - t0, t2 - t1, t3 - t2, t3 - t0), jp_cs, jp_ct, theta_f

    rss_before = current_rss_mb()
    if warmup:
        _run_once()

    reset_gpu_peak(backend)
    tracemalloc.start()
    init_ts, ref_ts, final_ts, total_ts = [], [], [], []
    last_jp_cs = last_jp_ct = last_theta_f = None
    for _ in range(repeats):
        (t_init, t_ref, t_fin, t_tot), last_jp_cs, last_jp_ct, last_theta_f = _run_once()
        init_ts.append(t_init)
        ref_ts.append(t_ref)
        final_ts.append(t_fin)
        total_ts.append(t_tot)
    _, py_peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss_peak = peak_rss_mb()
    vram_alloc, vram_res = peak_gpu_vram_mb(backend)

    assert last_jp_cs is not None and last_jp_ct is not None and last_theta_f is not None

    # Align columns to R references and compute accuracy metrics.
    def _align(arr: np.ndarray, cols: tuple[str, ...], ref_df) -> tuple[np.ndarray, np.ndarray]:
        ref_cols = list(ref_df.columns)
        idx = [cols.index(c) for c in ref_cols]
        return arr[:, idx], ref_df.to_numpy(dtype=np.float64)

    acc: dict[str, Any] = {}
    if "r_bayesprism_theta_ini_ct" in r_refs:
        p, r = _align(last_jp_ct.theta, last_jp_ct.cell_names, r_refs["r_bayesprism_theta_ini_ct"])
        acc["vs_r_bayesprism_theta_ini_ct"] = accuracy_metrics(p, r)
    if "r_bayesprism_theta_final" in r_refs:
        p, r = _align(
            last_theta_f.theta, last_theta_f.cell_names, r_refs["r_bayesprism_theta_final"]
        )
        acc["vs_r_bayesprism_theta_final"] = accuracy_metrics(p, r)
    if "r_bayesprism_theta_cv_final" in r_refs and method == "bayesprism":
        p_cv, r_cv = _align(
            last_theta_f.theta_cv, last_theta_f.cell_names, r_refs["r_bayesprism_theta_cv_final"]
        )
        p_th, r_th = _align(
            last_theta_f.theta, last_theta_f.cell_names, r_refs["r_bayesprism_theta_final"]
        )
        stable = (p_th >= 0.05) & (r_th >= 0.05)
        acc["vs_r_bayesprism_theta_cv_final_ge005"] = accuracy_metrics(p_cv[stable], r_cv[stable])
    if "r_instaprism_theta_ct" in r_refs:
        p, r = _align(last_jp_ct.theta, last_jp_ct.cell_names, r_refs["r_instaprism_theta_ct"])
        acc["vs_r_instaprism_theta_ini_ct"] = accuracy_metrics(p, r)
    if "r_instaprism_theta_cs" in r_refs:
        p, r = _align(last_jp_cs.theta, last_jp_cs.cell_names, r_refs["r_instaprism_theta_cs"])
        acc["vs_r_instaprism_theta_ini_cs"] = accuracy_metrics(p, r)

    row = {
        "label": spec["label"],
        "method": method,
        "backend": backend,
        "variant": variant,
        "n_jobs": n_jobs,
        "uses_triton": bool(getattr(backend_obj, "uses_triton", False)),
        "dtype": str(getattr(backend_obj, "dtype", "float64")),
        "opt_max_iter": max_iter_opt,
        "shape": {
            "N": int(prism.mixture.shape[0]),
            "G": int(prism.mixture.shape[1]),
            "K_state": int(prism.phi_cell_state.phi.shape[0]),
            "C_type": int(prism.phi_cell_type.phi.shape[0]),
        },
        "timing": {
            "total": summarize_times(total_ts),
            "initial_inference": summarize_times(init_ts),
            "reference_update": summarize_times(ref_ts),
            "final_theta": summarize_times(final_ts),
        },
        "memory": {
            "rss_before_mb": round(rss_before, 2) if rss_before is not None else None,
            "peak_rss_mb": round(rss_peak, 2),
            "rss_delta_mb": round(rss_peak - rss_before, 2) if rss_before is not None else None,
            "python_tracemalloc_peak_mb": round(py_peak_bytes / (1024.0 * 1024.0), 2),
            "peak_vram_alloc_mb": vram_alloc,
            "peak_vram_reserved_mb": vram_res,
        },
        "accuracy": acc,
    }
    write_json_atomic(out_json, row)
    if out_npz is not None:
        out_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_npz,
            theta_ini_ct=last_jp_ct.theta,
            theta_ini_cs=last_jp_cs.theta,
            theta_final=last_theta_f.theta,
            theta_cv_final=last_theta_f.theta_cv,
            cell_types=np.asarray(last_theta_f.cell_names),
            cell_states=np.asarray(last_jp_cs.cell_names),
            sample_names=np.asarray(last_theta_f.sample_names),
        )


def _default_specs(
    *,
    data_dir: Path,
    preset: str,
    n_jobs: int,
    repeats: int,
    include_slow: bool,
    include_torch_cpu: bool,
    has_cuda: bool,
    has_mps: bool,
) -> list[dict[str, Any]]:
    if preset == "quick":
        n_samples = 10
        chain_override = {"chain_length": 100, "burn_in": 50, "thinning": 2}
        fast_rep = max(1, repeats)
        slow_rep = 1
    else:
        n_samples = None
        chain_override = None
        fast_rep = repeats
        slow_rep = repeats

    base = {
        "data_dir": str(data_dir),
        "n_samples": n_samples,
        "chain_override": chain_override,
        "opt_max_iter": 500,
    }
    specs: list[dict[str, Any]] = [
        {
            **base,
            "label": "instaprism_cpu_1t",
            "method": "instaprism",
            "backend": "numpy",
            "variant": "instaprism",
            "n_jobs": 1,
            "repeats": fast_rep,
            "warmup": True,
        },
        {
            **base,
            "label": f"instaprism_cpu_{n_jobs}t",
            "method": "instaprism",
            "backend": "numpy",
            "variant": "instaprism",
            "n_jobs": n_jobs,
            "repeats": fast_rep,
            "warmup": True,
        },
    ]
    if include_torch_cpu:
        specs.append(
            {
                **base,
                "label": f"instaprism_torch_cpu_{n_jobs}t",
                "method": "instaprism",
                "backend": "torch_cpu",
                "variant": "instaprism",
                "n_jobs": n_jobs,
                "repeats": fast_rep,
                "warmup": True,
            }
        )
    if has_cuda:
        specs.extend(
            [
                {
                    **base,
                    "label": "instaprism_cuda",
                    "method": "instaprism",
                    "backend": "torch_cuda",
                    "variant": "instaprism",
                    "n_jobs": n_jobs,
                    "repeats": fast_rep,
                    "warmup": True,
                },
                {
                    **base,
                    "label": "bayesprism_exact_cuda_triton",
                    "method": "bayesprism",
                    "backend": "torch_cuda",
                    "variant": "exact",
                    "use_triton": True,
                    "n_jobs": n_jobs,
                    "repeats": fast_rep,
                    "warmup": True,
                },
                {
                    **base,
                    "label": "bayesprism_poisson_cuda",
                    "method": "bayesprism",
                    "backend": "torch_cuda",
                    "variant": "poisson",
                    "n_jobs": n_jobs,
                    "repeats": fast_rep,
                    "warmup": True,
                },
            ]
        )
        if include_slow:
            specs.append(
                {
                    **base,
                    "label": "bayesprism_exact_cuda_notriton",
                    "method": "bayesprism",
                    "backend": "torch_cuda",
                    "variant": "exact",
                    "use_triton": False,
                    "n_jobs": n_jobs,
                    "repeats": slow_rep,
                    "warmup": False,
                }
            )
    if has_mps:
        specs.append(
            {
                **base,
                "label": "instaprism_mps",
                "method": "instaprism",
                "backend": "torch_mps",
                "variant": "instaprism",
                "n_jobs": n_jobs,
                "repeats": fast_rep,
                "warmup": True,
            }
        )
    if include_slow or preset == "quick":
        specs.extend(
            [
                {
                    **base,
                    "label": f"bayesprism_exact_numpy_{n_jobs}t",
                    "method": "bayesprism",
                    "backend": "numpy",
                    "variant": "exact",
                    "n_jobs": n_jobs,
                    "repeats": slow_rep,
                    "warmup": True,
                },
                {
                    **base,
                    "label": f"bayesprism_poisson_numpy_{n_jobs}t",
                    "method": "bayesprism",
                    "backend": "numpy",
                    "variant": "poisson",
                    "n_jobs": n_jobs,
                    "repeats": slow_rep,
                    "warmup": False,
                },
            ]
        )
    return specs


def _print_table(rows: list[dict[str, Any]]) -> None:
    headers = [
        "label",
        "total (s)",
        "init (s)",
        "ref_upd (s)",
        "final (s)",
        "peak RSS (MB)",
        "peak VRAM (MB)",
        "r vs R-BP",
        "max|d| vs R-BP",
        "max|d| vs R-IP",
    ]
    print("| " + " | ".join(headers) + " |")
    print("| " + " | ".join(["---"] * len(headers)) + " |")
    for row in rows:
        t = row["timing"]
        m = row["memory"]
        a = row["accuracy"]
        bp = a.get("vs_r_bayesprism_theta_final") or {}
        ip = a.get("vs_r_instaprism_theta_ini_ct") or {}
        vram = f"{m['peak_vram_alloc_mb']:.1f}" if m["peak_vram_alloc_mb"] is not None else "n/a"
        r_bp = f"{bp['pearson_r']:.5f}" if bp.get("pearson_r") is not None else "n/a"
        md_bp = f"{bp['max_abs_diff']:.4f}" if bp.get("max_abs_diff") is not None else "n/a"
        md_ip = f"{ip['max_abs_diff']:.2e}" if ip.get("max_abs_diff") is not None else "n/a"
        vals = [
            row["label"],
            f"{t['total']['median_s']:.3f}",
            f"{t['initial_inference']['median_s']:.3f}",
            f"{t['reference_update']['median_s']:.3f}",
            f"{t['final_theta']['median_s']:.3f}",
            f"{m['peak_rss_mb']:.1f}",
            vram,
            r_bp,
            md_bp,
            md_ip,
        ]
        print("| " + " | ".join(vals) + " |")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=("quick", "paper"), default="paper")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_GBM_DIR)
    parser.add_argument("--out-dir", type=Path, default=Path("benchmarks/paper/results"))
    parser.add_argument("--n-jobs", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--include-slow",
        action="store_true",
        help="Include slow NumPy Gibbs & non-Triton CUDA Gibbs rows on full GBM.",
    )
    parser.add_argument("--include-torch-cpu", action="store_true")
    parser.add_argument("--labels", type=str, default=None, help="Comma-separated label filter.")
    # Internal subprocess worker hooks.
    parser.add_argument("--_worker-spec", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--_worker-json", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--_worker-npz", type=Path, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if args._worker_spec is not None:
        assert args._worker_json is not None
        _run_worker(json.loads(args._worker_spec), args._worker_json, args._worker_npz)
        return 0

    meta = collect_system_metadata(probe_torch=True)
    specs = _default_specs(
        data_dir=args.data_dir,
        preset=args.preset,
        n_jobs=args.n_jobs,
        repeats=args.repeats,
        include_slow=args.include_slow,
        include_torch_cpu=args.include_torch_cpu,
        has_cuda=bool(meta["cuda_available"]),
        has_mps=bool(meta["mps_available"]),
    )
    if args.labels:
        wanted = {s.strip() for s in args.labels.split(",") if s.strip()}
        specs = [s for s in specs if s["label"] in wanted]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    worker_dir = args.out_dir / "_b1_workers"
    worker_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    saved_arrays: dict[str, np.ndarray] = {}
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    env.setdefault("TRITON_CACHE_DIR", "/tmp/triton_cache")

    for spec in specs:
        label = spec["label"]
        w_json = worker_dir / f"{label}.json"
        w_npz = worker_dir / f"{label}.npz"
        print(f"[B1] Running {label} ...", flush=True)
        cmd = [
            sys.executable,
            "-m",
            "benchmarks.paper.bench_gbm_deconv",
            "--_worker-spec",
            json.dumps(spec),
            "--_worker-json",
            str(w_json),
            "--_worker-npz",
            str(w_npz),
        ]
        subprocess.run(cmd, check=True, env=env)
        row = json.loads(w_json.read_text(encoding="utf-8"))
        rows.append(row)
        t_tot = row["timing"]["total"]["median_s"]
        print(
            f"[B1] Done {label}: total={t_tot:.3f}s  "
            f"RSS={row['memory']['peak_rss_mb']:.1f}MB  "
            f"VRAM={row['memory']['peak_vram_alloc_mb']}MB",
            flush=True,
        )
        if w_npz.exists():
            with np.load(w_npz, allow_pickle=False) as z:
                for k in ("theta_ini_ct", "theta_ini_cs", "theta_final", "theta_cv_final"):
                    saved_arrays[f"{label}__{k}"] = z[k]
                if "cell_types" not in saved_arrays:
                    saved_arrays["cell_types"] = z["cell_types"]
                    saved_arrays["cell_states"] = z["cell_states"]
                    saved_arrays["sample_names"] = z["sample_names"]

    # Include R reference arrays in the bundle for plotting.
    n_ref = 10 if args.preset == "quick" else None
    _, r_refs, _, _ = load_gbm_fixture(args.data_dir, n_samples=n_ref)
    for rk, df in r_refs.items():
        saved_arrays[rk] = df.to_numpy(dtype=np.float64)
        saved_arrays[f"{rk}__cols"] = np.asarray(df.columns.astype(str))

    payload = {
        "benchmark": "B1_gbm_deconv",
        "preset": args.preset,
        "metadata": meta,
        "rows": rows,
    }
    write_json_atomic(args.out_dir / "b1_gbm_deconv.json", payload)
    np.savez_compressed(args.out_dir / "b1_gbm_deconv_arrays.npz", **saved_arrays)
    print()
    _print_table(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
