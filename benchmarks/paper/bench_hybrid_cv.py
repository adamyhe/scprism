"""B6: Hybrid fixed-point + single-pass Gibbs uncertainty (``compute_cv=True``) benchmark.

Evaluates both deconvolution (``Prism.run(method="instaprism", compute_cv=True)``)
and 20-cycle tumor-program embedding (``learn_embedding(method="fixed_point",
compute_cv=True)``) on TCGA-GBM (N=169, G=16,145, K_state=73, C=6, K_prog=5)
against full BayesPrism Gibbs runs.

Outputs ``b6_hybrid_cv.json`` and ``b6_hybrid_cv_arrays.npz``.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

from benchmarks.paper.bench_embedding import _make_nmf_eta_prior
from benchmarks.paper.common import (
    DEFAULT_GBM_DIR,
    collect_system_metadata,
    load_gbm_fixture,
    peak_gpu_vram_mb,
    reset_gpu_peak,
    summarize_times,
    sync_device,
    write_json_atomic,
)


def _cv_metrics(pred: np.ndarray, ref: np.ndarray, weights: np.ndarray) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, thresh in (("active_1e4", 1e-4), ("substantial_005", 0.05)):
        mask = (weights >= thresh) & np.isfinite(pred) & np.isfinite(ref) & (ref > 0)
        pv = pred[mask]
        rv = ref[mask]
        ratios = pv / rv
        rho = float(stats.spearmanr(pv, rv).statistic) if pv.size > 1 else float("nan")
        pr = float(stats.pearsonr(pv, rv).statistic) if pv.size > 1 else float("nan")
        out[name] = {
            "n": int(mask.sum()),
            "spearman_rho": rho,
            "pearson_r": pr,
            "median_ratio": float(np.median(ratios)) if pv.size > 0 else float("nan"),
            "iqr_ratio": float(np.percentile(ratios, 75) - np.percentile(ratios, 25))
            if pv.size > 0
            else float("nan"),
            "max_abs_diff": float(np.max(np.abs(pv - rv))) if pv.size > 0 else float("nan"),
        }
    return out


def _fraction_metrics(pred: np.ndarray, ref: np.ndarray) -> dict[str, float]:
    diff = pred - ref
    return {
        "pearson_r": float(stats.pearsonr(pred.ravel(), ref.ravel()).statistic),
        "rmse": float(np.sqrt(np.mean(diff**2))),
        "max_abs_diff": float(np.max(np.abs(diff))),
    }


def _time_fn(fn, backend: str, repeats: int, warmup: bool = True):
    res = None
    if warmup:
        sync_device(backend)
        res = fn()
        sync_device(backend)
    reset_gpu_peak(backend)
    ts: list[float] = []
    for _ in range(repeats):
        sync_device(backend)
        t0 = time.perf_counter()
        res = fn()
        sync_device(backend)
        ts.append(time.perf_counter() - t0)
    vram_alloc, vram_res = peak_gpu_vram_mb(backend)
    return res, summarize_times(ts), vram_alloc, vram_res


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=("quick", "paper"), default="paper")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_GBM_DIR)
    parser.add_argument("--out-dir", type=Path, default=Path("benchmarks/paper/results"))
    parser.add_argument("--n-jobs", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args(argv)

    from scprism.embedding import learn_embedding
    from scprism.run_prism import run_prism

    meta = collect_system_metadata(probe_torch=True)
    quick = args.preset == "quick"
    has_cuda = bool(meta["cuda_available"])
    n_jobs = args.n_jobs
    reps = 1 if quick else args.repeats

    prism, r_refs, gibbs_ctrl, opt_ctrl = load_gbm_fixture(
        args.data_dir, n_samples=25 if quick else None
    )
    if quick:
        gibbs_ctrl = dict(gibbs_ctrl, chain_length=100, burn_in=50, thinning=2)
    cycle = 5 if quick else 20
    n_programs = 5
    exact_opts = dict(gibbs_ctrl, allocation_sampler="exact")
    # Use a distinct seed for hybrid CV passes so CUDA hybrid runs do not share
    # the reference CUDA Gibbs random stream (apples-to-apples with CPU hybrid).
    hybrid_seed = int(gibbs_ctrl["seed"]) + 1
    hybrid_exact_opts = dict(exact_opts, seed=hybrid_seed)
    hybrid_pois_opts = dict(gibbs_ctrl, allocation_sampler="poisson", seed=hybrid_seed)

    r_theta = (
        r_refs["r_bayesprism_theta_final"]
        .loc[list(prism.sample_names), list(prism.phi_cell_type.cell_names)]
        .to_numpy(dtype=np.float64)
    )
    r_cv = (
        r_refs["r_bayesprism_theta_cv_final"]
        .loc[list(prism.sample_names), list(prism.phi_cell_type.cell_names)]
        .to_numpy(dtype=np.float64)
    )

    deconv_rows: list[dict[str, Any]] = []
    embed_rows: list[dict[str, Any]] = []
    arrays: dict[str, np.ndarray] = {
        "r_bayesprism_theta_final": r_theta,
        "r_bayesprism_theta_cv_final": r_cv,
    }

    # --- Part A: Main Deconvolution (Pure IP vs Hybrid compute_cv=True vs Full BP Exact) ---
    deconv_specs: list[tuple[str, str, str, bool, dict[str, Any] | None, int, bool]] = [
        ("ip_cpu_8t", "instaprism", "numpy", False, None, reps, True),
        ("hybrid_exact_cpu_8t", "instaprism", "numpy", True, hybrid_exact_opts, 1, False),
    ]
    if has_cuda:
        deconv_specs.extend(
            [
                ("ip_cuda", "instaprism", "torch_cuda", False, None, reps, True),
                ("hybrid_exact_cuda", "instaprism", "torch_cuda", True, hybrid_exact_opts, reps, True),
                ("hybrid_poisson_cuda", "instaprism", "torch_cuda", True, hybrid_pois_opts, reps, True),
                ("full_bp_exact_cuda", "bayesprism", "torch_cuda", False, exact_opts, 1, True),
            ]
        )

    scp_for_embed = None
    full_bp_theta = None
    full_bp_cv = None

    for label, method, backend, compute_cv, cv_or_inf_opts, r_cnt, do_warm in deconv_specs:
        print(f"[B6-deconv] {label} ...", flush=True)
        if method == "bayesprism":
            run_kwargs: dict[str, Any] = dict(
                method=method,
                backend=backend,
                inference_options=cv_or_inf_opts,
                optimization_options=opt_ctrl,
                n_jobs=n_jobs,
                progress=False,
            )
        else:
            run_kwargs = dict(
                method=method,
                backend=backend,
                optimization_options=opt_ctrl,
                n_jobs=n_jobs,
                progress=False,
                compute_cv=compute_cv,
                cv_inference_options=cv_or_inf_opts if compute_cv else None,
            )
        scp, timing, vram_a, vram_r = _time_fn(
            lambda kw=run_kwargs: run_prism(prism, **kw), backend, r_cnt, warmup=do_warm
        )
        assert scp.posterior_theta_f is not None
        th = scp.posterior_theta_f.theta
        cv = scp.posterior_theta_f.theta_cv
        arrays[f"deconv__{label}__theta"] = th
        arrays[f"deconv__{label}__theta_cv"] = cv
        if label == "ip_cuda" or (not has_cuda and label == "ip_cpu_8t"):
            scp_for_embed = scp
        if label == "full_bp_exact_cuda":
            full_bp_theta = th
            full_bp_cv = cv
        row: dict[str, Any] = {
            "label": label,
            "method": method,
            "backend": backend,
            "compute_cv": compute_cv or method == "bayesprism",
            "timing": timing,
            "peak_vram_alloc_mb": vram_a,
            "peak_vram_reserved_mb": vram_r,
            "theta_vs_r_bp": _fraction_metrics(th, r_theta),
        }
        if compute_cv or method == "bayesprism":
            row["cv_vs_r_bp"] = _cv_metrics(cv, r_cv, r_theta)
        deconv_rows.append(row)
        print(
            f"[B6-deconv] Done {label}: {timing['median_s']:.3f}s (VRAM={vram_a}MB)",
            flush=True,
        )

    if full_bp_theta is not None and full_bp_cv is not None:
        for row in deconv_rows:
            lbl = row["label"]
            if row["compute_cv"]:
                row["theta_vs_full_bp_cuda"] = _fraction_metrics(
                    arrays[f"deconv__{lbl}__theta"], full_bp_theta
                )
                row["cv_vs_full_bp_cuda"] = _cv_metrics(
                    arrays[f"deconv__{lbl}__theta_cv"], full_bp_cv, full_bp_theta
                )

    # --- Part B: 20-cycle Tumor-Program Embedding (Pure FP vs Hybrid vs Full Gibbs) ---
    assert scp_for_embed is not None and scp_for_embed.reference_update is not None
    eta_prior = _make_nmf_eta_prior(
        scp_for_embed.reference_update.psi_mal,
        scp_for_embed.reference_update.pseudo_min,
        n_programs=n_programs,
    )

    embed_specs: list[tuple[str, str, str, bool, dict[str, Any] | None, int, bool]] = [
        ("fp_cpu_8t", "fixed_point", "numpy", False, None, reps, True),
        ("hybrid_exact_cpu_8t", "fixed_point", "numpy", True, hybrid_exact_opts, 1, False),
    ]
    if has_cuda:
        embed_specs.extend(
            [
                ("fp_cuda", "fixed_point", "torch_cuda", False, None, reps, True),
                ("hybrid_exact_cuda", "fixed_point", "torch_cuda", True, hybrid_exact_opts, reps, True),
                ("hybrid_poisson_cuda", "fixed_point", "torch_cuda", True, hybrid_pois_opts, reps, True),
                ("full_gibbs_exact_cuda", "gibbs", "torch_cuda", False, exact_opts, 1, False),
            ]
        )

    full_emb_omega = None
    full_emb_cv = None

    for label, method, backend, compute_cv, cv_or_inf_opts, r_cnt, do_warm in embed_specs:
        print(f"[B6-embed] {label} ({cycle} cycles) ...", flush=True)
        if method == "gibbs":
            emb_kwargs: dict[str, Any] = dict(
                eta_prior=eta_prior,
                cycle=cycle,
                method=method,
                backend=backend,
                inference_options=cv_or_inf_opts,
                optimization_options=opt_ctrl,
                n_jobs=n_jobs,
                progress=False,
            )
        else:
            emb_kwargs = dict(
                eta_prior=eta_prior,
                cycle=cycle,
                method=method,
                backend=backend,
                optimization_options=opt_ctrl,
                n_jobs=n_jobs,
                progress=False,
                compute_cv=compute_cv,
                cv_inference_options=cv_or_inf_opts if compute_cv else None,
            )
        emb, timing, vram_a, vram_r = _time_fn(
            lambda kw=emb_kwargs: learn_embedding(scp_for_embed, **kw),
            backend,
            r_cnt,
            warmup=do_warm,
        )
        arrays[f"embed__{label}__omega"] = emb.omega
        if emb.omega_cv is not None:
            arrays[f"embed__{label}__omega_cv"] = emb.omega_cv
        if label == "full_gibbs_exact_cuda":
            full_emb_omega = emb.omega
            full_emb_cv = emb.omega_cv
        embed_rows.append(
            {
                "label": label,
                "method": method,
                "backend": backend,
                "cycle": cycle,
                "compute_cv": compute_cv or method == "gibbs",
                "timing": timing,
                "peak_vram_alloc_mb": vram_a,
                "peak_vram_reserved_mb": vram_r,
            }
        )
        print(
            f"[B6-embed] Done {label}: {timing['median_s']:.3f}s (VRAM={vram_a}MB)",
            flush=True,
        )

    if full_emb_omega is not None and full_emb_cv is not None:
        for row in embed_rows:
            lbl = row["label"]
            row["omega_vs_full_gibbs_cuda"] = _fraction_metrics(
                arrays[f"embed__{lbl}__omega"], full_emb_omega
            )
            if row["compute_cv"] and f"embed__{lbl}__omega_cv" in arrays:
                row["cv_vs_full_gibbs_cuda"] = _cv_metrics(
                    arrays[f"embed__{lbl}__omega_cv"], full_emb_cv, full_emb_omega
                )

    payload = {
        "benchmark": "B6_hybrid_cv",
        "preset": args.preset,
        "metadata": meta,
        "N": int(prism.mixture.shape[0]),
        "G": int(prism.mixture.shape[1]),
        "K_state": int(prism.phi_cell_state.phi.shape[0]),
        "C_type": int(prism.phi_cell_type.phi.shape[0]),
        "K_prog": n_programs,
        "cycle": cycle,
        "deconvolution": deconv_rows,
        "embedding": embed_rows,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_json_atomic(args.out_dir / "b6_hybrid_cv.json", payload)
    np.savez_compressed(args.out_dir / "b6_hybrid_cv_arrays.npz", **arrays)
    print(f"[B6] Wrote {args.out_dir / 'b6_hybrid_cv.json'} and b6_hybrid_cv_arrays.npz")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
