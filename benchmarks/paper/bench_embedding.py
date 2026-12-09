"""B4: Tumor-program embedding (learn_embedding) speed, memory, ELBO, and concordance.

Initializes a shared deterministic NMF ``eta_prior`` (K=5 programs) from the
TCGA-GBM malignant expression matrix and runs ``learn_embedding()`` across
available CPU and GPU backends with per-cycle E-step vs M-step timing.

Outputs:
  - ``b4_embedding.json``: metadata + per-backend wall time, E/M breakdown,
    peak VRAM, tumor-mass conservation, ELBO trajectory, and concordance.
  - ``b4_embedding_arrays.npz``: ``eta_prior``, ``eta``, ``omega``, and ``elbo``
    per backend for paper figures.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.decomposition import NMF

from benchmarks.paper.common import (
    DEFAULT_GBM_DIR,
    accuracy_metrics,
    collect_system_metadata,
    load_gbm_fixture,
    peak_gpu_vram_mb,
    peak_rss_mb,
    reset_gpu_peak,
    summarize_times,
    sync_device,
    write_json_atomic,
)


def _make_nmf_eta_prior(psi_mal: np.ndarray, pseudo_min: float, n_programs: int = 5) -> np.ndarray:
    from scprism.preprocessing import norm_to_one

    model = NMF(n_components=n_programs, init="nndsvda", random_state=123456, max_iter=200)
    W = model.fit_transform(psi_mal.T)
    return norm_to_one(W.T, pseudo_min)


def _time_embedding_with_em_split(
    scp_result,
    eta_prior: np.ndarray,
    *,
    cycle: int,
    method: str,
    backend: str,
    inf_opts: dict[str, Any] | None,
    opt_opts: dict[str, Any],
    n_jobs: int,
    compute_elbo: bool,
):
    """Run ``learn_embedding`` while timing E-step vs M-step via lightweight wrapper."""
    import scprism.embedding as emb_mod

    orig_e = emb_mod._run_embedding_e_step
    orig_m = emb_mod._update_eta
    e_times: list[float] = []
    m_times: list[float] = []

    def _wrapped_e(*args, **kwargs):
        sync_device(backend)
        t0 = time.perf_counter()
        out = orig_e(*args, **kwargs)
        sync_device(backend)
        e_times.append(time.perf_counter() - t0)
        return out

    def _wrapped_m(*args, **kwargs):
        t0 = time.perf_counter()
        out = orig_m(*args, **kwargs)
        m_times.append(time.perf_counter() - t0)
        return out

    emb_mod._run_embedding_e_step = _wrapped_e
    emb_mod._update_eta = _wrapped_m
    try:
        sync_device(backend)
        t0 = time.perf_counter()
        res = emb_mod.learn_embedding(
            scp_result,
            eta_prior=eta_prior,
            cycle=cycle,
            inference_options=inf_opts,
            optimization_options=opt_opts,
            compute_elbo=compute_elbo,
            method=method,
            backend=backend,
            n_jobs=n_jobs,
            progress=False,
        )
        sync_device(backend)
        total_s = time.perf_counter() - t0
    finally:
        emb_mod._run_embedding_e_step = orig_e
        emb_mod._update_eta = orig_m
    return res, total_s, sum(e_times), sum(m_times)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=("quick", "paper"), default="paper")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_GBM_DIR)
    parser.add_argument("--out-dir", type=Path, default=Path("benchmarks/paper/results"))
    parser.add_argument("--n-jobs", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--n-programs", type=int, default=5)
    parser.add_argument("--cycle", type=int, default=None)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args(argv)

    from scprism.run_prism import run_prism

    meta = collect_system_metadata(probe_torch=True)
    quick = args.preset == "quick"
    cycle = args.cycle if args.cycle is not None else (3 if quick else 20)
    repeats = 1 if quick else args.repeats

    n_sub = 10 if quick else None
    prism, _, gibbs_ctrl, opt_ctrl = load_gbm_fixture(args.data_dir, n_samples=n_sub)
    if quick:
        gibbs_ctrl = dict(gibbs_ctrl, chain_length=100, burn_in=50, thinning=2)

    print("[B4] Preparing RefTumor and deterministic NMF eta_prior ...", flush=True)
    scp = run_prism(
        prism,
        method="instaprism",
        backend="numpy",
        n_jobs=args.n_jobs,
        optimization_options=opt_ctrl,
    )
    assert scp.reference_update is not None and scp.posterior_theta_f is not None
    eta_prior = _make_nmf_eta_prior(
        scp.reference_update.psi_mal, scp.reference_update.pseudo_min, n_programs=args.n_programs
    )
    tumor_idx = scp.posterior_theta_f.cell_names.index(scp.reference_update.key)
    tumor_mass = scp.posterior_theta_f.theta[:, tumor_idx]

    configs: list[tuple[str, str, str, dict[str, Any] | None, int, bool, int]] = [
        ("instaprism_cpu_1t", "instaprism", "numpy", None, 1, False, repeats),
        (
            f"instaprism_cpu_{args.n_jobs}t",
            "instaprism",
            "numpy",
            None,
            args.n_jobs,
            False,
            repeats,
        ),
    ]
    if meta["cuda_available"]:
        configs.extend(
            [
                ("instaprism_cuda", "instaprism", "torch_cuda", None, args.n_jobs, False, repeats),
                (
                    "bayesprism_exact_cuda_triton",
                    "bayesprism",
                    "torch_cuda",
                    dict(gibbs_ctrl, allocation_sampler="exact"),
                    args.n_jobs,
                    True,
                    1 if cycle >= 20 else repeats,
                ),
                (
                    "bayesprism_poisson_cuda",
                    "bayesprism",
                    "torch_cuda",
                    dict(gibbs_ctrl, allocation_sampler="poisson"),
                    args.n_jobs,
                    False,
                    1 if cycle >= 20 else repeats,
                ),
            ]
        )
    elif meta["mps_available"]:
        configs.append(
            ("instaprism_mps", "instaprism", "torch_mps", None, args.n_jobs, False, repeats)
        )

    rows: list[dict[str, Any]] = []
    saved: dict[str, np.ndarray] = {"eta_prior": eta_prior, "tumor_mass": tumor_mass}
    results_by_label: dict[str, Any] = {}

    for label, method, backend, inf_opts, nj, compute_elbo, rep in configs:
        print(f"[B4] Running {label} (cycle={cycle}, K_prog={args.n_programs}) ...", flush=True)
        # Warmup 1 cycle
        _time_embedding_with_em_split(
            scp,
            eta_prior,
            cycle=1,
            method=method,
            backend=backend,
            inf_opts=inf_opts,
            opt_opts=opt_ctrl,
            n_jobs=nj,
            compute_elbo=False,
        )
        reset_gpu_peak(backend)
        tot_ts, e_ts, m_ts = [], [], []
        last_res = None
        for _ in range(rep):
            last_res, tt, te, tm = _time_embedding_with_em_split(
                scp,
                eta_prior,
                cycle=cycle,
                method=method,
                backend=backend,
                inf_opts=inf_opts,
                opt_opts=opt_ctrl,
                n_jobs=nj,
                compute_elbo=compute_elbo,
            )
            tot_ts.append(tt)
            e_ts.append(te)
            m_ts.append(tm)
        vram_alloc, vram_res = peak_gpu_vram_mb(backend)
        assert last_res is not None
        results_by_label[label] = last_res
        saved[f"{label}__eta"] = last_res.eta
        saved[f"{label}__omega"] = last_res.omega
        if last_res.elbo is not None:
            saved[f"{label}__elbo"] = last_res.elbo

        mass_err = float(np.max(np.abs(last_res.omega.sum(axis=1) - tumor_mass)))
        rows.append(
            {
                "label": label,
                "method": method,
                "backend": backend,
                "n_jobs": nj,
                "cycle": cycle,
                "n_programs": args.n_programs,
                "N": int(prism.mixture.shape[0]),
                "G": int(prism.mixture.shape[1]),
                "timing": {
                    "total": summarize_times(tot_ts),
                    "e_step": summarize_times(e_ts),
                    "m_step": summarize_times(m_ts),
                },
                "memory": {
                    "peak_rss_mb": round(peak_rss_mb(), 2),
                    "peak_vram_alloc_mb": vram_alloc,
                    "peak_vram_reserved_mb": vram_res,
                },
                "tumor_mass_max_err": mass_err,
                "elbo": last_res.elbo.tolist() if last_res.elbo is not None else None,
            }
        )
        print(
            f"[B4] Done {label}: total={rows[-1]['timing']['total']['median_s']:.3f}s "
            f"(E={rows[-1]['timing']['e_step']['median_s']:.3f}s, "
            f"M={rows[-1]['timing']['m_step']['median_s']:.3f}s) mass_err={mass_err:.2e}",
            flush=True,
        )

    # Cross-method concordance against Exact Gibbs CUDA (if present) or InstaPrism CPU.
    ref_key = (
        "bayesprism_exact_cuda_triton"
        if "bayesprism_exact_cuda_triton" in results_by_label
        else f"instaprism_cpu_{args.n_jobs}t"
    )
    ref_res = results_by_label[ref_key]
    for row in rows:
        res = results_by_label[row["label"]]
        row["concordance_ref"] = ref_key
        row["omega_vs_ref"] = accuracy_metrics(res.omega, ref_res.omega)
        row["log_eta_vs_ref"] = accuracy_metrics(
            np.log1p(res.eta * 1e6), np.log1p(ref_res.eta * 1e6)
        )

    payload = {
        "benchmark": "B4_embedding",
        "preset": args.preset,
        "metadata": meta,
        "rows": rows,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_json_atomic(args.out_dir / "b4_embedding.json", payload)
    np.savez_compressed(args.out_dir / "b4_embedding_arrays.npz", **saved)
    print(f"[B4] Wrote {args.out_dir / 'b4_embedding.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
