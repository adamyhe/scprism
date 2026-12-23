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


def _moments_from_trace(draws: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    d64 = draws.astype(np.float64)
    mean = d64.mean(axis=0)
    var = np.maximum(d64.var(axis=0, ddof=0), 0.0)
    cv = np.sqrt(var) / np.maximum(mean, 1e-300)
    return mean, cv


def _autocorr_summary(draws: np.ndarray, mask: np.ndarray, max_lag: int = 50) -> dict[str, Any]:
    _, n_samples, n_comp = draws.shape
    d64 = draws.astype(np.float64)
    rho1s: list[float] = []
    taus: list[float] = []
    for n in range(n_samples):
        for k in range(n_comp):
            if not mask[n, k]:
                continue
            x = d64[:, n, k]
            x = x - x.mean()
            v = float(np.dot(x, x))
            if v <= 1e-30:
                continue
            rho1s.append(float(np.dot(x[:-1], x[1:]) / v))
            tau = 1.0
            for lag in range(1, min(max_lag, x.shape[0] - 1) + 1):
                rl = float(np.dot(x[:-lag], x[lag:]) / v)
                if rl <= 0.0:
                    break
                tau += 2.0 * rl
            taus.append(tau)
    return {
        "n_entries": len(taus),
        "rho1_median": float(np.median(rho1s)) if rho1s else float("nan"),
        "rho1_p90": float(np.percentile(rho1s, 90)) if rho1s else float("nan"),
        "rho1_max": float(np.max(rho1s)) if rho1s else float("nan"),
        "tau_median": float(np.median(taus)) if taus else float("nan"),
        "tau_p90": float(np.percentile(taus, 90)) if taus else float("nan"),
        "tau_max": float(np.max(taus)) if taus else float("nan"),
    }


def _rank_norm_split_rhat_ess(chains: np.ndarray) -> dict[str, Any]:
    """Vehtari et al. (2021) rank-normalized split-Rhat, bulk ESS, and tail ESS.

    ``chains`` has shape ``(M, T, N, K)`` where ``M`` is the number of independent
    chains (each already post-burn-in with even length ``T``).
    """
    m_orig, t_len, n_samples, n_comp = chains.shape
    half = t_len // 2
    # Split each chain in half -> (2*M, half, N, K)
    split = np.concatenate([chains[:, :half], chains[:, half : 2 * half]], axis=0)
    m_split, n_draw = split.shape[0], split.shape[1]
    total = m_split * n_draw

    def _split_rhat_and_ess_1d(x_2d: np.ndarray) -> tuple[float, float]:
        # x_2d: (m_split, n_draw)
        chain_means = x_2d.mean(axis=1)
        chain_vars = x_2d.var(axis=1, ddof=1)
        w = float(chain_vars.mean())
        b = float(n_draw * chain_means.var(ddof=1))
        if w <= 1e-30 and b <= 1e-30:
            return 1.0, float(total)
        var_hat = ((n_draw - 1.0) / n_draw) * w + (1.0 / n_draw) * b
        rhat = float(np.sqrt(max(var_hat / max(w, 1e-30), 1.0)))
        # Geyer initial positive sequence via FFT autocorrelation per chain
        fft_len = 1 << int(np.ceil(np.log2(2 * n_draw)))
        centered = x_2d - chain_means[:, None]
        f = np.fft.rfft(centered, n=fft_len, axis=1)
        acov = np.fft.irfft(f * np.conj(f), n=fft_len, axis=1)[:, :n_draw] / n_draw
        # Combine across chains per Vehtari et al. eq. (10)
        mean_acov = acov.mean(axis=0)
        rho_hat = 1.0 - (w - mean_acov) / max(var_hat, 1e-30)
        rho_hat[0] = 1.0
        # Pairwise sums P_t = rho_{2t} + rho_{2t+1} until negative
        max_pairs = (n_draw - 2) // 2
        tau = -1.0
        prev_p = float("inf")
        for t in range(max_pairs):
            pt = float(rho_hat[2 * t] + rho_hat[2 * t + 1])
            if pt <= 0.0:
                break
            pt = min(pt, prev_p)  # initial monotone sequence
            prev_p = pt
            tau += 2.0 * pt
        tau = max(tau, 1.0)
        ess = float(total / tau)
        return rhat, ess

    def _rank_normalize(x_2d: np.ndarray) -> np.ndarray:
        flat = x_2d.ravel()
        ranks = stats.rankdata(flat, method="average")
        u = (ranks - 0.375) / (flat.size + 0.25)
        return stats.norm.ppf(u).reshape(x_2d.shape)

    rhat_bulk: list[float] = []
    rhat_folded: list[float] = []
    ess_bulk: list[float] = []
    ess_tail: list[float] = []
    cv_mcse_rel: list[float] = []

    for n in range(n_samples):
        for k in range(n_comp):
            x = split[:, :, n, k].astype(np.float64)
            mean_all = float(x.mean())
            sd_all = float(x.std(ddof=0))
            if mean_all < 1e-4 or sd_all <= 1e-12:
                continue
            z_bulk = _rank_normalize(x)
            rh_b, es_b = _split_rhat_and_ess_1d(z_bulk)
            z_fold = _rank_normalize(np.abs(x - np.median(x)))
            rh_f, _ = _split_rhat_and_ess_1d(z_fold)
            # Tail ESS: min of 5% and 95% quantile indicator ESS
            q05 = np.quantile(x, 0.05)
            q95 = np.quantile(x, 0.95)
            _, es_q05 = _split_rhat_and_ess_1d((x <= q05).astype(np.float64))
            _, es_q95 = _split_rhat_and_ess_1d((x <= q95).astype(np.float64))
            rhat_bulk.append(rh_b)
            rhat_folded.append(rh_f)
            ess_bulk.append(es_b)
            ess_tail.append(min(es_q05, es_q95))
            # Split-chain CV Monte Carlo standard error (relative to CV)
            ch_cvs = x.std(axis=1, ddof=0) / np.maximum(x.mean(axis=1), 1e-300)
            cv_mcse = float(ch_cvs.std(ddof=1) / np.sqrt(m_split))
            cv_mcse_rel.append(cv_mcse / max(sd_all / mean_all, 1e-12))

    return {
        "n_chains": int(m_orig),
        "n_split_chains": int(m_split),
        "draws_per_chain": int(t_len),
        "total_draws": int(total),
        "n_evaluated": len(rhat_bulk),
        "rhat_max": float(max(max(rhat_bulk), max(rhat_folded))) if rhat_bulk else float("nan"),
        "rhat_p95": float(np.percentile(np.maximum(rhat_bulk, rhat_folded), 95))
        if rhat_bulk
        else float("nan"),
        "ess_bulk_min": float(min(ess_bulk)) if ess_bulk else float("nan"),
        "ess_bulk_median": float(np.median(ess_bulk)) if ess_bulk else float("nan"),
        "ess_tail_min": float(min(ess_tail)) if ess_tail else float("nan"),
        "ess_tail_median": float(np.median(ess_tail)) if ess_tail else float("nan"),
        "cv_mcse_rel_median": float(np.median(cv_mcse_rel)) if cv_mcse_rel else float("nan"),
        "cv_mcse_rel_max": float(max(cv_mcse_rel)) if cv_mcse_rel else float("nan"),
    }


def _eval_cv_vs_gt(
    mean: np.ndarray,
    cv: np.ndarray,
    gt_mean: np.ndarray,
    gt_cv: np.ndarray,
    active_mask: np.ndarray,
    subst_mask: np.ndarray,
    rare_mask: np.ndarray | None = None,
) -> dict[str, float]:
    ratios = cv[subst_mask] / gt_cv[subst_mask]
    log_err_sub = np.log(np.maximum(cv[subst_mask], 1e-12)) - np.log(
        np.maximum(gt_cv[subst_mask], 1e-12)
    )
    signed_rel_sub = (cv[subst_mask] - gt_cv[subst_mask]) / gt_cv[subst_mask]
    rel_err_sub = np.abs(signed_rel_sub)
    out = {
        "theta_max_diff": float(np.max(np.abs(mean - gt_mean))),
        "theta_rmse": float(np.sqrt(np.mean((mean - gt_mean) ** 2))),
        "cv_spearman_active": float(stats.spearmanr(cv[active_mask], gt_cv[active_mask]).statistic),
        "cv_median_ratio_subst": float(np.median(ratios)),
        "cv_iqr_ratio_subst": float(np.percentile(ratios, 75) - np.percentile(ratios, 25)),
        "cv_rel_mae_subst": float(np.mean(rel_err_sub)),
        "cv_signed_rel_bias_subst": float(np.mean(signed_rel_sub)),
        "cv_log_rmse_subst": float(np.sqrt(np.mean(log_err_sub**2))),
    }
    if rare_mask is not None and np.any(rare_mask):
        signed_rel_rare = (cv[rare_mask] - gt_cv[rare_mask]) / gt_cv[rare_mask]
        out["cv_rel_mae_rare"] = float(np.mean(np.abs(signed_rel_rare)))
        out["cv_signed_rel_bias_rare"] = float(np.mean(signed_rel_rare))
        out["cv_median_ratio_rare"] = float(np.median(cv[rare_mask] / gt_cv[rare_mask]))
    else:
        out["cv_rel_mae_rare"] = float("nan")
        out["cv_signed_rel_bias_rare"] = float("nan")
        out["cv_median_ratio_rare"] = float("nan")
    return out


def _run_triton_trace(
    X_t,
    phi_t,
    theta_init_t,
    n_iters: int,
    alpha: float,
    seed: int,
    *,
    record_from: int = 0,
    psi_mal_t=None,
    fixed_mask_t=None,
    tau_t=None,
) -> np.ndarray:
    import torch

    from scprism.sampler.triton_gibbs import (
        _iteration_seeds,
        triton_dirichlet_step,
        triton_gibbs_z,
    )

    n_samples = X_t.shape[0]
    k_cnt = (phi_t.shape[0] + 1) if psi_mal_t is not None else phi_t.shape[0]
    k_free = int((~fixed_mask_t).sum().item()) if fixed_mask_t is not None else k_cnt
    device = X_t.device
    torch.manual_seed(seed)
    theta = theta_init_t.to(device=device, dtype=torch.float32).clone().contiguous()
    Z_nk = torch.zeros((n_samples, k_cnt), device=device, dtype=torch.float64)
    theta_sum = torch.zeros((n_samples, k_cnt), device=device, dtype=torch.float64)
    theta2_sum = torch.zeros((n_samples, k_cnt), device=device, dtype=torch.float64)

    n_rec = max(0, n_iters - record_from)
    trace = torch.empty((n_rec, n_samples, k_cnt), device=device, dtype=torch.float32)
    z_seeds = _iteration_seeds(n_samples, k_cnt)
    d_seeds = _iteration_seeds(n_samples, k_cnt)
    for it in range(n_iters):
        triton_gibbs_z(
            phi_t,
            theta,
            X_t,
            Z_nk,
            None,
            next(z_seeds),
            psi_mal=psi_mal_t,
        )
        triton_dirichlet_step(
            Z_nk,
            theta,
            theta_sum,
            theta2_sum,
            alpha,
            next(d_seeds),
            retain=False,
            fixed_mask=fixed_mask_t,
            tau=tau_t,
            k_free=k_free,
        )
        if it >= record_from:
            trace[it - record_from].copy_(theta)
    torch.cuda.synchronize()
    return trace.cpu().numpy()


def _summarize_convergence_regime(
    gt_chains: np.ndarray,
    traces_unif: list[np.ndarray],
    traces_map: list[np.ndarray],
    chain_lengths: list[int],
    traj_iters: list[int],
    col_slice: slice | None = None,
) -> dict[str, Any]:
    if col_slice is not None:
        gt_chains = gt_chains[:, :, :, col_slice]
        traces_unif = [t[:, :, col_slice] for t in traces_unif]
        traces_map = [t[:, :, col_slice] for t in traces_map]

    # Pool all dispersed long chains (M, T, N, K) -> (M*T, N, K) for reference moments
    gt_draws = gt_chains.reshape(-1, gt_chains.shape[2], gt_chains.shape[3])
    gt_mean, gt_cv = _moments_from_trace(gt_draws)
    rhat_diag = _rank_norm_split_rhat_ess(gt_chains)
    half = gt_draws.shape[0] // 2
    m1, cv1 = _moments_from_trace(gt_draws[:half])
    m2, cv2 = _moments_from_trace(gt_draws[half:])
    active = (gt_mean >= 1e-4) & np.isfinite(gt_cv) & (gt_cv > 0.0)
    subst = (gt_mean >= 0.05) & np.isfinite(gt_cv) & (gt_cv > 0.0)
    rare = (gt_mean >= 1e-4) & (gt_mean < 0.05) & np.isfinite(gt_cv) & (gt_cv > 0.0)
    gt_stab = _eval_cv_vs_gt(m1, cv1, m2, cv2, active, subst, rare)

    trajectory = []
    for it in traj_iters:
        idx = it - 1
        u_max = [float(np.max(np.abs(tr[idx] - gt_mean))) for tr in traces_unif]
        m_max = [float(np.max(np.abs(tr[idx] - gt_mean))) for tr in traces_map]
        u_rmse = [float(np.sqrt(np.mean((tr[idx] - gt_mean) ** 2))) for tr in traces_unif]
        m_rmse = [float(np.sqrt(np.mean((tr[idx] - gt_mean) ** 2))) for tr in traces_map]
        trajectory.append(
            {
                "iter": int(it),
                "unif_max_mean": float(np.mean(u_max)),
                "unif_max_std": float(np.std(u_max)),
                "unif_max_worst": float(np.max(u_max)),
                "map_max_mean": float(np.mean(m_max)),
                "map_max_std": float(np.std(m_max)),
                "map_max_worst": float(np.max(m_max)),
                "unif_rmse_mean": float(np.mean(u_rmse)),
                "map_rmse_mean": float(np.mean(m_rmse)),
            }
        )

    def _agg_curve(traces: list[np.ndarray], schedule_fn) -> list[dict[str, Any]]:
        pts: list[dict[str, Any]] = []
        for L in chain_lengths:
            burn_in, thin = schedule_fn(L)
            idx = np.arange(burn_in, L, thin)
            per_seed = []
            for tr in traces:
                m, cv = _moments_from_trace(tr[idx])
                per_seed.append(_eval_cv_vs_gt(m, cv, gt_mean, gt_cv, active, subst, rare))
            row: dict[str, Any] = {
                "chain_length": int(L),
                "burn_in": int(burn_in),
                "thinning": int(thin),
                "n_retained": int(idx.size),
            }
            for k in per_seed[0]:
                vals = [d[k] for d in per_seed]
                row[f"{k}_mean"] = float(np.mean(vals))
                row[f"{k}_std"] = float(np.std(vals))
            pts.append(row)
        return pts

    burn_short = min(50, chain_lengths[0] // 2)
    curves = {
        "map_b50_th1": _agg_curve(traces_map, lambda L: (burn_short, 1)),
        "unif_b50_th1": _agg_curve(traces_unif, lambda L: (burn_short, 1)),
        "unif_half_th2": _agg_curve(traces_unif, lambda L: (L // 2, 2)),
    }
    return {
        "n_active": int(active.sum()),
        "n_subst": int(subst.sum()),
        "n_rare": int(rare.sum()),
        "gt_rhat_ess": rhat_diag,
        "gt_stability_half_vs_half": gt_stab,
        "autocorr_subst": _autocorr_summary(gt_chains[0], subst),
        "autocorr_active": _autocorr_summary(gt_chains[0], active),
        "trajectory": trajectory,
        "curves": curves,
    }


def _run_map_warmstart_convergence(
    prism,
    scp_ip,
    emb_fp,
    alphas: tuple[float, ...],
    quick: bool,
) -> dict[str, Any]:
    """Benchmark burn-in & CV convergence vs dispersed multi-chain ground truth on CUDA."""
    import torch

    from scprism.embedding import _theta_env_from_result
    from scprism.sampler.torch_backend import TorchInstaPrismBackend

    device = torch.device("cuda")
    ref = scp_ip.reference_update
    theta_f = scp_ip.posterior_theta_f
    assert ref is not None and theta_f is not None

    n_total = prism.mixture.shape[0]
    purity = theta_f.theta[:, 0]
    if quick:
        n_sub = min(8, n_total)
        order = np.argsort(purity)
        sub_idx = order[np.linspace(0, n_total - 1, n_sub, dtype=int)]
    else:
        n_sub = n_total
        sub_idx = np.arange(n_total, dtype=int)

    # 4 dispersed long chains (2 uniform + 2 FP-started) per target & alpha
    n_gt_chains = 2 if quick else 4
    gt_iters = 2_000 if quick else 50_000
    gt_burn = 400 if quick else 10_000
    n_seeds = 3 if quick else 10
    short_len = 200 if quick else 1_000
    chain_lengths = (
        [40, 80, 120, 160, 200]
        if quick
        else [100, 150, 200, 250, 300, 400, 500, 550, 650, 750, 850, 1000]
    )
    traj_iters = (
        [1, 2, 5, 10, 20, 50, 100, 200]
        if quick
        else [1, 2, 3, 4, 5, 7, 10, 15, 20, 30, 50, 75, 100, 150, 200, 300, 500]
    )
    seeds = [1001 + i for i in range(n_seeds)]

    X_sub = np.ascontiguousarray(prism.mixture[sub_idx], dtype=np.float64)
    psi_mal_sub = np.ascontiguousarray(ref.psi_mal[sub_idx], dtype=np.float64)
    psi_env = np.ascontiguousarray(ref.psi_env, dtype=np.float64)
    X_t = torch.as_tensor(X_sub, device=device, dtype=torch.float32)
    psi_mal_t = torch.as_tensor(psi_mal_sub, device=device, dtype=torch.float32)
    psi_env_t = torch.as_tensor(psi_env, device=device, dtype=torch.float32)

    ip_cuda = TorchInstaPrismBackend(device="cuda")
    c_type = psi_env.shape[0] + 1
    theta_unif_dec = torch.full((n_sub, c_type), 1.0 / c_type, device=device, dtype=torch.float32)
    theta_map_dec_np, _ = ip_cuda.run_all_theta_only_tumor(
        X_sub, psi_mal_sub, psi_env, {"max_iter": 1000, "tol": 1e-6, "alpha": 1e-8}
    )
    theta_map_dec = torch.as_tensor(theta_map_dec_np, device=device, dtype=torch.float32)

    k_prog = emb_fp.eta.shape[0]
    k_env = psi_env.shape[0]
    k_total = k_prog + k_env
    phi_emb = np.vstack([emb_fp.eta, psi_env])
    theta_env_sub = _theta_env_from_result(theta_f, ref)[sub_idx]
    tau_sub = np.clip(1.0 - theta_env_sub.sum(axis=1), 0.0, 1.0)
    fixed_mask_np = np.zeros(k_total, dtype=bool)
    fixed_mask_np[k_prog:] = True
    theta_fixed_np = np.zeros((n_sub, k_total), dtype=np.float64)
    theta_fixed_np[:, k_prog:] = theta_env_sub

    _, theta_map_emb_np, _, _ = ip_cuda.run_all_joint_conditional_stats(
        X_sub,
        phi_emb,
        {"max_iter": 1000, "tol": 1e-6, "alpha": 1e-8},
        theta_fixed_np,
        fixed_mask_np,
    )
    theta_unif_emb_np = theta_fixed_np.copy()
    theta_unif_emb_np[:, :k_prog] = tau_sub[:, None] / k_prog

    phi_emb_t = torch.as_tensor(phi_emb, device=device, dtype=torch.float32)
    fixed_mask_t = torch.as_tensor(fixed_mask_np, device=device, dtype=torch.bool)
    tau_t = torch.as_tensor(tau_sub, device=device, dtype=torch.float32)
    theta_unif_emb_t = torch.as_tensor(theta_unif_emb_np, device=device, dtype=torch.float32)
    theta_map_emb_t = torch.as_tensor(theta_map_emb_np, device=device, dtype=torch.float32)

    by_alpha: dict[str, dict[str, Any]] = {}
    for a_idx, alpha in enumerate(alphas):
        a_key = f"{alpha:g}"
        print(
            f"[B6-warmstart alpha={a_key}] Running {n_gt_chains}x{gt_iters:,}-iter GT "
            f"+ {n_seeds}x{short_len} traces on N={n_sub} tumors ...",
            flush=True,
        )
        # 1. Stage-3 Deconvolution (half uniform-start, half FP-start long reference chains)
        gt_dec_list = []
        for ci in range(n_gt_chains):
            init_c = theta_map_dec if (ci % 2 == 0) else theta_unif_dec
            gt_dec_list.append(
                _run_triton_trace(
                    X_t,
                    psi_env_t,
                    init_c,
                    gt_iters,
                    alpha,
                    90000 + 100 * a_idx + ci,
                    record_from=gt_burn,
                    psi_mal_t=psi_mal_t,
                )
            )
        gt_dec_chains = np.stack(gt_dec_list, axis=0)
        del gt_dec_list
        traces_dec_unif = [
            _run_triton_trace(
                X_t, psi_env_t, theta_unif_dec, short_len, alpha, s + 5000 * a_idx, psi_mal_t=psi_mal_t
            )
            for s in seeds
        ]
        traces_dec_map = [
            _run_triton_trace(
                X_t, psi_env_t, theta_map_dec, short_len, alpha, s + 5000 * a_idx, psi_mal_t=psi_mal_t
            )
            for s in seeds
        ]
        dec_summary = _summarize_convergence_regime(
            gt_dec_chains, traces_dec_unif, traces_dec_map, chain_lengths, traj_iters
        )
        del gt_dec_chains, traces_dec_unif, traces_dec_map

        # 2. Conditional Tumor-Program Embedding (on final converged eta)
        gt_emb_list = []
        for ci in range(n_gt_chains):
            init_c = theta_map_emb_t if (ci % 2 == 0) else theta_unif_emb_t
            gt_emb_list.append(
                _run_triton_trace(
                    X_t,
                    phi_emb_t,
                    init_c,
                    gt_iters,
                    alpha,
                    80000 + 100 * a_idx + ci,
                    record_from=gt_burn,
                    fixed_mask_t=fixed_mask_t,
                    tau_t=tau_t,
                )
            )
        gt_emb_chains = np.stack(gt_emb_list, axis=0)
        del gt_emb_list
        traces_emb_unif = [
            _run_triton_trace(
                X_t,
                phi_emb_t,
                theta_unif_emb_t,
                short_len,
                alpha,
                s + 1000 + 5000 * a_idx,
                fixed_mask_t=fixed_mask_t,
                tau_t=tau_t,
            )
            for s in seeds
        ]
        traces_emb_map = [
            _run_triton_trace(
                X_t,
                phi_emb_t,
                theta_map_emb_t,
                short_len,
                alpha,
                s + 1000 + 5000 * a_idx,
                fixed_mask_t=fixed_mask_t,
                tau_t=tau_t,
            )
            for s in seeds
        ]
        emb_summary = _summarize_convergence_regime(
            gt_emb_chains,
            traces_emb_unif,
            traces_emb_map,
            chain_lengths,
            traj_iters,
            col_slice=slice(0, k_prog),
        )
        del gt_emb_chains, traces_emb_unif, traces_emb_map
        by_alpha[a_key] = {
            "alpha": float(alpha),
            "deconvolution": dec_summary,
            "embedding": emb_summary,
        }
        print(
            f"[B6-warmstart alpha={a_key}] Done. "
            f"deconv Rhat_max={dec_summary['gt_rhat_ess']['rhat_max']:.4f}, "
            f"embed Rhat_max={emb_summary['gt_rhat_ess']['rhat_max']:.4f}",
            flush=True,
        )

    primary_key = f"{alphas[0]:g}"
    return {
        "primary_alpha": float(alphas[0]),
        "alphas": [float(a) for a in alphas],
        "n_samples": int(n_sub),
        "sample_indices": [int(i) for i in sub_idx],
        "purity_range": [float(purity[sub_idx].min()), float(purity[sub_idx].max())],
        "n_gt_chains": int(n_gt_chains),
        "gt_chain_length": int(gt_iters),
        "gt_burn_in": int(gt_burn),
        "gt_draws_total": int(n_gt_chains * (gt_iters - gt_burn)),
        "n_seeds": int(n_seeds),
        "deconvolution": by_alpha[primary_key]["deconvolution"],
        "embedding": by_alpha[primary_key]["embedding"],
        "by_alpha": by_alpha,
    }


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
    # Option A (default MAP-warm-started hybrid schedule: burn_in=50, L=550, thin=1)
    # and Option B (same warm-start with L=1000 for tighter CVs at standard runtime).
    if quick:
        hybrid_exact_opts = dict(
            chain_length=60, burn_in=10, thinning=1, allocation_sampler="exact", seed=hybrid_seed
        )
        hybrid_exact_alpha1_opts = dict(
            chain_length=60,
            burn_in=10,
            thinning=1,
            allocation_sampler="exact",
            seed=hybrid_seed,
            alpha=float(gibbs_ctrl["alpha"]),
        )
        hybrid_exact_1000_opts = dict(
            chain_length=100, burn_in=10, thinning=1, allocation_sampler="exact", seed=hybrid_seed
        )
        hybrid_pois_opts = dict(
            chain_length=60, burn_in=10, thinning=1, allocation_sampler="poisson", seed=hybrid_seed
        )
    else:
        hybrid_exact_opts = dict(allocation_sampler="exact", seed=hybrid_seed)
        hybrid_exact_alpha1_opts = dict(
            allocation_sampler="exact", seed=hybrid_seed, alpha=float(gibbs_ctrl["alpha"])
        )
        hybrid_exact_1000_opts = dict(
            chain_length=1000, allocation_sampler="exact", seed=hybrid_seed
        )
        hybrid_pois_opts = dict(allocation_sampler="poisson", seed=hybrid_seed)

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
        ("hybrid_exact_cpu_8t", "instaprism", "numpy", True, hybrid_exact_opts, reps, True),
    ]
    if has_cuda:
        deconv_specs.extend(
            [
                ("ip_cuda", "instaprism", "torch_cuda", False, None, reps, True),
                (
                    "hybrid_exact_cuda",
                    "instaprism",
                    "torch_cuda",
                    True,
                    hybrid_exact_opts,
                    reps,
                    True,
                ),
                (
                    "hybrid_exact_alpha1_cuda",
                    "instaprism",
                    "torch_cuda",
                    True,
                    hybrid_exact_alpha1_opts,
                    reps,
                    True,
                ),
                (
                    "hybrid_exact_1000_cuda",
                    "instaprism",
                    "torch_cuda",
                    True,
                    hybrid_exact_1000_opts,
                    reps,
                    True,
                ),
                (
                    "hybrid_poisson_cuda",
                    "instaprism",
                    "torch_cuda",
                    True,
                    hybrid_pois_opts,
                    reps,
                    True,
                ),
                ("full_bp_exact_cuda", "bayesprism", "torch_cuda", False, exact_opts, reps, True),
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
            "cv_warm_start": bool(scp.control_param.get("cv_warm_start", False)),
            "cv_inference_options": scp.control_param.get("cv_inference_options"),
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
        ("hybrid_exact_cpu_8t", "fixed_point", "numpy", True, hybrid_exact_opts, reps, True),
    ]
    if has_cuda:
        embed_specs.extend(
            [
                ("fp_cuda", "fixed_point", "torch_cuda", False, None, reps, True),
                (
                    "hybrid_exact_cuda",
                    "fixed_point",
                    "torch_cuda",
                    True,
                    hybrid_exact_opts,
                    reps,
                    True,
                ),
                (
                    "hybrid_exact_alpha1_cuda",
                    "fixed_point",
                    "torch_cuda",
                    True,
                    hybrid_exact_alpha1_opts,
                    reps,
                    True,
                ),
                (
                    "hybrid_exact_1000_cuda",
                    "fixed_point",
                    "torch_cuda",
                    True,
                    hybrid_exact_1000_opts,
                    reps,
                    True,
                ),
                (
                    "hybrid_poisson_cuda",
                    "fixed_point",
                    "torch_cuda",
                    True,
                    hybrid_pois_opts,
                    reps,
                    True,
                ),
                ("full_gibbs_exact_cuda", "gibbs", "torch_cuda", False, exact_opts, reps, True),
            ]
        )

    full_emb_omega = None
    full_emb_cv = None
    fp_emb_for_conv = None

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
        if label == "fp_cuda" or (not has_cuda and label == "fp_cpu_8t"):
            fp_emb_for_conv = emb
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
                "cv_warm_start": bool(emb.control_param.get("cv_warm_start", False)),
                "cv_inference_options": emb.control_param.get("cv_inference_options"),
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

    # --- Part C: Warm-Start Burn-In & CV Convergence vs Dispersed Multi-Chain GT ---
    warmstart_conv: dict[str, Any] | None = None
    if has_cuda and scp_for_embed is not None and fp_emb_for_conv is not None:
        fixture_alpha = float(gibbs_ctrl.get("alpha", 1.0))
        alphas = (1e-8, fixture_alpha) if abs(fixture_alpha - 1e-8) > 1e-12 else (1e-8,)
        warmstart_conv = _run_map_warmstart_convergence(
            prism=prism,
            scp_ip=scp_for_embed,
            emb_fp=fp_emb_for_conv,
            alphas=alphas,
            quick=quick,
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
        "map_warmstart_convergence": warmstart_conv,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_json_atomic(args.out_dir / "b6_hybrid_cv.json", payload)
    np.savez_compressed(args.out_dir / "b6_hybrid_cv_arrays.npz", **arrays)
    print(f"[B6] Wrote {args.out_dir / 'b6_hybrid_cv.json'} and b6_hybrid_cv_arrays.npz")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
