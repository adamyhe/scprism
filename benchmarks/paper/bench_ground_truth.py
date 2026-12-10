"""B5: Multi-regime pseudobulk ground-truth accuracy and posterior uncertainty calibration.

Evaluates Exact Gibbs, Poisson Gibbs, and InstaPrism against known ground-truth
cell-type proportions ``theta_true`` across three realistic bulk scenarios:
  1. ``non_tumor_balanced`` (``key=None``, 6 cell types, 24 states)
  2. ``tumor_heterogeneous`` (``key="tumor"``, sample-specific malignant expression
     perturbed by log-normal fold changes, matching BayesPrism's generative model)
  3. ``depth_sensitivity`` (low vs medium vs high sequencing depth, quantifying
     how Gibbs posterior uncertainty ``theta_cv`` tracks empirical error)

Outputs ``b5_ground_truth.json`` and ``b5_ground_truth_arrays.npz``.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

from benchmarks.paper.common import (
    accuracy_metrics,
    collect_system_metadata,
    write_json_atomic,
)


def _simulate_scenario(
    *,
    name: str,
    n_samples: int,
    n_genes: int,
    n_types: int,
    states_per_type: int,
    depth: float,
    tumor_mode: bool,
    seed: int,
):
    from scprism.preprocessing import norm_to_one
    from scprism.types import Prism, RefPhi

    rng = np.random.default_rng(seed)
    k_states = n_types * states_per_type
    ct_names = tuple(
        ["tumor"] + [f"env_{i}" for i in range(1, n_types)]
        if tumor_mode
        else [f"type_{i}" for i in range(n_types)]
    )
    cs_names: list[str] = []
    map_dict: dict[str, tuple[str, ...]] = {}
    for ct in ct_names:
        sts = tuple(f"{ct}_s{s}" for s in range(states_per_type))
        cs_names.extend(sts)
        map_dict[ct] = sts

    # Realistic heavy-tailed baseline expression + cell-type & state markers
    base_log = rng.normal(loc=0.0, scale=1.5, size=n_genes)
    phi_ct_raw = np.empty((n_types, n_genes), dtype=np.float64)
    phi_cs_raw = np.empty((k_states, n_genes), dtype=np.float64)
    markers_per_type = max(20, n_genes // (n_types * 4))
    for t in range(n_types):
        type_log = base_log + rng.normal(0.0, 0.4, size=n_genes)
        lo = t * markers_per_type
        hi = min(n_genes, lo + markers_per_type)
        type_log[lo:hi] += rng.uniform(2.0, 4.0, size=hi - lo)
        for s in range(states_per_type):
            st_log = type_log + rng.normal(0.0, 0.25, size=n_genes)
            idx = t * states_per_type + s
            phi_cs_raw[idx] = np.exp(st_log)
        phi_ct_raw[t] = phi_cs_raw[t * states_per_type : (t + 1) * states_per_type].mean(axis=0)

    pseudo_min = 1e-8
    phi_cs = norm_to_one(phi_cs_raw, pseudo_min)
    phi_ct = norm_to_one(phi_ct_raw, pseudo_min)

    # True sample-level cell-type proportions (imbalanced Dirichlet for realism)
    conc = np.array([2.5] + [0.8] * (n_types - 1)) if tumor_mode else np.full(n_types, 1.0)
    theta_true = rng.dirichlet(conc, size=n_samples)

    # Sample-level bulk counts with platform/patient fold-change shifts (psi vs phi)
    env_shift = np.exp(rng.normal(0.0, 0.5, size=(n_types, n_genes)))
    X = np.empty((n_samples, n_genes), dtype=np.float64)
    for n in range(n_samples):
        if tumor_mode:
            mal_n = phi_ct[0] * np.exp(rng.normal(0.0, 0.8, size=n_genes))
            mal_n /= mal_n.sum()
            psi_n = np.vstack([mal_n, phi_ct[1:] * env_shift[1:]])
            psi_n /= psi_n.sum(axis=1, keepdims=True)
        else:
            psi_n = phi_ct * env_shift
            psi_n /= psi_n.sum(axis=1, keepdims=True)
        expected = theta_true[n] @ psi_n
        expected /= expected.sum()
        X[n] = rng.poisson(expected * depth).astype(np.float64)

    gene_names = tuple(f"G{g}" for g in range(n_genes))
    sample_names = tuple(f"{name}_s{n}" for n in range(n_samples))
    prism = Prism(
        phi_cell_state=RefPhi(phi_cs, tuple(cs_names), gene_names, pseudo_min),
        phi_cell_type=RefPhi(phi_ct, ct_names, gene_names, pseudo_min),
        map=map_dict,
        key="tumor" if tumor_mode else None,
        mixture=X,
        sample_names=sample_names,
    )
    return prism, theta_true


def _uncertainty_calibration(
    theta_hat: np.ndarray, theta_cv: np.ndarray, theta_true: np.ndarray
) -> dict[str, float | None]:
    if not np.isfinite(theta_cv).any():
        return {"sd_vs_abs_err_spearman": None, "mean_theta_cv": None, "z_score_median": None}
    sd = np.abs(theta_hat) * theta_cv
    err = np.abs(theta_hat - theta_true)
    mask = np.isfinite(sd) & (sd > 0) & (theta_true >= 0.02)
    if mask.sum() < 5:
        return {"sd_vs_abs_err_spearman": None, "mean_theta_cv": None, "z_score_median": None}
    rho = float(stats.spearmanr(sd[mask], err[mask]).statistic)
    z = err[mask] / sd[mask]
    return {
        "sd_vs_abs_err_spearman": rho,
        "mean_theta_cv": float(np.mean(theta_cv[mask])),
        "z_score_median": float(np.median(z)),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=("quick", "paper"), default="paper")
    parser.add_argument("--out-dir", type=Path, default=Path("benchmarks/paper/results"))
    parser.add_argument("--n-jobs", type=int, default=min(8, os.cpu_count() or 1))
    args = parser.parse_args(argv)

    from scprism.run_prism import run_prism

    meta = collect_system_metadata(probe_torch=True)
    quick = args.preset == "quick"
    n_samples = 20 if quick else 100
    n_genes = 1500 if quick else 5000
    gibbs_opts = (
        {"chain_length": 200, "burn_in": 100, "thinning": 2, "seed": 123, "alpha": 1.0}
        if quick
        else {"chain_length": 1000, "burn_in": 500, "thinning": 2, "seed": 123, "alpha": 1.0}
    )

    scenarios = [
        ("non_tumor_balanced", 5e5, False, 101),
        ("tumor_heterogeneous", 5e5, True, 102),
        ("tumor_low_depth", 2e4, True, 103),
    ]
    methods: list[tuple[str, str, str, dict[str, Any] | None]] = [
        ("instaprism_cpu", "instaprism", "numpy", None),
    ]
    if meta["cuda_available"]:
        methods.extend(
            [
                ("instaprism_cuda", "instaprism", "torch_cuda", None),
                (
                    "bayesprism_exact_cuda_triton",
                    "bayesprism",
                    "torch_cuda",
                    dict(gibbs_opts, allocation_sampler="exact"),
                ),
                (
                    "bayesprism_poisson_cuda",
                    "bayesprism",
                    "torch_cuda",
                    dict(gibbs_opts, allocation_sampler="poisson"),
                ),
            ]
        )
    else:
        methods.append(
            (
                "bayesprism_exact_numpy",
                "bayesprism",
                "numpy",
                dict(gibbs_opts, allocation_sampler="exact"),
            )
        )

    rows: list[dict[str, Any]] = []
    saved: dict[str, np.ndarray] = {}

    for scen_name, depth, tumor_mode, seed in scenarios:
        prism, theta_true = _simulate_scenario(
            name=scen_name,
            n_samples=n_samples,
            n_genes=n_genes,
            n_types=6,
            states_per_type=4,
            depth=depth,
            tumor_mode=tumor_mode,
            seed=seed,
        )
        saved[f"{scen_name}__theta_true"] = theta_true
        for label, method, backend, inf_opts in methods:
            print(f"[B5] {scen_name:22s} {label} ...", flush=True)
            res = run_prism(
                prism,
                method=method,
                backend=backend,
                n_jobs=args.n_jobs,
                inference_options=inf_opts,
                optimization_options={"max_iter": 500, "sigma": 2.0, "optimizer": "MAP"},
            )
            assert res.posterior_theta_f is not None
            idx = [
                res.posterior_theta_f.cell_names.index(c) for c in prism.phi_cell_type.cell_names
            ]
            th_final = res.posterior_theta_f.theta[:, idx]
            cv_final = res.posterior_theta_f.theta_cv[:, idx]
            th_ini = res.posterior_initial_cell_type.theta[
                :,
                [
                    res.posterior_initial_cell_type.cell_names.index(c)
                    for c in prism.phi_cell_type.cell_names
                ],
            ]

            saved[f"{scen_name}__{label}__theta_final"] = th_final
            saved[f"{scen_name}__{label}__theta_cv_final"] = cv_final

            acc_ini = accuracy_metrics(th_ini, theta_true)
            acc_fin = accuracy_metrics(th_final, theta_true)
            cal = _uncertainty_calibration(th_final, cv_final, theta_true)
            rows.append(
                {
                    "scenario": scen_name,
                    "depth": depth,
                    "tumor_mode": tumor_mode,
                    "N": n_samples,
                    "G": n_genes,
                    "label": label,
                    "method": method,
                    "backend": backend,
                    "initial_vs_true": acc_ini,
                    "final_vs_true": acc_fin,
                    "uncertainty_calibration": cal,
                }
            )
            print(
                f"[B5] Done {scen_name:22s} {label:28s}: "
                f"r_ini={acc_ini['pearson_r']:.4f} -> r_fin={acc_fin['pearson_r']:.4f} "
                f"RMSE={acc_fin['rmse']:.4f} sd_err_rho={cal['sd_vs_abs_err_spearman']}",
                flush=True,
            )

    payload = {
        "benchmark": "B5_ground_truth",
        "preset": args.preset,
        "metadata": meta,
        "rows": rows,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_json_atomic(args.out_dir / "b5_ground_truth.json", payload)
    np.savez_compressed(args.out_dir / "b5_ground_truth_arrays.npz", **saved)
    print(f"[B5] Wrote {args.out_dir / 'b5_ground_truth.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
