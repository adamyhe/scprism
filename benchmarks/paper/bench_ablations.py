"""B3: Thread scaling and architectural ablation benchmarks.

Measures:
  - B3a: Strong CPU thread scaling (``n_jobs = 1, 2, 4, 8, ...``) for
    ``instaprism/numpy`` end-to-end workflow and isolated ``update_reference``.
  - B3b: Reference-update ``max_iter=500`` vs ``max_iter=100000`` speed vs
    final-``theta`` drift tradeoff on TCGA-GBM.
  - B3c: ``keep_cell_state_z=False`` vs ``True`` memory and runtime savings.
  - B3d: GPU Gibbs ablation — Triton exact vs plain Torch exact vs Poisson
    Gibbs (wall time, peak VRAM, ``theta`` & ``theta_cv`` fidelity vs R).
"""

from __future__ import annotations

import argparse
import os
import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np

from benchmarks.paper.common import (
    DEFAULT_GBM_DIR,
    accuracy_metrics,
    collect_system_metadata,
    load_gbm_fixture,
    peak_gpu_vram_mb,
    reset_gpu_peak,
    summarize_times,
    sync_device,
    write_json_atomic,
)


def _thread_ladder(max_jobs: int) -> list[int]:
    vals = [1]
    t = 2
    while t < max_jobs:
        vals.append(t)
        t *= 2
    if max_jobs > 1 and max_jobs not in vals:
        vals.append(max_jobs)
    return vals


def _bench_thread_scaling(
    data_dir: Path, max_jobs: int, repeats: int, quick: bool
) -> list[dict[str, Any]]:
    from scprism.optimization.map_optim import normalize_optimization_options
    from scprism.run_prism import (
        _initial_posteriors,
        _method_options,
        _normalize_backend_options,
        _resolve_method_backend,
        _run_final_inference,
    )
    from scprism.update_reference import update_reference

    prism, _, _, opt_ctrl = load_gbm_fixture(data_dir, n_samples=20 if quick else None)
    be_obj = _resolve_method_backend("instaprism", "numpy").backend
    norm_inf = _normalize_backend_options(
        be_obj, _method_options("instaprism", None, prism.phi_cell_state.phi.shape[0])
    )
    rows: list[dict[str, Any]] = []

    for nj in _thread_ladder(max_jobs):
        norm_opt = normalize_optimization_options(dict(opt_ctrl, n_jobs=nj))
        norm_opt["n_jobs"] = nj
        # Warmup
        _jp_cs, jp_ct = _initial_posteriors(prism, be_obj, "instaprism", norm_inf, nj, False, False)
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
        _run_final_inference(psi, prism.mixture, prism.sample_names, norm_inf, be_obj, nj, False)

        init_ts, ref_ts, fin_ts, tot_ts = [], [], [], []
        for _ in range(repeats):
            t0 = time.perf_counter()
            _, jp_ct = _initial_posteriors(prism, be_obj, "instaprism", norm_inf, nj, False, False)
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
            t2 = time.perf_counter()
            _run_final_inference(
                psi, prism.mixture, prism.sample_names, norm_inf, be_obj, nj, False
            )
            t3 = time.perf_counter()
            init_ts.append(t1 - t0)
            ref_ts.append(t2 - t1)
            fin_ts.append(t3 - t2)
            tot_ts.append(t3 - t0)
        rows.append(
            {
                "n_jobs": nj,
                "N": int(prism.mixture.shape[0]),
                "timing": {
                    "total": summarize_times(tot_ts),
                    "initial_inference": summarize_times(init_ts),
                    "reference_update": summarize_times(ref_ts),
                    "final_theta": summarize_times(fin_ts),
                },
            }
        )
        tot_med = rows[-1]["timing"]["total"]["median_s"]
        ref_med = rows[-1]["timing"]["reference_update"]["median_s"]
        print(
            f"[B3a] instaprism n_jobs={nj:2d}: total={tot_med:.3f}s (ref={ref_med:.3f}s)",
            flush=True,
        )
    return rows


def _bench_opt_max_iter(data_dir: Path, n_jobs: int, quick: bool) -> list[dict[str, Any]]:
    from scprism.run_prism import run_prism

    prism, r_refs, _, opt_ctrl = load_gbm_fixture(data_dir, n_samples=20 if quick else None)
    max_iters = [500, 2000] if quick else [500, 100000]
    results = {}
    rows: list[dict[str, Any]] = []
    for mx in max_iters:
        t0 = time.perf_counter()
        res = run_prism(
            prism,
            method="instaprism",
            backend="numpy",
            n_jobs=n_jobs,
            optimization_options=dict(opt_ctrl, max_iter=mx),
        )
        dt = time.perf_counter() - t0
        results[mx] = res.posterior_theta_f.theta
        ref_df = r_refs.get("r_bayesprism_theta_final")
        acc_r = None
        if ref_df is not None:
            idx = [res.posterior_theta_f.cell_names.index(c) for c in ref_df.columns]
            acc_r = accuracy_metrics(
                res.posterior_theta_f.theta[:, idx], ref_df.to_numpy(dtype=np.float64)
            )
        rows.append(
            {
                "opt_max_iter": mx,
                "N": int(prism.mixture.shape[0]),
                "n_jobs": n_jobs,
                "seconds": round(dt, 4),
                "vs_r_bayesprism_theta_final": acc_r,
            }
        )
        print(f"[B3b] opt_max_iter={mx}: {dt:.3f}s", flush=True)
    if len(max_iters) == 2:
        drift = accuracy_metrics(results[max_iters[0]], results[max_iters[1]])
        rows[0]["drift_vs_high_max_iter"] = drift
    return rows


def _bench_keep_cell_state_z(
    data_dir: Path, n_jobs: int, has_cuda: bool, quick: bool
) -> list[dict[str, Any]]:
    from scprism.run_prism import run_prism

    prism, _, gibbs_ctrl, opt_ctrl = load_gbm_fixture(data_dir, n_samples=20 if quick else None)
    if quick:
        gibbs_ctrl = dict(gibbs_ctrl, chain_length=100, burn_in=50, thinning=2)

    configs: list[tuple[str, str, str, dict[str, Any] | None]] = [
        ("instaprism_cpu", "instaprism", "numpy", None),
    ]
    if has_cuda:
        configs.append(("instaprism_cuda", "instaprism", "torch_cuda", None))
        configs.append(
            ("bayesprism_cuda_triton", "bayesprism", "torch_cuda", dict(gibbs_ctrl))
        )

    rows: list[dict[str, Any]] = []
    for label, method, backend, inf_opts in configs:
        for keep_z in (False, True):
            # Warmup once when False
            if not keep_z:
                run_prism(
                    prism,
                    method=method,
                    backend=backend,
                    n_jobs=n_jobs,
                    inference_options=inf_opts,
                    optimization_options=opt_ctrl,
                    keep_cell_state_z=False,
                    update_gibbs=False,
                )
            reset_gpu_peak(backend)
            tracemalloc.start()
            sync_device(backend)
            t0 = time.perf_counter()
            res = run_prism(
                prism,
                method=method,
                backend=backend,
                n_jobs=n_jobs,
                inference_options=inf_opts,
                optimization_options=opt_ctrl,
                keep_cell_state_z=keep_z,
                update_gibbs=False,
            )
            sync_device(backend)
            dt = time.perf_counter() - t0
            _, py_peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            vram_alloc, vram_res = peak_gpu_vram_mb(backend)
            z_cs_mb = (
                res.posterior_initial_cell_state.Z.nbytes / (1024.0**2)
                if res.posterior_initial_cell_state.Z is not None
                else 0.0
            )
            z_ct_mb = (
                res.posterior_initial_cell_type.Z.nbytes / (1024.0**2)
                if res.posterior_initial_cell_type.Z is not None
                else 0.0
            )
            rows.append(
                {
                    "label": label,
                    "keep_cell_state_z": keep_z,
                    "N": int(prism.mixture.shape[0]),
                    "seconds": round(dt, 4),
                    "retained_z_cs_mb": round(z_cs_mb, 2),
                    "retained_z_ct_mb": round(z_ct_mb, 2),
                    "python_tracemalloc_peak_mb": round(py_peak / (1024.0**2), 2),
                    "peak_vram_alloc_mb": vram_alloc,
                    "peak_vram_reserved_mb": vram_res,
                }
            )
            print(
                f"[B3c] {label} keep_z={keep_z!s:5s}: {dt:.3f}s "
                f"Z_cs={z_cs_mb:.1f}MB py_peak={rows[-1]['python_tracemalloc_peak_mb']:.1f}MB "
                f"VRAM={vram_alloc}MB",
                flush=True,
            )
            del res
    return rows


def _bench_gibbs_ablation(
    data_dir: Path, n_jobs: int, has_cuda: bool, quick: bool
) -> list[dict[str, Any]]:
    if not has_cuda:
        return []
    from scprism.joint_post import merge_plan
    from scprism.sampler.torch_backend import TorchGibbsBackend

    # Use N=25 in paper mode (N=5 in quick) so plain Torch non-Triton exact runs in ~20-40s
    # while still measuring exact per-iteration speedup, VRAM savings, and accuracy.
    n_sub = 5 if quick else 25
    prism, r_refs, gibbs_ctrl, _ = load_gbm_fixture(data_dir, n_samples=n_sub)
    if quick:
        gibbs_ctrl = dict(gibbs_ctrl, chain_length=100, burn_in=50, thinning=2)

    state_order, type_start, cell_types = merge_plan(prism.phi_cell_state.cell_names, prism.map)
    s2t = np.empty(len(prism.phi_cell_state.cell_names), dtype=np.int32)
    for t in range(len(cell_types)):
        s2t[state_order[type_start[t] : type_start[t + 1]]] = t

    variants = [
        ("triton_exact_merged", True, "exact", True),
        ("triton_exact_full_z", True, "exact", False),
        ("triton_poisson_merged", True, "poisson", True),
        ("torch_exact_notriton", False, "exact", False),
        ("torch_poisson_notriton", False, "poisson", False),
    ]
    rows: list[dict[str, Any]] = []
    for label, use_triton, alloc, merged in variants:
        be = TorchGibbsBackend(device="cuda", use_triton=use_triton)
        opts = dict(gibbs_ctrl, allocation_sampler=alloc)
        # Warmup 10-iter compile if Triton
        if use_triton:
            w_opts = dict(opts, chain_length=10, burn_in=5, thinning=1)
            if merged:
                be.run_all_joint_merged(
                    prism.mixture, prism.phi_cell_state.phi, w_opts, s2t, len(cell_types)
                )
            else:
                be.run_all_joint(prism.mixture, prism.phi_cell_state.phi, w_opts)

        reset_gpu_peak("torch_cuda")
        sync_device("torch_cuda")
        t0 = time.perf_counter()
        if merged:
            _, th_cs, cv_cs, _ = be.run_all_joint_merged(
                prism.mixture, prism.phi_cell_state.phi, opts, s2t, len(cell_types)
            )
        else:
            _, th_cs, cv_cs, _ = be.run_all_joint(prism.mixture, prism.phi_cell_state.phi, opts)
        sync_device("torch_cuda")
        dt = time.perf_counter() - t0
        vram_alloc, vram_res = peak_gpu_vram_mb("torch_cuda")

        # Merge cell-state theta to cell-type theta to compare vs R BayesPrism.
        th_ct = np.column_stack(
            [
                th_cs[:, state_order[type_start[t] : type_start[t + 1]]].sum(axis=1)
                for t in range(len(cell_types))
            ]
        )
        acc_r = None
        if "r_bayesprism_theta_ini_ct" in r_refs:
            ref_df = r_refs["r_bayesprism_theta_ini_ct"]
            idx = [cell_types.index(c) for c in ref_df.columns]
            acc_r = accuracy_metrics(th_ct[:, idx], ref_df.to_numpy(dtype=np.float64))

        rows.append(
            {
                "label": label,
                "N": n_sub,
                "G": int(prism.mixture.shape[1]),
                "K_state": int(prism.phi_cell_state.phi.shape[0]),
                "chain_length": int(opts["chain_length"]),
                "uses_triton": bool(be.uses_triton),
                "allocation_sampler": alloc,
                "merged_z": merged,
                "seconds": round(dt, 4),
                "ms_per_iter": round(dt * 1000.0 / int(opts["chain_length"]), 3),
                "peak_vram_alloc_mb": vram_alloc,
                "peak_vram_reserved_mb": vram_res,
                "vs_r_bayesprism_theta_ini_ct": acc_r,
            }
        )
        print(
            f"[B3d] {label:22s}: {dt:6.3f}s ({rows[-1]['ms_per_iter']:.2f} ms/iter) "
            f"VRAM={vram_alloc}MB",
            flush=True,
        )
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=("quick", "paper"), default="paper")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_GBM_DIR)
    parser.add_argument("--out-dir", type=Path, default=Path("benchmarks/paper/results"))
    parser.add_argument("--n-jobs", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args(argv)

    meta = collect_system_metadata(probe_torch=True)
    quick = args.preset == "quick"
    rep = 1 if quick else args.repeats

    payload = {
        "benchmark": "B3_ablations",
        "preset": args.preset,
        "metadata": meta,
        "thread_scaling": _bench_thread_scaling(args.data_dir, args.n_jobs, rep, quick),
        "opt_max_iter_tradeoff": _bench_opt_max_iter(args.data_dir, args.n_jobs, quick),
        "keep_cell_state_z": _bench_keep_cell_state_z(
            args.data_dir, args.n_jobs, bool(meta["cuda_available"]), quick
        ),
        "gpu_gibbs_ablation": _bench_gibbs_ablation(
            args.data_dir, args.n_jobs, bool(meta["cuda_available"]), quick
        ),
    }
    write_json_atomic(args.out_dir / "b3_ablations.json", payload)
    print(f"[B3] Wrote {args.out_dir / 'b3_ablations.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
