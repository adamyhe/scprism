"""B2: Cohort size (N), tumor vs non-tumor, scRNA-seq reference collapse (M), and rebuild_z scaling.

Outputs ``b2_scaling.json`` containing:
  - ``cohort_scaling``: wall time (total + phases), peak RSS, and peak VRAM
    across cohort sizes N (e.g. 10 -> 5,000 bulk samples).
  - ``reference_collapse``: ``new_prism()`` runtime and peak memory across
    sparse scRNA-seq atlas sizes M (1k -> 250k cells).
  - ``rebuild_z``: ``rebuild_cell_type_z()`` latency and memory for 1..6 types
    vs looping ``get_exp()``.
"""

from __future__ import annotations

import argparse
import os
import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse

from benchmarks.paper.common import (
    DEFAULT_GBM_DIR,
    collect_system_metadata,
    load_gbm_fixture,
    make_scaled_gbm_prism,
    peak_gpu_vram_mb,
    peak_rss_mb,
    reset_gpu_peak,
    summarize_times,
    sync_device,
    write_json_atomic,
)


def _time_workflow_phases(
    prism,
    method: str,
    backend: str,
    n_jobs: int,
    inf_opts: dict[str, Any] | None,
    opt_opts: dict[str, Any],
    repeats: int,
    warmup: bool = True,
) -> dict[str, Any]:
    from scprism.optimization.map_optim import normalize_optimization_options
    from scprism.run_prism import (
        _initial_posteriors,
        _method_options,
        _normalize_backend_options,
        _resolve_method_backend,
        _run_final_inference,
    )
    from scprism.update_reference import update_reference

    res_be = _resolve_method_backend(method, backend)
    be_obj = res_be.backend
    sel_inf = _method_options(res_be.method_used, inf_opts, prism.phi_cell_state.phi.shape[0])
    norm_inf = _normalize_backend_options(be_obj, sel_inf)
    norm_opt = normalize_optimization_options(opt_opts)
    norm_opt["n_jobs"] = n_jobs
    if prism.phi_cell_state.pseudo_min == 0.0:
        norm_inf = dict(norm_inf)
        norm_inf["alpha"] = max(1.0, float(norm_inf["alpha"]))

    def _once():
        sync_device(backend)
        t0 = time.perf_counter()
        _jp_cs, jp_ct = _initial_posteriors(
            prism, be_obj, res_be.method_used, norm_inf, n_jobs, False, False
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
        _run_final_inference(
            reference=psi,
            mixture=prism.mixture,
            sample_names=prism.sample_names,
            inference_options=norm_inf,
            backend=be_obj,
            n_jobs=n_jobs,
            progress=False,
        )
        sync_device(backend)
        t3 = time.perf_counter()
        return t1 - t0, t2 - t1, t3 - t2, t3 - t0

    if warmup:
        _once()

    reset_gpu_peak(backend)
    init_ts, ref_ts, fin_ts, tot_ts = [], [], [], []
    for _ in range(repeats):
        ti, tr, tf, tt = _once()
        init_ts.append(ti)
        ref_ts.append(tr)
        fin_ts.append(tf)
        tot_ts.append(tt)
    vram_alloc, vram_res = peak_gpu_vram_mb(backend)
    return {
        "timing": {
            "total": summarize_times(tot_ts),
            "initial_inference": summarize_times(init_ts),
            "reference_update": summarize_times(ref_ts),
            "final_theta": summarize_times(fin_ts),
        },
        "memory": {
            "peak_rss_mb": round(peak_rss_mb(), 2),
            "peak_vram_alloc_mb": vram_alloc,
            "peak_vram_reserved_mb": vram_res,
        },
    }


def _bench_cohort_scaling(
    data_dir: Path,
    n_list: list[int],
    n_jobs: int,
    repeats: int,
    has_cuda: bool,
    has_mps: bool,
    quick: bool,
) -> list[dict[str, Any]]:
    base_prism, _, gibbs_ctrl, opt_ctrl = load_gbm_fixture(data_dir)
    if quick:
        gibbs_ctrl = dict(gibbs_ctrl, chain_length=100, burn_in=50, thinning=2)

    rows: list[dict[str, Any]] = []
    modes: list[tuple[str, str, str, dict[str, Any] | None, int]] = [
        ("instaprism_cpu", "instaprism", "numpy", None, max(n_list)),
    ]
    if has_cuda:
        modes.append(("instaprism_cuda", "instaprism", "torch_cuda", None, max(n_list)))
        modes.append(
            (
                "bayesprism_exact_cuda_triton",
                "bayesprism",
                "torch_cuda",
                dict(gibbs_ctrl, allocation_sampler="exact"),
                max(n_list),
            )
        )
        modes.append(
            (
                "bayesprism_poisson_cuda",
                "bayesprism",
                "torch_cuda",
                dict(gibbs_ctrl, allocation_sampler="poisson"),
                max(n_list),
            )
        )
    elif has_mps:
        modes.append(("instaprism_mps", "instaprism", "torch_mps", None, max(n_list)))

    for n in n_list:
        for tumor_mode in (True, False) if n in (169, 1000) else (True,):
            prism = make_scaled_gbm_prism(base_prism, n, seed=42, tumor_mode=tumor_mode)
            for label, method, backend, inf_opts, max_n in modes:
                if n > max_n:
                    continue
                if label == "bayesprism_poisson_cuda" and not tumor_mode and not quick:
                    continue
                rep = 1 if (method == "bayesprism" and n >= 169) else repeats
                do_warmup = (rep > 1) or (n == n_list[0])
                print(
                    f"[B2a] N={n:4d} tumor={tumor_mode!s:5s} {label} ...",
                    flush=True,
                )
                res = _time_workflow_phases(
                    prism,
                    method,
                    backend,
                    n_jobs,
                    inf_opts,
                    opt_ctrl,
                    repeats=rep,
                    warmup=do_warmup,
                )
                rows.append(
                    {
                        "label": label,
                        "method": method,
                        "backend": backend,
                        "N": n,
                        "G": int(prism.mixture.shape[1]),
                        "K_state": int(prism.phi_cell_state.phi.shape[0]),
                        "C_type": int(prism.phi_cell_type.phi.shape[0]),
                        "tumor_mode": tumor_mode,
                        "n_jobs": n_jobs,
                        **res,
                    }
                )
                print(
                    f"[B2a] Done N={n:4d} {label}: {res['timing']['total']['median_s']:.3f}s "
                    f"(VRAM={res['memory']['peak_vram_alloc_mb']}MB)",
                    flush=True,
                )
    return rows


def _bench_reference_collapse(
    m_list: list[int], g_genes: int = 20_000, k_states: int = 73
) -> list[dict[str, Any]]:
    from scprism.new_prism import new_prism

    rng = np.random.default_rng(7)
    n_bulk = 100
    n_types = 6
    gene_names = [f"G{i}" for i in range(g_genes)]
    mix = rng.poisson(50.0, size=(n_bulk, g_genes)).astype(np.float64)
    sample_names = [f"S{i}" for i in range(n_bulk)]
    rows: list[dict[str, Any]] = []

    for m_cells in m_list:
        print(f"[B2b] new_prism sparse reference M={m_cells:,} x G={g_genes:,} ...", flush=True)
        # ~5% nonzero counts (realistic scRNA-seq sparsity), ~1000 nonzeros/cell
        nnz_per_cell = max(1, int(0.05 * g_genes))
        total_nnz = m_cells * nnz_per_cell
        indptr = np.arange(0, total_nnz + 1, nnz_per_cell, dtype=np.int64)
        indices = rng.integers(0, g_genes, size=total_nnz, dtype=np.int32)
        data = rng.integers(1, 30, size=total_nnz, dtype=np.int32).astype(np.float32)
        ref_csr = scipy.sparse.csr_matrix((data, indices, indptr), shape=(m_cells, g_genes))
        ref_csr.sum_duplicates()
        ref_csr.sort_indices()

        state_ids = rng.integers(0, k_states, size=m_cells)
        cs_labels = [f"state_{s}" for s in state_ids]
        ct_labels = [f"type_{s % n_types}" for s in state_ids]

        tracemalloc.start()
        t0 = time.perf_counter()
        _ = new_prism(
            reference=ref_csr,
            cell_type_labels=ct_labels,
            cell_state_labels=cs_labels,
            mixture=mix,
            ref_gene_names=gene_names,
            mixture_gene_names=gene_names,
            sample_names=sample_names,
            outlier_cut=1.0,
        )
        dt = time.perf_counter() - t0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        rows.append(
            {
                "M_cells": m_cells,
                "G_genes": g_genes,
                "K_states": k_states,
                "nnz": int(ref_csr.nnz),
                "density": round(float(ref_csr.nnz) / (m_cells * g_genes), 4),
                "seconds": round(dt, 4),
                "tracemalloc_peak_mb": round(peak_bytes / (1024.0 * 1024.0), 2),
            }
        )
        py_peak_mb = rows[-1]["tracemalloc_peak_mb"]
        print(f"[B2b] Done M={m_cells:,}: {dt:.3f}s  py_peak={py_peak_mb:.1f}MB", flush=True)
    return rows


def _bench_reference_collapse_real(
    real_data_root: Path, repeats: int = 3
) -> dict[str, list[dict[str, Any]]] | None:
    """Subsample real GTEx snRNA-seq and Wu 2021 BRCA scRNA-seq CSR atlases at matched N=100 bulk."""
    import gc

    from benchmarks.paper import bench_brca_cohort as b8_mod
    from benchmarks.paper import bench_gtex_cohort as b7_mod
    from scprism.new_prism import new_prism

    gtex_dir = real_data_root / "gtex"
    brca_dir = real_data_root / "brca"
    out: dict[str, list[dict[str, Any]]] = {}
    rng = np.random.default_rng(7)

    def _sweep_atlas(
        ref_csr,
        ct_all,
        cs_all,
        ref_genes: list[str],
        bulk_100: np.ndarray,
        bulk_genes: list[str],
        m_points: list[int],
        key: str | None,
    ) -> list[dict[str, Any]]:
        m_total = ref_csr.shape[0]
        g_genes = ref_csr.shape[1]
        sample_names = [f"S{i}" for i in range(bulk_100.shape[0])]
        # Warm up Numba CSR collapse kernel once outside timing
        w_idx = np.sort(rng.choice(m_total, size=min(1000, m_total), replace=False))
        _ = new_prism(
            reference=ref_csr[w_idx].tocsr(),
            cell_type_labels=ct_all[w_idx],
            cell_state_labels=cs_all[w_idx],
            mixture=bulk_100,
            ref_gene_names=ref_genes,
            mixture_gene_names=bulk_genes,
            sample_names=sample_names,
            key=key,
            outlier_cut=1.0,
        )
        rows: list[dict[str, Any]] = []
        for m in m_points:
            m_use = min(m, m_total)
            idx = np.arange(m_total) if m_use == m_total else np.sort(rng.choice(m_total, size=m_use, replace=False))
            sub_csr = ref_csr[idx].tocsr()
            sub_ct = ct_all[idx]
            sub_cs = cs_all[idx]
            ts: list[float] = []
            peak_mbs: list[float] = []
            for _ in range(repeats):
                gc.collect()
                tracemalloc.start()
                t0 = time.perf_counter()
                _ = new_prism(
                    reference=sub_csr,
                    cell_type_labels=sub_ct,
                    cell_state_labels=sub_cs,
                    mixture=bulk_100,
                    ref_gene_names=ref_genes,
                    mixture_gene_names=bulk_genes,
                    sample_names=sample_names,
                    key=key,
                    outlier_cut=1.0,
                )
                ts.append(time.perf_counter() - t0)
                _, pb = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                peak_mbs.append(pb / (1024.0 * 1024.0))
            rows.append(
                {
                    "M_cells": int(m_use),
                    "G_genes": int(g_genes),
                    "K_states": int(len(np.unique(sub_cs))),
                    "nnz": int(sub_csr.nnz),
                    "density": round(float(sub_csr.nnz) / (m_use * g_genes), 4),
                    "seconds": round(float(np.median(ts)), 4),
                    "seconds_raw": [round(x, 4) for x in ts],
                    "tracemalloc_peak_mb": round(float(np.median(peak_mbs)), 2),
                }
            )
        return rows

    if (gtex_dir / "GTEx_8_tissues_snRNAseq_atlas_071421.public_obs.h5ad").exists():
        prism_g, _, meta_g = b7_mod._prepare_gtex_inputs(gtex_dir, max_per_tissue=20)
        bulk_100 = np.ascontiguousarray(prism_g.mixture[:100], dtype=np.float64)
        out["gtex_snrna"] = _sweep_atlas(
            meta_g["ref_pc"],
            meta_g["cell_types_all"],
            meta_g["cell_states_all"],
            list(meta_g["pc_genes"]),
            bulk_100,
            list(prism_g.phi_cell_state.gene_names),
            [1_000, 10_000, 50_000, 100_000, int(meta_g["ref_pc"].shape[0])],
            key=None,
        )
    if brca_dir.exists() and (
        (brca_dir / "prepared_wu2021_csr.npz").exists()
        or (brca_dir / "Wu2021_BRCA_scRNA").exists()
    ):
        prism_b, _, _, _, ref_b, genes_b, wu_meta = b8_mod._prepare_brca_inputs(brca_dir, max_tumors=100)
        bulk_100 = np.ascontiguousarray(prism_b.mixture[:100], dtype=np.float64)
        out["brca_scrna"] = _sweep_atlas(
            ref_b,
            wu_meta["celltype_major"].astype(str).to_numpy(),
            wu_meta["celltype_minor"].astype(str).to_numpy(),
            list(genes_b),
            bulk_100,
            list(prism_b.phi_cell_state.gene_names),
            [1_000, 10_000, 25_000, 50_000, int(ref_b.shape[0])],
            key="Cancer Epithelial",
        )
    return out or None


def _bench_rebuild_z(data_dir: Path, n_jobs: int, repeats: int) -> list[dict[str, Any]]:
    from scprism.extract import get_exp
    from scprism.run_prism import rebuild_cell_type_z, run_prism

    prism, _, _, _ = load_gbm_fixture(data_dir)
    scp = run_prism(prism, method="instaprism", backend="numpy", n_jobs=n_jobs, update_gibbs=False)
    cell_types = list(scp.posterior_initial_cell_type.cell_names)
    rows: list[dict[str, Any]] = []

    # Warmup
    rebuild_cell_type_z(scp, cell_names=(cell_types[0],), n_jobs=n_jobs)

    for k_req in (1, 2, 3, len(cell_types)):
        names = tuple(cell_types[:k_req])
        ts = []
        arr_mb = 0.0
        for _ in range(repeats):
            t0 = time.perf_counter()
            z = rebuild_cell_type_z(scp, cell_names=names, n_jobs=n_jobs)
            ts.append(time.perf_counter() - t0)
            arr_mb = z.nbytes / (1024.0 * 1024.0)
        rows.append(
            {
                "mode": f"rebuild_cell_type_z_{k_req}_types",
                "n_types_requested": k_req,
                "output_mb": round(arr_mb, 2),
                "timing": summarize_times(ts),
            }
        )

    # Compare looping get_exp across all 6 types individually.
    ts_loop = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        for ct in cell_types:
            _ = get_exp(scp, ct, state_or_type="type")
        ts_loop.append(time.perf_counter() - t0)
    rows.append(
        {
            "mode": "loop_get_exp_all_types",
            "n_types_requested": len(cell_types),
            "output_mb": round(
                prism.mixture.shape[0] * prism.mixture.shape[1] * len(cell_types) * 8 / (1024.0**2),
                2,
            ),
            "timing": summarize_times(ts_loop),
        }
    )
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=("quick", "paper"), default="paper")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_GBM_DIR)
    parser.add_argument("--out-dir", type=Path, default=Path("benchmarks/paper/results"))
    parser.add_argument("--n-jobs", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--real-data-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "data" / "real_benchmarks",
    )
    args = parser.parse_args(argv)

    meta = collect_system_metadata(probe_torch=True)
    quick = args.preset == "quick"
    n_list = [50, 169] if quick else [50, 169, 500, 1000, 2500, 5000]
    m_list = [1_000, 10_000] if quick else [1_000, 10_000, 50_000, 100_000, 250_000]

    cohort_rows = _bench_cohort_scaling(
        args.data_dir,
        n_list,
        args.n_jobs,
        1 if quick else args.repeats,
        bool(meta["cuda_available"]),
        bool(meta["mps_available"]),
        quick,
    )
    ref_rows = _bench_reference_collapse(m_list)
    real_sweep = (
        None
        if quick or not args.real_data_dir.is_dir()
        else _bench_reference_collapse_real(args.real_data_dir, repeats=args.repeats)
    )
    rebuild_rows = _bench_rebuild_z(args.data_dir, args.n_jobs, 1 if quick else args.repeats)

    payload: dict[str, Any] = {
        "benchmark": "B2_scaling",
        "preset": args.preset,
        "metadata": meta,
        "cohort_scaling": cohort_rows,
        "reference_collapse": ref_rows,
        "rebuild_z": rebuild_rows,
    }
    if real_sweep is not None:
        payload["reference_collapse_real_sweep"] = real_sweep
    write_json_atomic(args.out_dir / "b2_scaling.json", payload)
    print(f"[B2] Wrote {args.out_dir / 'b2_scaling.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
