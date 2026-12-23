#!/usr/bin/env python3
"""B8: Real large-cohort tumor deconvolution & tumor-program embedding on TCGA-BRCA + Wu 2021.

Benchmarks ``scprism`` end-to-end on real open-access oncology data:
  - Single-cell reference: Wu et al. (Nat. Genet. 2021, GSE176078) breast cancer
    scRNA-seq atlas (100,064 cells x 29,733 genes, sparse CSR raw counts,
    9 major cell types including ``Cancer Epithelial``, 29 minor cell states).
  - Bulk cohort: 1,095 unique primary breast tumors from TCGA-BRCA (GDC STAR
    counts via UCSC Xena, 100% matched to PanCanAtlas PAM50 subtypes: LumA,
    LumB, Basal, Her2, Normal), plus 113 matched solid-tissue normal samples
    as an explicit negative control.

Measures:
  1. Real 100k-cell sparse CSR reference collapse (``Prism.from_counts``) wall
     time and ``tracemalloc`` peak Python heap.
  2. Tumor-mode deconvolution (``key="Cancer Epithelial"``, ``N=1,095``) wall
     time, peak VRAM, and point/uncertainty concordance across
     ``instaprism_cpu_8t``, ``instaprism_cuda``, ``hybrid_exact_cuda``
     (``compute_cv=True``), and ``bayesprism_exact_cuda`` (full Gibbs).
  3. Negative-control validation on the 113 adjacent normal breast samples
     (inferred ``Cancer Epithelial`` fraction in primary tumors vs. normals).
  4. 20-cycle tumor-program embedding (``K_prog=5`` malignant programs across
     all 1,095 primary tumors): wall time, peak VRAM, and ``omega`` / ``eta`` /
     ``omega_cv`` concordance across ``fp_cpu_8t``, ``fp_cuda``,
     ``hybrid_exact_cuda``, and ``full_gibbs_exact_cuda``.
  5. Clinical PAM50 subtype biological validation: unsupervised enrichment and
     AUROC of inferred malignant program weights against clinical PAM50 subtypes
     (Basal, Her2, LumA, LumB, Normal) plus canonical breast-cancer marker gene
     expression (ESR1, FOXA1, GATA3, ERBB2, GRB7, KRT5, KRT14, FOXC1, MKI67).

Usage
-----
    python benchmarks/paper/fetch_real_cohorts.py --dataset brca
    python benchmarks/paper/bench_brca_cohort.py \
        --out-dir benchmarks/paper/results/workstation_rtx5080_scprism_rs_ports
"""

from __future__ import annotations

import argparse
import gc
import gzip
import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.io
import scipy.sparse as sp
from scipy import stats
from sklearn.decomposition import NMF
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score

from benchmarks.paper.common import (
    REPO_ROOT,
    accuracy_metrics,
    collect_system_metadata,
    peak_gpu_vram_mb,
    peak_rss_mb,
    reset_gpu_peak,
    summarize_times,
    sync_device,
    write_json_atomic,
)
from scprism import Prism, pp
from scprism.preprocessing import norm_to_one

DEFAULT_DATA_DIR = REPO_ROOT / "data" / "real_benchmarks" / "brca"
CANONICAL_BRCA_MARKERS = [
    "ESR1",
    "PGR",
    "FOXA1",
    "GATA3",
    "ERBB2",
    "GRB7",
    "KRT5",
    "KRT14",
    "FOXC1",
    "MKI67",
    "TOP2A",
]


def _cv_metrics(
    pred_cv: np.ndarray,
    ref_cv: np.ndarray,
    ref_val: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    mask = (
        (ref_val >= threshold)
        & np.isfinite(pred_cv)
        & np.isfinite(ref_cv)
        & (pred_cv > 0.0)
        & (ref_cv > 0.0)
    )
    n = int(mask.sum())
    if n < 3:
        return {
            "n": n,
            "spearman_rho": None,
            "pearson_r": None,
            "median_ratio": None,
            "iqr_ratio": None,
        }
    p = pred_cv[mask].astype(np.float64)
    r = ref_cv[mask].astype(np.float64)
    ratio = p / r
    q25, q75 = np.percentile(ratio, [25, 75])
    return {
        "n": n,
        "spearman_rho": float(stats.spearmanr(p, r).statistic),
        "pearson_r": float(np.corrcoef(p, r)[0, 1]),
        "median_ratio": float(np.median(ratio)),
        "iqr_ratio": float(q75 - q25),
    }


def _load_wu2021_csr(data_dir: Path) -> tuple[sp.csr_matrix, list[str], pd.DataFrame]:
    """Load Wu et al. 2021 (100,064 cells x 29,733 genes) as float32 CSR, caching binary CSR."""
    wu_dir = data_dir / "Wu_etal_2021_BRCA_scRNASeq"
    cache_csr = data_dir / "prepared_wu2021_csr.npz"

    genes = pd.read_csv(wu_dir / "count_matrix_genes.tsv", header=None)[0].astype(str).tolist()
    barcodes = (
        pd.read_csv(wu_dir / "count_matrix_barcodes.tsv", header=None)[0].astype(str).tolist()
    )
    meta = pd.read_csv(wu_dir / "metadata.csv", index_col=0).loc[barcodes]

    if cache_csr.exists():
        print(f"[B8] Loading cached Wu 2021 CSR matrix: {cache_csr}")
        ref_csr = sp.load_npz(cache_csr).tocsr().astype(np.float32, copy=False)
    else:
        print("[B8] Parsing Wu 2021 MTX (2.3 GB text -> binary CSR cache)...")
        t0 = time.perf_counter()
        mtx = scipy.io.mmread(wu_dir / "count_matrix_sparse.mtx")
        # 10x MTX is (genes x cells); transpose to (cells x genes) float32 CSR
        ref_csr = mtx.T.tocsr().astype(np.float32)
        sp.save_npz(cache_csr, ref_csr, compressed=False)
        print(
            f"[B8] Parsed & cached Wu 2021 CSR {ref_csr.shape} "
            f"(nnz={ref_csr.nnz:,}) in {time.perf_counter() - t0:.1f}s"
        )

    assert ref_csr.shape == (len(barcodes), len(genes))
    return ref_csr, genes, meta


def _load_tcga_brca_bulk(
    data_dir: Path,
    target_genes: list[str],
) -> tuple[np.ndarray, list[str], list[str], np.ndarray, list[str]]:
    """Load TCGA-BRCA GDC STAR counts (converted from log2(count+1) -> integer counts).

    Returns
    -------
    primary_mat : (N_prim, G) float64 counts for 1,095 unique primary tumors with PAM50
    primary_ids : list[str]
    primary_pam50 : list[str]
    normal_mat : (N_norm, G) float64 counts for matched solid-tissue normal samples (-11)
    normal_ids : list[str]
    """
    cache_path = data_dir / "prepared_tcga_brca_bulk.npz"
    if cache_path.exists():
        print(f"[B8] Loading cached TCGA-BRCA bulk matrix: {cache_path}")
        z = np.load(cache_path, allow_pickle=True)
        if z["gene_names"].tolist() == target_genes:
            return (
                z["primary_mat"],
                z["primary_ids"].tolist(),
                z["primary_pam50"].tolist(),
                z["normal_mat"],
                z["normal_ids"].tolist(),
            )

    pm = pd.read_csv(data_dir / "gencode.v36.probemap.tsv", sep="\t")
    ens_to_sym = dict(zip(pm["id"].astype(str), pm["gene"].astype(str)))
    sub = (
        pd.read_csv(data_dir / "TCGASubtype.20170308.tsv.gz", sep="\t")
        .set_index("sampleID")["Subtype_mRNA"]
        .dropna()
    )
    pam50_by_15 = dict(zip(sub.index.astype(str), sub.astype(str)))

    gene_to_col = {g: i for i, g in enumerate(target_genes)}

    with gzip.open(data_dir / "TCGA-BRCA.star_counts.tsv.gz", "rt", encoding="utf-8") as f:
        header = f.readline().rstrip("\n").split("\t")
        all_samples = header[1:]

        # Select deduplicated primary tumors (-01) with PAM50 labels + all normals (-11)
        seen_15: set[str] = set()
        prim_cols: list[int] = []
        prim_ids: list[str] = []
        prim_pam50: list[str] = []
        norm_cols: list[int] = []
        norm_ids: list[str] = []
        for idx, sid in enumerate(all_samples):
            parts = sid.split("-")
            if len(parts) < 4:
                continue
            code = parts[3][:2]
            sid15 = sid[:15]
            if code == "01":
                if sid15 in seen_15:
                    continue
                p50 = pam50_by_15.get(sid15)
                if p50 is None:
                    continue
                seen_15.add(sid15)
                prim_cols.append(idx)
                prim_ids.append(sid)
                prim_pam50.append(p50)
            elif code == "11":
                norm_cols.append(idx)
                norm_ids.append(sid)

        n_genes = len(target_genes)
        prim_mat = np.zeros((len(prim_cols), n_genes), dtype=np.float64)
        norm_mat = np.zeros((len(norm_cols), n_genes), dtype=np.float64)
        prim_idx = np.asarray(prim_cols, dtype=np.int64)
        norm_idx = np.asarray(norm_cols, dtype=np.int64)
        matched_rows = 0

        for line in f:
            tab = line.find("\t")
            ens = line[:tab]
            sym = ens_to_sym.get(ens)
            if sym is None:
                continue
            col_pos = gene_to_col.get(sym)
            if col_pos is None:
                continue
            log2_vals = np.fromstring(line[tab + 1 :], sep="\t", dtype=np.float64)
            # Xena GDC STAR counts are stored as log2(count + 1); recover exact raw integer counts
            raw_counts = np.rint(np.maximum(np.power(2.0, log2_vals) - 1.0, 0.0))
            # Sum if multiple Ensembl IDs map to the same HGNC symbol
            prim_mat[:, col_pos] += raw_counts[prim_idx]
            norm_mat[:, col_pos] += raw_counts[norm_idx]
            matched_rows += 1

    print(
        f"[B8] Loaded TCGA-BRCA bulk: primary={prim_mat.shape} (100% PAM50-matched), "
        f"normal={norm_mat.shape}, mapped_rows={matched_rows}"
    )
    np.savez(
        cache_path,
        primary_mat=prim_mat,
        primary_ids=np.asarray(prim_ids, dtype=object),
        primary_pam50=np.asarray(prim_pam50, dtype=object),
        normal_mat=norm_mat,
        normal_ids=np.asarray(norm_ids, dtype=object),
        gene_names=np.asarray(target_genes, dtype=object),
    )
    return prim_mat, prim_ids, prim_pam50, norm_mat, norm_ids


def _prepare_brca_inputs(
    data_dir: Path,
    max_tumors: int | None = None,
) -> tuple[Prism, Prism, dict[str, Any], dict[str, Any]]:
    ref_csr, wu_genes, meta = _load_wu2021_csr(data_dir)
    prim_mat, prim_ids, prim_pam50, norm_mat, norm_ids = _load_tcga_brca_bulk(data_dir, wu_genes)

    # Filter to genes present in bulk + standard BayesPrism cleanup & protein-coding selection
    bulk_pos = prim_mat.sum(axis=0) > 0
    ref_csr = ref_csr[:, bulk_pos].tocsr()
    prim_mat = np.ascontiguousarray(prim_mat[:, bulk_pos], dtype=np.float64)
    norm_mat = np.ascontiguousarray(norm_mat[:, bulk_pos], dtype=np.float64)
    genes_pos = [g for g, ok in zip(wu_genes, bulk_pos) if ok]

    ref_clean, clean_genes = pp.cleanup_genes(
        ref_csr,
        genes_pos,
        input_type="count.matrix",
        species="hs",
        gene_group=["Rb", "Mrp", "other_Rb", "chrM", "MALAT1", "chrX", "chrY"],
        exp_cells=5,
    )
    ref_pc, pc_genes = pp.select_gene_type(ref_clean, clean_genes, gene_type=["protein_coding"])
    ref_pc = sp.csr_matrix(ref_pc, dtype=np.float32)

    g_idx = {g: i for i, g in enumerate(genes_pos)}
    col_idx = [g_idx[g] for g in pc_genes]
    prim_pc = np.ascontiguousarray(prim_mat[:, col_idx], dtype=np.float64)
    norm_pc = np.ascontiguousarray(norm_mat[:, col_idx], dtype=np.float64)

    if max_tumors is not None and max_tumors < prim_pc.shape[0]:
        # Stratified subset by PAM50 for quick smoke mode
        keep: list[int] = []
        by_sub: dict[str, list[int]] = {}
        for i, s in enumerate(prim_pam50):
            by_sub.setdefault(s, []).append(i)
        per_sub = max(1, max_tumors // len(by_sub))
        for s in sorted(by_sub):
            keep.extend(by_sub[s][:per_sub])
        keep = keep[:max_tumors]
        prim_pc = np.ascontiguousarray(prim_pc[keep], dtype=np.float64)
        prim_ids = [prim_ids[i] for i in keep]
        prim_pam50 = [prim_pam50[i] for i in keep]

    ct_labels = meta["celltype_major"].astype(str).to_numpy()
    cs_labels = meta["celltype_minor"].astype(str).to_numpy()

    # Measure real 100k-cell sparse CSR reference collapse
    gc.collect()
    tracemalloc.start()
    t0 = time.perf_counter()
    prism_tumors = Prism.from_counts(
        reference=ref_pc,
        cell_type_labels=ct_labels,
        cell_state_labels=cs_labels,
        mixture=prim_pc,
        ref_gene_names=pc_genes,
        mixture_gene_names=pc_genes,
        sample_names=prim_ids,
        key="Cancer Epithelial",
        outlier_cut=0.01,
        outlier_fraction=0.1,
    )
    collapse_s = time.perf_counter() - t0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    collapse_info = {
        "n_cells": int(ref_pc.shape[0]),
        "n_genes_input": int(ref_pc.shape[1]),
        "n_genes_final": int(prism_tumors.mixture.shape[1]),
        "nnz": int(ref_pc.nnz),
        "density": float(ref_pc.nnz / (ref_pc.shape[0] * ref_pc.shape[1])),
        "n_cell_types": len(prism_tumors.phi_cell_type.cell_names),
        "n_cell_states": len(prism_tumors.phi_cell_state.cell_names),
        "collapse_s": round(collapse_s, 4),
        "collapse_tracemalloc_peak_mb": round(peak_bytes / (1024.0 * 1024.0), 2),
    }
    print(
        f"[B8] Sparse collapse: {collapse_info['n_cells']:,} cells x "
        f"{collapse_info['n_genes_final']:,} genes "
        f"-> {collapse_info['n_cell_states']} states / {collapse_info['n_cell_types']} types "
        f"in {collapse_s:.2f}s (tracemalloc peak "
        f"{collapse_info['collapse_tracemalloc_peak_mb']:.1f} MB)"
    )

    # Also build a matching Prism for the 113 adjacent normal samples (same collapsed reference!)
    final_genes = list(prism_tumors.phi_cell_state.gene_names)
    pc_idx = {g: i for i, g in enumerate(pc_genes)}
    norm_aligned = np.ascontiguousarray(
        norm_pc[:, [pc_idx[g] for g in final_genes]], dtype=np.float64
    )
    prism_normals = Prism(
        phi_cell_state=prism_tumors.phi_cell_state,
        phi_cell_type=prism_tumors.phi_cell_type,
        map=prism_tumors.map,
        key=prism_tumors.key,
        mixture=norm_aligned,
        sample_names=tuple(norm_ids),
    )

    cohort_meta = {
        "primary_ids": prim_ids,
        "primary_pam50": prim_pam50,
        "normal_ids": norm_ids,
        "ref_raw": ref_csr,
        "raw_genes": tuple(genes_pos),
    }
    return prism_tumors, prism_normals, collapse_info, cohort_meta, ref_pc, pc_genes, meta


def _time_deconv(
    prism: Prism,
    *,
    label: str,
    method: str,
    backend: str,
    compute_cv: bool,
    n_jobs: int,
    repeats: int,
    seed: int = 123,
):
    times: list[float] = []
    vram_alloc: float | None = None
    vram_res: float | None = None
    res = None

    def _run_once(run_seed: int):
        kw: dict[str, Any] = {
            "method": method,
            "backend": backend,
            "n_jobs": n_jobs,
            "update_gibbs": True,
            "compute_cv": compute_cv,
            "optimization_options": {"max_iter": 500},
            "progress": False,
        }
        if method == "bayesprism":
            kw["inference_options"] = {"seed": run_seed}
        elif compute_cv:
            kw["cv_inference_options"] = {"seed": run_seed}
        return prism.run(**kw)

    if repeats > 1:
        _ = _run_once(seed)
        sync_device(backend)

    for r in range(repeats):
        reset_gpu_peak(backend)
        t0 = time.perf_counter()
        res = _run_once(seed + r)
        sync_device(backend)
        times.append(time.perf_counter() - t0)
        va, vr = peak_gpu_vram_mb(backend)
        if va is not None:
            vram_alloc = max(vram_alloc or 0.0, va)
            vram_res = max(vram_res or 0.0, vr or 0.0)

    assert res is not None
    theta_f = np.asarray(res.get_fraction(which_theta="final").to_numpy(), dtype=np.float64)
    theta_cv = (
        np.asarray(res.posterior_theta_f.theta_cv, dtype=np.float64)
        if res.posterior_theta_f is not None and res.posterior_theta_f.theta_cv is not None
        else None
    )
    row = {
        "label": label,
        "method": method,
        "backend": backend,
        "compute_cv": compute_cv,
        "n_jobs": n_jobs,
        "timing": summarize_times(times),
        "peak_vram_alloc_mb": vram_alloc,
        "peak_vram_reserved_mb": vram_res,
        "peak_rss_mb": round(peak_rss_mb(), 2),
        "backend_uses_triton": res.control_param.get("backend_uses_triton"),
    }
    print(
        f"[B8] Deconv {label:24s}: {row['timing']['median_s']:7.3f} s "
        f"(repeats={repeats}, VRAM={vram_alloc} MB)"
    )
    return row, res, theta_f, theta_cv


def _time_embedding(
    scp_res,
    eta_prior: np.ndarray,
    *,
    label: str,
    method: str,
    backend: str,
    compute_cv: bool,
    cycle: int,
    n_jobs: int,
    repeats: int,
    seed: int = 123,
):
    times: list[float] = []
    vram_alloc: float | None = None
    vram_res: float | None = None
    emb = None

    def _run_emb(run_seed: int):
        kw: dict[str, Any] = {
            "eta_prior": eta_prior,
            "cycle": cycle,
            "method": method,
            "backend": backend,
            "compute_cv": compute_cv,
            "optimization_options": {"max_iter": 500},
            "n_jobs": n_jobs,
            "progress": False,
        }
        if method == "gibbs":
            kw["inference_options"] = {"seed": run_seed}
        elif compute_cv:
            kw["cv_inference_options"] = {"seed": run_seed}
        return scp_res.learn_embedding(**kw)

    if repeats > 1:
        _ = _run_emb(seed)
        sync_device(backend)

    for r in range(repeats):
        reset_gpu_peak(backend)
        t0 = time.perf_counter()
        emb = _run_emb(seed + r)
        sync_device(backend)
        times.append(time.perf_counter() - t0)
        va, vr = peak_gpu_vram_mb(backend)
        if va is not None:
            vram_alloc = max(vram_alloc or 0.0, va)
            vram_res = max(vram_res or 0.0, vr or 0.0)

    assert emb is not None
    row = {
        "label": label,
        "method": method,
        "backend": backend,
        "compute_cv": compute_cv,
        "cycle": cycle,
        "n_jobs": n_jobs,
        "timing": summarize_times(times),
        "peak_vram_alloc_mb": vram_alloc,
        "peak_vram_reserved_mb": vram_res,
        "peak_rss_mb": round(peak_rss_mb(), 2),
    }
    print(
        f"[B8] Embed  {label:24s}: {row['timing']['median_s']:7.3f} s "
        f"(repeats={repeats}, VRAM={vram_alloc} MB)"
    )
    return row, emb


def _pam50_validation(
    omega: np.ndarray,
    eta: np.ndarray,
    gene_names: list[str],
    pam50_labels: list[str],
) -> dict[str, Any]:
    pam = np.asarray(pam50_labels)
    # Within-tumor relative program weights (sum to 1 across malignant programs)
    tau = np.maximum(omega.sum(axis=1, keepdims=True), 1e-12)
    omega_rel = omega / tau

    subtypes = sorted(np.unique(pam).tolist())
    K = omega.shape[1]
    per_subtype: dict[str, Any] = {}
    for sub in subtypes:
        y = (pam == sub).astype(int)
        aurocs = [float(roc_auc_score(y, omega_rel[:, k])) for k in range(K)]
        best_k = int(np.argmax(aurocs))
        per_subtype[sub] = {
            "n_samples": int(y.sum()),
            "best_program": best_k,
            "best_program_auroc": aurocs[best_k],
            "all_program_aurocs": [round(a, 4) for a in aurocs],
            "mean_omega_rel": [round(float(omega_rel[y == 1, k].mean()), 4) for k in range(K)],
        }

    # 5-fold cross-validated PAM50 classification from the 5 unsupervised malignant programs
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    clf = LogisticRegression(max_iter=1000)
    cv_acc_all = cross_val_score(clf, omega_rel, pam, cv=skf, scoring="accuracy")
    # Also evaluate Basal vs Her2 vs Luminal (LumA+LumB) 3-way molecular class separation
    pam3 = np.where(np.isin(pam, ["LumA", "LumB"]), "Luminal", pam)
    mask3 = np.isin(pam3, ["Basal", "Her2", "Luminal"])
    cv_acc_3way = cross_val_score(clf, omega_rel[mask3], pam3[mask3], cv=skf, scoring="accuracy")

    # Canonical marker gene expression (log1p CPM) per program in eta
    g_idx = {g: i for i, g in enumerate(gene_names)}
    log_eta = np.log1p(eta * 1e6)
    marker_table: dict[str, list[float]] = {}
    for m in CANONICAL_BRCA_MARKERS:
        if m in g_idx:
            marker_table[m] = [round(float(log_eta[k, g_idx[m]]), 3) for k in range(K)]

    out = {
        "per_subtype": per_subtype,
        "pam50_5way_cv5_accuracy_mean": float(cv_acc_all.mean()),
        "pam50_5way_cv5_accuracy_std": float(cv_acc_all.std(ddof=1)),
        "basal_her2_luminal_cv5_accuracy_mean": float(cv_acc_3way.mean()),
        "basal_her2_luminal_cv5_accuracy_std": float(cv_acc_3way.std(ddof=1)),
        "canonical_marker_log_cpm": marker_table,
    }
    print(
        "[B8] PAM50 validation: "
        f"Basal AUROC={per_subtype.get('Basal', {}).get('best_program_auroc', 0):.3f}, "
        f"Her2 AUROC={per_subtype.get('Her2', {}).get('best_program_auroc', 0):.3f}, "
        f"LumA AUROC={per_subtype.get('LumA', {}).get('best_program_auroc', 0):.3f}, "
        f"3-way Basal/Her2/Luminal acc={out['basal_her2_luminal_cv5_accuracy_mean']:.3f}"
    )
    return out


def _absolute_purity_validation(
    data_dir: Path,
    primary_ids: list[str],
    theta_by_method: dict[str, np.ndarray],
    ct_names: list[str],
) -> dict[str, Any]:
    """Validate inferred Cancer Epithelial fraction against DNA-derived ABSOLUTE purity."""
    abs_path = data_dir / "TCGA_mastercalls.abs_tables_JSedit.fixed.txt"
    if not abs_path.exists():
        return {}
    abs_df = pd.read_csv(abs_path, sep="\t")
    abs_df["id15"] = abs_df["array"].astype(str).str[:15]
    abs_map = dict(
        zip(
            abs_df.loc[abs_df["purity"].notna(), "id15"],
            abs_df.loc[abs_df["purity"].notna(), "purity"].astype(float),
        )
    )
    mal_idx = ct_names.index("Cancer Epithelial")
    matched_rows = [i for i, sid in enumerate(primary_ids) if sid[:15] in abs_map]
    abs_purity = np.array([abs_map[primary_ids[i][:15]] for i in matched_rows], dtype=np.float64)

    out: dict[str, Any] = {"n_matched": len(matched_rows)}
    for name, th in theta_by_method.items():
        pred = th[matched_rows, mal_idx]
        out[name] = accuracy_metrics(pred, abs_purity)
    best = out.get("hybrid_exact_cuda") or next(iter(v for k, v in out.items() if k != "n_matched"))
    print(
        f"[B8] ABSOLUTE DNA purity (n={len(matched_rows)}): "
        f"r={best['pearson_r']:.4f}, rho={best['spearman_rho']:.4f}, RMSE={best['rmse']:.4f}"
    )
    return out


def _leave_patient_out_pseudobulk(
    ref_pc: sp.csr_matrix,
    pc_genes: tuple[str, ...],
    meta: pd.DataFrame,
    *,
    n_jobs: int,
    n_folds: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Zero-leakage 5-fold leave-patient-out real-cell pseudobulk validation on Wu 2021."""
    patients = meta["orig.ident"].astype(str).to_numpy()
    subtypes = meta.groupby("orig.ident")["subtype"].first()
    uniq_pats = sorted(subtypes.index.astype(str).tolist())
    pat_subs = [str(subtypes.loc[p]) for p in uniq_pats]

    ct_labels = meta["celltype_major"].astype(str).to_numpy()
    cs_labels = meta["celltype_minor"].astype(str).to_numpy()
    all_cts = sorted(np.unique(ct_labels).tolist())
    ct_to_idx = {c: i for i, c in enumerate(all_cts)}
    raw_gene_idx = {g: i for i, g in enumerate(pc_genes)}

    skf = StratifiedKFold(n_splits=min(n_folds, len(uniq_pats)), shuffle=True, random_state=seed)
    true_rna_list: list[np.ndarray] = []
    true_cell_list: list[np.ndarray] = []
    pred_ip_list: list[np.ndarray] = []
    pred_hyb_list: list[np.ndarray] = []
    cv_hyb_list: list[np.ndarray] = []
    pred_gb_list: list[np.ndarray] = []
    cv_gb_list: list[np.ndarray] = []
    held_patients: list[str] = []
    fold_gene_counts: list[int] = []

    for fold_idx, (tr_idx, te_idx) in enumerate(skf.split(uniq_pats, pat_subs)):
        te_pats = [uniq_pats[i] for i in te_idx]
        tr_mask = ~np.isin(patients, te_pats)

        # Training-fold-only gene cleanup & protein-coding selection (zero leakage)
        ref_tr_raw = ref_pc[tr_mask].tocsr()
        ref_tr_clean, tr_clean_genes = pp.cleanup_genes(
            ref_tr_raw,
            pc_genes,
            input_type="count.matrix",
            species="hs",
            gene_group=["Rb", "Mrp", "other_Rb", "chrM", "MALAT1", "chrX", "chrY"],
            exp_cells=5,
        )
        ref_tr_pc, fold_pc_genes = pp.select_gene_type(
            ref_tr_clean, tr_clean_genes, gene_type=["protein_coding"]
        )
        ref_tr_pc = sp.csr_matrix(ref_tr_pc, dtype=np.float32)
        fold_col_idx = np.array([raw_gene_idx[g] for g in fold_pc_genes], dtype=np.int64)

        # Build natural patient pseudobulks from held-out patients only
        pb_rows = np.zeros((len(te_pats), len(fold_pc_genes)), dtype=np.float64)
        pat_masks: list[np.ndarray] = []
        for pi, pat in enumerate(te_pats):
            pmask = patients == pat
            pat_masks.append(pmask)
            pb_rows[pi] = np.asarray(
                ref_pc[pmask][:, fold_col_idx].sum(axis=0), dtype=np.float64
            ).ravel()

        prism_fold = Prism.from_counts(
            reference=ref_tr_pc,
            cell_type_labels=ct_labels[tr_mask],
            cell_state_labels=cs_labels[tr_mask],
            mixture=pb_rows,
            ref_gene_names=fold_pc_genes,
            mixture_gene_names=fold_pc_genes,
            sample_names=te_pats,
            key="Cancer Epithelial",
            outlier_cut=0.01,
            outlier_fraction=0.1,
        )
        final_genes = list(prism_fold.phi_cell_state.gene_names)
        fold_gene_counts.append(len(final_genes))
        final_raw_idx = np.array([raw_gene_idx[g] for g in final_genes], dtype=np.int64)

        fold_true_rna = np.zeros((len(te_pats), len(all_cts)), dtype=np.float64)
        fold_true_cell = np.zeros((len(te_pats), len(all_cts)), dtype=np.float64)
        for pi, pmask in enumerate(pat_masks):
            p_cts = ct_labels[pmask]
            p_umis = np.asarray(
                ref_pc[pmask][:, final_raw_idx].sum(axis=1), dtype=np.float64
            ).ravel()
            tot_umi = float(p_umis.sum())
            tot_cells = float(pmask.sum())
            for c_name, ci in ct_to_idx.items():
                cm = p_cts == c_name
                fold_true_rna[pi, ci] = float(p_umis[cm].sum()) / max(tot_umi, 1.0)
                fold_true_cell[pi, ci] = float(cm.sum()) / max(tot_cells, 1.0)
        res_ip = prism_fold.run(
            method="instaprism",
            backend="torch_cuda",
            n_jobs=n_jobs,
            update_gibbs=True,
            compute_cv=False,
            optimization_options={"max_iter": 500},
            progress=False,
        )
        res_hyb = prism_fold.run(
            method="instaprism",
            backend="torch_cuda",
            n_jobs=n_jobs,
            update_gibbs=True,
            compute_cv=True,
            optimization_options={"max_iter": 500},
            cv_inference_options={"seed": seed + fold_idx},
            progress=False,
        )
        res_gb = prism_fold.run(
            method="bayesprism",
            backend="torch_cuda",
            n_jobs=n_jobs,
            update_gibbs=True,
            compute_cv=False,
            optimization_options={"max_iter": 500},
            inference_options={"seed": seed + 100 + fold_idx},
            progress=False,
        )

        # Always align using theta_final's actual column order (tumor mode puts key at col 0).
        df_ip = res_ip.get_fraction("final")
        df_hyb = res_hyb.get_fraction("final")
        df_gb = res_gb.get_fraction("final")
        col_ip = [list(df_ip.columns).index(c) for c in all_cts]
        col_hyb = [list(df_hyb.columns).index(c) for c in all_cts]
        col_gb = [list(df_gb.columns).index(c) for c in all_cts]

        true_rna_list.append(fold_true_rna)
        true_cell_list.append(fold_true_cell)
        pred_ip_list.append(df_ip.to_numpy()[:, col_ip])
        pred_hyb_list.append(df_hyb.to_numpy()[:, col_hyb])
        cv_hyb_list.append(
            np.asarray(res_hyb.posterior_theta_f.theta_cv, dtype=np.float64)[:, col_hyb]
        )
        pred_gb_list.append(df_gb.to_numpy()[:, col_gb])
        cv_gb_list.append(
            np.asarray(res_gb.posterior_theta_f.theta_cv, dtype=np.float64)[:, col_gb]
        )
        held_patients.extend(te_pats)

    true_rna = np.vstack(true_rna_list)
    true_cell = np.vstack(true_cell_list)
    pred_ip = np.vstack(pred_ip_list)
    pred_hyb = np.vstack(pred_hyb_list)
    cv_hyb = np.vstack(cv_hyb_list)
    pred_gb = np.vstack(pred_gb_list)
    cv_gb = np.vstack(cv_gb_list)

    # Uncertainty informativeness: does posterior SD (= CV * theta) correlate with |pred - true|?
    abs_err_hyb = np.abs(pred_hyb - true_rna)
    sd_hyb = cv_hyb * pred_hyb
    act = (pred_hyb >= 1e-4) & np.isfinite(sd_hyb) & (sd_hyb > 0)
    err_sd_rho = float(stats.spearmanr(sd_hyb[act], abs_err_hyb[act]).statistic)
    z_act = abs_err_hyb[act] / sd_hyb[act]

    # Patient-level cluster bootstrap 95% CIs (1,000 resamples)
    boot_rng = np.random.default_rng(seed + 999)
    n_p = true_rna.shape[0]
    boot_r: list[float] = []
    boot_rho: list[float] = []
    for _ in range(1000):
        idx_b = boot_rng.integers(0, n_p, size=n_p)
        boot_r.append(float(stats.pearsonr(pred_hyb[idx_b].ravel(), true_rna[idx_b].ravel()).statistic))
        p_b, e_b, s_b = pred_hyb[idx_b], abs_err_hyb[idx_b], sd_hyb[idx_b]
        m_b = (p_b >= 1e-4) & np.isfinite(s_b) & (s_b > 0)
        if m_b.sum() > 2:
            boot_rho.append(float(stats.spearmanr(s_b[m_b], e_b[m_b]).statistic))

    out = {
        "n_patients": len(held_patients),
        "n_cell_types": len(all_cts),
        "cell_types": all_cts,
        "fold_gene_counts": fold_gene_counts,
        "training_fold_only_gene_filter": True,
        "vs_true_rna_fraction": {
            "instaprism_cuda": accuracy_metrics(pred_ip, true_rna),
            "hybrid_exact_cuda": accuracy_metrics(pred_hyb, true_rna),
            "bayesprism_exact_cuda": accuracy_metrics(pred_gb, true_rna),
        },
        "vs_true_cell_fraction": {
            "instaprism_cuda": accuracy_metrics(pred_ip, true_cell),
            "hybrid_exact_cuda": accuracy_metrics(pred_hyb, true_cell),
            "bayesprism_exact_cuda": accuracy_metrics(pred_gb, true_cell),
        },
        "hybrid_vs_gibbs_cv": {
            "active_1e4": _cv_metrics(cv_hyb, cv_gb, pred_gb, 1e-4),
            "substantial_005": _cv_metrics(cv_hyb, cv_gb, pred_gb, 0.05),
        },
        "uncertainty_error_spearman_rho": err_sd_rho,
        "uncertainty_diagnostics": {
            "n_total_entries": int(pred_hyb.size),
            "n_retained_pred_ge_1e4": int(act.sum()),
            "n_excluded_pred_lt_1e4_or_zero_sd": int(pred_hyb.size - act.sum()),
            "median_sd": float(np.median(sd_hyb[act])),
            "median_abs_err": float(np.median(abs_err_hyb[act])),
            "median_err_over_sd": float(np.median(z_act)),
            "empirical_95ci_coverage": float(np.mean(z_act <= 1.959964)),
            "patient_bootstrap_r_ci95": [
                float(np.percentile(boot_r, 2.5)),
                float(np.percentile(boot_r, 97.5)),
            ],
            "patient_bootstrap_sd_err_rho_ci95": [
                float(np.percentile(boot_rho, 2.5)),
                float(np.percentile(boot_rho, 97.5)),
            ],
        },
        "_arrays": {
            "lpo_true_rna": true_rna,
            "lpo_true_cell": true_cell,
            "lpo_pred_ip": pred_ip,
            "lpo_pred_hyb": pred_hyb,
            "lpo_cv_hyb": cv_hyb,
            "lpo_pred_gb": pred_gb,
            "lpo_cv_gb": cv_gb,
        },
    }
    print(
        f"[B8] LPO pseudobulk (n={len(held_patients)} patients): "
        f"vs true RNA r={out['vs_true_rna_fraction']['hybrid_exact_cuda']['pearson_r']:.4f} "
        f"(RMSE={out['vs_true_rna_fraction']['hybrid_exact_cuda']['rmse']:.4f}), "
        f"vs true cell r={out['vs_true_cell_fraction']['hybrid_exact_cuda']['pearson_r']:.4f}, "
        f"hybrid SD vs |err| rho={err_sd_rho:.3f}"
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="B8: TCGA-BRCA + Wu 2021 real-cohort benchmark")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT
        / "benchmarks"
        / "paper"
        / "results"
        / "workstation_rtx5080_scprism_rs_ports",
    )
    parser.add_argument("--n-jobs", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--n-programs", type=int, default=5)
    parser.add_argument("--cycle", type=int, default=20)
    parser.add_argument("--quick", action="store_true", help="Subset to 150 tumors and 5 EM cycles")
    parser.add_argument(
        "--skip-full-gibbs", action="store_true", help="Skip full CUDA Gibbs baselines"
    )
    args = parser.parse_args()

    meta = collect_system_metadata()
    prism_tumors, prism_normals, collapse_info, cohort_meta, ref_pc, pc_genes, wu_meta = (
        _prepare_brca_inputs(
            args.data_dir,
            max_tumors=150 if args.quick else None,
        )
    )
    ct_names = list(prism_tumors.phi_cell_type.cell_names)
    gene_names = list(prism_tumors.phi_cell_state.gene_names)
    repeats = 1 if args.quick else args.repeats
    cycle = 5 if args.quick else args.cycle

    deconv_rows: list[dict[str, Any]] = []
    embed_rows: list[dict[str, Any]] = []
    arrays: dict[str, np.ndarray] = {
        "cell_types": np.asarray(ct_names, dtype=object),
        "gene_names": np.asarray(gene_names, dtype=object),
        "primary_ids": np.asarray(cohort_meta["primary_ids"], dtype=object),
        "primary_pam50": np.asarray(cohort_meta["primary_pam50"], dtype=object),
        "normal_ids": np.asarray(cohort_meta["normal_ids"], dtype=object),
    }

    # --- Deconvolution on all 1,095 primary tumors ---
    r_d_cpu, _, th_d_cpu, _ = _time_deconv(
        prism_tumors,
        label="instaprism_cpu_8t",
        method="instaprism",
        backend="numpy",
        compute_cv=False,
        n_jobs=args.n_jobs,
        repeats=repeats,
    )
    deconv_rows.append(r_d_cpu)

    r_d_cu, res_ip_cu, th_d_cu, _ = _time_deconv(
        prism_tumors,
        label="instaprism_cuda",
        method="instaprism",
        backend="torch_cuda",
        compute_cv=False,
        n_jobs=args.n_jobs,
        repeats=repeats,
    )
    deconv_rows.append(r_d_cu)
    # Use theta_final's actual column order (tumor mode puts malignant key at col 0)
    ct_names = list(res_ip_cu.get_fraction("final").columns)
    arrays["cell_types"] = np.asarray(ct_names, dtype=object)
    arrays["deconv__instaprism_cuda__theta"] = th_d_cu

    r_d_hyb, res_hyb_cu, th_d_hyb, cv_d_hyb = _time_deconv(
        prism_tumors,
        label="hybrid_exact_cuda",
        method="instaprism",
        backend="torch_cuda",
        compute_cv=True,
        n_jobs=args.n_jobs,
        repeats=repeats,
    )
    deconv_rows.append(r_d_hyb)
    arrays["deconv__hybrid_exact_cuda__theta"] = th_d_hyb
    if cv_d_hyb is not None:
        arrays["deconv__hybrid_exact_cuda__theta_cv"] = cv_d_hyb

    th_d_bp = None
    cv_d_bp = None
    res_bp_cu = None
    if not args.skip_full_gibbs:
        r_d_bp, res_bp_cu, th_d_bp, cv_d_bp = _time_deconv(
            prism_tumors,
            label="bayesprism_exact_cuda",
            method="bayesprism",
            backend="torch_cuda",
            compute_cv=False,
            n_jobs=args.n_jobs,
            repeats=repeats,
        )
        deconv_rows.append(r_d_bp)
        arrays["deconv__bayesprism_exact_cuda__theta"] = th_d_bp
        if cv_d_bp is not None:
            arrays["deconv__bayesprism_exact_cuda__theta_cv"] = cv_d_bp

    # Negative-control check on the 113 adjacent normal breast samples
    res_norm = prism_normals.run(
        method="instaprism",
        backend="torch_cuda",
        n_jobs=args.n_jobs,
        update_gibbs=True,
        optimization_options={"max_iter": 500},
        progress=False,
    )
    th_norm = np.asarray(res_norm.get_fraction(which_theta="final").to_numpy(), dtype=np.float64)
    arrays["normal__instaprism_cuda__theta"] = th_norm
    mal_idx = ct_names.index("Cancer Epithelial")
    norm_ep_idx = ct_names.index("Normal Epithelial")
    y_tn = np.concatenate([np.ones(th_d_cu.shape[0]), np.zeros(th_norm.shape[0])])
    s_mal = np.concatenate([th_d_cu[:, mal_idx], th_norm[:, mal_idx]])
    normal_control = {
        "n_primary_tumors": int(th_d_cu.shape[0]),
        "n_normal_samples": int(th_norm.shape[0]),
        "cancer_epithelial_mean_tumor": float(th_d_cu[:, mal_idx].mean()),
        "cancer_epithelial_median_tumor": float(np.median(th_d_cu[:, mal_idx])),
        "cancer_epithelial_mean_normal": float(th_norm[:, mal_idx].mean()),
        "cancer_epithelial_median_normal": float(np.median(th_norm[:, mal_idx])),
        "normal_epithelial_mean_tumor": float(th_d_cu[:, norm_ep_idx].mean()),
        "normal_epithelial_mean_normal": float(th_norm[:, norm_ep_idx].mean()),
        "tumor_vs_normal_auroc": float(roc_auc_score(y_tn, s_mal)),
    }
    print(
        "[B8] Tumor vs Normal control: Cancer Epithelial "
        f"mean={normal_control['cancer_epithelial_mean_tumor']:.3f} (tumor) "
        f"vs {normal_control['cancer_epithelial_mean_normal']:.3f} (normal), "
        f"AUROC={normal_control['tumor_vs_normal_auroc']:.4f}"
    )

    # --- 20-cycle Tumor-Program Embedding (K_prog=5) on all 1,095 primary tumors ---
    base_res_for_emb = res_bp_cu if res_bp_cu is not None else res_ip_cu
    psi_mal = np.asarray(base_res_for_emb.reference_update.psi_mal, dtype=np.float64)
    nmf = NMF(n_components=args.n_programs, init="nndsvda", random_state=123456, max_iter=200)
    W = nmf.fit_transform(psi_mal.T)
    eta_prior = norm_to_one(W.T, base_res_for_emb.reference_update.pseudo_min)
    arrays["embed__eta_prior"] = eta_prior

    r_e_cpu, emb_cpu = _time_embedding(
        base_res_for_emb,
        eta_prior,
        label="fp_cpu_8t",
        method="fixed_point",
        backend="numpy",
        compute_cv=False,
        cycle=cycle,
        n_jobs=args.n_jobs,
        repeats=repeats,
    )
    embed_rows.append(r_e_cpu)

    r_e_cu, emb_cu = _time_embedding(
        base_res_for_emb,
        eta_prior,
        label="fp_cuda",
        method="fixed_point",
        backend="torch_cuda",
        compute_cv=False,
        cycle=cycle,
        n_jobs=args.n_jobs,
        repeats=repeats,
    )
    embed_rows.append(r_e_cu)
    arrays["embed__fp_cuda__omega"] = np.asarray(emb_cu.omega, dtype=np.float64)
    arrays["embed__fp_cuda__eta"] = np.asarray(emb_cu.eta, dtype=np.float64)

    r_e_hyb, emb_hyb = _time_embedding(
        base_res_for_emb,
        eta_prior,
        label="hybrid_exact_cuda",
        method="fixed_point",
        backend="torch_cuda",
        compute_cv=True,
        cycle=cycle,
        n_jobs=args.n_jobs,
        repeats=repeats,
    )
    embed_rows.append(r_e_hyb)
    arrays["embed__hybrid_exact_cuda__omega"] = np.asarray(emb_hyb.omega, dtype=np.float64)
    arrays["embed__hybrid_exact_cuda__eta"] = np.asarray(emb_hyb.eta, dtype=np.float64)
    if emb_hyb.omega_cv is not None:
        arrays["embed__hybrid_exact_cuda__omega_cv"] = np.asarray(
            emb_hyb.omega_cv, dtype=np.float64
        )

    emb_gibbs = None
    if not args.skip_full_gibbs:
        r_e_gb, emb_gibbs = _time_embedding(
            base_res_for_emb,
            eta_prior,
            label="full_gibbs_exact_cuda",
            method="gibbs",
            backend="torch_cuda",
            compute_cv=False,
            cycle=cycle,
            n_jobs=args.n_jobs,
            repeats=repeats,
        )
        embed_rows.append(r_e_gb)
        arrays["embed__full_gibbs_exact_cuda__omega"] = np.asarray(
            emb_gibbs.omega, dtype=np.float64
        )
        arrays["embed__full_gibbs_exact_cuda__eta"] = np.asarray(emb_gibbs.eta, dtype=np.float64)
        if emb_gibbs.omega_cv is not None:
            arrays["embed__full_gibbs_exact_cuda__omega_cv"] = np.asarray(
                emb_gibbs.omega_cv, dtype=np.float64
            )

    # --- Parity summaries ---
    deconv_parity: dict[str, Any] = {
        "instaprism_cuda_vs_cpu": accuracy_metrics(th_d_cu, th_d_cpu),
    }
    if th_d_bp is not None:
        deconv_parity["instaprism_cuda_vs_full_gibbs"] = accuracy_metrics(th_d_cu, th_d_bp)
        deconv_parity["hybrid_cuda_vs_full_gibbs_theta"] = accuracy_metrics(th_d_hyb, th_d_bp)
        if cv_d_hyb is not None and cv_d_bp is not None:
            deconv_parity["hybrid_cuda_vs_full_gibbs_cv"] = {
                "active_1e4": _cv_metrics(cv_d_hyb, cv_d_bp, th_d_bp, 1e-4),
                "substantial_005": _cv_metrics(cv_d_hyb, cv_d_bp, th_d_bp, 0.05),
            }
            dp_th = deconv_parity["hybrid_cuda_vs_full_gibbs_theta"]
            dp_cv = deconv_parity["hybrid_cuda_vs_full_gibbs_cv"]
            print(
                f"[B8] Deconv Hybrid vs Full Gibbs: theta r={dp_th['pearson_r']:.6f}, "
                f"CV active rho={dp_cv['active_1e4']['spearman_rho']:.4f}, "
                f"CV subst med_ratio={dp_cv['substantial_005']['median_ratio']:.3f}"
            )

    embed_parity: dict[str, Any] = {
        "fp_cuda_vs_cpu_omega": accuracy_metrics(emb_cu.omega, emb_cpu.omega),
    }
    if emb_gibbs is not None:
        embed_parity["fp_cuda_vs_full_gibbs_omega"] = accuracy_metrics(
            emb_cu.omega, emb_gibbs.omega
        )
        embed_parity["fp_cuda_vs_full_gibbs_log_eta"] = accuracy_metrics(
            np.log1p(emb_cu.eta * 1e6), np.log1p(emb_gibbs.eta * 1e6)
        )
        if emb_hyb.omega_cv is not None and emb_gibbs.omega_cv is not None:
            embed_parity["hybrid_cuda_vs_full_gibbs_omega_cv"] = {
                "active_1e4": _cv_metrics(
                    emb_hyb.omega_cv, emb_gibbs.omega_cv, emb_gibbs.omega, 1e-4
                ),
                "substantial_005": _cv_metrics(
                    emb_hyb.omega_cv, emb_gibbs.omega_cv, emb_gibbs.omega, 0.05
                ),
            }
            ep_om = embed_parity["fp_cuda_vs_full_gibbs_omega"]
            ep_et = embed_parity["fp_cuda_vs_full_gibbs_log_eta"]
            ep_cv = embed_parity["hybrid_cuda_vs_full_gibbs_omega_cv"]
            print(
                f"[B8] Embed FP/Hybrid vs Full Gibbs: omega r={ep_om['pearson_r']:.5f}, "
                f"log_eta r={ep_et['pearson_r']:.5f}, "
                f"omega_cv active rho={ep_cv['active_1e4']['spearman_rho']:.4f}, "
                f"subst med_ratio={ep_cv['substantial_005']['median_ratio']:.3f}"
            )

    th_by_method: dict[str, np.ndarray] = {
        "instaprism_cuda": th_d_cu,
        "hybrid_exact_cuda": th_d_hyb,
    }
    if th_d_bp is not None:
        th_by_method["bayesprism_exact_cuda"] = th_d_bp
    abs_val = _absolute_purity_validation(
        args.data_dir,
        cohort_meta["primary_ids"],
        th_by_method,
        ct_names,
    )
    lpo_val = _leave_patient_out_pseudobulk(
        cohort_meta["ref_raw"],
        cohort_meta["raw_genes"],
        wu_meta,
        n_jobs=args.n_jobs,
    )
    for k_arr, v_arr in lpo_val.pop("_arrays", {}).items():
        arrays[k_arr] = v_arr

    pam50_val = _pam50_validation(
        np.asarray(emb_cu.omega, dtype=np.float64),
        np.asarray(emb_cu.eta, dtype=np.float64),
        gene_names,
        cohort_meta["primary_pam50"],
    )

    payload = {
        "benchmark": "B8_brca_cohort",
        "preset": "quick" if args.quick else "paper",
        "metadata": meta,
        "dataset": {
            "n_primary_tumors": int(prism_tumors.mixture.shape[0]),
            "n_normal_samples": int(prism_normals.mixture.shape[0]),
            "n_genes": int(prism_tumors.mixture.shape[1]),
            "n_cell_types": len(ct_names),
            "n_cell_states": len(prism_tumors.phi_cell_state.cell_names),
            "n_programs": args.n_programs,
            "cycle": cycle,
            "tumor_mode": True,
            "malignant_key": "Cancer Epithelial",
            "pam50_counts": {
                s: int(sum(1 for x in cohort_meta["primary_pam50"] if x == s))
                for s in sorted(set(cohort_meta["primary_pam50"]))
            },
        },
        "sparse_collapse": collapse_info,
        "deconvolution": {
            "rows": deconv_rows,
            "parity": deconv_parity,
            "normal_control": normal_control,
            "absolute_dna_purity": abs_val,
            "leave_patient_out_pseudobulk": lpo_val,
        },
        "embedding": {
            "rows": embed_rows,
            "parity": embed_parity,
            "pam50_validation": pam50_val,
        },
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.out_dir / "b8_brca_cohort.json"
    out_npz = args.out_dir / "b8_brca_cohort_arrays.npz"
    write_json_atomic(out_json, payload)
    np.savez_compressed(out_npz, **arrays)
    print(f"[B8] Wrote {out_json} and {out_npz}")


if __name__ == "__main__":
    main()
