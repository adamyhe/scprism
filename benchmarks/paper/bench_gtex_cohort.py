#!/usr/bin/env python3
"""B7: Real population-scale non-tumor deconvolution on GTEx v8 + Eraslan snRNA-seq.

Benchmarks ``scprism`` end-to-end on real open-access human data:
  - Single-nucleus reference: Eraslan et al. (Science 2022) 8-tissue GTEx atlas
    (209,126 nuclei x 17,695 genes, sparse CSR raw counts, 114 tissue-specific
    cell states across 44 broad cell types).
  - Bulk cohort: 4,288 exact-site-matched GTEx v8 bulk RNA-seq samples across
    the same 8 tissue sites (``Muscle - Skeletal``, ``Skin - Sun Exposed``,
    ``Lung``, ``Esophagus - Mucosa``, ``Esophagus - Muscularis``,
    ``Breast - Mammary Tissue``, ``Heart - Left Ventricle``, ``Prostate``).

Measures:
  1. Sparse CSR reference collapse (``Prism.from_counts``) wall time and
     ``tracemalloc`` peak Python heap on all 209,126 nuclei without densification.
  2. Full non-tumor deconvolution wall time and peak VRAM across
     ``instaprism_cpu_8t``, ``instaprism_cuda``, ``hybrid_exact_cuda``
     (``compute_cv=True``), and ``bayesprism_exact_cuda`` (full Gibbs).
  3. Point-estimate (``theta_f``) and uncertainty (``theta_cv``) concordance
     vs. full CUDA Gibbs across all 4,288 samples x 44 cell types.
  4. Biological validation: tissue-specific marker cell-type recovery (AUROC),
     5-fold cross-validated tissue-of-origin accuracy, and donor-tissue paired
     concordance across the 25 exact ``(donor, tissue)`` pairs shared between
     the Eraslan snRNA-seq atlas and GTEx v8 bulk RNA-seq.

Usage
-----
    python benchmarks/paper/fetch_real_cohorts.py --dataset gtex
    python benchmarks/paper/bench_gtex_cohort.py \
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

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats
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

DEFAULT_DATA_DIR = REPO_ROOT / "data" / "real_benchmarks" / "gtex"

# Canonical tissue-specific broad cell types expected to enrich in each GTEx site.
TISSUE_SIGNATURE_TYPES: dict[str, list[str]] = {
    "Heart - Left Ventricle": ["Myocyte (cardiac)", "Myocyte (cardiac, cytoplasmic)"],
    "Muscle - Skeletal": ["Myocyte (sk. muscle)", "Myocyte (sk. muscle, cytoplasmic)"],
    "Lung": [
        "Epithelial cell (alveolar type II)",
        "Epithelial cell (alveolar type I)",
        "Immune (alveolar macrophage)",
    ],
    "Skin - Sun Exposed (Lower leg)": [
        "Epithelial cell (basal keratinocyte)",
        "Epithelial cell (suprabasal keratinocyte)",
        "Epithelial cell (mature keratinocyte)",
    ],
    "Esophagus - Muscularis": ["Myocyte (smooth muscle)"],
    "Esophagus - Mucosa": ["Epithelial cell (squamous)", "Epithelial cell (suprabasal)"],
    "Breast - Mammary Tissue": ["Adipocyte", "Epithelial cell (luminal)", "Myoepithelial (basal)"],
    "Prostate": ["Epithelial cell (luminal)", "Epithelial cell (basal)"],
}


def _cv_metrics(
    pred_cv: np.ndarray,
    ref_cv: np.ndarray,
    ref_theta: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    mask = (
        (ref_theta >= threshold)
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


def _load_gtex_bulk_matched(
    data_dir: Path,
    target_sites: set[str],
    target_ens_order: list[str],
) -> tuple[np.ndarray, list[str], list[str], list[str]]:
    """Stream GTEx v8 GCT gene counts for exact-site-matched samples and shared genes."""
    sa_path = data_dir / "GTEx_Analysis_v8_Annotations_SampleAttributesDS.txt"
    gct_path = data_dir / "GTEx_Analysis_2017-06-05_v8_RNASeQCv1.1.9_gene_reads.gct.gz"

    sa = pd.read_csv(sa_path, sep="\t", usecols=["SAMPID", "SMTSD", "SMAFRZE"])
    sa = sa[(sa["SMAFRZE"] == "RNASEQ") & (sa["SMTSD"].isin(target_sites))]
    site_by_samp = dict(zip(sa["SAMPID"].astype(str), sa["SMTSD"].astype(str)))

    ens_to_row: dict[str, int] = {e: i for i, e in enumerate(target_ens_order)}
    with gzip.open(gct_path, "rt", encoding="utf-8") as f:
        f.readline()  # #1.2
        f.readline()  # n_genes n_samples
        header = f.readline().rstrip("\n").split("\t")
        col_indices: list[int] = []
        sample_ids: list[str] = []
        sample_sites: list[str] = []
        for idx in range(2, len(header)):
            sid = header[idx]
            site = site_by_samp.get(sid)
            if site is not None:
                col_indices.append(idx)
                sample_ids.append(sid)
                sample_sites.append(site)

        n_samples = len(sample_ids)
        n_genes = len(target_ens_order)
        mat = np.zeros((n_samples, n_genes), dtype=np.float64)
        col_idx_arr = np.asarray(col_indices, dtype=np.int64) - 2
        seen_genes = 0

        for line in f:
            tab1 = line.find("\t")
            ens_ver = line[:tab1]
            ens = ens_ver.split(".", 1)[0]
            row_pos = ens_to_row.get(ens)
            if row_pos is None:
                continue
            tab2 = line.find("\t", tab1 + 1)
            vals = np.fromstring(line[tab2 + 1 :], sep="\t", dtype=np.float64)
            mat[:, row_pos] = vals[col_idx_arr]
            seen_genes += 1

    print(f"[B7] Loaded GTEx bulk matrix: {mat.shape} ({seen_genes}/{n_genes} genes matched)")
    donor_ids = ["-".join(s.split("-")[:2]) for s in sample_ids]
    return mat, sample_ids, sample_sites, donor_ids


def _prepare_gtex_inputs(
    data_dir: Path,
    max_per_tissue: int | None = None,
) -> tuple[Prism, dict[str, Any], dict[str, Any]]:
    """Load the 209k-nucleus GTEx h5ad + 4,288 bulk samples, timing sparse collapse."""
    h5ad_path = data_dir / "GTEx_8_tissues_snRNAseq_atlas_071421.public_obs.h5ad"
    cache_path = data_dir / "prepared_gtex_bulk_4288.npz"

    print(f"[B7] Reading GTEx snRNA-seq h5ad: {h5ad_path}")
    t_load0 = time.perf_counter()
    adata = ad.read_h5ad(h5ad_path)
    t_load_h5ad = time.perf_counter() - t_load0

    ref_csr = sp.csr_matrix(adata.layers["counts"], dtype=np.float32)
    raw_ens = [str(g).split(".", 1)[0] for g in adata.var["gene_ids"]]
    # Deduplicate Ensembl IDs keeping first occurrence
    seen: set[str] = set()
    keep_unique: list[int] = []
    unique_ens: list[str] = []
    for i, e in enumerate(raw_ens):
        if e not in seen:
            seen.add(e)
            keep_unique.append(i)
            unique_ens.append(e)
    if len(keep_unique) != ref_csr.shape[1]:
        ref_csr = ref_csr[:, keep_unique].tocsr()

    cell_types_all = adata.obs["Broad cell type"].astype(str).to_numpy()
    tissues_sn = adata.obs["Tissue"].astype(str).to_numpy()
    sites_sn = adata.obs["Tissue Site Detail"].astype(str).to_numpy()
    donors_sn = adata.obs["Participant ID"].astype(str).to_numpy()
    cell_states_all = np.array(
        [f"{ct} | {t}" for ct, t in zip(cell_types_all, tissues_sn)], dtype=object
    )
    target_sites = set(np.unique(sites_sn).tolist())

    # Compute ground-truth snRNA empirical broad cell-type proportions per (donor, site)
    sn_df = pd.DataFrame({"donor": donors_sn, "site": sites_sn, "cell_type": cell_types_all})
    sn_ct_counts = sn_df.groupby(["donor", "site", "cell_type"]).size().unstack(fill_value=0)
    sn_ct_props = sn_ct_counts.div(sn_ct_counts.sum(axis=1), axis=0)

    del adata
    gc.collect()

    # Load or reuse cached 4,288-sample GTEx bulk matrix aligned to unique_ens
    if cache_path.exists():
        print(f"[B7] Loading cached GTEx bulk matrix: {cache_path}")
        z = np.load(cache_path, allow_pickle=True)
        bulk_mat = z["bulk_mat"]
        sample_ids = z["sample_ids"].tolist()
        sample_sites = z["sample_sites"].tolist()
        donor_ids = z["donor_ids"].tolist()
        cached_ens = z["gene_ens"].tolist()
        if cached_ens != unique_ens:
            raise RuntimeError(
                "Cached GTEx bulk gene order does not match h5ad; remove cache file."
            )
    else:
        bulk_mat, sample_ids, sample_sites, donor_ids = _load_gtex_bulk_matched(
            data_dir, target_sites, unique_ens
        )
        np.savez(
            cache_path,
            bulk_mat=bulk_mat,
            sample_ids=np.asarray(sample_ids, dtype=object),
            sample_sites=np.asarray(sample_sites, dtype=object),
            donor_ids=np.asarray(donor_ids, dtype=object),
            gene_ens=np.asarray(unique_ens, dtype=object),
        )

    # Keep genes present (nonzero) in bulk and passing standard BayesPrism gene cleanup
    bulk_pos = bulk_mat.sum(axis=0) > 0
    ref_csr = ref_csr[:, bulk_pos].tocsr()
    bulk_mat = np.ascontiguousarray(bulk_mat[:, bulk_pos], dtype=np.float64)
    gene_ens = [e for e, ok in zip(unique_ens, bulk_pos) if ok]

    ref_clean, clean_genes = pp.cleanup_genes(
        ref_csr,
        gene_ens,
        input_type="count.matrix",
        species="hs",
        gene_group=["Rb", "Mrp", "other_Rb", "chrM", "MALAT1", "chrX", "chrY"],
        exp_cells=5,
    )
    ref_pc, pc_genes = pp.select_gene_type(ref_clean, clean_genes, gene_type=["protein_coding"])
    ref_pc = sp.csr_matrix(ref_pc, dtype=np.float32)

    ens_idx = {e: i for i, e in enumerate(gene_ens)}
    bulk_col_idx = [ens_idx[e] for e in pc_genes]
    bulk_pc = np.ascontiguousarray(bulk_mat[:, bulk_col_idx], dtype=np.float64)

    if max_per_tissue is not None:
        keep_rows: list[int] = []
        by_site: dict[str, list[int]] = {}
        for i, s in enumerate(sample_sites):
            by_site.setdefault(s, []).append(i)
        for s in sorted(by_site):
            keep_rows.extend(by_site[s][:max_per_tissue])
        bulk_pc = np.ascontiguousarray(bulk_pc[keep_rows], dtype=np.float64)
        sample_ids = [sample_ids[i] for i in keep_rows]
        sample_sites = [sample_sites[i] for i in keep_rows]
        donor_ids = [donor_ids[i] for i in keep_rows]

    # Measure real 209k-nucleus sparse CSR collapse (Prism.from_counts)
    gc.collect()
    tracemalloc.start()
    t0 = time.perf_counter()
    prism = Prism.from_counts(
        reference=ref_pc,
        cell_type_labels=cell_types_all,
        cell_state_labels=cell_states_all,
        mixture=bulk_pc,
        ref_gene_names=pc_genes,
        mixture_gene_names=pc_genes,
        sample_names=sample_ids,
        key=None,
        outlier_cut=0.01,
        outlier_fraction=0.1,
    )
    collapse_s = time.perf_counter() - t0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    collapse_info = {
        "n_nuclei": int(ref_pc.shape[0]),
        "n_genes_input": int(ref_pc.shape[1]),
        "n_genes_final": int(prism.mixture.shape[1]),
        "nnz": int(ref_pc.nnz),
        "density": float(ref_pc.nnz / (ref_pc.shape[0] * ref_pc.shape[1])),
        "n_cell_types": len(prism.phi_cell_type.cell_names),
        "n_cell_states": len(prism.phi_cell_state.cell_names),
        "h5ad_read_s": round(t_load_h5ad, 3),
        "collapse_s": round(collapse_s, 4),
        "collapse_tracemalloc_peak_mb": round(peak_bytes / (1024.0 * 1024.0), 2),
    }
    print(
        f"[B7] Sparse collapse: {collapse_info['n_nuclei']:,} nuclei x "
        f"{collapse_info['n_genes_final']:,} genes "
        f"-> {collapse_info['n_cell_states']} states / {collapse_info['n_cell_types']} types "
        f"in {collapse_s:.2f}s (tracemalloc peak "
        f"{collapse_info['collapse_tracemalloc_peak_mb']:.1f} MB)"
    )

    meta_cohort = {
        "sample_ids": sample_ids,
        "sample_sites": sample_sites,
        "donor_ids": donor_ids,
        "sn_ct_props": sn_ct_props,
        "ref_raw": ref_csr,
        "raw_genes": tuple(gene_ens),
        "ref_pc": ref_pc,
        "pc_genes": pc_genes,
        "cell_types_all": cell_types_all,
        "cell_states_all": cell_states_all,
        "donors_sn": donors_sn,
        "sites_sn": sites_sn,
    }
    return prism, collapse_info, meta_cohort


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
    keep_cell_type_z: bool = True,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray | None]:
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
            "keep_cell_type_z": keep_cell_type_z,
            "optimization_options": {"max_iter": 500},
            "progress": False,
        }
        if method == "bayesprism":
            kw["inference_options"] = {"seed": run_seed}
        elif compute_cv:
            kw["cv_inference_options"] = {"seed": run_seed}
        return prism.run(**kw)

    # One warmup run for repeated configs (GPU JIT/graph warmup)
    if repeats > 1:
        _ = _run_once(seed)
        sync_device(backend)

    for r in range(repeats):
        reset_gpu_peak(backend)
        t0 = time.perf_counter()
        res = _run_once(seed + r)
        sync_device(backend)
        dt = time.perf_counter() - t0
        times.append(dt)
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
        "keep_cell_type_z": keep_cell_type_z,
        "n_jobs": n_jobs,
        "timing": summarize_times(times),
        "peak_vram_alloc_mb": vram_alloc,
        "peak_vram_reserved_mb": vram_res,
        "peak_rss_mb": round(peak_rss_mb(), 2),
        "backend_uses_triton": res.control_param.get("backend_uses_triton"),
    }
    print(
        f"[B7] {label:24s}: {row['timing']['median_s']:7.3f} s "
        f"(repeats={repeats}, VRAM={vram_alloc} MB, RSS={row['peak_rss_mb']:.0f} MB)"
    )
    return row, theta_f, theta_cv


def _biological_validation(
    theta_f: np.ndarray,
    ct_names: list[str],
    meta_cohort: dict[str, Any],
) -> dict[str, Any]:
    sites = np.asarray(meta_cohort["sample_sites"])
    donors = np.asarray(meta_cohort["donor_ids"])
    ct_idx = {c: i for i, c in enumerate(ct_names)}

    # 1. Per-tissue signature cell-type enrichment & AUROC
    tissue_summary: dict[str, Any] = {}
    for site, sig_cts in TISSUE_SIGNATURE_TYPES.items():
        present = [c for c in sig_cts if c in ct_idx]
        if not present:
            continue
        score = sum(theta_f[:, ct_idx[c]] for c in present)
        y = (sites == site).astype(int)
        auroc = float(roc_auc_score(y, score)) if y.sum() > 0 and y.sum() < len(y) else None
        tissue_summary[site] = {
            "n_samples": int(y.sum()),
            "signature_cell_types": present,
            "mean_in_target": float(score[y == 1].mean()),
            "mean_off_target": float(score[y == 0].mean()),
            "auroc": auroc,
        }

    # 2. 5-fold cross-validated tissue-of-origin classification from deconvolved fractions
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    clf = LogisticRegression(max_iter=1000)
    cv_acc = cross_val_score(clf, theta_f, sites, cv=skf, scoring="accuracy")

    # 3. Matched (donor, site) comparison against snRNA-seq empirical broad cell-type proportions
    sn_props: pd.DataFrame = meta_cohort["sn_ct_props"]
    common_cts = [c for c in ct_names if c in sn_props.columns]
    bulk_df = pd.DataFrame(theta_f, columns=ct_names)
    bulk_df["donor"] = donors
    bulk_df["site"] = sites
    bulk_grouped = bulk_df.groupby(["donor", "site"])[common_cts].mean()

    shared_idx = bulk_grouped.index.intersection(sn_props.index)
    paired_bulk = bulk_grouped.loc[shared_idx, common_cts].to_numpy(dtype=np.float64)
    paired_sn = sn_props.loc[shared_idx, common_cts].to_numpy(dtype=np.float64)
    per_pair_r = [
        float(np.corrcoef(paired_bulk[i], paired_sn[i])[0, 1])
        for i in range(len(shared_idx))
        if np.std(paired_bulk[i]) > 0 and np.std(paired_sn[i]) > 0
    ]
    per_pair_rho = [
        float(stats.spearmanr(paired_bulk[i], paired_sn[i]).statistic)
        for i in range(len(shared_idx))
        if np.std(paired_bulk[i]) > 0 and np.std(paired_sn[i]) > 0
    ]

    bio = {
        "tissue_signature_enrichment": tissue_summary,
        "mean_signature_auroc": float(
            np.mean([v["auroc"] for v in tissue_summary.values() if v["auroc"] is not None])
        ),
        "tissue_cv5_accuracy_mean": float(cv_acc.mean()),
        "tissue_cv5_accuracy_std": float(cv_acc.std(ddof=1)),
        "donor_tissue_paired": {
            "n_pairs": int(len(shared_idx)),
            "n_cell_types": len(common_cts),
            "pooled_pearson_r": float(np.corrcoef(paired_bulk.ravel(), paired_sn.ravel())[0, 1]),
            "pooled_spearman_rho": float(
                stats.spearmanr(paired_bulk.ravel(), paired_sn.ravel()).statistic
            ),
            "median_per_sample_pearson_r": float(np.median(per_pair_r)) if per_pair_r else None,
            "median_per_sample_spearman_rho": float(np.median(per_pair_rho))
            if per_pair_rho
            else None,
        },
    }
    print(
        f"[B7] Bio validation: mean signature AUROC={bio['mean_signature_auroc']:.4f}, "
        f"5-fold tissue acc={bio['tissue_cv5_accuracy_mean']:.4f}, "
        f"25 donor-tissue pairs pooled r={bio['donor_tissue_paired']['pooled_pearson_r']:.3f} "
        f"(median per-sample r={bio['donor_tissue_paired']['median_per_sample_pearson_r']:.3f})"
    )
    return bio


def _leave_donor_out_pseudobulk(
    meta_cohort: dict[str, Any],
    *,
    n_jobs: int,
    n_folds: int = 4,
    seed: int = 42,
) -> dict[str, Any]:
    """Zero-leakage 4-fold leave-donor-out real-cell pseudobulk validation across 16 GTEx donors.

    Both cell-level reference aggregation AND gene cleanup / protein-coding selection
    (``exp_cells=5``) are fit strictly on each fold's training donors, and true RNA
    fractions are computed on the exact post-outlier-filtering gene set used in inference.
    """
    ref_raw: sp.csr_matrix = meta_cohort.get("ref_raw", meta_cohort["ref_pc"])
    raw_genes: tuple[str, ...] = tuple(meta_cohort.get("raw_genes", meta_cohort["pc_genes"]))
    raw_gene_idx = {g: i for i, g in enumerate(raw_genes)}
    ct_all: np.ndarray = meta_cohort["cell_types_all"]
    cs_all: np.ndarray = meta_cohort["cell_states_all"]
    donors_sn: np.ndarray = meta_cohort["donors_sn"]
    sites_sn: np.ndarray = meta_cohort["sites_sn"]

    all_cts = sorted(np.unique(ct_all).tolist())
    ct_to_idx = {c: i for i, c in enumerate(all_cts)}

    uniq_donors = sorted(np.unique(donors_sn).tolist())
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(uniq_donors).tolist()
    folds = [shuffled[i::n_folds] for i in range(n_folds)]

    true_rna_list: list[np.ndarray] = []
    true_cell_list: list[np.ndarray] = []
    pred_ip_list: list[np.ndarray] = []
    pred_hyb_list: list[np.ndarray] = []
    cv_hyb_list: list[np.ndarray] = []
    pred_gb_list: list[np.ndarray] = []
    cv_gb_list: list[np.ndarray] = []
    sample_labels: list[str] = []
    sample_donors: list[str] = []
    fold_gene_counts: list[int] = []

    for fold_idx, te_donors in enumerate(folds):
        tr_mask = ~np.isin(donors_sn, te_donors)
        te_mask = ~tr_mask

        # Training-fold-only gene cleanup & protein-coding selection (zero leakage)
        ref_tr_raw = ref_raw[tr_mask].tocsr()
        ref_tr_clean, tr_clean_genes = pp.cleanup_genes(
            ref_tr_raw,
            raw_genes,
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

        # Collect held-out (donor, site) pairs on the training-selected genes
        te_pairs = sorted(set(zip(donors_sn[te_mask].tolist(), sites_sn[te_mask].tolist())))
        pb_rows = np.zeros((len(te_pairs), len(fold_pc_genes)), dtype=np.float64)
        fold_names: list[str] = []
        fold_donors_cur: list[str] = []
        pair_masks: list[np.ndarray] = []

        for pi, (d_id, site) in enumerate(te_pairs):
            pmask = (donors_sn == d_id) & (sites_sn == site)
            pair_masks.append(pmask)
            pb_rows[pi] = np.asarray(
                ref_raw[pmask][:, fold_col_idx].sum(axis=0), dtype=np.float64
            ).ravel()
            fold_names.append(f"{d_id}|{site}")
            fold_donors_cur.append(d_id)

        prism_fold = Prism.from_counts(
            reference=ref_tr_pc,
            cell_type_labels=ct_all[tr_mask],
            cell_state_labels=cs_all[tr_mask],
            mixture=pb_rows,
            ref_gene_names=fold_pc_genes,
            mixture_gene_names=fold_pc_genes,
            sample_names=fold_names,
            key=None,
            outlier_cut=0.01,
            outlier_fraction=0.1,
        )
        final_genes = list(prism_fold.phi_cell_state.gene_names)
        fold_gene_counts.append(len(final_genes))
        final_raw_idx = np.array([raw_gene_idx[g] for g in final_genes], dtype=np.int64)

        # True RNA fractions on the exact post-outlier-filtering gene set used by Prism
        fold_true_rna = np.zeros((len(te_pairs), len(all_cts)), dtype=np.float64)
        fold_true_cell = np.zeros((len(te_pairs), len(all_cts)), dtype=np.float64)
        for pi, pmask in enumerate(pair_masks):
            p_cts = ct_all[pmask]
            p_umis = np.asarray(
                ref_raw[pmask][:, final_raw_idx].sum(axis=1), dtype=np.float64
            ).ravel()
            tot_umi = float(p_umis.sum())
            tot_cells = float(pmask.sum())
            for c_name, ci in ct_to_idx.items():
                cm = p_cts == c_name
                fold_true_rna[pi, ci] = float(p_umis[cm].sum()) / max(tot_umi, 1.0)
                fold_true_cell[pi, ci] = float(cm.sum()) / max(tot_cells, 1.0)
        fold_cts = list(prism_fold.phi_cell_type.cell_names)
        fold_ct_idx = {c: i for i, c in enumerate(fold_cts)}

        def _align(mat: np.ndarray) -> np.ndarray:
            out_m = np.zeros((mat.shape[0], len(all_cts)), dtype=np.float64)
            for ci, c_name in enumerate(all_cts):
                j = fold_ct_idx.get(c_name)
                if j is not None:
                    out_m[:, ci] = mat[:, j]
            return out_m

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

        true_rna_list.append(fold_true_rna)
        true_cell_list.append(fold_true_cell)
        pred_ip_list.append(_align(res_ip.get_fraction("final").to_numpy()))
        pred_hyb_list.append(_align(res_hyb.get_fraction("final").to_numpy()))
        cv_hyb_list.append(_align(np.asarray(res_hyb.posterior_theta_f.theta_cv, dtype=np.float64)))
        pred_gb_list.append(_align(res_gb.get_fraction("final").to_numpy()))
        cv_gb_list.append(_align(np.asarray(res_gb.posterior_theta_f.theta_cv, dtype=np.float64)))
        sample_labels.extend(fold_names)
        sample_donors.extend(fold_donors_cur)

    true_rna = np.vstack(true_rna_list)
    true_cell = np.vstack(true_cell_list)
    pred_ip = np.vstack(pred_ip_list)
    pred_hyb = np.vstack(pred_hyb_list)
    cv_hyb = np.vstack(cv_hyb_list)
    pred_gb = np.vstack(pred_gb_list)
    cv_gb = np.vstack(cv_gb_list)

    abs_err_hyb = np.abs(pred_hyb - true_rna)
    sd_hyb = cv_hyb * pred_hyb
    act = (pred_hyb >= 1e-4) & np.isfinite(sd_hyb) & (sd_hyb > 0)
    err_sd_rho = float(stats.spearmanr(sd_hyb[act], abs_err_hyb[act]).statistic)
    z_act = abs_err_hyb[act] / sd_hyb[act]

    # Donor-level cluster bootstrap 95% CIs (1,000 resamples preserving within-donor dependence)
    boot_rng = np.random.default_rng(seed + 999)
    sample_donors_arr = np.asarray(sample_donors)
    donor_row_idx = {d: np.where(sample_donors_arr == d)[0] for d in uniq_donors}
    boot_r: list[float] = []
    boot_rho: list[float] = []
    for _ in range(1000):
        chosen = boot_rng.choice(uniq_donors, size=len(uniq_donors), replace=True)
        idx_b = np.concatenate([donor_row_idx[d] for d in chosen])
        boot_r.append(float(stats.pearsonr(pred_hyb[idx_b].ravel(), true_rna[idx_b].ravel()).statistic))
        p_b, e_b, s_b = pred_hyb[idx_b], abs_err_hyb[idx_b], sd_hyb[idx_b]
        m_b = (p_b >= 1e-4) & np.isfinite(s_b) & (s_b > 0)
        if m_b.sum() > 2:
            boot_rho.append(float(stats.spearmanr(s_b[m_b], e_b[m_b]).statistic))

    out = {
        "n_donors": len(uniq_donors),
        "n_donor_tissue_samples": len(sample_labels),
        "n_cell_types": len(all_cts),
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
            "donor_bootstrap_r_ci95": [
                float(np.percentile(boot_r, 2.5)),
                float(np.percentile(boot_r, 97.5)),
            ],
            "donor_bootstrap_sd_err_rho_ci95": [
                float(np.percentile(boot_rho, 2.5)),
                float(np.percentile(boot_rho, 97.5)),
            ],
        },
        "_arrays": {
            "ldo_true_rna": true_rna,
            "ldo_true_cell": true_cell,
            "ldo_pred_ip": pred_ip,
            "ldo_pred_hyb": pred_hyb,
            "ldo_cv_hyb": cv_hyb,
            "ldo_pred_gb": pred_gb,
            "ldo_cv_gb": cv_gb,
        },
    }
    print(
        f"[B7] LDO pseudobulk (n={len(sample_labels)} donor-tissue pairs across "
        f"{len(uniq_donors)} donors): "
        f"vs true RNA r={out['vs_true_rna_fraction']['hybrid_exact_cuda']['pearson_r']:.4f} "
        f"(RMSE={out['vs_true_rna_fraction']['hybrid_exact_cuda']['rmse']:.4f}), "
        f"vs true cell r={out['vs_true_cell_fraction']['hybrid_exact_cuda']['pearson_r']:.4f}, "
        f"hybrid SD vs |err| rho={err_sd_rho:.3f}"
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="B7: GTEx v8 + Eraslan snRNA-seq real-cohort benchmark"
    )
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
    parser.add_argument(
        "--quick", action="store_true", help="Subset to 50 samples per tissue (N=400)"
    )
    parser.add_argument(
        "--gibbs-parity-per-tissue",
        type=int,
        default=0,
        help=(
            "Optional stratified samples per tissue for full CUDA Gibbs "
            "(default 0 = full cohort using keep_cell_type_z=False)"
        ),
    )
    parser.add_argument(
        "--skip-full-gibbs", action="store_true", help="Skip full CUDA Gibbs baseline"
    )
    parser.add_argument(
        "--lodo-only",
        action="store_true",
        help="Run only leave-donor-out pseudobulks and merge into existing JSON",
    )
    args = parser.parse_args()

    meta = collect_system_metadata()
    prism, collapse_info, meta_cohort = _prepare_gtex_inputs(
        args.data_dir,
        max_per_tissue=50 if args.quick else None,
    )
    if args.lodo_only:
        import json as _json

        out_json = args.out_dir / "b7_gtex_cohort.json"
        lodo = _leave_donor_out_pseudobulk(meta_cohort, n_jobs=args.n_jobs)
        payload = _json.loads(out_json.read_text(encoding="utf-8")) if out_json.exists() else {}
        payload["leave_donor_out_pseudobulk"] = lodo
        write_json_atomic(out_json, payload)
        print(f"[B7] Merged leave_donor_out_pseudobulk into {out_json}")
        return

    # Run 4-fold leave-donor-out pseudobulks while ref_pc is loaded, then free ref_pc.
    lodo = _leave_donor_out_pseudobulk(meta_cohort, n_jobs=args.n_jobs)
    for k in ("ref_pc", "cell_types_all", "cell_states_all", "donors_sn", "sites_sn"):
        meta_cohort.pop(k, None)
    gc.collect()
    ct_names = list(prism.phi_cell_type.cell_names)
    repeats = 1 if args.quick else args.repeats

    rows: list[dict[str, Any]] = []
    arrays: dict[str, np.ndarray] = {
        "cell_types": np.asarray(ct_names, dtype=object),
        "sample_ids": np.asarray(meta_cohort["sample_ids"], dtype=object),
        "sample_sites": np.asarray(meta_cohort["sample_sites"], dtype=object),
        "donor_ids": np.asarray(meta_cohort["donor_ids"], dtype=object),
    }

    r_cpu, th_cpu, _ = _time_deconv(
        prism,
        label="instaprism_cpu_8t",
        method="instaprism",
        backend="numpy",
        compute_cv=False,
        n_jobs=args.n_jobs,
        repeats=repeats,
    )
    rows.append(r_cpu)

    r_ip_cu, th_ip_cu, _ = _time_deconv(
        prism,
        label="instaprism_cuda",
        method="instaprism",
        backend="torch_cuda",
        compute_cv=False,
        n_jobs=args.n_jobs,
        repeats=repeats,
    )
    rows.append(r_ip_cu)
    arrays["instaprism_cuda__theta_final"] = th_ip_cu

    r_hyb_cu, th_hyb_cu, cv_hyb_cu = _time_deconv(
        prism,
        label="hybrid_exact_cuda",
        method="instaprism",
        backend="torch_cuda",
        compute_cv=True,
        n_jobs=args.n_jobs,
        repeats=repeats,
    )
    rows.append(r_hyb_cu)
    arrays["hybrid_exact_cuda__theta_final"] = th_hyb_cu
    if cv_hyb_cu is not None:
        arrays["hybrid_exact_cuda__theta_cv"] = cv_hyb_cu

    th_bp_cu: np.ndarray | None = None
    cv_bp_cu: np.ndarray | None = None
    th_hyb_parity: np.ndarray | None = None
    cv_hyb_parity: np.ndarray | None = None
    parity_sub_idx: list[int] | None = None
    if not args.skip_full_gibbs:
        if args.gibbs_parity_per_tissue > 0:
            by_site: dict[str, list[int]] = {}
            for i, s in enumerate(meta_cohort["sample_sites"]):
                by_site.setdefault(s, []).append(i)
            parity_sub_idx = []
            for s in sorted(by_site):
                parity_sub_idx.extend(by_site[s][: args.gibbs_parity_per_tissue])
            sub_prism = Prism(
                phi_cell_state=prism.phi_cell_state,
                phi_cell_type=prism.phi_cell_type,
                map=prism.map,
                key=prism.key,
                mixture=np.ascontiguousarray(prism.mixture[parity_sub_idx], dtype=np.float64),
                sample_names=tuple(prism.sample_names[i] for i in parity_sub_idx),
            )
            r_bp_cu, th_bp_cu, cv_bp_cu = _time_deconv(
                sub_prism,
                label=f"bayesprism_exact_cuda_n{len(parity_sub_idx)}",
                method="bayesprism",
                backend="torch_cuda",
                compute_cv=False,
                n_jobs=args.n_jobs,
                repeats=1,
                keep_cell_type_z=False,
            )
            r_bp_cu["n_samples_subset"] = len(parity_sub_idx)
            rows.append(r_bp_cu)
            arrays["bayesprism_exact_cuda_sub__idx"] = np.asarray(parity_sub_idx, dtype=np.int64)
            arrays["bayesprism_exact_cuda_sub__theta_final"] = th_bp_cu
            if cv_bp_cu is not None:
                arrays["bayesprism_exact_cuda_sub__theta_cv"] = cv_bp_cu
            r_hyb_sub, th_hyb_parity, cv_hyb_parity = _time_deconv(
                sub_prism,
                label=f"hybrid_exact_cuda_n{len(parity_sub_idx)}",
                method="instaprism",
                backend="torch_cuda",
                compute_cv=True,
                n_jobs=args.n_jobs,
                repeats=1,
            )
            r_hyb_sub["n_samples_subset"] = len(parity_sub_idx)
            rows.append(r_hyb_sub)
            arrays["hybrid_exact_cuda_sub__theta_final"] = th_hyb_parity
            if cv_hyb_parity is not None:
                arrays["hybrid_exact_cuda_sub__theta_cv"] = cv_hyb_parity
            del sub_prism
            gc.collect()
        else:
            # Full cohort with streaming keep_cell_type_z=False (5.8 MB Z_gt vs 24.9 GB Z).
            r_bp_cu, th_bp_cu, cv_bp_cu = _time_deconv(
                prism,
                label="bayesprism_exact_cuda",
                method="bayesprism",
                backend="torch_cuda",
                compute_cv=False,
                n_jobs=args.n_jobs,
                repeats=repeats,
                keep_cell_type_z=False,
            )
            rows.append(r_bp_cu)
            arrays["bayesprism_exact_cuda__theta_final"] = th_bp_cu
            if cv_bp_cu is not None:
                arrays["bayesprism_exact_cuda__theta_cv"] = cv_bp_cu
            th_hyb_parity = th_hyb_cu
            cv_hyb_parity = cv_hyb_cu

    parity: dict[str, Any] = {
        "instaprism_cuda_vs_cpu": accuracy_metrics(th_ip_cu, th_cpu),
    }
    if th_bp_cu is not None and th_hyb_parity is not None:
        if parity_sub_idx is not None:
            n_par = len(parity_sub_idx)
            ip_ref = th_ip_cu[parity_sub_idx]
            suffix = "_sub"
        else:
            n_par = int(prism.mixture.shape[0])
            ip_ref = th_ip_cu
            suffix = ""
        parity["full_gibbs_parity_n_samples"] = n_par
        parity[f"instaprism_cuda_vs_full_gibbs{suffix}"] = accuracy_metrics(ip_ref, th_bp_cu)
        parity[f"hybrid_cuda_vs_full_gibbs_theta{suffix}"] = accuracy_metrics(
            th_hyb_parity, th_bp_cu
        )
        if cv_hyb_parity is not None and cv_bp_cu is not None:
            parity[f"hybrid_cuda_vs_full_gibbs_cv{suffix}"] = {
                "active_1e4": _cv_metrics(cv_hyb_parity, cv_bp_cu, th_bp_cu, 1e-4),
                "substantial_005": _cv_metrics(cv_hyb_parity, cv_bp_cu, th_bp_cu, 0.05),
            }
            p_th = parity[f"hybrid_cuda_vs_full_gibbs_theta{suffix}"]
            p_cv = parity[f"hybrid_cuda_vs_full_gibbs_cv{suffix}"]
            print(
                f"[B7] Hybrid vs Full Gibbs (N={n_par}): "
                f"theta r={p_th['pearson_r']:.6f}, "
                f"CV active rho={p_cv['active_1e4']['spearman_rho']:.4f}, "
                f"CV subst med_ratio={p_cv['substantial_005']['median_ratio']:.3f}"
            )

    bio = _biological_validation(th_hyb_cu, ct_names, meta_cohort)
    for k_arr, v_arr in lodo.pop("_arrays", {}).items():
        arrays[k_arr] = v_arr

    payload = {
        "benchmark": "B7_gtex_cohort",
        "preset": "quick" if args.quick else "paper",
        "metadata": meta,
        "dataset": {
            "n_samples": int(prism.mixture.shape[0]),
            "n_genes": int(prism.mixture.shape[1]),
            "n_cell_types": len(ct_names),
            "n_cell_states": len(prism.phi_cell_state.cell_names),
            "tumor_mode": False,
            "sites": {
                s: int(sum(1 for x in meta_cohort["sample_sites"] if x == s))
                for s in sorted(set(meta_cohort["sample_sites"]))
            },
        },
        "sparse_collapse": collapse_info,
        "rows": rows,
        "parity": parity,
        "biological_validation": bio,
        "leave_donor_out_pseudobulk": lodo,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.out_dir / "b7_gtex_cohort.json"
    out_npz = args.out_dir / "b7_gtex_cohort_arrays.npz"
    write_json_atomic(out_json, payload)
    np.savez_compressed(out_npz, **arrays)
    print(f"[B7] Wrote {out_json} and {out_npz}")


if __name__ == "__main__":
    main()
