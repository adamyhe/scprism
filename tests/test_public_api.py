"""Tests for the public class-based API (Prism, SCPrism, scprism.pp)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import pytest

import scprism
from scprism import EmbeddingResult, NMFControl, Prism, SCPrism, pp


@dataclass
class _MiniAnnData:
    X: np.ndarray
    obs: pd.DataFrame
    var: pd.DataFrame
    layers: dict[str, np.ndarray] = field(default_factory=dict)
    obsm: dict[str, Any] = field(default_factory=dict)
    uns: dict[str, Any] = field(default_factory=dict)

    @property
    def obs_names(self) -> pd.Index:
        return self.obs.index

    @property
    def var_names(self) -> pd.Index:
        return self.var.index

    def copy(self) -> _MiniAnnData:
        return _MiniAnnData(
            X=self.X.copy(),
            obs=self.obs.copy(),
            var=self.var.copy(),
            layers={k: v.copy() for k, v in self.layers.items()},
            obsm={k: v.copy() for k, v in self.obsm.items()},
            uns=dict(self.uns),
        )


def _toy_counts() -> tuple[np.ndarray, list[str], list[str], np.ndarray, list[str], list[str]]:
    reference = np.array(
        [
            [20, 1, 2, 0, 15, 0],
            [18, 2, 1, 0, 12, 1],
            [1, 25, 0, 4, 0, 10],
            [0, 22, 1, 5, 1, 9],
            [2, 1, 30, 12, 0, 2],
            [1, 0, 28, 15, 1, 1],
        ],
        dtype=np.float64,
    )
    cell_types = ["tumor", "tumor", "T", "T", "myeloid", "myeloid"]
    cell_states = ["tumor_1", "tumor_2", "T_1", "T_2", "mye_1", "mye_2"]
    mixture = np.array(
        [
            [80, 40, 35, 20, 45, 15],
            [30, 90, 50, 25, 20, 35],
            [50, 55, 70, 35, 30, 25],
        ],
        dtype=np.float64,
    )
    genes = [f"g{i}" for i in range(6)]
    samples = ["s1", "s2", "s3"]
    return reference, cell_types, cell_states, mixture, genes, samples


def test_top_level_exports_are_classes_and_pp_only():
    assert set(scprism.__all__) == {
        "__version__",
        "EmbeddingResult",
        "NMFControl",
        "Prism",
        "SCPrism",
        "pp",
    }
    # No top-level functions are exported (note ``new_prism`` and ``run_prism``
    # remain internal submodules, not callable functions).
    for removed in (
        "new_prism",
        "run_prism",
        "new_prism_from_adata",
        "update_theta",
        "get_fraction",
        "get_exp",
        "rebuild_cell_type_z",
        "learn_embedding",
        "learn_embedding_nmf",
        "scprism_to_adata",
        "cleanup_genes",
        "select_gene_type",
        "get_exp_stat",
        "select_marker",
    ):
        assert removed not in scprism.__all__
        assert not callable(getattr(scprism, removed, None)), (
            f"unexpected top-level callable {removed!r}"
        )

    for removed_attr in (
        "new_prism_from_adata",
        "update_theta",
        "get_fraction",
        "get_exp",
        "rebuild_cell_type_z",
        "learn_embedding",
        "learn_embedding_nmf",
        "scprism_to_adata",
        "cleanup_genes",
        "select_gene_type",
        "get_exp_stat",
        "select_marker",
    ):
        assert not hasattr(scprism, removed_attr), f"unexpected top-level symbol {removed_attr!r}"


def test_pp_namespace_exports_and_runs():
    assert set(pp.__all__) == {
        "cleanup_genes",
        "get_exp_stat",
        "select_gene_type",
        "select_marker",
    }
    reference, cell_types, _, _, genes, _ = _toy_counts()
    cleaned, kept = pp.cleanup_genes(
        reference,
        gene_names=genes,
        input_type="count.matrix",
        species="hs",
        gene_group=["custom"],
        exp_cells=1,
        custom_genelist={"custom": ["g0"]},
    )
    assert cleaned.shape == (6, 5)
    assert "g0" not in kept

    typed, kept_typed = pp.select_gene_type(
        reference,
        gene_names=genes,
        gene_type=["protein_coding"],
        custom_gene_categories={g: ("protein_coding" if g != "g5" else "lincRNA") for g in genes},
    )
    assert typed.shape == (6, 5)
    assert "g5" not in kept_typed

    stats = pp.get_exp_stat(
        np.tile(reference, (10, 1)),
        cell_type_labels=cell_types * 10,
        gene_names=genes,
        cell_count_cutoff=1,
    )
    assert set(stats) == {"tumor", "T", "myeloid"}
    markers, marker_genes = pp.select_marker(
        reference, gene_names=genes, stat=stats, pval_max=1.0, lfc_min=0.0
    )
    assert markers.shape[1] == len(marker_genes) > 0


def test_prism_and_scprism_method_workflow():
    reference, cell_types, cell_states, mixture, genes, samples = _toy_counts()

    prism = Prism.from_counts(
        reference=reference,
        cell_type_labels=cell_types,
        cell_state_labels=cell_states,
        mixture=mixture,
        ref_gene_names=genes,
        mixture_gene_names=genes,
        sample_names=samples,
        key="tumor",
        outlier_cut=1.0,
    )
    assert isinstance(prism, Prism)

    res = prism.run(
        method="instaprism",
        backend="numpy",
        inference_options={"max_iter": 25},
        optimization_options={"max_iter": 50},
    )
    assert isinstance(res, SCPrism)

    theta = res.get_fraction(which_theta="final")
    assert theta.shape == (3, 3)
    np.testing.assert_allclose(theta.sum(axis=1).to_numpy(), 1.0, atol=1e-6)

    exp_tumor = res.get_exp("tumor")
    exp_t = res.get_exp("T")
    assert exp_tumor.shape == (3, 6)
    assert exp_t.shape == (3, 6)

    z_all = res.rebuild_cell_type_z()
    assert z_all.shape == (3, 6, 3)

    res_updated = res.update_theta(optimization_options={"max_iter": 20})
    assert isinstance(res_updated, SCPrism)
    assert res_updated.get_fraction().shape == (3, 3)

    # Hybrid workflow: InstaPrism initial + reference update -> BayesPrism final Gibbs pass
    res_hybrid = res.update_theta(
        method="bayesprism",
        inference_options={"chain_length": 20, "burn_in": 8, "thinning": 2, "seed": 7},
        optimization_options={"max_iter": 20},
    )
    assert res_hybrid.control_param["method_used"] == "bayesprism"
    assert res_hybrid.control_param["backend_requested"] == "numpy"
    assert res_hybrid.control_param["backend_used"] == "NumpyGibbsBackend"
    assert res_hybrid.posterior_theta_f is not None
    assert np.isfinite(res_hybrid.posterior_theta_f.theta_cv).all()

    # Cross-method update_theta with inference_options=None must not leak InstaPrism options
    res_hybrid_default = res.update_theta(
        method="bayesprism",
        optimization_options={"max_iter": 20},
    )
    assert res_hybrid_default.control_param["method_used"] == "bayesprism"
    assert res_hybrid_default.posterior_theta_f is not None
    assert np.isfinite(res_hybrid_default.posterior_theta_f.theta_cv).all()

    # Hybrid shortcut directly on Prism.run(..., method="instaprism", compute_cv=True)
    # Warm-starts the Stage-3 Gibbs chain from the InstaPrism MAP estimate on psi
    # and defaults to burn_in=50, chain_length=550, thinning=1 when omitted.
    res_shortcut = prism.run(
        method="instaprism",
        backend="numpy",
        inference_options={"max_iter": 25},
        optimization_options={"max_iter": 20},
        compute_cv=True,
        cv_inference_options={"chain_length": 20, "burn_in": 8, "thinning": 2, "seed": 7},
    )
    assert res_shortcut.control_param["method_used"] == "instaprism"
    assert res_shortcut.control_param["compute_cv"] is True
    assert res_shortcut.control_param["cv_warm_start"] is True
    assert res_shortcut.control_param["final_method_used"] == "bayesprism"
    assert res_shortcut.control_param["final_backend_used"] == "NumpyGibbsBackend"
    assert res_shortcut.posterior_theta_f is not None
    assert np.isfinite(res_shortcut.posterior_theta_f.theta_cv).all()
    np.testing.assert_allclose(
        res_shortcut.posterior_theta_f.theta,
        res_hybrid.posterior_theta_f.theta,
        rtol=0.15,
        atol=0.05,
    )
    res_shortcut_default = prism.run(
        method="instaprism",
        backend="numpy",
        inference_options={"max_iter": 25},
        optimization_options={"max_iter": 20},
        compute_cv=True,
    )
    assert res_shortcut_default.control_param["cv_warm_start"] is True
    assert res_shortcut_default.control_param["cv_inference_options"]["chain_length"] == 550
    assert res_shortcut_default.control_param["cv_inference_options"]["burn_in"] == 50
    assert res_shortcut_default.control_param["cv_inference_options"]["thinning"] == 1

    with pytest.raises(ValueError, match="update_gibbs=True"):
        prism.run(method="instaprism", backend="numpy", update_gibbs=False, compute_cv=True)

    eta_prior = np.array(
        [
            [0.5, 0.05, 0.05, 0.05, 0.3, 0.05],
            [0.2, 0.1, 0.1, 0.1, 0.4, 0.1],
        ],
        dtype=np.float64,
    )
    emb = res.learn_embedding(
        eta_prior=eta_prior,
        cycle=2,
        method="fixed_point",
        backend="numpy",
        inference_options={"max_iter": 15},
        optimization_options={"max_iter": 20},
    )
    assert isinstance(emb, EmbeddingResult)
    assert emb.eta.shape == (2, 6)
    assert emb.omega.shape == (3, 2)

    emb_nmf = res.learn_embedding_nmf(
        n_programs=2,
        cycle=2,
        nmf_control=NMFControl(nrun=2, seed=0, max_iter=50),
        method="fixed_point",
        backend="numpy",
        inference_options={"max_iter": 15},
        optimization_options={"max_iter": 20},
    )
    assert isinstance(emb_nmf, EmbeddingResult)
    assert emb_nmf.eta.shape == (2, 6)


def test_prism_from_adata_and_scprism_to_adata():
    reference, cell_types, cell_states, mixture, genes, samples = _toy_counts()
    ref_adata = _MiniAnnData(
        X=reference,
        obs=pd.DataFrame(
            {"cell_type": cell_types, "cell_state": cell_states},
            index=[f"c{i}" for i in range(6)],
        ),
        var=pd.DataFrame(index=genes),
    )
    mix_adata = _MiniAnnData(
        X=mixture,
        obs=pd.DataFrame(index=samples),
        var=pd.DataFrame(index=genes),
    )

    prism = Prism.from_adata(
        ref_adata,
        mix_adata,
        cell_type_key="cell_type",
        cell_state_key="cell_state",
        malignant_key="tumor",
        outlier_cut=1.0,
    )
    res = prism.run(
        method="instaprism",
        backend="numpy",
        inference_options={"max_iter": 20},
        optimization_options={"max_iter": 30},
    )
    out = res.to_adata(mix_adata)
    assert "scprism_theta" in out.obsm
    assert "scprism_theta_cv" in out.obsm
    assert "scprism_initial_cell_type_Z" in out.uns
    assert out is not mix_adata


def test_removed_top_level_imports_raise():
    for name in ("get_fraction", "get_exp", "update_theta", "learn_embedding", "cleanup_genes"):
        with pytest.raises(ImportError):
            exec(f"from scprism import {name}", {})
