"""Tests for public extraction helpers."""

from __future__ import annotations

import numpy as np
import pytest

from scprism.extract import get_exp, get_exp_stat, get_fraction
from scprism.new_prism import select_marker
from scprism.types import JointPost, Prism, RefPhi, SCPrism, ThetaPost


def _make_scp_result(with_final: bool = True) -> SCPrism:
    sample_names = ("s1", "s2")
    gene_names = ("g1", "g2", "g3")
    state_names = ("A_1", "A_2", "B_1")
    type_names = ("A", "B")

    phi_state = RefPhi(
        phi=np.array(
            [
                [0.7, 0.2, 0.1],
                [0.6, 0.3, 0.1],
                [0.1, 0.7, 0.2],
            ]
        ),
        cell_names=state_names,
        gene_names=gene_names,
        pseudo_min=1e-8,
    )
    phi_type = RefPhi(
        phi=np.array([[0.65, 0.25, 0.1], [0.1, 0.7, 0.2]]),
        cell_names=type_names,
        gene_names=gene_names,
        pseudo_min=1e-8,
    )
    prism = Prism(
        phi_cell_state=phi_state,
        phi_cell_type=phi_type,
        map={"A": ("A_1", "A_2"), "B": ("B_1",)},
        key=None,
        mixture=np.array([[10.0, 5.0, 2.0], [8.0, 6.0, 1.0]]),
        sample_names=sample_names,
    )
    jp_state = JointPost(
        Z=np.array(
            [
                [[4.0, 3.0, 3.0], [1.0, 0.5, 3.5], [0.5, 0.5, 1.0]],
                [[3.0, 3.0, 2.0], [1.0, 1.0, 4.0], [0.5, 0.5, 0.0]],
            ]
        ),
        theta=np.array([[0.35, 0.25, 0.40], [0.45, 0.25, 0.30]]),
        theta_cv=np.array([[0.10, 0.20, 0.30], [0.20, 0.25, 0.35]]),
        constant=0.0,
        sample_names=sample_names,
        gene_names=gene_names,
        cell_names=state_names,
    )
    jp_type = JointPost(
        Z=np.array(
            [
                [[7.0, 3.0], [1.5, 3.5], [1.0, 1.0]],
                [[6.0, 2.0], [2.0, 4.0], [1.0, 0.0]],
            ]
        ),
        theta=np.array([[0.60, 0.40], [0.70, 0.30]]),
        theta_cv=np.array([[0.0, 0.0], [0.0, 0.0]]),
        constant=0.0,
        sample_names=sample_names,
        gene_names=gene_names,
        cell_names=type_names,
    )
    theta_f = None
    if with_final:
        theta_f = ThetaPost(
            theta=np.array([[0.55, 0.45], [0.72, 0.28]]),
            theta_cv=np.array([[0.08, 0.18], [0.12, 0.25]]),
            sample_names=sample_names,
            cell_names=type_names,
        )

    return SCPrism(
        prism=prism,
        posterior_initial_cell_state=jp_state,
        posterior_initial_cell_type=jp_type,
        reference_update=phi_type if with_final else None,
        posterior_theta_f=theta_f,
        control_param={},
    )


class TestGetFraction:
    def test_initial_state_fraction_is_labeled_dataframe(self):
        result = _make_scp_result()
        frame = get_fraction(result, which_theta="initial", state_or_type="state")
        assert list(frame.index) == ["s1", "s2"]
        assert list(frame.columns) == ["A_1", "A_2", "B_1"]
        np.testing.assert_allclose(
            frame.to_numpy(),
            result.posterior_initial_cell_state.theta,
        )

    def test_initial_type_fraction_accepts_first_alias(self):
        result = _make_scp_result()
        frame = get_fraction(result, which_theta="first", state_or_type="type")
        assert list(frame.columns) == ["A", "B"]
        np.testing.assert_allclose(
            frame.to_numpy(),
            result.posterior_initial_cell_type.theta,
        )

    def test_final_type_fraction(self):
        result = _make_scp_result()
        frame = get_fraction(result, which_theta="final", state_or_type="type")
        assert list(frame.columns) == ["A", "B"]
        np.testing.assert_allclose(frame.to_numpy(), result.posterior_theta_f.theta)

    def test_final_state_warns_and_returns_type_fraction(self):
        result = _make_scp_result()
        with pytest.warns(RuntimeWarning, match="cell-type resolution"):
            frame = get_fraction(result, which_theta="final", state_or_type="state")
        np.testing.assert_allclose(frame.to_numpy(), result.posterior_theta_f.theta)

    def test_missing_final_theta_raises(self):
        result = _make_scp_result(with_final=False)
        with pytest.raises(ValueError, match="no final theta"):
            get_fraction(result, which_theta="final")


class TestGetExp:
    def test_extracts_type_expression(self):
        result = _make_scp_result()
        frame = get_exp(result, "A", state_or_type="type")
        assert list(frame.index) == ["s1", "s2"]
        assert list(frame.columns) == ["g1", "g2", "g3"]
        np.testing.assert_allclose(frame.to_numpy(), result.posterior_initial_cell_type.Z[:, :, 0])

    def test_extracts_state_expression(self):
        result = _make_scp_result()
        frame = get_exp(result, "A_2", state_or_type="state")
        np.testing.assert_allclose(frame.to_numpy(), result.posterior_initial_cell_state.Z[:, :, 1])

    def test_unknown_cell_name_raises(self):
        result = _make_scp_result()
        with pytest.raises(KeyError, match="unknown cell_name"):
            get_exp(result, "missing", state_or_type="type")


class TestGetExpStat:
    def test_synthetic_markers_and_select_marker(self):
        high = np.array([96.0, 98.0, 99.0, 100.0, 101.0, 102.0, 103.0, 105.0])
        low = np.array([4.0, 5.0, 5.0, 6.0, 4.0, 5.0, 5.0, 6.0])
        shared = np.full(8, 20.0)
        a_counts = np.column_stack([high, low, shared])
        b_counts = np.column_stack([low, high, shared])
        sc_dat = np.vstack([a_counts, b_counts]).astype(float)
        cell_types = ["A"] * 8 + ["B"] * 8
        gene_names = ("gA", "gB", "gShared")

        stat = get_exp_stat(
            sc_dat,
            cell_types,
            gene_names=gene_names,
            cell_count_cutoff=3,
        )

        assert set(stat) == {"A", "B"}
        assert list(stat["A"].columns) == ["pval_up_min", "min_lfc"]
        assert list(stat["A"].index) == list(gene_names)
        assert stat["A"].loc["gA", "pval_up_min"] < 0.01
        assert stat["A"].loc["gA", "min_lfc"] > 0.1
        assert stat["B"].loc["gB", "pval_up_min"] < 0.01
        assert stat["B"].loc["gB", "min_lfc"] > 0.1

        selected, selected_names = select_marker(
            sc_dat,
            gene_names,
            stat,
            pval_max=0.05,
            lfc_min=0.1,
        )
        assert set(selected_names) == {"gA", "gB"}
        assert selected.shape == (16, 2)

    def test_invalid_shapes_raise(self):
        with pytest.raises(ValueError, match="2-D"):
            get_exp_stat(np.ones(3), ["A", "A", "B"])
        with pytest.raises(ValueError, match="cell_type_labels length"):
            get_exp_stat(np.ones((3, 2)), ["A", "B"])

    def test_gene_name_length_mismatch_raises(self):
        with pytest.raises(ValueError, match="gene_names length"):
            get_exp_stat(np.ones((3, 2)), ["A", "A", "B"], gene_names=["g1"])

    def test_zero_library_size_raises(self):
        sc_dat = np.array([[0.0, 0.0], [1.0, 2.0]])
        with pytest.raises(ValueError, match="positive library"):
            get_exp_stat(sc_dat, ["A", "B"])

    def test_sparse_matches_dense_without_densifying(self):
        import scipy.sparse

        rng = np.random.default_rng(42)
        n_cells, n_genes = 60, 40
        dense = rng.poisson(0.6, size=(n_cells, n_genes)).astype(np.float64)
        dense[:20, :5] += rng.poisson(20, size=(20, 5))
        dense[20:40, 5:10] += rng.poisson(20, size=(20, 5))
        dense[:, 10] = 15.0  # constant nonzero gene across all cells (tests Chan variance)
        dense[:, 11] = 0.0  # all-zero gene
        dense[dense.sum(axis=1) == 0, 0] = 1.0
        cell_types = ["A"] * 20 + ["B"] * 20 + ["C"] * 20
        cell_states = ["A1"] * 10 + ["A2"] * 10 + ["B1"] * 20 + ["C1"] * 20
        gene_names = tuple(f"g{i}" for i in range(n_genes))

        stat_dense = get_exp_stat(
            dense, cell_types, cell_states, gene_names=gene_names, cell_count_cutoff=5
        )
        stat_sparse = get_exp_stat(
            scipy.sparse.csr_matrix(dense.astype(np.float32)),
            cell_types,
            cell_states,
            gene_names=gene_names,
            cell_count_cutoff=5,
        )
        assert set(stat_sparse) == set(stat_dense)
        for ct in stat_dense:
            np.testing.assert_allclose(
                stat_sparse[ct]["min_lfc"].to_numpy(),
                stat_dense[ct]["min_lfc"].to_numpy(),
                atol=1e-6,
                rtol=1e-6,
            )
            np.testing.assert_allclose(
                stat_sparse[ct]["pval_up_min"].to_numpy(),
                stat_dense[ct]["pval_up_min"].to_numpy(),
                atol=1e-6,
                rtol=1e-5,
            )

    def test_get_exp_reuses_cached_z_ng_mal(self, monkeypatch):
        from scprism.new_prism import new_prism
        from scprism.run_prism import run_prism

        rng = np.random.default_rng(7)
        ref = rng.poisson(10, size=(12, 20)).astype(np.float64) + 1.0
        mix = rng.poisson(50, size=(4, 20)).astype(np.float64) + 1.0
        genes = [f"g{i}" for i in range(20)]
        prism = new_prism(
            ref,
            ["tumor"] * 6 + ["env"] * 6,
            ["t1"] * 3 + ["t2"] * 3 + ["e1"] * 6,
            mix,
            genes,
            genes,
            key="tumor",
            outlier_cut=1.0,
        )
        scp = run_prism(prism, method="instaprism", update_gibbs=False)
        assert scp.posterior_initial_cell_type.Z is None
        assert scp.posterior_initial_cell_type.Z_ng_mal is not None

        def _forbid_rebuild(*args, **kwargs):
            raise AssertionError("rebuild_cell_type_z should not be called for cached tumor type")

        import importlib

        run_prism_mod = importlib.import_module("scprism.run_prism")
        monkeypatch.setattr(run_prism_mod, "rebuild_cell_type_z", _forbid_rebuild)
        df = get_exp(scp, "tumor", state_or_type="type")
        np.testing.assert_array_equal(df.to_numpy(), scp.posterior_initial_cell_type.Z_ng_mal)
