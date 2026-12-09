"""Unit tests for preprocessing.py — deterministic arithmetic verified analytically."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from scprism.preprocessing import collapse, filter_bulk_outlier, norm_to_one, validate_input

# ---------------------------------------------------------------------------
# norm_to_one
# ---------------------------------------------------------------------------


class TestNormToOne:
    def test_rows_sum_to_one_with_zeros(self):
        ref = np.array([[10.0, 0.0, 0.0], [5.0, 5.0, 0.0]], dtype=np.float64)
        pseudo_min = 1e-8
        phi = norm_to_one(ref, pseudo_min)
        np.testing.assert_allclose(phi.sum(axis=1), [1.0, 1.0], rtol=1e-12)

    def test_zero_entries_replaced_with_pseudo_min(self):
        ref = np.array([[10.0, 0.0, 0.0]], dtype=np.float64)
        phi = norm_to_one(ref, pseudo_min=1e-8)
        assert phi[0, 1] == pytest.approx(1e-8, rel=1e-12)
        assert phi[0, 2] == pytest.approx(1e-8, rel=1e-12)

    def test_all_positive_row_uses_plain_normalization(self):
        """Rows with no zeros get plain normalization — pseudo_min is NOT applied."""
        ref = np.array([[1.0, 2.0, 3.0]], dtype=np.float64)
        phi = norm_to_one(ref, pseudo_min=1e-8)
        expected = ref / ref.sum()
        np.testing.assert_allclose(phi, expected, rtol=1e-12)

    def test_mixed_rows(self):
        """One row has zeros, one does not."""
        ref = np.array(
            [
                [10.0, 0.0, 5.0],  # has zero — pseudo_min applied
                [4.0, 2.0, 6.0],  # all positive — plain norm
            ],
            dtype=np.float64,
        )
        pseudo_min = 1e-8
        phi = norm_to_one(ref, pseudo_min)
        # all-positive row: plain normalization
        np.testing.assert_allclose(phi[1], ref[1] / ref[1].sum(), rtol=1e-12)
        # row with zero: minimum value should equal pseudo_min
        assert phi[0].min() == pytest.approx(pseudo_min, rel=1e-12)
        np.testing.assert_allclose(phi.sum(axis=1), [1.0, 1.0], rtol=1e-12)

    def test_formula_exact(self):
        """Verify the arithmetic formula directly: phi = ref/sum * (1 - pm*G) + pm."""
        ref = np.array([[3.0, 0.0, 0.0, 0.0]], dtype=np.float64)
        pseudo_min = 0.01
        G = 4
        phi = norm_to_one(ref, pseudo_min)
        expected = ref / ref.sum() * (1.0 - pseudo_min * G) + pseudo_min
        np.testing.assert_allclose(phi, expected, rtol=1e-12)


# ---------------------------------------------------------------------------
# collapse
# ---------------------------------------------------------------------------


class TestCollapse:
    def test_basic_grouping(self):
        ref = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float64)
        labels = ["A", "B", "A"]
        result, names = collapse(ref, labels)
        assert names == ("A", "B")
        np.testing.assert_allclose(result[0], [6.0, 8.0], rtol=1e-12)  # A: rows 0+2
        np.testing.assert_allclose(result[1], [3.0, 4.0], rtol=1e-12)  # B: row 1

    def test_output_shape(self):
        ref = np.ones((10, 5), dtype=np.float64)
        labels = ["X"] * 5 + ["Y"] * 5
        result, names = collapse(ref, labels)
        assert result.shape == (2, 5)
        assert set(names) == {"X", "Y"}

    def test_none_labels_excluded(self):
        ref = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float64)
        labels = ["A", None, "A"]
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result, names = collapse(ref, labels)
        assert any("NA found" in str(warning.message) for warning in w)
        assert names == ("A",)
        np.testing.assert_allclose(result[0], [6.0, 8.0], rtol=1e-12)

    def test_label_order_follows_first_occurrence(self):
        ref = np.ones((4, 2), dtype=np.float64)
        labels = ["B", "A", "B", "A"]
        _, names = collapse(ref, labels)
        assert names == ("B", "A")

    def test_single_label(self):
        ref = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
        result, names = collapse(ref, ["A", "A"])
        assert names == ("A",)
        np.testing.assert_allclose(result[0], [4.0, 6.0], rtol=1e-12)


# ---------------------------------------------------------------------------
# filter_bulk_outlier
# ---------------------------------------------------------------------------


class TestFilterBulkOutlier:
    def _make_mixture(self) -> tuple[np.ndarray, tuple[str, ...]]:
        # 3 samples, 4 genes
        # G0: fraction ~0.9 in every sample → outlier (> outlier_cut=0.5)
        # G1-G3: fractions ~0.033 → not outliers
        mixture = np.array(
            [
                [900.0, 33.0, 34.0, 33.0],
                [900.0, 34.0, 33.0, 33.0],
                [900.0, 33.0, 33.0, 34.0],
            ],
            dtype=np.float64,
        )
        gene_names = ("G0", "G1", "G2", "G3")
        return mixture, gene_names

    def test_outlier_gene_removed(self):
        mixture, gene_names = self._make_mixture()
        result, kept = filter_bulk_outlier(
            mixture, gene_names, outlier_cut=0.5, outlier_fraction=0.5
        )
        assert "G0" not in kept
        assert result.shape[1] == len(kept)

    def test_non_outlier_genes_kept(self):
        mixture, gene_names = self._make_mixture()
        _, kept = filter_bulk_outlier(mixture, gene_names, outlier_cut=0.5, outlier_fraction=0.5)
        assert "G1" in kept
        assert "G2" in kept

    def test_no_outliers(self):
        mixture = np.ones((5, 10), dtype=np.float64)  # uniform → fraction = 0.1 each
        gene_names = tuple(f"G{i}" for i in range(10))
        # outlier_cut=0.15 → fraction 0.1 never exceeds it
        result, kept = filter_bulk_outlier(mixture, gene_names, outlier_cut=0.15)
        assert result.shape == mixture.shape
        assert kept == gene_names


# ---------------------------------------------------------------------------
# validate_input
# ---------------------------------------------------------------------------


class TestValidateInput:
    def test_negative_values_raise(self):
        arr = np.array([[-1.0, 2.0], [3.0, 4.0]])
        with pytest.raises(ValueError, match="negative"):
            validate_input(arr)

    def test_nan_raises(self):
        arr = np.array([[1.0, float("nan")]])
        with pytest.raises(ValueError, match="NaN"):
            validate_input(arr)

    def test_normalized_warns(self):
        arr = np.array([[0.5, 0.5]])
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            validate_input(arr)
        assert any("normalized" in str(warning.message) for warning in w)

    def test_log_transformed_warns(self):
        arr = np.array([[5.0, 10.0]])
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            validate_input(arr)
        assert any("log-transformed" in str(warning.message) for warning in w)

    def test_valid_count_matrix_no_warning(self):
        arr = np.array([[100.0, 200.0, 50.0]])
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            validate_input(arr)
        assert len(w) == 0
