import numpy as np
import pytest

from scprism.new_prism import cleanup_genes, select_gene_type


def _matrix(n_genes: int, n_rows: int = 3) -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.integers(0, 10, size=(n_rows, n_genes)).astype(np.float64)


class TestCleanupGenesVendoredTable:
    def test_removes_known_group_members(self):
        gene_names = ["MALAT1", "HBA1", "GENE_A", "GENE_B"]
        input = _matrix(len(gene_names))
        filtered, kept = cleanup_genes(
            input,
            gene_names,
            "count.matrix",
            species="hs",
            gene_group=["MALAT1", "hb"],
            exp_cells=0,
        )
        assert kept == ("GENE_A", "GENE_B")
        assert filtered.shape == (3, 2)

    def test_unknown_group_raises(self):
        with pytest.raises(ValueError, match="Unknown gene groups"):
            cleanup_genes(
                _matrix(2),
                ["GENE_A", "GENE_B"],
                "count.matrix",
                species="hs",
                gene_group=["not_a_real_group"],
                exp_cells=0,
            )


class TestCleanupGenesCustomGenelist:
    def test_custom_genelist_overrides_vendored_table(self):
        gene_names = ["MALAT1", "HBA1", "GENE_A", "GENE_B"]
        input = _matrix(len(gene_names))
        # "hb" is a real vendored group, but with a custom list it should be
        # ignored entirely in favor of the user-supplied mapping.
        filtered, kept = cleanup_genes(
            input,
            gene_names,
            "count.matrix",
            species="hs",
            gene_group=["my_group"],
            exp_cells=0,
            custom_genelist={"my_group": ["GENE_A"]},
        )
        assert kept == ("MALAT1", "HBA1", "GENE_B")
        assert filtered.shape == (3, 3)

    def test_custom_genelist_strips_ensembl_version(self):
        gene_names = ["ENSG00000141510.14", "ENSG00000075624.12"]
        input = _matrix(len(gene_names))
        filtered, kept = cleanup_genes(
            input,
            gene_names,
            "count.matrix",
            species="hs",
            gene_group=["tp53_group"],
            exp_cells=0,
            custom_genelist={"tp53_group": ["ENSG00000141510"]},
        )
        assert kept == ("ENSG00000075624.12",)
        assert filtered.shape == (3, 1)

    def test_group_not_in_custom_genelist_raises(self):
        with pytest.raises(ValueError, match="Unknown gene groups"):
            cleanup_genes(
                _matrix(2),
                ["GENE_A", "GENE_B"],
                "count.matrix",
                species="hs",
                gene_group=["hb"],  # valid in the vendored table, not in custom_genelist
                exp_cells=0,
                custom_genelist={"my_group": ["GENE_A"]},
            )


class TestSelectGeneTypeVendoredTable:
    def test_keeps_only_requested_categories(self):
        gene_names = ["ACTB", "TP53", "NOT_A_REAL_GENE"]
        input = _matrix(len(gene_names))
        filtered, kept = select_gene_type(input, gene_names, ["protein_coding"])
        assert kept == ("ACTB", "TP53")
        assert filtered.shape == (3, 2)

    def test_unknown_gene_type_raises(self):
        with pytest.raises(ValueError, match="Unknown gene types"):
            select_gene_type(_matrix(2), ["ACTB", "TP53"], ["not_a_real_category"])


class TestSelectGeneTypeCustomCategories:
    def test_custom_categories_overrides_vendored_table(self):
        gene_names = ["ACTB", "TP53", "GENE_C"]
        input = _matrix(len(gene_names))
        filtered, kept = select_gene_type(
            input,
            gene_names,
            ["custom_category"],
            custom_gene_categories={"ACTB": "custom_category", "TP53": "other_category"},
        )
        assert kept == ("ACTB",)
        assert filtered.shape == (3, 1)

    def test_custom_categories_strips_ensembl_version(self):
        gene_names = ["ENSG00000141510.14", "ENSG00000075624.12"]
        input = _matrix(len(gene_names))
        filtered, kept = select_gene_type(
            input,
            gene_names,
            ["mock_type"],
            custom_gene_categories={"ENSG00000141510": "mock_type"},
        )
        assert kept == ("ENSG00000141510.14",)
        assert filtered.shape == (3, 1)

    def test_gene_type_not_in_custom_categories_raises(self):
        with pytest.raises(ValueError, match="Unknown gene types"):
            select_gene_type(
                _matrix(2),
                ["ACTB", "TP53"],
                ["protein_coding"],  # valid vendored category, not in custom map's values
                custom_gene_categories={"ACTB": "custom_category"},
            )
