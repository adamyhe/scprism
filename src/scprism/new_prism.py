from __future__ import annotations

import gzip
import importlib.resources
import warnings
from collections.abc import Mapping, Sequence
from functools import lru_cache
from typing import Literal

import numpy as np
import scipy.sparse

from .preprocessing import (
    _bulk_outlier_keep_mask,
    collapse,
    norm_to_one,
    validate_input,
)
from .types import Prism, RefPhi

_GENE_GROUPS = frozenset(["other_Rb", "chrM", "chrX", "chrY", "Rb", "Mrp", "act", "hb", "MALAT1"])
_GENE_TYPES = frozenset(["protein_coding", "pseudogene", "lincRNA"])


# ---------------------------------------------------------------------------
# Gene annotation helpers
# ---------------------------------------------------------------------------


@lru_cache(maxsize=2)
def _load_genelist(species: Literal["hs", "mm"]) -> np.ndarray:
    """Load gene group annotation table for the given species. Cached after first load."""
    fname = f"genelist.{species}.txt.gz"
    data_pkg = importlib.resources.files("scprism").joinpath("data")
    with gzip.open((data_pkg / fname).open("rb")) as fh:
        text = fh.read().decode()
    rows = [line.split("\t") for line in text.splitlines() if line.strip()]
    return np.array(rows, dtype=object)  # columns: [group, ensembl_id, gene_symbol]


@lru_cache(maxsize=1)
def _load_gencode() -> np.ndarray:
    """Load gencode v22 broad category table. Cached after first load."""
    data_pkg = importlib.resources.files("scprism").joinpath("data")
    with gzip.open((data_pkg / "gencode.v22.broad.category.txt.gz").open("rb")) as fh:
        text = fh.read().decode()
    rows = [line.split("\t") for line in text.splitlines() if line.strip()]
    # cols: chr, start, end, ensembl_versioned, symbol, strand, type_detail, ensembl, broad_category
    return np.array(rows, dtype=object)


@lru_cache(maxsize=2)
def _gencode_lookup(is_ensembl: bool) -> dict[str, str]:
    """Cached gene-identifier -> broad category map from vendored GENCODE v22."""
    table = _load_gencode()
    # columns: 0=chr,1=start,2=end,3=ensembl_versioned,4=symbol,5=strand,
    #          6=type_detail,7=ensembl,8=broad_category
    id_col = 7 if is_ensembl else 4
    return {row[id_col]: row[8] for row in table if len(row) > 8}


def _is_ensembl(genes: np.ndarray) -> bool:
    """Return True if ≥80% of gene names look like Ensembl IDs."""
    return (np.char.startswith(genes.astype(str), "ENS")).sum() > len(genes) * 0.8


def _strip_version(ensembl_id: str) -> str:
    return ensembl_id.split(".")[0]


# ---------------------------------------------------------------------------
# Public preprocessing utilities
# ---------------------------------------------------------------------------


def _float64_keep_sparse(
    matrix: np.ndarray | scipy.sparse.spmatrix,
) -> np.ndarray | scipy.sparse.spmatrix:
    """Widen to float64 *without* densifying a sparse mixture.

    The mixture is the one input whose dense form can exceed host memory: a
    Visium HD 2 um slide is 1,545 GB dense float64 against ~1 GB as CSR, and
    8 um is already 96.7 GB. Backends that chunk densify one chunk at a time
    via ``sampler.protocol.dense_rows``, so the dense whole is never needed;
    the ones that do not chunk call ``ensure_dense`` themselves and behave
    exactly as before.

    The *reference* still goes through ``_densify_float64``: it is ``(K, G)``,
    so a few MB, and every downstream consumer wants it dense.
    """
    if scipy.sparse.issparse(matrix):
        return scipy.sparse.csr_matrix(matrix).astype(np.float64, copy=False)
    return np.asarray(matrix, dtype=np.float64)


def _densify_float64(matrix: np.ndarray | scipy.sparse.spmatrix) -> np.ndarray:
    """Dense float64, without ever holding two dense copies.

    ``toarray()`` returns the source dtype, so widening afterwards allocates a
    second full array while the first is still alive. Converting the sparse
    values first costs only the nonzeros. Byte-identical either way; this is
    purely about the peak.
    """
    if scipy.sparse.issparse(matrix):
        return scipy.sparse.csr_matrix(matrix).astype(np.float64, copy=False).toarray()
    return np.asarray(matrix, dtype=np.float64)


def cleanup_genes(
    input: np.ndarray,
    gene_names: Sequence[str],
    input_type: Literal["count.matrix", "GEP"],
    species: Literal["hs", "mm"],
    gene_group: Sequence[str],
    exp_cells: int = 1,
    custom_genelist: Mapping[str, Sequence[str]] | None = None,
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Filter genes by group (Rb, chrM, …) and optionally by minimum expression breadth.

    Parameters
    ----------
    input:
        (M, G) count matrix — cells×genes (count.matrix) or states×genes (GEP).
    gene_names:
        Column labels for input, length G.
    input_type:
        "count.matrix" or "GEP".
    species:
        "hs" (human) or "mm" (mouse). Ignored if `custom_genelist` is given.
    gene_group:
        Group names to remove. Subset of _GENE_GROUPS, or of `custom_genelist`'s
        keys when given.
    exp_cells:
        Exclude genes expressed in fewer than this many cells/rows (ignored for GEP if <1).
    custom_genelist:
        Optional override for the vendored group→gene table. Maps group name to
        a list of gene identifiers (Ensembl IDs or symbols, matching whichever
        type `gene_names` uses — versioned Ensembl IDs are accepted and
        version-stripped automatically). When given, `species` is ignored and
        `gene_group` may reference any of this mapping's keys.

    Returns
    -------
    Filtered matrix and corresponding gene name tuple.
    """
    if input_type not in ("count.matrix", "GEP"):
        raise ValueError("input_type must be 'count.matrix' or 'GEP'")
    valid_groups = set(custom_genelist) if custom_genelist is not None else _GENE_GROUPS
    invalid = set(gene_group) - valid_groups
    if invalid:
        raise ValueError(f"Unknown gene groups: {invalid}")

    if input_type == "GEP":
        exp_cells = min(exp_cells, 1)

    gene_arr = np.array([g.upper() for g in gene_names], dtype=object)
    is_ensembl = _is_ensembl(gene_arr)
    if is_ensembl:
        gene_arr_lookup = np.array([_strip_version(g) for g in gene_arr], dtype=object)
    else:
        gene_arr_lookup = gene_arr

    # build exclusion mask via a single union set lookup
    excluded_genes: set[str] = set()
    if custom_genelist is not None:
        for grp in gene_group:
            excluded_genes.update(_strip_version(str(g)).upper() for g in custom_genelist[grp])
    else:
        table = _load_genelist(species)
        group_col, id_col = (0, 1) if is_ensembl else (0, 2)
        grp_set = set(gene_group)
        for row in table:
            if row[group_col] in grp_set:
                excluded_genes.add(str(row[id_col]).upper())

    exclude = np.fromiter(
        (g in excluded_genes for g in gene_arr_lookup),
        dtype=bool,
        count=len(gene_names),
    )
    print(f"Genes excluded by group filters: {int(exclude.sum())}")

    kept = ~exclude
    if exp_cells > 0:
        if scipy.sparse.issparse(input):
            nnz_per_col = np.asarray((input > 0).sum(axis=0)).ravel()
        else:
            nnz_per_col = (input > 0).sum(axis=0)
        low_exp = kept & (nnz_per_col < exp_cells)
        print(f"Genes excluded for low expression (< {exp_cells} cells): {int(low_exp.sum())}")
        kept = kept & ~low_exp

    filtered = input[:, kept]
    filtered_names = tuple(g for g, k in zip(gene_names, kept) if k)
    return filtered, filtered_names


def select_gene_type(
    input: np.ndarray,
    gene_names: Sequence[str],
    gene_type: Sequence[str],
    custom_gene_categories: Mapping[str, str] | None = None,
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Keep only genes matching the specified broad categories from gencode v22.

    Parameters
    ----------
    input:
        (N, G) matrix.
    gene_names:
        Column labels, length G.
    gene_type:
        Subset of {"protein_coding", "pseudogene", "lincRNA"}, or of the
        category values present in `custom_gene_categories` when given.
    custom_gene_categories:
        Optional override for the vendored GENCODE v22 category table. Maps
        gene identifier (Ensembl ID or symbol, matching whichever type
        `gene_names` uses — versioned Ensembl IDs are accepted and
        version-stripped automatically) to a category string.

    Returns
    -------
    Filtered matrix and corresponding gene name tuple.
    """
    if custom_gene_categories is not None:
        valid_types = set(custom_gene_categories.values())
    else:
        valid_types = _GENE_TYPES
    invalid = set(gene_type) - valid_types
    if invalid:
        raise ValueError(f"Unknown gene types: {invalid}")

    gene_arr = np.array(list(gene_names), dtype=object)
    is_ensembl = _is_ensembl(gene_arr)
    lookup_arr = (
        np.array([_strip_version(g) for g in gene_arr], dtype=object) if is_ensembl else gene_arr
    )

    if custom_gene_categories is not None:
        gene_to_cat: dict[str, str] = {
            _strip_version(str(k)): v for k, v in custom_gene_categories.items()
        }
    else:
        gene_to_cat = _gencode_lookup(is_ensembl)

    target_types = set(gene_type)
    selected = np.fromiter(
        (gene_to_cat.get(g, "") in target_types for g in lookup_arr),
        dtype=bool,
        count=len(gene_names),
    )
    print(f"Genes retained: {int(selected.sum())} / {len(gene_names)}")
    kept_names = tuple(g for g, k in zip(gene_names, selected) if k)
    return input[:, selected], kept_names


def select_marker(
    sc_dat: np.ndarray,
    gene_names: Sequence[str],
    stat: dict[str, object],
    pval_max: float = 0.01,
    lfc_min: float = 0.1,
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Filter sc_dat to marker genes identified by get_exp_stat.

    Parameters
    ----------
    sc_dat:
        (M, G) count matrix.
    gene_names:
        Column labels, length G.
    stat:
        Output of get_exp_stat: dict mapping cell_type → DataFrame with columns
        ``pval_up_min`` and ``min_lfc``, indexed by gene name.
    pval_max, lfc_min:
        Filtering thresholds.

    Returns
    -------
    Filtered matrix and corresponding gene name tuple.
    """
    import pandas as pd

    markers: set[str] = set()
    for ct, df in stat.items():
        assert isinstance(df, pd.DataFrame)
        keep = df[(df["pval_up_min"] < pval_max) & (df["min_lfc"] > lfc_min)]
        print(f"{ct}: {len(keep)} markers")
        markers |= set(keep.index)

    selected = np.array([g in markers for g in gene_names], dtype=bool)
    kept_names = tuple(g for g, k in zip(gene_names, selected) if k)
    return sc_dat[:, selected], kept_names


# ---------------------------------------------------------------------------
# Main factory
# ---------------------------------------------------------------------------


def new_prism(
    reference: np.ndarray | scipy.sparse.spmatrix,
    cell_type_labels: Sequence[str],
    cell_state_labels: Sequence[str] | None,
    mixture: np.ndarray | scipy.sparse.spmatrix,
    ref_gene_names: Sequence[str],
    mixture_gene_names: Sequence[str],
    sample_names: Sequence[str] | None = None,
    key: str | None = None,
    outlier_cut: float = 0.01,
    outlier_fraction: float = 0.1,
    pseudo_min: float = 1e-8,
) -> Prism:
    """Construct a Prism object from scRNA-seq reference and bulk mixture.

    Parameters
    ----------
    reference:
        (M, G_ref) count matrix — cells×genes or states×genes.
    cell_type_labels:
        Cell type label for each row of reference, length M.
    cell_state_labels:
        Cell state label for each row of reference, length M.
        If None, defaults to cell_type_labels (one state per type).
    mixture:
        (N, G_mix) bulk RNA-seq raw count matrix.
    ref_gene_names:
        Gene names for reference columns, length G_ref.
    mixture_gene_names:
        Gene names for mixture columns, length G_mix.
    sample_names:
        Row labels for mixture. Auto-generated if None.
    key:
        Cell type name for malignant cells. None if no tumor mode.
    outlier_cut, outlier_fraction:
        Bulk outlier gene filter thresholds.
    pseudo_min:
        Minimum value after row normalisation.

    Returns
    -------
    Prism object ready for run_prism.
    """
    # Keep sparse inputs sparse. Leave sparse reference in its native numeric
    # dtype (e.g. float32/int32) so ``collapse`` accumulates directly into
    # float64 (K, G) without duplicating a large scRNA-seq CSR data buffer.
    if scipy.sparse.issparse(reference):
        if not scipy.sparse.isspmatrix_csr(reference):
            reference = scipy.sparse.csr_matrix(reference)
    else:
        reference = np.asarray(reference)
    mixture = _float64_keep_sparse(mixture)

    # default state labels
    cell_type_labels = [str(ct) for ct in cell_type_labels]
    if cell_state_labels is None:
        cell_state_labels = cell_type_labels
    else:
        cell_state_labels = [str(cs) for cs in cell_state_labels]

    if len(cell_type_labels) != len(cell_state_labels):
        raise ValueError("cell_type_labels and cell_state_labels lengths do not match")
    if len(cell_type_labels) != reference.shape[0]:
        raise ValueError("cell_type_labels length does not match reference rows")

    # ensure mixture is 2-D
    if mixture.ndim == 1:
        mixture = mixture[np.newaxis, :]
        mixture_gene_names = list(mixture_gene_names)

    # auto sample names
    if sample_names is None:
        sample_names = [f"mixture-{i + 1}" for i in range(mixture.shape[0])]
    else:
        sample_names = list(sample_names)

    # validate state→type mapping is injective (each state belongs to one type)
    state_to_type: dict[str, str] = {}
    for ct, cs in zip(cell_type_labels, cell_state_labels):
        if cs in state_to_type and state_to_type[cs] != ct:
            raise ValueError(f"Cell state '{cs}' belongs to multiple cell types")
        state_to_type[cs] = ct

    if len(set(cell_type_labels)) > len(set(cell_state_labels)):
        raise ValueError("More cell types than cell states")

    # validate inputs
    validate_input(reference, "reference")
    validate_input(mixture, "mixture")

    # Compute bulk outlier mask without copying mixture yet; combine with gene
    # intersection below so mixture is column-sliced once.
    mix_keep = _bulk_outlier_keep_mask(mixture, outlier_cut, outlier_fraction)
    mix_keep_idx = np.flatnonzero(mix_keep)
    mixture_gene_names_t = tuple(mixture_gene_names[i] for i in mix_keep_idx)

    # Collapse reference M -> K_states BEFORE gene slicing so large scRNA-seq
    # atlases never pay a full (M, G) column-slice copy. Exact because all
    # cell_state_labels are non-None strings and reference >= 0 (validated above).
    print("Collapsing reference by cell state and cell type...")
    ref_cs_all, cs_names = collapse(reference, cell_state_labels)

    # remove all-zero genes from reference
    ref_gene_names_arr = np.array(list(ref_gene_names), dtype=object)
    nonzero_genes = ref_cs_all.sum(axis=0) > 0
    ref_gene_names_arr = ref_gene_names_arr[nonzero_genes]
    nonzero_ref_idx = np.flatnonzero(nonzero_genes)

    # intersect genes
    ref_set = set(ref_gene_names_arr.tolist())
    mix_set = set(mixture_gene_names_t)
    shared = sorted(ref_set & mix_set)  # sorted for determinism
    if len(shared) == 0:
        raise ValueError("No shared genes between reference and mixture")
    if len(shared) < 100:
        warnings.warn(
            f"Only {len(shared)} genes shared between reference and mixture; "
            "check gene name format.",
            stacklevel=2,
        )
    print(f"Aligning reference and mixture on {len(shared)} shared genes...")

    ref_gene_to_idx = {g: int(nonzero_ref_idx[i]) for i, g in enumerate(ref_gene_names_arr)}
    mix_gene_to_idx = {g: int(mix_keep_idx[i]) for i, g in enumerate(mixture_gene_names_t)}
    ref_cols = [ref_gene_to_idx[g] for g in shared]
    mix_cols = [mix_gene_to_idx[g] for g in shared]

    ref_cs = np.ascontiguousarray(ref_cs_all[:, ref_cols])
    mixture = mixture[:, mix_cols]
    gene_names_shared = tuple(shared)

    # Derive cell types by summing collapsed states
    # (exact because state -> type is injective, validated above).
    ct_names_list = list(dict.fromkeys(cell_type_labels))
    ct_names = tuple(ct_names_list)
    cs_to_idx = {cs: i for i, cs in enumerate(cs_names)}
    states_by_ct: dict[str, list[str]] = {ct: [] for ct in ct_names}
    for cs, ct in state_to_type.items():
        states_by_ct[ct].append(cs)
    map_dict: dict[str, tuple[str, ...]] = {
        ct: tuple(sorted(states_by_ct[ct])) for ct in ct_names
    }
    ref_ct = np.empty((len(ct_names), ref_cs.shape[1]), dtype=np.float64)
    for t, ct in enumerate(ct_names):
        ref_ct[t] = ref_cs[[cs_to_idx[s] for s in states_by_ct[ct]]].sum(axis=0)

    # normalize
    print("Normalizing reference...")
    ref_cs = norm_to_one(ref_cs, pseudo_min)
    ref_ct = norm_to_one(ref_ct, pseudo_min)

    return Prism(
        phi_cell_state=RefPhi(
            phi=ref_cs,
            cell_names=cs_names,
            gene_names=gene_names_shared,
            pseudo_min=pseudo_min,
        ),
        phi_cell_type=RefPhi(
            phi=ref_ct,
            cell_names=ct_names,
            gene_names=gene_names_shared,
            pseudo_min=pseudo_min,
        ),
        map=map_dict,
        key=key,
        mixture=mixture,
        sample_names=tuple(sample_names),
    )
