from __future__ import annotations

import warnings
from collections.abc import Sequence

import numba
import numpy as np
import scipy.sparse


@numba.njit(cache=True)
def _collapse_csr_nb(
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    row_group: np.ndarray,
    n_groups: int,
    n_cols: int,
) -> np.ndarray:
    """Sum CSR rows by group directly into float64 ``(n_groups, n_cols)``.

    Avoids copying ``data`` to float64 for float32/int32 scRNA-seq matrices and
    avoids allocating a sparse indicator matrix.
    """
    out = np.zeros((n_groups, n_cols), dtype=np.float64)
    n_rows = row_group.shape[0]
    for i in range(n_rows):
        grp = row_group[i]
        if grp < 0:
            continue
        start = indptr[i]
        end = indptr[i + 1]
        for p in range(start, end):
            out[grp, indices[p]] += float(data[p])
    return out


def norm_to_one(ref: np.ndarray, pseudo_min: float) -> np.ndarray:
    """Normalize ref (K, G) so each row sums to 1, replacing zeros with pseudo_min.

    Rows where every gene has non-zero expression are normalized without pseudo_min
    (plain division by row sum), matching the R reference implementation.
    All-zero rows fall back to the uniform distribution ``1 / G`` instead of ``NaN``.
    """
    G = ref.shape[1]
    if pseudo_min < 0.0 or pseudo_min * G >= 1.0:
        raise ValueError(
            f"pseudo_min={pseudo_min} must be non-negative with pseudo_min * G < 1 (G={G})"
        )
    row_sums = ref.sum(axis=1, keepdims=True)
    zero_rows = row_sums[:, 0] <= 0.0
    safe_sums = np.where(row_sums > 0.0, row_sums, 1.0)
    phi = ref / safe_sums * (1.0 - pseudo_min * G) + pseudo_min

    all_positive = (ref.min(axis=1) > 0) & (~zero_rows)
    if all_positive.any():
        phi[all_positive] = ref[all_positive] / safe_sums[all_positive]
    if zero_rows.any():
        phi[zero_rows] = 1.0 / G

    return phi


def collapse(
    ref: np.ndarray | scipy.sparse.spmatrix,
    labels: Sequence[str | None],
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Sum rows of ref (M, G) within each label group, returning (K, G) and label order.

    None entries in labels are excluded with a warning. Label order in the output
    follows first-occurrence order of the input, matching R's unique() behaviour.
    Accepts dense arrays or scipy sparse matrices without densifying ``(M, G)``.
    """
    valid_indices: list[int] = []
    valid_labels: list[str] = []
    label_to_group: dict[str, int] = {}
    group_indices: list[int] = []
    for idx, lbl in enumerate(labels):
        if lbl is None:
            continue
        lbl_str = str(lbl)
        grp = label_to_group.get(lbl_str)
        if grp is None:
            grp = len(label_to_group)
            label_to_group[lbl_str] = grp
            valid_labels.append(lbl_str)
        valid_indices.append(idx)
        group_indices.append(grp)

    n_dropped = len(labels) - len(valid_indices)
    if n_dropped > 0:
        warnings.warn(
            f"NA found in cell type/state labels. {n_dropped} cells excluded.",
            stacklevel=2,
        )

    n_groups = len(valid_labels)
    n_rows = ref.shape[0]
    if scipy.sparse.isspmatrix_csr(ref):
        row_group = np.full(n_rows, -1, dtype=np.int64)
        for row_i, grp_i in zip(valid_indices, group_indices):
            row_group[row_i] = grp_i
        collapsed = _collapse_csr_nb(
            ref.indptr, ref.indices, ref.data, row_group, n_groups, ref.shape[1]
        )
        return collapsed, tuple(valid_labels)
    # Sparse (K, M) indicator multiply sums every group in a single C/SpMM pass
    # with zero row-slice copies and without densifying a sparse reference.
    indicator = scipy.sparse.csr_matrix(
        (
            np.ones(len(valid_indices), dtype=np.float64),
            (np.asarray(group_indices, dtype=np.int64), np.asarray(valid_indices, dtype=np.int64)),
        ),
        shape=(n_groups, n_rows),
    )
    collapsed_raw = indicator @ ref
    if scipy.sparse.issparse(collapsed_raw):
        collapsed = np.asarray(collapsed_raw.toarray(), dtype=np.float64)
    else:
        collapsed = np.asarray(collapsed_raw, dtype=np.float64)
    return collapsed, tuple(valid_labels)


def validate_input(
    arr: np.ndarray | scipy.sparse.spmatrix,
    name: str = "input",
) -> None:
    """Warn on likely-normalized or log-transformed input; raise on invalid values."""
    if not isinstance(arr, (np.ndarray, scipy.sparse.spmatrix)):
        raise TypeError(f"{name} must be a numpy array or scipy sparse matrix")

    # **Never densify to run three reductions.** This used to call
    # ``arr.toarray()``, which on a Visium HD 2 um mixture (10.65M spots x
    # 18,132 genes) attempts a 1,545 GB allocation purely to compute a min, a
    # max, and an isfinite -- all of which the stored values already answer.
    # Implicit zeros cannot be negative or non-finite, and for count data they
    # cannot be the maximum either unless the matrix is entirely zero, which
    # the ``size == 0`` fallback covers.
    if scipy.sparse.issparse(arr):
        values = np.asarray(arr.data).ravel()
        vmin = float(values.min()) if values.size else 0.0
        vmax = float(values.max()) if values.size else 0.0
    else:
        dense = np.asarray(arr)
        vmin = float(dense.min()) if dense.size else 0.0
        vmax = float(dense.max()) if dense.size else 0.0

    # min/max propagate NaN and +-inf in NumPy, so checking their finiteness
    # avoids allocating a full boolean array for a third pass over all entries.
    if not (np.isfinite(vmin) and np.isfinite(vmax)):
        raise ValueError(f"{name} contains NaN or infinite values.")
    if vmin < 0:
        raise ValueError(f"{name} contains negative values; expected raw counts.")

    if vmax <= 1.0:
        warnings.warn(
            f"{name} seems to be normalized (max ≤ 1); expected raw counts.", stacklevel=2
        )
    elif vmax < 20:
        warnings.warn(
            f"{name} seems log-transformed (max < 20); expected raw counts.", stacklevel=2
        )


def _bulk_outlier_keep_mask(
    mixture: np.ndarray | scipy.sparse.spmatrix,
    outlier_cut: float = 0.01,
    outlier_fraction: float = 0.1,
) -> np.ndarray:
    """Boolean mask of bulk genes passing the outlier filter (True = keep)."""
    if scipy.sparse.issparse(mixture):
        # Sparse route: ``sum(axis=1)`` yields a matrix and takes no
        # ``keepdims``, and ``mixture / row_sums`` would densify. ``multiply``
        # by the reciprocal keeps the CSR, and only stored values can exceed a
        # positive ``outlier_cut``, so the comparison stays sparse too.
        row_sums = np.asarray(mixture.sum(axis=1)).reshape(-1, 1)
        with np.errstate(divide="ignore", invalid="ignore"):
            inv = np.where(row_sums > 0, 1.0 / np.where(row_sums == 0, 1.0, row_sums), 0.0)
        norm = mixture.multiply(inv)
        over = np.asarray((norm > outlier_cut).sum(axis=0)).ravel()
        is_outlier: np.ndarray = over / mixture.shape[0] > outlier_fraction
    else:
        row_sums = mixture.sum(axis=1, keepdims=True)
        # Compare without dividing the full (N, G) matrix into a float64 copy.
        over = ((mixture > row_sums * outlier_cut) & (row_sums > 0)).sum(axis=0)
        is_outlier = over / mixture.shape[0] > outlier_fraction
    n_outliers = int(is_outlier.sum())
    print(f"Number of outlier genes filtered from mixture = {n_outliers}")
    return ~is_outlier


def filter_bulk_outlier(
    mixture: np.ndarray,
    gene_names: tuple[str, ...],
    outlier_cut: float = 0.01,
    outlier_fraction: float = 0.1,
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Remove genes where expression fraction > outlier_cut in > outlier_fraction of samples."""
    keep = _bulk_outlier_keep_mask(mixture, outlier_cut, outlier_fraction)
    kept_genes = tuple(g for g, k in zip(gene_names, keep) if k)
    return mixture[:, keep], kept_genes
