"""User-facing result extraction helpers."""

from __future__ import annotations

import warnings
from collections import OrderedDict
from collections.abc import Sequence

import numpy as np
import pandas as pd
import scipy.sparse
from scipy import stats

from .types import JointPost, SCPrism, ThetaPost


def _theta_frame(theta_post: ThetaPost) -> pd.DataFrame:
    return pd.DataFrame(
        theta_post.theta,
        index=theta_post.sample_names,
        columns=theta_post.cell_names,
    )


def _joint_theta_frame(joint_post: JointPost) -> pd.DataFrame:
    return pd.DataFrame(
        joint_post.theta,
        index=joint_post.sample_names,
        columns=joint_post.cell_names,
    )


def get_fraction(
    scp_result: SCPrism,
    which_theta: str = "final",
    state_or_type: str = "type",
) -> pd.DataFrame:
    """Extract posterior mean cell fractions as a labeled DataFrame.

    Parameters
    ----------
    scp_result:
        Output from ``run_prism()``.
    which_theta:
        ``"final"`` for the final theta-only posterior, or ``"initial"`` /
        ``"first"`` for the initial joint posterior.
    state_or_type:
        ``"state"`` or ``"type"``. Final theta is only available at cell-type
        resolution; requesting final state-level output warns and returns final
        cell-type fractions, matching BayesPrism's R accessor.
    """
    which = which_theta.strip().lower()
    level = state_or_type.strip().lower()
    if which not in {"initial", "first", "final"}:
        raise ValueError("which_theta must be 'initial', 'first', or 'final'")
    if level not in {"state", "type"}:
        raise ValueError("state_or_type must be 'state' or 'type'")

    if which in {"initial", "first"}:
        if level == "state":
            return _joint_theta_frame(scp_result.posterior_initial_cell_state)
        return _joint_theta_frame(scp_result.posterior_initial_cell_type)

    if scp_result.posterior_theta_f is None:
        raise ValueError("scprism result has no final theta; run_prism(..., update_gibbs=True).")
    if level == "state":
        warnings.warn(
            "Final theta is only available at cell-type resolution; returning cell-type info.",
            RuntimeWarning,
            stacklevel=2,
        )
    return _theta_frame(scp_result.posterior_theta_f)


def get_exp(
    scp_result: SCPrism,
    cell_name: str,
    state_or_type: str = "type",
) -> pd.DataFrame:
    """Extract posterior mean sample-specific expression for one cell state/type.

    The returned DataFrame is shaped samples × genes and is always taken from
    the initial joint posterior, because final theta-only passes do not produce
    gene-level allocations.
    """
    level = state_or_type.strip().lower()
    if level not in {"state", "type"}:
        raise ValueError("state_or_type must be 'state' or 'type'")

    joint_post = (
        scp_result.posterior_initial_cell_state
        if level == "state"
        else scp_result.posterior_initial_cell_type
    )
    Z = joint_post.Z
    if Z is None and level == "type":
        # run_prism keeps only the statistics update_reference reads, so the
        # cell-type block is rebuilt on demand -- see rebuild_cell_type_z.
        from .run_prism import rebuild_cell_type_z

        try:
            # Only the requested type: the full block is (N, G, T) and this
            # needs one slice of it.
            Z = rebuild_cell_type_z(scp_result, cell_names=(cell_name,))
        except ValueError as exc:
            raise ValueError(
                "this result has no cell-type posterior Z and it cannot be rebuilt "
                f"for this method: {exc}"
            ) from exc
    if Z is None:
        raise ValueError(
            f"this result has no {level}-level posterior Z, so per-{level} expression "
            "is unavailable. Re-run with run_prism(..., keep_cell_state_z=True) -- it "
            "is off by default because that array is the largest object the pipeline "
            "produces and nothing else reads it. Cell-state *fractions* are always "
            'available via get_fraction(..., state_or_type="state").'
        )
    try:
        k = joint_post.cell_names.index(cell_name)
    except ValueError as exc:
        known = ", ".join(joint_post.cell_names)
        raise KeyError(f"unknown cell_name {cell_name!r}; expected one of: {known}") from exc

    return pd.DataFrame(
        # A rebuild covers only the requested type, so it is already the slice.
        Z[:, :, 0] if Z.shape[2] == 1 and joint_post.Z is None else Z[:, :, k],
        index=joint_post.sample_names,
        columns=joint_post.gene_names,
    )


def _as_count_matrix(sc_dat: np.ndarray | scipy.sparse.spmatrix) -> np.ndarray:
    if scipy.sparse.issparse(sc_dat):
        sc_dat = sc_dat.toarray()
    arr = np.asarray(sc_dat, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("sc_dat must be a 2-D cell-by-gene matrix")
    if not np.isfinite(arr).all():
        raise ValueError("sc_dat contains NaN or infinite values")
    if (arr < 0).any():
        raise ValueError("sc_dat contains negative values")
    return arr


def _labels(values: Sequence[str], name: str, expected_len: int) -> tuple[str, ...]:
    labels = tuple(str(v) for v in values)
    if len(labels) != expected_len:
        raise ValueError(f"{name} length {len(labels)} does not match sc_dat rows {expected_len}")
    return labels


def _gene_names(gene_names: Sequence[str] | None, n_genes: int) -> tuple[str, ...]:
    if gene_names is None:
        return tuple(f"gene-{i + 1}" for i in range(n_genes))
    names = tuple(str(g) for g in gene_names)
    if len(names) != n_genes:
        raise ValueError(f"gene_names length {len(names)} does not match sc_dat columns {n_genes}")
    return names


def _ordered_unique(values: Sequence[str]) -> tuple[str, ...]:
    return tuple(OrderedDict.fromkeys(values))


def _one_sided_welch_from_stats(
    mean1: np.ndarray,
    var1: np.ndarray,
    n1: int,
    mean2: np.ndarray,
    var2: np.ndarray,
    n2: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Closed-form one-sided Welch's t-test from precomputed per-state summary stats."""
    lfc = mean1 - mean2
    if n1 < 2 or n2 < 2:
        return np.ones(mean1.shape[0], dtype=np.float64), lfc

    vn1 = var1 / n1
    vn2 = var2 / n2
    se2 = vn1 + vn2
    with np.errstate(divide="ignore", invalid="ignore"):
        t_stat = lfc / np.sqrt(se2)
        df = (se2 * se2) / ((vn1 * vn1) / (n1 - 1) + (vn2 * vn2) / (n2 - 1))
        pvals = np.asarray(stats.t.sf(t_stat, df), dtype=np.float64)
    nan = ~np.isfinite(pvals)
    if nan.any():
        pvals[nan] = np.where(lfc[nan] > 0.0, 0.0, 1.0)
    return np.clip(pvals, 0.0, 1.0), lfc


def get_exp_stat(
    sc_dat: np.ndarray | scipy.sparse.spmatrix,
    cell_type_labels: Sequence[str],
    cell_state_labels: Sequence[str] | None = None,
    gene_names: Sequence[str] | None = None,
    pseudo_count: float = 0.1,
    cell_count_cutoff: int = 50,
) -> dict[str, pd.DataFrame]:
    """Compute BayesPrism-style marker statistics for reference cells.

    Returns one DataFrame per cell type with ``pval_up_min`` and ``min_lfc``
    columns. The output is designed to be consumed directly by
    ``select_marker()``.
    """
    counts = _as_count_matrix(sc_dat)
    n_cells, n_genes = counts.shape
    cell_types = _labels(cell_type_labels, "cell_type_labels", n_cells)
    cell_states = (
        cell_types
        if cell_state_labels is None
        else _labels(cell_state_labels, "cell_state_labels", n_cells)
    )
    genes = _gene_names(gene_names, n_genes)

    if pseudo_count <= 0.0:
        raise ValueError("pseudo_count must be positive")
    if cell_count_cutoff < 1:
        raise ValueError("cell_count_cutoff must be at least 1")

    lib_size = counts.sum(axis=1)
    median_lib_size = float(np.median(lib_size))
    if (lib_size <= 0.0).any() or median_lib_size <= 0.0:
        raise ValueError("all cells must have positive library sizes")

    normalized = counts / (lib_size / median_lib_size)[:, np.newaxis]
    log_expr = np.log2(normalized + pseudo_count) - np.log2(pseudo_count)

    state_to_type: dict[str, str] = {}
    for ct, state in zip(cell_types, cell_states):
        prior = state_to_type.setdefault(state, ct)
        if prior != ct:
            raise ValueError(f"cell state {state!r} maps to multiple cell types")

    states_by_type: dict[str, list[str]] = {ct: [] for ct in _ordered_unique(cell_types)}
    for state, ct in state_to_type.items():
        states_by_type[ct].append(state)

    # Group cell row indices by state once and precompute per-state (mean, var, n)
    # instead of re-slicing log_expr inside the O(K_states^2) pairwise loop.
    rows_by_state: dict[str, list[int]] = {state: [] for state in state_to_type}
    for row_idx, state in enumerate(cell_states):
        rows_by_state[state].append(row_idx)

    state_stats: dict[str, tuple[np.ndarray, np.ndarray, int]] = {}
    for state, row_idxs in rows_by_state.items():
        block = log_expr[row_idxs]
        n_s = block.shape[0]
        mean_s = block.mean(axis=0)
        var_s = block.var(axis=0, ddof=1) if n_s >= 2 else np.zeros(n_genes, dtype=np.float64)
        state_stats[state] = (mean_s, var_s, n_s)

    valid_comparator_states = {
        state for state, row_idxs in rows_by_state.items() if len(row_idxs) >= cell_count_cutoff
    }

    output: dict[str, pd.DataFrame] = {}
    for ct, target_states in states_by_type.items():
        target_pvals: list[np.ndarray] = []
        target_lfcs: list[np.ndarray] = []

        comparator_states = [
            state for state in valid_comparator_states if state_to_type[state] != ct
        ]
        if not comparator_states:
            warnings.warn(
                f"No valid comparator cell states for cell type {ct!r}; "
                "returning conservative stats.",
                RuntimeWarning,
                stacklevel=2,
            )

        for target_state in target_states:
            m1, v1, n1 = state_stats[target_state]
            pvals_by_comparison: list[np.ndarray] = []
            lfcs_by_comparison: list[np.ndarray] = []
            for comparator_state in comparator_states:
                m2, v2, n2 = state_stats[comparator_state]
                pvals, lfc = _one_sided_welch_from_stats(m1, v1, n1, m2, v2, n2)
                pvals_by_comparison.append(pvals)
                lfcs_by_comparison.append(lfc)

            if pvals_by_comparison:
                target_pvals.append(np.maximum.reduce(pvals_by_comparison))
                target_lfcs.append(np.minimum.reduce(lfcs_by_comparison))

        if target_pvals:
            pval_up_min = np.minimum.reduce(target_pvals)
            min_lfc = np.maximum.reduce(target_lfcs)
        else:
            pval_up_min = np.ones(n_genes, dtype=np.float64)
            min_lfc = np.zeros(n_genes, dtype=np.float64)

        output[ct] = pd.DataFrame(
            {"pval_up_min": pval_up_min, "min_lfc": min_lfc},
            index=genes,
        )

    return output
