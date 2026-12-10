"""User-facing result extraction helpers."""

from __future__ import annotations

import math
import warnings
from collections import OrderedDict
from collections.abc import Sequence

import numba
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
    try:
        k = joint_post.cell_names.index(cell_name)
    except ValueError as exc:
        known = ", ".join(joint_post.cell_names)
        raise KeyError(f"unknown cell_name {cell_name!r}; expected one of: {known}") from exc

    Z = joint_post.Z
    if Z is None and level == "type":
        if joint_post.Z_ng_mal is not None and k == joint_post.Z_ng_mal_idx:
            return pd.DataFrame(
                joint_post.Z_ng_mal.copy(),
                index=joint_post.sample_names,
                columns=joint_post.gene_names,
            )
        # run_prism keeps only the statistics update_reference reads, so the
        # cell-type block is rebuilt on demand -- see rebuild_cell_type_z.
        from .run_prism import rebuild_cell_type_z

        opt_opts = scp_result.control_param.get("optimization_options")
        rebuild_jobs = int(opt_opts.get("n_jobs", 1)) if isinstance(opt_opts, dict) else 1
        try:
            # Only the requested type: the full block is (N, G, T) and this
            # needs one slice of it.
            Z = rebuild_cell_type_z(
                scp_result, cell_names=(cell_name,), n_jobs=max(1, rebuild_jobs)
            )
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

    return pd.DataFrame(
        # A rebuild covers only the requested type, so it is already the slice.
        Z[:, :, 0] if Z.shape[2] == 1 and joint_post.Z is None else Z[:, :, k],
        index=joint_post.sample_names,
        columns=joint_post.gene_names,
    )


@numba.njit(cache=True)
def _state_log_stats_csr_nb(
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    row_state: np.ndarray,
    inv_scale: np.ndarray,
    pseudo_count: float,
    state_counts: np.ndarray,
    n_genes: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-state mean and sample variance of ``log2(c * inv_scale + pc) - log2(pc)`` on CSR.

    Since ``c == 0`` maps to exactly ``0.0``, runs Welford's online variance over
    stored nonzeros only and combines with the implicit zeros via Chan's formula,
    avoiding both ``(M, G)`` densification and catastrophic cancellation.
    """
    n_states = state_counts.shape[0]
    nnz_sg = np.zeros((n_states, n_genes), dtype=np.int64)
    mean_nz = np.zeros((n_states, n_genes), dtype=np.float64)
    m2_nz = np.zeros((n_states, n_genes), dtype=np.float64)
    log2_pc = math.log2(pseudo_count)

    n_rows = row_state.shape[0]
    for i in range(n_rows):
        s = row_state[i]
        scale_i = inv_scale[i]
        start = indptr[i]
        end = indptr[i + 1]
        for p in range(start, end):
            c = float(data[p])
            if c == 0.0:
                continue
            g = indices[p]
            val = math.log2(c * scale_i + pseudo_count) - log2_pc
            cnt = nnz_sg[s, g] + 1
            nnz_sg[s, g] = cnt
            delta = val - mean_nz[s, g]
            mean_nz[s, g] += delta / cnt
            m2_nz[s, g] += delta * (val - mean_nz[s, g])

    means = np.zeros((n_states, n_genes), dtype=np.float64)
    variances = np.zeros((n_states, n_genes), dtype=np.float64)
    for s in range(n_states):
        n_s = state_counts[s]
        if n_s <= 0:
            continue
        inv_n = 1.0 / n_s
        for g in range(n_genes):
            n1 = nnz_sg[s, g]
            if n1 == 0:
                continue
            m1 = mean_nz[s, g]
            means[s, g] = m1 * (n1 * inv_n)
            if n_s >= 2:
                n0 = n_s - n1
                m2_tot = m2_nz[s, g] + (m1 * m1) * (n1 * n0 * inv_n)
                variances[s, g] = m2_tot / (n_s - 1)
    return means, variances


def _validate_count_matrix(
    sc_dat: np.ndarray | scipy.sparse.spmatrix,
) -> tuple[np.ndarray | scipy.sparse.csr_matrix, bool]:
    """Validate sc_dat without densifying sparse inputs."""
    if scipy.sparse.issparse(sc_dat):
        csr = sc_dat if scipy.sparse.isspmatrix_csr(sc_dat) else sc_dat.tocsr()
        if csr.ndim != 2:
            raise ValueError("sc_dat must be a 2-D cell-by-gene matrix")
        vals = np.asarray(csr.data).ravel()
        if vals.size:
            vmin = float(vals.min())
            vmax = float(vals.max())
            if not (np.isfinite(vmin) and np.isfinite(vmax)):
                raise ValueError("sc_dat contains NaN or infinite values")
            if vmin < 0.0:
                raise ValueError("sc_dat contains negative values")
        return csr, True
    arr = np.asarray(sc_dat, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("sc_dat must be a 2-D cell-by-gene matrix")
    if arr.size:
        vmin = float(arr.min())
        vmax = float(arr.max())
        if not (np.isfinite(vmin) and np.isfinite(vmax)):
            raise ValueError("sc_dat contains NaN or infinite values")
        if vmin < 0.0:
            raise ValueError("sc_dat contains negative values")
    return arr, False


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
    counts, is_sparse = _validate_count_matrix(sc_dat)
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

    if is_sparse:
        lib_size = np.asarray(counts.sum(axis=1), dtype=np.float64).ravel()
    else:
        lib_size = counts.sum(axis=1)
    median_lib_size = float(np.median(lib_size))
    if (lib_size <= 0.0).any() or median_lib_size <= 0.0:
        raise ValueError("all cells must have positive library sizes")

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
    state_list = list(state_to_type)
    state_to_idx = {state: idx for idx, state in enumerate(state_list)}
    state_stats: dict[str, tuple[np.ndarray, np.ndarray, int]] = {}
    if is_sparse:
        assert scipy.sparse.isspmatrix_csr(counts)
        row_state = np.array([state_to_idx[s] for s in cell_states], dtype=np.int64)
        state_counts = np.bincount(row_state, minlength=len(state_list)).astype(np.int64)
        inv_scale = np.ascontiguousarray(median_lib_size / lib_size, dtype=np.float64)
        means, variances = _state_log_stats_csr_nb(
            counts.indptr,
            counts.indices,
            counts.data,
            row_state,
            inv_scale,
            float(pseudo_count),
            state_counts,
            n_genes,
        )
        for idx, state in enumerate(state_list):
            state_stats[state] = (means[idx], variances[idx], int(state_counts[idx]))
        valid_comparator_states = {
            state
            for idx, state in enumerate(state_list)
            if int(state_counts[idx]) >= cell_count_cutoff
        }
    else:
        assert isinstance(counts, np.ndarray)
        # In-place log transform halves peak host memory vs separate normalized + log_expr.
        log_expr = counts / (lib_size / median_lib_size)[:, np.newaxis]
        log_expr += pseudo_count
        np.log2(log_expr, out=log_expr)
        log_expr -= math.log2(pseudo_count)

        rows_by_state: dict[str, list[int]] = {state: [] for state in state_list}
        for row_idx, state in enumerate(cell_states):
            rows_by_state[state].append(row_idx)
        for state, row_idxs in rows_by_state.items():
            block = log_expr[row_idxs]
            n_s = block.shape[0]
            mean_s = block.mean(axis=0)
            var_s = (
                block.var(axis=0, ddof=1) if n_s >= 2 else np.zeros(n_genes, dtype=np.float64)
            )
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
