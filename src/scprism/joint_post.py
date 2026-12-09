"""Utilities operating on JointPost objects."""

from __future__ import annotations

import numba
import numpy as np
from numba import prange

from ._threading import set_numba_threads
from .sampler._allocation import _parallel_is_safe
from .types import JointPost


# Deliberately serial. merge_k runs for every method and backend, including the
# Torch ones, and Numba's OpenMP threading layer segfaults when a parallel
# region runs in a process that has also loaded Torch (reproduced here in
# tests/test_benchmark_backends.py; see docs/testing_and_benchmarking.md on
# NUMBA_THREADING_LAYER=workqueue). A serial pass already gets 9.6x of the 37x
# that prange would (0.95 s -> 0.10 s vs 0.02 s at N=169, G=16145, K=73), which
# is not worth putting a crash on the shared path.
@numba.njit(cache=True)
def _merge_z_nb(
    Z: np.ndarray,
    state_order: np.ndarray,
    type_start: np.ndarray,
    n_types: int,
) -> np.ndarray:
    """Sum Z over the cell states of each cell type in one pass (serial)."""
    N, G, _ = Z.shape
    out = np.empty((N, G, n_types))
    for n in range(N):
        for g in range(G):
            for t in range(n_types):
                acc = 0.0
                for p in range(type_start[t], type_start[t + 1]):
                    acc += Z[n, g, state_order[p]]
                out[n, g, t] = acc
    return out


@numba.njit(parallel=True, cache=True)
def _merge_z_parallel_nb(
    Z: np.ndarray,
    state_order: np.ndarray,
    type_start: np.ndarray,
    n_types: int,
) -> np.ndarray:
    """Parallel twin of ``_merge_z_nb``; dispatched only when ``_parallel_is_safe()``."""
    N, G, _ = Z.shape
    out = np.empty((N, G, n_types))
    for n in prange(N):
        for g in range(G):
            for t in range(n_types):
                acc = 0.0
                for p in range(type_start[t], type_start[t + 1]):
                    acc += Z[n, g, state_order[p]]
                out[n, g, t] = acc
    return out


def merge_plan(
    cell_names: tuple[str, ...],
    map: dict[str, tuple[str, ...]],
) -> "tuple[np.ndarray, np.ndarray, tuple[str, ...]]":
    """Describe the cell-state -> cell-type collapse as flat index arrays.

    Returns ``(state_order, type_start, cell_types)``: ``state_order`` lists
    state indices into ``cell_names`` grouped by cell type, ``type_start`` gives
    each type's slice bounds into it, and ``cell_types`` is the resulting
    component order -- the flat form ``_merge_z_nb`` consumes.
    """
    state_to_idx = {name: i for i, name in enumerate(cell_names)}
    cell_types = tuple(map.keys())
    state_order: list[int] = []
    type_start = np.zeros(len(cell_types) + 1, dtype=np.int64)
    for k, cell_type in enumerate(cell_types):
        state_order.extend(state_to_idx[s] for s in map[cell_type])
        type_start[k + 1] = len(state_order)
    return np.asarray(state_order, dtype=np.int64), type_start, cell_types


def merge_k(
    joint_post: JointPost,
    map: dict[str, tuple[str, ...]],
    Z_merged: "np.ndarray | None" = None,
    Z_gt: "np.ndarray | None" = None,
    Z_ng_mal: "np.ndarray | None" = None,
    Z_ng_mal_idx: int = -1,
    n_jobs: int = 1,
) -> JointPost:
    """Collapse cell states → cell types by summing Z and theta.

    Matches R's mergeK: Z and theta are summed over the cell states belonging to
    each cell type. theta_cv is not re-computed (zeros, same as R leaving it NA).

    Parameters
    ----------
    joint_post:
        Output of initial Gibbs over cell states. Z is (N, G, K_state).
    map:
        Ordered dict cell_type → (cell_state, ...) from Prism.map.
    Z_merged:
        An already-summed (N, G, K_type) block, when the caller built one
        directly rather than going through a cell-state Z -- see
        ``sampler._allocation.expected_z_merged``. In that case
        ``joint_post.Z`` may be ``None``. Omit it to sum here.
    Z_gt, Z_ng_mal:
        Sufficient statistics carried in place of the block entirely -- see
        ``sampler._allocation.expected_z_stats``. Pass these with
        ``Z_merged=None`` and ``joint_post.Z=None`` to get a cell-type
        posterior that never materializes ``(N, G, K_type)``.

    Returns
    -------
    New JointPost with Z (N, G, K_type) and theta (N, K_type).
    """
    state_order, type_start, cell_types_tuple = merge_plan(joint_post.cell_names, map)
    cell_types = list(cell_types_tuple)
    K_merged = len(cell_types)
    N = joint_post.theta.shape[0]

    theta_merged = np.zeros((N, K_merged))
    for k in range(K_merged):
        idxs = state_order[type_start[k] : type_start[k + 1]]
        theta_merged[:, k] = joint_post.theta[:, idxs].sum(axis=1)

    if Z_merged is None and Z_gt is None:
        Z_arr = np.ascontiguousarray(joint_post.require_Z())
        if n_jobs > 1 and _parallel_is_safe():
            set_numba_threads(min(n_jobs, Z_arr.shape[0]))
            numba.set_parallel_chunksize(1)
            Z_merged = _merge_z_parallel_nb(Z_arr, state_order, type_start, K_merged)
        else:
            Z_merged = _merge_z_nb(Z_arr, state_order, type_start, K_merged)

    return JointPost(
        Z=Z_merged,
        theta=theta_merged,
        theta_cv=np.zeros((N, K_merged)),
        constant=joint_post.constant,
        sample_names=joint_post.sample_names,
        gene_names=joint_post.gene_names,
        cell_names=tuple(cell_types),
        Z_gt=Z_gt,
        Z_ng_mal=Z_ng_mal,
        Z_ng_mal_idx=Z_ng_mal_idx,
    )
