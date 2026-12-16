"""Expected-allocation helpers for deterministic deconvolution.

Every sample splits its bulk counts across components via::

    Z[g, k] = X[g] * phi[k, g] * theta[k] / sum_k' phi[k', g] * theta[k']

The merged variant sums directly into cell types during construction so the
full ``(N, G, K_state)`` block is never allocated.
"""

from __future__ import annotations

import os
import sys

import numba
import numpy as np
from numba import prange

from .._threading import set_numba_threads
from .protocol import as_sorted_csr


@numba.njit(cache=True)
def _expected_z_into_nb(
    X_n: np.ndarray,
    phi_gk: np.ndarray,
    theta: np.ndarray,
    out: np.ndarray,
) -> None:
    """Write one sample's expected allocations into ``out`` (G, K).

    Writes into a caller-owned slice instead of returning a fresh array so the
    batch kernels can allocate their (N, G, K) block with ``np.empty`` rather
    than ``np.zeros``: a large ``np.zeros`` inside a ``parallel=True`` region
    costs ~30x the fill itself (measured 15.4 s -> 0.5 s for N=40, G=16145,
    K=73, and ~80x fewer page faults). That makes this function responsible
    for every element of ``out``, including the zeros the ``denom <= 0`` case
    previously inherited from ``np.zeros``.
    """
    G, K = phi_gk.shape
    pt = np.empty(K)
    for g in range(G):
        x_g = X_n[g]
        if x_g == 0.0:
            for k in range(K):
                out[g, k] = 0.0
            continue
        denom = 0.0
        for k in range(K):
            v = phi_gk[g, k] * theta[k]
            pt[k] = v
            denom += v
        if denom <= 0.0:
            for k in range(K):
                out[g, k] = 0.0
            continue
        scale = x_g / denom
        for k in range(K):
            out[g, k] = scale * pt[k]


@numba.njit(cache=True)
def _expected_z_merged_into_nb(
    X_n: np.ndarray,
    phi_gk: np.ndarray,
    theta: np.ndarray,
    state_order: np.ndarray,
    type_start: np.ndarray,
    out: np.ndarray,
) -> None:
    """``_expected_z_into_nb``, summed per cell type: ``out`` is (G, n_types).

    ``state_order``/``type_start`` come from ``joint_post.merge_plan``, so each
    type's components are accumulated in ``map[cell_type]`` order -- the same
    order the host-side ``_merge_z_nb`` uses.

    Caches each gene's ``phi_gk[g, k] * theta[k]`` in an L1-resident ``(K,)``
    scratch vector so ``phi_gk`` is read once per gene instead of twice,
    keeping the exact same ``denom`` and per-type accumulation order (bitwise
    identical to the two-read version).
    """
    G, K = phi_gk.shape
    n_types = type_start.shape[0] - 1
    pt = np.empty(K)
    for g in range(G):
        x_g = X_n[g]
        if x_g == 0.0:
            for t in range(n_types):
                out[g, t] = 0.0
            continue
        denom = 0.0
        for k in range(K):
            v = phi_gk[g, k] * theta[k]
            pt[k] = v
            denom += v
        if denom <= 0.0:
            for t in range(n_types):
                out[g, t] = 0.0
            continue
        scale = x_g / denom
        for t in range(n_types):
            acc = 0.0
            for p in range(type_start[t], type_start[t + 1]):
                acc += pt[state_order[p]]
            out[g, t] = scale * acc


@numba.njit(cache=True)
def _expected_z_stats_sample_nb(
    X_n: np.ndarray,
    phi_gk: np.ndarray,
    theta: np.ndarray,
    state_order: np.ndarray,
    type_start: np.ndarray,
    mal_idx: int,
    Z_gt_acc: np.ndarray,
    Z_ng_mal_n: np.ndarray,
    pt: np.ndarray,
) -> None:
    """Accumulate one sample's cell-type Z stats directly with no (G, T) buffer."""
    G, K = phi_gk.shape
    n_types = type_start.shape[0] - 1
    for g in range(G):
        x_g = X_n[g]
        if x_g == 0.0:
            if mal_idx >= 0:
                Z_ng_mal_n[g] = 0.0
            continue
        denom = 0.0
        for k in range(K):
            v = phi_gk[g, k] * theta[k]
            pt[k] = v
            denom += v
        if denom <= 0.0:
            if mal_idx >= 0:
                Z_ng_mal_n[g] = 0.0
            continue
        scale = x_g / denom
        for t in range(n_types):
            acc = 0.0
            for p in range(type_start[t], type_start[t + 1]):
                acc += pt[state_order[p]]
            val = scale * acc
            Z_gt_acc[g, t] += val
            if t == mal_idx:
                Z_ng_mal_n[g] = val


def _parallel_is_safe() -> bool:
    """Whether a Numba ``parallel=True`` region can run in this process.

    Numba's default OpenMP threading layer segfaults when a parallel region runs
    in a process that has also loaded PyTorch -- two OpenMP runtimes, one
    process. ``joint_post._merge_z_nb`` is deliberately serial for exactly this
    reason, and this kernel sits on the same shared path: unlike the backends'
    own batch kernels, it runs for Torch backends too.

    Confirmed directly, not inferred: ``run_prism(method="instaprism",
    backend="torch_mps", n_jobs=10)`` dies with SIGSEGV through the parallel
    kernel and completes through the serial one, while ``backend="numpy",
    n_jobs=10`` is fine either way. ``n_jobs=1`` also survives, because Numba
    then asks for a single thread and the region is degenerate -- which is why
    a default-``n_jobs`` test suite does not catch this.

    ``workqueue`` and ``tbb`` avoid OpenMP entirely, so a process running under
    either keeps full parallelism. That is the common case now that
    ``scprism._threading.pin_threading_layer`` selects ``workqueue`` at import
    whenever Torch is already loaded -- this asks Numba which layer is actually
    in force rather than reading ``NUMBA_THREADING_LAYER``, since the pin sets
    it programmatically and the environment variable would not show it.
    """
    if "torch" not in sys.modules:
        return True
    try:
        import numba

        return numba.threading_layer() in {"workqueue", "tbb"}
    except (ImportError, ValueError):
        # ValueError: no parallel region has run yet, so no layer is chosen and
        # calling one here would freeze the choice as a side effect. Assume the
        # unsafe default rather than decide it.
        return os.environ.get("NUMBA_THREADING_LAYER", "").strip().lower() in {
            "workqueue",
            "tbb",
        }


@numba.njit(cache=True)
def _expected_z_merged_batch_serial_nb(
    X: np.ndarray,
    phi_gk: np.ndarray,
    theta_NK: np.ndarray,
    state_order: np.ndarray,
    type_start: np.ndarray,
) -> np.ndarray:
    """Serial twin of ``_expected_z_merged_batch_nb`` -- see ``_parallel_is_safe``."""
    N, G = X.shape
    n_types = type_start.shape[0] - 1
    out = np.empty((N, G, n_types))
    for n in range(N):
        _expected_z_merged_into_nb(X[n], phi_gk, theta_NK[n], state_order, type_start, out[n])
    return out


@numba.njit(parallel=True, cache=True)
def _expected_z_merged_batch_nb(
    X: np.ndarray,
    phi_gk: np.ndarray,
    theta_NK: np.ndarray,
    state_order: np.ndarray,
    type_start: np.ndarray,
) -> np.ndarray:
    N, G = X.shape
    n_types = type_start.shape[0] - 1
    out = np.empty((N, G, n_types))
    for n in prange(N):
        _expected_z_merged_into_nb(X[n], phi_gk, theta_NK[n], state_order, type_start, out[n])
    return out


@numba.njit(cache=True)
def _expected_z_merged_into_csr_nb(
    indices: np.ndarray,
    data: np.ndarray,
    lo: int,
    hi: int,
    phi_gk: np.ndarray,
    theta: np.ndarray,
    state_order: np.ndarray,
    type_start: np.ndarray,
    out: np.ndarray,
    pt: np.ndarray,
) -> None:
    """CSR counterpart of ``_expected_z_merged_into_nb`` (zero-densification)."""
    K = phi_gk.shape[1]
    n_types = type_start.shape[0] - 1
    out[:, :] = 0.0
    for idx in range(lo, hi):
        x_g = data[idx]
        if x_g == 0.0:
            continue
        g = indices[idx]
        denom = 0.0
        for k in range(K):
            v = phi_gk[g, k] * theta[k]
            pt[k] = v
            denom += v
        if denom <= 0.0:
            continue
        scale = x_g / denom
        for t in range(n_types):
            acc = 0.0
            for p in range(type_start[t], type_start[t + 1]):
                acc += pt[state_order[p]]
            out[g, t] = scale * acc


@numba.njit(cache=True)
def _expected_z_stats_sample_csr_nb(
    indices: np.ndarray,
    data: np.ndarray,
    lo: int,
    hi: int,
    phi_gk: np.ndarray,
    theta: np.ndarray,
    state_order: np.ndarray,
    type_start: np.ndarray,
    mal_idx: int,
    Z_gt_acc: np.ndarray,
    Z_ng_mal_n: np.ndarray,
    pt: np.ndarray,
) -> None:
    """CSR counterpart of ``_expected_z_stats_sample_nb`` (zero-densification)."""
    K = phi_gk.shape[1]
    n_types = type_start.shape[0] - 1
    if mal_idx >= 0:
        Z_ng_mal_n[:] = 0.0
    for idx in range(lo, hi):
        x_g = data[idx]
        if x_g == 0.0:
            continue
        g = indices[idx]
        denom = 0.0
        for k in range(K):
            v = phi_gk[g, k] * theta[k]
            pt[k] = v
            denom += v
        if denom <= 0.0:
            continue
        scale = x_g / denom
        for t in range(n_types):
            acc = 0.0
            for p in range(type_start[t], type_start[t + 1]):
                acc += pt[state_order[p]]
            val = scale * acc
            Z_gt_acc[g, t] += val
            if t == mal_idx:
                Z_ng_mal_n[g] = val


@numba.njit(cache=True)
def _expected_z_batch_csr_serial_nb(
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    phi_gk: np.ndarray,
    theta_NK: np.ndarray,
) -> np.ndarray:
    """Serial CSR ``(N, G, K)`` expected allocations."""
    N = indptr.shape[0] - 1
    G, K = phi_gk.shape
    out = np.empty((N, G, K))
    pt = np.empty(K)
    for n in range(N):
        out[n, :, :] = 0.0
        th = theta_NK[n]
        for idx in range(indptr[n], indptr[n + 1]):
            x_g = data[idx]
            if x_g == 0.0:
                continue
            g = indices[idx]
            denom = 0.0
            for k in range(K):
                v = phi_gk[g, k] * th[k]
                pt[k] = v
                denom += v
            if denom <= 0.0:
                continue
            scale = x_g / denom
            for k in range(K):
                out[n, g, k] = scale * pt[k]
    return out


@numba.njit(parallel=True, cache=True)
def _expected_z_batch_csr_nb(
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    phi_gk: np.ndarray,
    theta_NK: np.ndarray,
) -> np.ndarray:
    """Parallel CSR ``(N, G, K)`` expected allocations."""
    N = indptr.shape[0] - 1
    G, K = phi_gk.shape
    out = np.empty((N, G, K))
    for n in prange(N):
        out[n, :, :] = 0.0
        pt = np.empty(K)
        th = theta_NK[n]
        for idx in range(indptr[n], indptr[n + 1]):
            x_g = data[idx]
            if x_g == 0.0:
                continue
            g = indices[idx]
            denom = 0.0
            for k in range(K):
                v = phi_gk[g, k] * th[k]
                pt[k] = v
                denom += v
            if denom <= 0.0:
                continue
            scale = x_g / denom
            for k in range(K):
                out[n, g, k] = scale * pt[k]
    return out


@numba.njit(cache=True)
def _expected_z_gt_csr_serial_nb(
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    phi_gk: np.ndarray,
    theta_NK: np.ndarray,
) -> np.ndarray:
    """Serial CSR ``Z_gt (G, K)`` accumulation without densifying ``X``."""
    N = indptr.shape[0] - 1
    G, K = phi_gk.shape
    Z_gt = np.zeros((G, K))
    pt = np.empty(K)
    for n in range(N):
        th = theta_NK[n]
        for idx in range(indptr[n], indptr[n + 1]):
            x_g = data[idx]
            if x_g == 0.0:
                continue
            g = indices[idx]
            denom = 0.0
            for k in range(K):
                v = phi_gk[g, k] * th[k]
                pt[k] = v
                denom += v
            if denom <= 0.0:
                continue
            scale = x_g / denom
            for k in range(K):
                Z_gt[g, k] += scale * pt[k]
    return Z_gt


@numba.njit(parallel=True, cache=True)
def _expected_z_gt_csr_nb(
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    phi_gk: np.ndarray,
    theta_NK: np.ndarray,
    n_workers: int,
) -> np.ndarray:
    """Parallel CSR ``Z_gt (G, K)`` accumulation using worker-local buffers."""
    N = indptr.shape[0] - 1
    G, K = phi_gk.shape
    W = n_workers if n_workers < N else N
    if W <= 0:
        return np.zeros((G, K))
    partials = np.zeros((W, G, K))
    for wid in prange(W):
        local_gt = partials[wid]
        pt = np.empty(K)
        for n in range(wid, N, W):
            th = theta_NK[n]
            for idx in range(indptr[n], indptr[n + 1]):
                x_g = data[idx]
                if x_g == 0.0:
                    continue
                g = indices[idx]
                denom = 0.0
                for k in range(K):
                    v = phi_gk[g, k] * th[k]
                    pt[k] = v
                    denom += v
                if denom <= 0.0:
                    continue
                scale = x_g / denom
                for k in range(K):
                    local_gt[g, k] += scale * pt[k]
    Z_gt = np.zeros((G, K))
    for wid in range(W):
        for g in range(G):
            for k in range(K):
                Z_gt[g, k] += partials[wid, g, k]
    return Z_gt


@numba.njit(cache=True)
def _expected_z_merged_batch_csr_serial_nb(
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    phi_gk: np.ndarray,
    theta_NK: np.ndarray,
    state_order: np.ndarray,
    type_start: np.ndarray,
) -> np.ndarray:
    N = indptr.shape[0] - 1
    G, K = phi_gk.shape
    n_types = type_start.shape[0] - 1
    out = np.empty((N, G, n_types))
    pt = np.empty(K)
    for n in range(N):
        _expected_z_merged_into_csr_nb(
            indices,
            data,
            indptr[n],
            indptr[n + 1],
            phi_gk,
            theta_NK[n],
            state_order,
            type_start,
            out[n],
            pt,
        )
    return out


@numba.njit(parallel=True, cache=True)
def _expected_z_merged_batch_csr_nb(
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    phi_gk: np.ndarray,
    theta_NK: np.ndarray,
    state_order: np.ndarray,
    type_start: np.ndarray,
) -> np.ndarray:
    N = indptr.shape[0] - 1
    G, K = phi_gk.shape
    n_types = type_start.shape[0] - 1
    out = np.empty((N, G, n_types))
    for n in prange(N):
        pt = np.empty(K)
        _expected_z_merged_into_csr_nb(
            indices,
            data,
            indptr[n],
            indptr[n + 1],
            phi_gk,
            theta_NK[n],
            state_order,
            type_start,
            out[n],
            pt,
        )
    return out


def expected_z_merged(
    X: np.ndarray,
    phi_gk: np.ndarray,
    theta_NK: np.ndarray,
    state_order: np.ndarray,
    type_start: np.ndarray,
    n_jobs: int = 1,
) -> np.ndarray:
    """Cell-type-resolution expected allocations for a whole batch: (N, G, T).

    ``phi_gk`` must already be the (G, K) reference the method allocates
    against (e.g. ``_phi_positive_gk`` for InstaPrism).
    ``theta_NK`` is whatever the method's theta pass returned, which is what
    makes driving this from ``run_all_theta_only`` exact. Accepts both dense
    arrays and scipy sparse CSR matrices without densifying sparse inputs.
    """
    theta_NK = np.asarray(theta_NK, dtype=np.float64)
    order = np.asarray(state_order, dtype=np.int64)
    starts = np.asarray(type_start, dtype=np.int64)
    csr = as_sorted_csr(X)
    if csr is not None:
        data_f64 = np.asarray(csr.data, dtype=np.float64)
        if n_jobs == 1 or not _parallel_is_safe():
            serial_csr: np.ndarray = _expected_z_merged_batch_csr_serial_nb(
                csr.indptr, csr.indices, data_f64, phi_gk, theta_NK, order, starts
            )
            return serial_csr
        set_numba_threads(min(n_jobs, max(1, csr.shape[0])))
        numba.set_parallel_chunksize(1)
        out_csr: np.ndarray = _expected_z_merged_batch_csr_nb(
            csr.indptr, csr.indices, data_f64, phi_gk, theta_NK, order, starts
        )
        return out_csr

    X = np.asarray(X, dtype=np.float64)
    if n_jobs == 1 or not _parallel_is_safe():
        serial: np.ndarray = _expected_z_merged_batch_serial_nb(X, phi_gk, theta_NK, order, starts)
        return serial
    set_numba_threads(min(n_jobs, max(1, X.shape[0])))
    numba.set_parallel_chunksize(1)
    out: np.ndarray = _expected_z_merged_batch_nb(X, phi_gk, theta_NK, order, starts)
    return out


@numba.njit(cache=True)
def _expected_z_stats_batch_serial_nb(
    X: np.ndarray,
    phi_gk: np.ndarray,
    theta_NK: np.ndarray,
    state_order: np.ndarray,
    type_start: np.ndarray,
    mal_idx: int,
    Z_ng_mal: np.ndarray,
) -> np.ndarray:
    """Serial twin of ``_expected_z_stats_batch_nb`` -- see ``_parallel_is_safe``."""
    N, G = X.shape
    K = phi_gk.shape[1]
    n_types = type_start.shape[0] - 1
    Z_gt = np.zeros((G, n_types))
    pt = np.empty(K)
    empty_row = np.empty(0)
    for n in range(N):
        mal_row = Z_ng_mal[n] if mal_idx >= 0 else empty_row
        _expected_z_stats_sample_nb(
            X[n], phi_gk, theta_NK[n], state_order, type_start, mal_idx, Z_gt, mal_row, pt
        )
    return Z_gt


@numba.njit(parallel=True, cache=True)
def _expected_z_stats_batch_nb(
    X: np.ndarray,
    phi_gk: np.ndarray,
    theta_NK: np.ndarray,
    state_order: np.ndarray,
    type_start: np.ndarray,
    mal_idx: int,
    n_workers: int,
    Z_ng_mal: np.ndarray,
) -> np.ndarray:
    """Parallel dense ``Z_gt`` reduction using ``W`` worker-local accumulators."""
    N, G = X.shape
    K = phi_gk.shape[1]
    n_types = type_start.shape[0] - 1
    W = n_workers if n_workers < N else N
    if W <= 0:
        return np.zeros((G, n_types))
    partials = np.zeros((W, G, n_types))
    empty_row = np.empty(0)
    for wid in prange(W):
        local_gt = partials[wid]
        pt = np.empty(K)
        for n in range(wid, N, W):
            mal_row = Z_ng_mal[n] if mal_idx >= 0 else empty_row
            _expected_z_stats_sample_nb(
                X[n], phi_gk, theta_NK[n], state_order, type_start, mal_idx, local_gt, mal_row, pt
            )
    Z_gt = np.zeros((G, n_types))
    for wid in range(W):
        for g in range(G):
            for t in range(n_types):
                Z_gt[g, t] += partials[wid, g, t]
    return Z_gt


@numba.njit(cache=True)
def _expected_z_stats_batch_csr_serial_nb(
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    phi_gk: np.ndarray,
    theta_NK: np.ndarray,
    state_order: np.ndarray,
    type_start: np.ndarray,
    mal_idx: int,
    Z_ng_mal: np.ndarray,
) -> np.ndarray:
    N = indptr.shape[0] - 1
    G, K = phi_gk.shape
    n_types = type_start.shape[0] - 1
    Z_gt = np.zeros((G, n_types))
    pt = np.empty(K)
    empty_row = np.empty(0)
    for n in range(N):
        mal_row = Z_ng_mal[n] if mal_idx >= 0 else empty_row
        _expected_z_stats_sample_csr_nb(
            indices,
            data,
            indptr[n],
            indptr[n + 1],
            phi_gk,
            theta_NK[n],
            state_order,
            type_start,
            mal_idx,
            Z_gt,
            mal_row,
            pt,
        )
    return Z_gt


@numba.njit(parallel=True, cache=True)
def _expected_z_stats_batch_csr_nb(
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    phi_gk: np.ndarray,
    theta_NK: np.ndarray,
    state_order: np.ndarray,
    type_start: np.ndarray,
    mal_idx: int,
    n_workers: int,
    Z_ng_mal: np.ndarray,
) -> np.ndarray:
    """Parallel CSR ``Z_gt`` reduction using ``W`` worker-local accumulators."""
    N = indptr.shape[0] - 1
    G, K = phi_gk.shape
    n_types = type_start.shape[0] - 1
    W = n_workers if n_workers < N else N
    if W <= 0:
        return np.zeros((G, n_types))
    partials = np.zeros((W, G, n_types))
    empty_row = np.empty(0)
    for wid in prange(W):
        local_gt = partials[wid]
        pt = np.empty(K)
        for n in range(wid, N, W):
            mal_row = Z_ng_mal[n] if mal_idx >= 0 else empty_row
            _expected_z_stats_sample_csr_nb(
                indices,
                data,
                indptr[n],
                indptr[n + 1],
                phi_gk,
                theta_NK[n],
                state_order,
                type_start,
                mal_idx,
                local_gt,
                mal_row,
                pt,
            )
    Z_gt = np.zeros((G, n_types))
    for wid in range(W):
        for g in range(G):
            for t in range(n_types):
                Z_gt[g, t] += partials[wid, g, t]
    return Z_gt


def expected_z_stats(
    X: np.ndarray,
    phi_gk: np.ndarray,
    theta_NK: np.ndarray,
    state_order: np.ndarray,
    type_start: np.ndarray,
    mal_idx: int = -1,
    n_jobs: int = 1,
) -> "tuple[np.ndarray, np.ndarray | None]":
    """The statistics ``update_reference`` reads, without the ``(N, G, T)`` block.

    Returns ``(Z_gt, Z_ng_mal)``: the ``(G, n_types)`` sum over samples, and --
    when ``mal_idx >= 0`` -- that type's ``(N, G)`` slice. Those are the only
    two things ``update_reference`` ever touches: with no tumor key it computes
    ``Z.sum(axis=0)`` on its first line, and in tumor mode it adds one
    ``Z[:, :, mal_idx]`` slice for the per-sample malignant MLE.

    Accepts both dense arrays and scipy sparse CSR matrices directly without
    densifying sparse inputs.
    """
    theta_NK = np.asarray(theta_NK, dtype=np.float64)
    order = np.asarray(state_order, dtype=np.int64)
    starts = np.asarray(type_start, dtype=np.int64)
    n_types = starts.shape[0] - 1
    if not -1 <= mal_idx < n_types:
        raise ValueError(f"mal_idx must be -1 or a cell-type index below {n_types}, got {mal_idx}")
    n_samples, n_genes = X.shape
    # Allocated even when unused: Numba needs a concrete array argument, and a
    # (0, 0) placeholder costs nothing.
    Z_ng_mal = np.empty((n_samples, n_genes)) if mal_idx >= 0 else np.empty((0, 0))

    csr = as_sorted_csr(X)
    if csr is not None:
        data_f64 = np.asarray(csr.data, dtype=np.float64)
        if n_jobs == 1 or n_samples <= 1 or not _parallel_is_safe():
            Z_gt: np.ndarray = _expected_z_stats_batch_csr_serial_nb(
                csr.indptr,
                csr.indices,
                data_f64,
                phi_gk,
                theta_NK,
                order,
                starts,
                mal_idx,
                Z_ng_mal,
            )
        else:
            workers = set_numba_threads(min(n_jobs, n_samples))
            numba.set_parallel_chunksize(1)
            Z_gt = _expected_z_stats_batch_csr_nb(
                csr.indptr,
                csr.indices,
                data_f64,
                phi_gk,
                theta_NK,
                order,
                starts,
                mal_idx,
                workers,
                Z_ng_mal,
            )
        return Z_gt, (Z_ng_mal if mal_idx >= 0 else None)

    X = np.asarray(X, dtype=np.float64)
    if n_jobs == 1 or n_samples <= 1 or not _parallel_is_safe():
        Z_gt = _expected_z_stats_batch_serial_nb(
            X, phi_gk, theta_NK, order, starts, mal_idx, Z_ng_mal
        )
    else:
        workers = set_numba_threads(min(n_jobs, n_samples))
        numba.set_parallel_chunksize(1)
        Z_gt = _expected_z_stats_batch_nb(
            X, phi_gk, theta_NK, order, starts, mal_idx, workers, Z_ng_mal
        )
    return Z_gt, (Z_ng_mal if mal_idx >= 0 else None)
