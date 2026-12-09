"""Batched BLAS form of the deterministic fixed point (dense input).

Iterates, per sample ``n``,

    eta_nk  = alpha + theta_nk * sum_g X_ng * phi_kg / (sum_j theta_nj * phi_jg)
    theta_n = eta_n / sum(eta_n)

(InstaPrism is the ``alpha = 0`` case on an offset ``phi``). The per-sample Numba
kernels evaluate it gene by gene, which keeps every sample independent but runs
at loop speed. Here the two inner sums are matrix products over a block of
samples:

    D = theta @ phi            (B, G)   per-gene denominators
    R = X / D                  (B, G)   zero where D == 0
    eta = alpha + theta * (R @ phi.T)

That is about 7x faster single-threaded at GBM scale and ~3x at 16 threads.

**Not bitwise equal to the per-sample kernels.** The sums are reordered, so
results agree to ~1e-15, not exactly; they also depend at that level on which
samples share a GEMM. Each sample still stops on its own: converged rows leave
the active set and are not updated again, so iteration counts match the
per-sample kernels unless a ``max_delta`` sits within rounding of ``tol``.

**Threads.** The GEMMs are the only parallel part, run on BLAS threads capped
at ``n_threads`` with ``threadpoolctl``. The ratio pass is deliberately a
serial Numba loop: a ``parallel=True`` ratio next to multithreaded BLAS puts
two thread pools on the same cores, which measured 14x slower (0.35 s ->
4.96 s at 16 threads).
"""

from __future__ import annotations

from collections.abc import Callable

import numba
import numpy as np
from numba import prange
from threadpoolctl import threadpool_limits

from ._allocation import _expected_z_into_nb

# Bytes of (B, G) float64 scratch per block. Not a tuning knob: any block size
# gives the same answer to rounding, and at GBM scale (G=16,145) it holds ~500
# samples, so a bulk batch is one block. It only bounds the extra memory a
# large dense input costs.
_BLOCK_BYTES = 64 * 2**20

# (eta, theta, tau) of the active rows -> (rows, K) E-step weights. ``tau`` is
# None outside the conditional update.
WeightFn = Callable[[np.ndarray, np.ndarray, "np.ndarray | None"], np.ndarray]


@numba.njit(cache=True)
def _ratio_all_nb(X: np.ndarray, D: np.ndarray) -> None:
    """``D[i] = X[i] / D[i]`` in place for all rows, 0 where ``D <= 0``. Serial on purpose."""
    B, G = D.shape
    for i in range(B):
        for g in range(G):
            d = D[i, g]
            D[i, g] = X[i, g] / d if d > 0.0 else 0.0


@numba.njit(cache=True)
def _ratio_rows_nb(X: np.ndarray, rows: np.ndarray, D: np.ndarray) -> None:
    """``D[i] = X[rows[i]] / D[i]`` in place, 0 where ``D <= 0``. Serial on purpose."""
    G = D.shape[1]
    for i in range(rows.shape[0]):
        n = rows[i]
        for g in range(G):
            d = D[i, g]
            D[i, g] = X[n, g] / d if d > 0.0 else 0.0


def expected_z_gt_blas(
    X: np.ndarray,
    phi_kg: np.ndarray,
    weights_NK: np.ndarray,
    n_threads: int,
) -> np.ndarray:
    """``Z_gt[g, k] = sum_n X[n, g] * w[n, k] * phi[k, g] / (w @ phi)[n, g]`` via BLAS.

    Computes ``(Y.T @ w) * phi.T`` in blocks bounded by ``_BLOCK_BYTES`` so
    ``(N, G, K)`` never has to exist (used by ``learn_embedding``).
    """
    phi_kg = np.ascontiguousarray(phi_kg, dtype=np.float64)
    weights_NK = np.ascontiguousarray(weights_NK, dtype=np.float64)
    N, G = X.shape
    K = phi_kg.shape[0]
    rows = max(1, _BLOCK_BYTES // (8 * max(G, 1)))
    W_gk = np.zeros((G, K), dtype=np.float64)
    D_buf = np.empty((min(N, rows), G), dtype=np.float64)
    with threadpool_limits(limits=max(1, int(n_threads)), user_api="blas"):
        for lo in range(0, N, rows):
            hi = min(N, lo + rows)
            X_blk = np.ascontiguousarray(X[lo:hi], dtype=np.float64)
            w_blk = weights_NK[lo:hi]
            D = D_buf[: hi - lo]
            np.matmul(w_blk, phi_kg, out=D)
            _ratio_all_nb(X_blk, D)
            W_gk += np.matmul(D.T, w_blk)
    return W_gk * phi_kg.T


@numba.njit(parallel=True, cache=True)
def expected_z_batch_nb(X: np.ndarray, phi_gk: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """``(N, G, K)`` expected allocations, threaded over samples."""
    N, G = X.shape
    K = phi_gk.shape[1]
    Z = np.empty((N, G, K))
    for n in prange(N):
        _expected_z_into_nb(X[n], phi_gk, theta[n], Z[n])
    return Z


def _run_block(
    X: np.ndarray,
    phi_kg: np.ndarray,
    phi_gk_free: np.ndarray,
    theta: np.ndarray,
    eta: np.ndarray,
    free_idx: np.ndarray | None,
    tau: np.ndarray | None,
    max_iter: int,
    tol: float,
    alpha: float,
    weights: WeightFn | None,
) -> None:
    """Iterate one block of rows in place (``theta`` and ``eta`` are views)."""
    B, G = X.shape
    D_buf = np.empty((B, G))
    E_buf = np.empty((B, phi_gk_free.shape[1]))
    active = np.arange(B)
    for _ in range(max_iter):
        na = active.size
        all_active = na == B
        th = theta if all_active else theta[active]
        if weights is None:
            w = th
        else:
            e_act = eta if all_active else eta[active]
            tau_act = None if tau is None else (tau if all_active else tau[active])
            w = weights(e_act, th, tau_act)
        D = D_buf if all_active else D_buf[:na]
        np.matmul(w, phi_kg, out=D)
        if all_active:
            _ratio_all_nb(X, D)
        else:
            _ratio_rows_nb(X, active, D)
        E = E_buf if all_active else E_buf[:na]
        np.matmul(D, phi_gk_free, out=E)

        th_free = th if free_idx is None else th[:, free_idx]
        w_free = w if free_idx is None else w[:, free_idx]
        e = alpha + w_free * E
        s = e.sum(axis=1, keepdims=True)
        s = np.where(s > 0.0, s, 1e-300)
        if tau is None:
            new = e / s
        else:
            t_vec = tau if all_active else tau[active]
            t = t_vec[:, None]
            new = np.where(t > 0.0, t * e / s, 0.0)
        if tol > 0.0:
            delta = np.abs(new - th_free).max(axis=1)
            if tau is not None:
                delta[(tau if all_active else tau[active]) <= 0.0] = 0.0

        if all_active:
            eta[:] = e
            if free_idx is None:
                theta[:] = new
            else:
                theta[:, free_idx] = new
        else:
            eta[active] = e
            if free_idx is None:
                theta[active] = new
            else:
                th[:, free_idx] = new
                theta[active] = th
        if tol > 0.0:
            active = active[~(delta < tol)]
            if active.size == 0:
                break


def batched_fixed_point(
    X: np.ndarray,
    phi_kg: np.ndarray,
    max_iter: int,
    tol: float,
    alpha: float,
    n_threads: int,
    theta_fixed: np.ndarray | None = None,
    fixed_mask: np.ndarray | None = None,
    free_idx: np.ndarray | None = None,
    weights: WeightFn | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Run the fixed point on dense ``X`` (N, G) against a shared ``phi`` (K, G).

    Returns ``(theta, eta)``: ``theta`` is ``(N, K)`` from the last update and
    ``eta`` the matching unnormalized weights, ``(N, K)`` or, for a conditional
    run, ``(N, K_free)``.

    With ``theta_fixed``/``fixed_mask``/``free_idx`` it is the conditional
    update: fixed columns stay at ``theta_fixed`` and enter the denominators,
    and the free columns share the remaining mass ``tau = 1 - sum(fixed)``.

    ``weights`` optionally replaces ``theta`` as the E-step weight in both GEMMs
    and in ``eta = alpha + w * (R @ phi.T)``; it is called each iteration with the
    active rows' ``eta``, ``theta`` and ``tau``. Any per-row scale of ``w``
    cancels; the convergence test still compares successive ``theta``.

    The stopping rule is ``tol > 0 and max_delta < tol`` per sample, which is
    every backend's rule: ``max_delta < tol`` is never true for ``tol <= 0``.
    """
    phi_kg = np.ascontiguousarray(phi_kg, dtype=np.float64)
    N, G = X.shape
    K = phi_kg.shape[0]
    need_init_eta = weights is not None or max_iter == 0
    x_sum = X.sum(axis=1) if need_init_eta else None

    if free_idx is None:
        theta = np.full((N, K), 1.0 / K)
        if need_init_eta:
            assert x_sum is not None
            eta = alpha + np.repeat(x_sum[:, None] / K, K, axis=1)
        else:
            eta = np.empty((N, K))
        # BLAS dgemm consumes the transposed view natively with zero copy.
        phi_gk_free = phi_kg.T
        tau = None
    else:
        assert theta_fixed is not None and fixed_mask is not None
        K_free = free_idx.shape[0]
        # Subtract column by column, as the per-sample kernels do, so tau
        # rounds identically.
        tau = np.ones(N)
        for k in np.flatnonzero(fixed_mask):
            tau = tau - theta_fixed[:, k]
        tau = np.maximum(tau, 0.0)
        theta = np.empty((N, K))
        theta[:, fixed_mask] = theta_fixed[:, fixed_mask]
        theta[:, free_idx] = (tau / K_free)[:, None]
        if need_init_eta:
            assert x_sum is not None
            eta = alpha + np.repeat(x_sum[:, None] / K_free, K_free, axis=1)
        else:
            eta = np.empty((N, K_free))
        phi_gk_free = np.ascontiguousarray(phi_kg[free_idx]).T

    rows = max(1, _BLOCK_BYTES // (8 * max(G, 1)))
    with threadpool_limits(limits=max(1, int(n_threads)), user_api="blas"):
        for lo in range(0, N, rows):
            hi = min(N, lo + rows)
            _run_block(
                np.ascontiguousarray(X[lo:hi], dtype=np.float64),
                phi_kg,
                phi_gk_free,
                theta[lo:hi],
                eta[lo:hi],
                free_idx,
                None if tau is None else tau[lo:hi],
                max_iter,
                tol,
                alpha,
                weights,
            )
    return theta, eta
