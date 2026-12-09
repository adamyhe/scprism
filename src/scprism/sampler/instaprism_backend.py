"""InstaPrism-style deterministic fixed-point backend.

This backend ports R InstaPrism's (https://github.com/humengying0907/InstaPrism)
actual fixed-point algorithm, not just its general shape -- verified against
real R output to ~1e-13 (see ``tests/test_instaprism_equivalence.py`` and
``tests/fixtures/generate_instaprism_fixtures.R``). It is a deterministic
point estimator: returned ``theta`` values are fractions and returned ``Z``
values are expected allocations, not sampled posterior means. ``theta_cv`` is
filled with NaN because this method does not estimate posterior uncertainty.

The only regularization in the fixed point is ``_phi_with_offset``, which adds
a single scalar (the smallest positive value already present in ``phi``) to
every entry of ``phi`` -- matching R's reference-normalization step exactly.
Theta accumulation itself (``eta[k] = sum_g E[Z_ngk]``) has no additive term,
unlike Dirichlet-regularized updates. ``alpha`` is still accepted in function
signatures below for API consistency -- it is never used.
"""

from __future__ import annotations

from typing import cast

import numba
import numpy as np
from numba import prange

from .._threading import set_numba_threads
from ._batched_fixed_point import batched_fixed_point, expected_z_batch_nb, expected_z_gt_blas
from .conditional import _validate_conditional_inputs
from .protocol import (
    InferenceOptions,
    NormalizedInferenceOptions,
    SamplerBackend,
    SamplerResult,
    as_sorted_csr,
    ensure_dense,
    normalize_deterministic_options,
    run_over_dense_chunks,
)


def _phi_with_offset(phi: np.ndarray) -> np.ndarray:
    """Return the InstaPrism-positive reference used in fixed-point updates."""
    phi = np.asarray(phi, dtype=np.float64)
    positive = phi[phi > 0.0]
    offset = float(positive.min()) if positive.size else 1e-300
    return phi + offset


def _phi_positive_gk(phi: np.ndarray) -> np.ndarray:
    """Return the positive reference as a C-contiguous (G, K) array.

    The batch kernels walk every gene and, for each one, every cell state. On a
    (K, G) reference that inner loop strides G*8 bytes per step (129 KB at
    G=16145), so each gene's K values come from K different cache lines; on
    (G, K) they are one contiguous run. Measured 1.93x on the theta fixed point
    (56.1 -> 29.1 ms/sample at G=16145, K=73, max_iter=50) with bitwise
    identical output, against a one-off 0.32 ms transpose per batch call.
    """
    return np.ascontiguousarray(_phi_with_offset(phi).T)


def _expected_z_instaprism(
    X_n: np.ndarray,
    phi_positive: np.ndarray,
    theta: np.ndarray,
) -> np.ndarray:
    """Compute expected allocations using current theta and positive reference.

    Single-sample NumPy path: takes the (K, G) reference, unlike the batch
    kernels, which use the (G, K) layout from ``_phi_positive_gk``.
    """
    prob_mat = phi_positive * theta[:, np.newaxis]
    denom = prob_mat.sum(axis=0, keepdims=True)
    probs = np.divide(prob_mat, denom, out=np.zeros_like(prob_mat), where=denom > 0.0)
    return X_n[:, np.newaxis] * probs.T


def _theta_cv_placeholder(theta: np.ndarray) -> np.ndarray:
    return np.full_like(theta, np.nan, dtype=np.float64)


@numba.njit(cache=True)
def _instaprism_theta_nb(
    X_n: np.ndarray,
    phi_gk: np.ndarray,
    max_iter: int,
    tol: float,
    alpha: float,
) -> np.ndarray:
    """``alpha`` is accepted but unused: R InstaPrism's fixed point has no
    additive pseudocount at theta accumulation --
    kept only so ``InstaPrismBackend`` shares the same options shape as the
    other deterministic backends. See ``_phi_with_offset`` for the actual
    regularization this method uses (a positive offset added to ``phi``,
    matching R InstaPrism's reference-normalization exactly).
    """
    G, K = phi_gk.shape
    theta = np.empty(K)
    eta = np.empty(K)
    x_sum = 0.0
    for g in range(G):
        x_sum += X_n[g]
    for k in range(K):
        theta[k] = 1.0 / K
        eta[k] = x_sum / K

    for _ in range(max_iter):
        max_delta = 0.0
        for k in range(K):
            eta[k] = 0.0
        for g in range(G):
            x_g = X_n[g]
            if x_g == 0.0:
                continue
            denom = 0.0
            for k in range(K):
                denom += phi_gk[g, k] * theta[k]
            if denom <= 0.0:
                continue
            for k in range(K):
                eta[k] += x_g * phi_gk[g, k] * theta[k] / denom

        eta_sum = 0.0
        for k in range(K):
            eta_sum += eta[k]
        if eta_sum <= 0.0:
            eta_sum = 1e-300
        for k in range(K):
            next_theta = eta[k] / eta_sum
            delta = abs(next_theta - theta[k])
            if delta > max_delta:
                max_delta = delta
            theta[k] = next_theta
        if tol > 0.0 and max_delta < tol:
            break

    return theta


@numba.njit(cache=True)
def _instaprism_theta_csr_nb(
    indices: np.ndarray,
    data: np.ndarray,
    lo: int,
    hi: int,
    phi_gk: np.ndarray,
    max_iter: int,
    tol: float,
    alpha: float,
) -> np.ndarray:
    """``_instaprism_theta_nb`` over one CSR row's stored entries.

    The dense kernel scans all ``G`` columns per iteration and branches on
    zero. That branch is cheap but the *scan* is not: at Visium HD 2 um a row
    holds ~6.8 nonzeros against G=18,132, so ~2,600 loads happen per unit of
    useful work. Iterating ``indices[lo:hi]`` instead removes the scan.

    **Bitwise identical to the dense kernel**, not merely close: CSR indices are
    sorted ascending, so ``eta`` accumulates in exactly the order the dense scan
    produces, and the skipped columns contributed nothing. Measured 1.0x / 1.7x
    / 3.5x / 30.8x at 82 / 98.1 / 99.5 / 99.96% zeros with ``array_equal`` true
    at every one. ``alpha`` is unused, as in the dense kernel.
    """
    K = phi_gk.shape[1]
    theta = np.empty(K)
    eta = np.empty(K)
    for k in range(K):
        theta[k] = 1.0 / K

    for _ in range(max_iter):
        max_delta = 0.0
        for k in range(K):
            eta[k] = 0.0
        for idx in range(lo, hi):
            x_g = data[idx]
            if x_g == 0.0:
                continue
            g = indices[idx]
            denom = 0.0
            for k in range(K):
                denom += phi_gk[g, k] * theta[k]
            if denom <= 0.0:
                continue
            for k in range(K):
                eta[k] += x_g * phi_gk[g, k] * theta[k] / denom

        eta_sum = 0.0
        for k in range(K):
            eta_sum += eta[k]
        if eta_sum <= 0.0:
            eta_sum = 1e-300
        for k in range(K):
            next_theta = eta[k] / eta_sum
            delta = abs(next_theta - theta[k])
            if delta > max_delta:
                max_delta = delta
            theta[k] = next_theta
        if tol > 0.0 and max_delta < tol:
            break

    return theta


@numba.njit(parallel=True, cache=True)
def _instaprism_batch_theta_csr_nb(
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    phi_gk: np.ndarray,
    max_iter: int,
    tol: float,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray]:
    """CSR counterpart of ``_instaprism_batch_theta_nb``, threaded over rows."""
    N = indptr.shape[0] - 1
    K = phi_gk.shape[1]
    theta_NK = np.empty((N, K))
    theta_cv_NK = np.empty((N, K))
    for n in prange(N):
        theta_NK[n, :] = _instaprism_theta_csr_nb(
            indices, data, indptr[n], indptr[n + 1], phi_gk, max_iter, tol, alpha
        )
        theta_cv_NK[n, :] = np.nan
    return theta_NK, theta_cv_NK


@numba.njit(parallel=True, cache=True)
def _instaprism_batch_theta_nb(
    X: np.ndarray,
    phi_gk: np.ndarray,
    max_iter: int,
    tol: float,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-sample dense theta-only fixed point, threaded over samples.

    No longer on the backend's dense path, which uses the batched GEMM form in
    ``_batched_fixed_point`` (Tier 12). Kept as the per-sample reference the
    CSR kernel is pinned bitwise against.
    """
    N = X.shape[0]
    K = phi_gk.shape[1]
    theta_NK = np.empty((N, K))
    theta_cv_NK = np.empty((N, K))
    for n in prange(N):
        theta_NK[n, :] = _instaprism_theta_nb(X[n], phi_gk, max_iter, tol, alpha)
        theta_cv_NK[n, :] = np.nan
    return theta_NK, theta_cv_NK


@numba.njit(parallel=True, cache=True)
def _instaprism_batch_theta_tumor_nb(
    X: np.ndarray,
    psi_mal: np.ndarray,
    psi_env: np.ndarray,
    env_max_g: np.ndarray,
    env_min_positive: float,
    max_iter: int,
    tol: float,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Tumor-mode theta-only fixed point, threaded over samples.

    Tumor mode's reference is per sample -- ``[psi_mal[n]; psi_env]`` -- so
    this cannot share one ``phi_gk`` across the batch the way
    ``_instaprism_batch_theta_nb`` does. It rebuilds the ``(G, K)`` reference
    per sample inside the loop instead, which is the same work the per-sample
    path did, minus the process dispatch.

    Two things have to be reproduced exactly for this to match the per-sample
    path bitwise.

    *The offset is per sample.* ``_phi_with_offset`` adds the smallest positive
    value in ``phi``, and ``psi_mal[n]`` varies, so each sample gets its own
    offset. ``env_min_positive`` is the shared part (``+inf`` when ``psi_env``
    has no positive entry), narrowed here by a pass over ``psi_mal[n]``.
    Masking cannot change it: the per-sample gene mask only drops columns that
    are zero across the whole stacked reference, and those contain no positive
    values.

    *Excluded genes need their counts zeroed, not their columns dropped.* The
    per-sample path drops genes whose stacked reference is all-zero, which
    gives a different gene count per sample and so defeats batching. Keeping
    the full gene axis is not equivalent on its own -- the offset makes every
    entry of those columns positive, so ``denom`` is positive and the gene
    would contribute ``x_g * theta[k] / sum(theta)`` to every ``eta[k]``.
    Zeroing the count instead hits the fixed point's ``if x_g == 0.0:
    continue`` guard, which is exactly equivalent to the gene not being there.
    (``_instaprism_theta_nb`` also reads ``X_n`` for an initial ``eta``, but
    that value is dead: every iteration zeroes ``eta`` before accumulating.)
    """
    N, G = X.shape
    K = psi_env.shape[0] + 1
    theta_NK = np.empty((N, K))
    theta_cv_NK = np.empty((N, K))
    for n in prange(N):
        offset = env_min_positive
        for g in range(G):
            v = psi_mal[n, g]
            if v > 0.0 and v < offset:
                offset = v
        if not np.isfinite(offset):
            offset = 1e-300
        # np.empty, never np.zeros: allocating a large array inside a
        # parallel region is what Tier 6 measured at ~30x the fill cost.
        phi_gk = np.empty((G, K))
        X_n = np.empty(G)
        for g in range(G):
            mal_g = psi_mal[n, g]
            X_n[g] = X[n, g] if (mal_g > 0.0 or env_max_g[g] > 0.0) else 0.0
            phi_gk[g, 0] = mal_g + offset
            for k in range(1, K):
                phi_gk[g, k] = psi_env[k - 1, g] + offset
        theta_NK[n, :] = _instaprism_theta_nb(X_n, phi_gk, max_iter, tol, alpha)
        theta_cv_NK[n, :] = np.nan
    return theta_NK, theta_cv_NK


def sample_joint_conditional_instaprism(
    X_n: np.ndarray,
    phi: np.ndarray,
    options: InferenceOptions,
    theta_fixed: np.ndarray,
    fixed_mask: np.ndarray,
    tol: float = 0.0,
) -> SamplerResult:
    """Conditional InstaPrism fixed-point update with fixed theta entries.

    ``options["alpha"]`` is accepted but unused -- see
    ``_instaprism_theta_nb``.
    """
    X_n, phi, theta_fixed, fixed_mask, free_idx, tau = _validate_conditional_inputs(
        X_n, phi, theta_fixed, fixed_mask
    )
    phi_positive = _phi_with_offset(phi)
    K = phi.shape[0]
    K_free = len(free_idx)

    theta = np.zeros(K, dtype=np.float64)
    theta[fixed_mask] = theta_fixed[fixed_mask]
    theta[free_idx] = tau / K_free
    eta = np.full(K_free, X_n.sum() / K_free, dtype=np.float64)

    for _ in range(int(options["max_iter"])):
        theta_prev = theta[free_idx].copy()
        Z = _expected_z_instaprism(X_n, phi_positive, theta)
        eta = Z[:, free_idx].sum(axis=0)
        if tau > 0.0:
            theta[free_idx] = tau * eta / np.maximum(eta.sum(), 1e-300)
        else:
            theta[free_idx] = 0.0
        theta[fixed_mask] = theta_fixed[fixed_mask]
        if tol > 0.0 and np.max(np.abs(theta[free_idx] - theta_prev)) < tol:
            break

    Z = _expected_z_instaprism(X_n, phi_positive, theta)
    return SamplerResult(
        Z=Z,
        theta=theta,
        theta_cv=_theta_cv_placeholder(theta),
        elbo_constant=0.0,
    )


class InstaPrismBackend:
    """Deterministic InstaPrism-style fixed-point backend."""

    def __init__(self, tol: float = 0.0) -> None:
        self.tol = tol

    def normalize_options(self, options: InferenceOptions | None) -> NormalizedInferenceOptions:
        return normalize_deterministic_options(
            options,
            backend_name=type(self).__name__,
            default_tol=self.tol,
            default_max_iter=100,
        )

    def sample_joint(
        self,
        X_n: np.ndarray,
        phi: np.ndarray,
        options: InferenceOptions,
    ) -> SamplerResult:
        Z, theta, theta_cv, elbo = self.run_all_joint(
            np.asarray(X_n, dtype=np.float64)[None, :],
            phi,
            options,
            n_jobs=1,
        )
        return SamplerResult(
            Z=Z[0],
            theta=theta[0],
            theta_cv=theta_cv[0],
            elbo_constant=elbo,
        )

    def sample_theta_only(
        self,
        X_n: np.ndarray,
        phi: np.ndarray,
        options: InferenceOptions,
    ) -> SamplerResult:
        theta_NK, theta_cv_NK = self.run_all_theta_only(
            np.asarray(X_n, dtype=np.float64)[None, :],
            phi,
            options,
            n_jobs=1,
        )
        G, K = phi.shape[1], phi.shape[0]
        return SamplerResult(
            Z=np.zeros((G, K), dtype=np.float64),
            theta=theta_NK[0],
            theta_cv=theta_cv_NK[0],
            elbo_constant=0.0,
        )

    def sample_joint_conditional(
        self,
        X_n: np.ndarray,
        phi: np.ndarray,
        options: InferenceOptions,
        theta_fixed: np.ndarray,
        fixed_mask: np.ndarray,
    ) -> SamplerResult:
        options = self.normalize_options(options)
        return sample_joint_conditional_instaprism(
            X_n, phi, options, theta_fixed, fixed_mask, tol=float(options["tol"])
        )

    def run_all_joint(
        self,
        X: np.ndarray,
        phi: np.ndarray,
        options: InferenceOptions,
        n_jobs: int = 1,
        progress: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        # These backends consume the whole mixture at once, so a sparse
        # mixture (now allowed, see ``new_prism._float64_keep_sparse``) is
        # densified here to keep behaviour identical to before.
        X = ensure_dense(X)
        options = self.normalize_options(options)
        X = np.asarray(X, dtype=np.float64)
        phi = np.asarray(phi, dtype=np.float64)
        phi_positive = _phi_with_offset(phi)
        # alpha=0.0: InstaPrism has no pseudocount (see ``_instaprism_theta_nb``).
        theta_NK, _ = batched_fixed_point(
            X, phi_positive, int(options["max_iter"]), float(options["tol"]), 0.0, n_jobs
        )
        set_numba_threads(min(n_jobs, X.shape[0]))
        numba.set_parallel_chunksize(1)
        Z_NGK = expected_z_batch_nb(X, np.ascontiguousarray(phi_positive.T), theta_NK)
        return Z_NGK, theta_NK, _theta_cv_placeholder(theta_NK), 0.0

    def run_all_theta_only(
        self,
        X: np.ndarray,
        phi: np.ndarray,
        options: InferenceOptions,
        n_jobs: int = 1,
        progress: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        # **Chunked, so a sparse mixture whose dense form does not fit still
        # runs here.** These kernels are per-nonzero, so block size does not
        # affect their speed -- only how much host memory is live. Visium HD
        # 8 um is 96.7 GB dense float64 and 2 um is 1,545 GB, against ~1 GB as
        # CSR; dense input short-circuits to a single unchanged call.
        options = self.normalize_options(options)
        phi = np.asarray(phi, dtype=np.float64)
        set_numba_threads(min(n_jobs, X.shape[0]))
        numba.set_parallel_chunksize(1)

        csr = as_sorted_csr(X)
        if csr is not None:
            phi_gk = _phi_positive_gk(phi)
            # Sparse in: run the CSR kernel over stored entries only. Nothing is
            # densified, so there is no memory ceiling and no chunking -- the
            # CSR arrays for a Visium HD 2 um slide are ~0.9 GB against 1,545 GB
            # dense. Bitwise identical to the per-sample dense kernel (the
            # backend's dense path is the batched form, ~1e-15 away); see
            # ``_instaprism_batch_theta_csr_nb``.
            return cast(
                "tuple[np.ndarray, np.ndarray]",
                _instaprism_batch_theta_csr_nb(
                    csr.indptr,
                    csr.indices,
                    np.asarray(csr.data, dtype=np.float64),
                    phi_gk,
                    int(options["max_iter"]),
                    float(options["tol"]),
                    float(options["alpha"]),
                ),
            )

        phi_positive = _phi_with_offset(phi)

        def _call(X_block: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            # Dense: the batched GEMM form (Tier 12), ~1e-15 from the CSR
            # kernel rather than bitwise.
            theta, _ = batched_fixed_point(
                X_block, phi_positive, int(options["max_iter"]), float(options["tol"]), 0.0, n_jobs
            )
            return theta, _theta_cv_placeholder(theta)

        return cast(
            "tuple[np.ndarray, np.ndarray]",
            run_over_dense_chunks(X, _call, ("concat", "concat")),
        )

    def run_all_theta_only_tumor(
        self,
        mixture: np.ndarray,
        psi_mal: np.ndarray,
        psi_env: np.ndarray,
        options: InferenceOptions,
        n_jobs: int = 1,
        progress: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Batched tumor-mode final theta pass, threaded over samples.

        Without this, ``_run_final_inference`` falls back to a
        ``joblib.Parallel(backend="loky")`` loop calling
        ``sample_theta_only`` once per sample -- one subprocess dispatch per
        sample, each pickling a ``(G,)`` count row and a ``(K, G)`` reference
        slice. Measured on the full GBM fixture that reached only ~20%
        parallel efficiency (1.6x from 8 workers), the same loky penalty
        Tier 6 measured on the M-step before its ``prange`` port. See
        Structured per-sample tumor pass avoiding a full ``(N, K, G)`` array.

        Output is bitwise identical to the per-sample path; see
        ``_instaprism_batch_theta_tumor_nb`` for what that requires.
        """
        # These backends consume the whole mixture at once, so a sparse
        # mixture (now allowed, see ``new_prism._float64_keep_sparse``) is
        # densified here to keep behaviour identical to before.
        mixture = ensure_dense(mixture)
        options = self.normalize_options(options)
        X = np.asarray(mixture, dtype=np.float64)
        psi_mal = np.asarray(psi_mal, dtype=np.float64)
        psi_env = np.asarray(psi_env, dtype=np.float64)
        env_positive = psi_env[psi_env > 0.0]
        set_numba_threads(min(n_jobs, X.shape[0]))
        numba.set_parallel_chunksize(1)
        return _instaprism_batch_theta_tumor_nb(
            X,
            psi_mal,
            psi_env,
            psi_env.max(axis=0) if psi_env.shape[0] else np.zeros(X.shape[1]),
            float(env_positive.min()) if env_positive.size else np.inf,
            int(options["max_iter"]),
            float(options["tol"]),
            float(options["alpha"]),
        )

    def run_all_joint_conditional(
        self,
        X: np.ndarray,
        phi: np.ndarray,
        options: InferenceOptions,
        theta_fixed: np.ndarray,
        fixed_mask: np.ndarray,
        n_jobs: int = 1,
        progress: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        # These backends consume the whole mixture at once, so a sparse
        # mixture (now allowed, see ``new_prism._float64_keep_sparse``) is
        # densified here to keep behaviour identical to before.
        X = ensure_dense(X)
        options = self.normalize_options(options)
        X = np.asarray(X, dtype=np.float64)
        phi = np.asarray(phi, dtype=np.float64)
        theta_fixed = np.asarray(theta_fixed, dtype=np.float64)
        fixed_mask = np.asarray(fixed_mask, dtype=bool)

        _, _, _, _, free_idx, _ = _validate_conditional_inputs(
            X[0], phi, theta_fixed[0], fixed_mask
        )
        phi_positive = _phi_with_offset(phi)
        theta_NK, _ = batched_fixed_point(
            X,
            phi_positive,
            int(options["max_iter"]),
            float(options["tol"]),
            0.0,
            n_jobs,
            theta_fixed=theta_fixed,
            fixed_mask=fixed_mask,
            free_idx=free_idx,
        )
        set_numba_threads(min(n_jobs, X.shape[0]))
        numba.set_parallel_chunksize(1)
        Z_NGK = expected_z_batch_nb(X, np.ascontiguousarray(phi_positive.T), theta_NK)
        return Z_NGK, theta_NK, _theta_cv_placeholder(theta_NK), 0.0

    def run_all_joint_conditional_stats(
        self,
        X: np.ndarray,
        phi: np.ndarray,
        options: InferenceOptions,
        theta_fixed: np.ndarray,
        fixed_mask: np.ndarray,
        n_jobs: int = 1,
        progress: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Conditional E-step returning ``Z_gt`` ``(G, K)`` via BLAS without ``(N, G, K)``."""
        X = ensure_dense(X)
        options = self.normalize_options(options)
        X = np.asarray(X, dtype=np.float64)
        phi = np.asarray(phi, dtype=np.float64)
        theta_fixed = np.asarray(theta_fixed, dtype=np.float64)
        fixed_mask = np.asarray(fixed_mask, dtype=bool)

        _, _, _, _, free_idx, _ = _validate_conditional_inputs(
            X[0], phi, theta_fixed[0], fixed_mask
        )
        phi_positive = _phi_with_offset(phi)
        theta_NK, _ = batched_fixed_point(
            X,
            phi_positive,
            int(options["max_iter"]),
            float(options["tol"]),
            0.0,
            n_jobs,
            theta_fixed=theta_fixed,
            fixed_mask=fixed_mask,
            free_idx=free_idx,
        )
        Z_gt = expected_z_gt_blas(X, phi_positive, theta_NK, n_jobs)
        return Z_gt, theta_NK, _theta_cv_placeholder(theta_NK), 0.0


assert isinstance(InstaPrismBackend(), SamplerBackend)
