"""Reference NumPy Gibbs sampler.

This module is the easiest-to-read implementation of BayesPrism-style Gibbs
inference in scprism.  ``allocation_sampler="exact"`` samples the constrained
multinomial latent allocations used by BayesPrism.  ``allocation_sampler="poisson"``
keeps the same Gibbs control flow but replaces each multinomial allocation with
independent Poisson draws, so it is faster but no longer preserves
``sum_k Z_ngk = X_ng`` in each sampled state.

The final theta-only pass intentionally avoids accumulating ``Z`` because the
updated reference only needs posterior fractions at that point.
"""

from __future__ import annotations

import numpy as np
from joblib import Parallel, delayed
from scipy.special import gammaln

from .. import progress as progress_mod
from .conditional import sample_joint_conditional_gibbs
from .protocol import (
    InferenceOptions,
    NormalizedInferenceOptions,
    SamplerBackend,
    SamplerResult,
    normalize_gibbs_options,
)


def _get_gibbs_idx(options: InferenceOptions) -> frozenset[int]:
    """Return the 0-based iteration indices to retain after burn-in and thinning.

    Matches R's get.gibbs.idx: burn.in iterations discarded, then every `thinning`-th kept.
    Python is 0-indexed: range(burn_in, chain_length, thinning).
    R is 1-indexed: seq(burn_in+1, chain_length, by=thinning).
    Both produce the same number of retained samples.
    """
    return frozenset(
        range(
            int(options["burn_in"]),
            int(options["chain_length"]),
            int(options["thinning"]),
        )
    )


def _sample_joint_inner(
    X_n: np.ndarray,
    phi: np.ndarray,
    options: InferenceOptions,
    rng: np.random.Generator,
) -> SamplerResult:
    """Run one joint Gibbs chain for ``p(Z, theta | X_n, phi; alpha)``.

    Returns posterior means of both latent allocations and theta.  The ELBO
    constant is only meaningful for exact allocation, where sampled ``Z`` rows
    satisfy the multinomial count constraint.
    """
    allocation_sampler = str(options["allocation_sampler"])
    K, G = phi.shape
    gibbs_idx = _get_gibbs_idx(options)
    n_retained = len(gibbs_idx)
    max_iter = max(gibbs_idx) + 1

    theta_i = np.full(K, 1.0 / K)
    Z_sum = np.zeros((G, K))
    theta_sum = np.zeros(K)
    theta2_sum = np.zeros(K)
    elbo = 0.0

    for i in range(max_iter):
        # --- sample Z_n: one allocation draw per gene ---
        prob_mat = phi * theta_i[:, np.newaxis]  # (K, G): phi[k,g] * theta[k]
        if allocation_sampler == "exact":
            # Exact Gibbs conditions on each observed gene count and allocates
            # all X_n[g] reads across K components.
            Z_n = np.empty((G, K))
            for g in range(G):
                p = prob_mat[:, g]
                s = p.sum()
                if s > 0:
                    Z_n[g] = rng.multinomial(int(X_n[g]), p / s)
                else:
                    Z_n[g] = 0.0
        else:
            # Poisson Gibbs uses the same pi_ngk probabilities but samples each
            # component independently. Row sums are preserved only in expectation.
            denom = prob_mat.sum(axis=0, keepdims=True)
            probs = np.divide(prob_mat, denom, out=np.zeros_like(prob_mat), where=denom > 0.0)
            rates = probs.T * X_n[:, np.newaxis]
            Z_n = rng.poisson(rates).astype(np.float64)

        # --- sample theta_n: Dirichlet via Gamma trick ---
        Z_nk = Z_n.sum(axis=0)  # (K,)
        gammas = rng.gamma(shape=Z_nk + float(options["alpha"]))  # (K,)
        theta_i = gammas / gammas.sum()

        if i in gibbs_idx:
            # Accumulate retained states only; burn-in and thinning are handled
            # by the membership test against the R-compatible retained index set.
            Z_sum += Z_n
            theta_sum += theta_i
            theta2_sum += theta_i**2
            if allocation_sampler == "exact":
                # ELBO contribution: sum(lfactorial(Z_nk)) - sum(lfactorial(Z_n))
                elbo += gammaln(Z_nk + 1).sum() - gammaln(Z_n + 1).sum()

    theta_mean = theta_sum / n_retained
    with np.errstate(invalid="ignore", divide="ignore"):
        theta_cv = np.sqrt(theta2_sum / n_retained - theta_mean**2) / theta_mean

    return SamplerResult(
        Z=Z_sum / n_retained,
        theta=theta_mean,
        theta_cv=theta_cv,
        elbo_constant=elbo / n_retained,
    )


def _sample_theta_inner(
    X_n: np.ndarray,
    phi: np.ndarray,
    options: InferenceOptions,
    rng: np.random.Generator,
) -> SamplerResult:
    """Run one theta-only Gibbs chain.

    The sampler still draws latent allocations internally because theta's
    Dirichlet posterior is conditioned on component totals, but it discards
    gene-level ``Z`` after each iteration.
    """
    allocation_sampler = str(options["allocation_sampler"])
    K, G = phi.shape
    gibbs_idx = _get_gibbs_idx(options)
    n_retained = len(gibbs_idx)
    max_iter = max(gibbs_idx) + 1

    theta_i = np.full(K, 1.0 / K)
    theta_sum = np.zeros(K)
    theta2_sum = np.zeros(K)

    for i in range(max_iter):
        prob_mat = phi * theta_i[:, np.newaxis]
        Z_nk = np.zeros(K)
        if allocation_sampler == "exact":
            for g in range(G):
                p = prob_mat[:, g]
                s = p.sum()
                if s > 0:
                    Z_nk += rng.multinomial(int(X_n[g]), p / s)
        else:
            # Theta-only mode only needs component totals, so the full Poisson
            # allocation matrix is immediately collapsed across genes.
            denom = prob_mat.sum(axis=0, keepdims=True)
            probs = np.divide(prob_mat, denom, out=np.zeros_like(prob_mat), where=denom > 0.0)
            rates = probs.T * X_n[:, np.newaxis]
            Z_nk = rng.poisson(rates).sum(axis=0).astype(np.float64)

        gammas = rng.gamma(shape=Z_nk + float(options["alpha"]))
        theta_i = gammas / gammas.sum()

        if i in gibbs_idx:
            theta_sum += theta_i
            theta2_sum += theta_i**2

    theta_mean = theta_sum / n_retained
    with np.errstate(invalid="ignore", divide="ignore"):
        theta_cv = np.sqrt(theta2_sum / n_retained - theta_mean**2) / theta_mean

    return SamplerResult(
        Z=np.zeros((G, K)),
        theta=theta_mean,
        theta_cv=theta_cv,
        elbo_constant=0.0,
    )


class NumpyGibbsBackend:
    """Reference Gibbs backend implemented with NumPy random generators.

    This is the default backend because it is simple, dependency-light, and
    closest to the BayesPrism Gibbs target.  It favors clarity and equivalence
    over throughput; InstaPrism and Torch backends are the preferred speed
    paths.
    """

    def normalize_options(self, options: InferenceOptions | None) -> NormalizedInferenceOptions:
        return normalize_gibbs_options(options, backend_name=type(self).__name__)

    def _make_rng(self, options: InferenceOptions, n: int) -> np.random.Generator:
        seed_value = options["seed"]
        seed = None if seed_value is None else int(seed_value) + n
        return np.random.default_rng(seed)

    def sample_joint(
        self,
        X_n: np.ndarray,
        phi: np.ndarray,
        options: InferenceOptions,
    ) -> SamplerResult:
        normalized = self.normalize_options(options)
        return _sample_joint_inner(X_n, phi, normalized, self._make_rng(normalized, 0))

    def sample_theta_only(
        self,
        X_n: np.ndarray,
        phi: np.ndarray,
        options: InferenceOptions,
    ) -> SamplerResult:
        normalized = self.normalize_options(options)
        return _sample_theta_inner(X_n, phi, normalized, self._make_rng(normalized, 0))

    def sample_joint_conditional(
        self,
        X_n: np.ndarray,
        phi: np.ndarray,
        options: InferenceOptions,
        theta_fixed: np.ndarray,
        fixed_mask: np.ndarray,
    ) -> SamplerResult:
        normalized = self.normalize_options(options)
        return sample_joint_conditional_gibbs(
            X_n, phi, normalized, theta_fixed, fixed_mask, self._make_rng(normalized, 0)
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
        normalized = self.normalize_options(options)

        def _run_one(n: int) -> SamplerResult:
            return sample_joint_conditional_gibbs(
                X[n],
                phi,
                normalized,
                theta_fixed[n],
                fixed_mask,
                self._make_rng(normalized, n),
            )

        results: list[SamplerResult] = Parallel(n_jobs=n_jobs, backend="loky")(
            delayed(_run_one)(n)
            for n in progress_mod.iter_progress(
                range(X.shape[0]),
                enabled=progress,
                total=X.shape[0],
                desc="conditional Gibbs",
            )
        )
        return (
            np.stack([r.Z for r in results]),
            np.stack([r.theta for r in results]),
            np.stack([r.theta_cv for r in results]),
            float(sum(r.elbo_constant for r in results)),
        )

    def run_all_joint(
        self,
        X: np.ndarray,
        phi: np.ndarray,
        options: InferenceOptions,
        n_jobs: int = 1,
        progress: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        normalized = self.normalize_options(options)
        N = X.shape[0]

        def _run_one(n: int) -> SamplerResult:
            return _sample_joint_inner(X[n], phi, normalized, self._make_rng(normalized, n))

        results: list[SamplerResult] = Parallel(n_jobs=n_jobs, backend="loky")(
            delayed(_run_one)(n)
            for n in progress_mod.iter_progress(
                range(N), enabled=progress, total=N, desc="Gibbs samples"
            )
        )

        Z_NGK = np.stack([r.Z for r in results])  # (N, G, K)
        theta_NK = np.stack([r.theta for r in results])  # (N, K)
        theta_cv_NK = np.stack([r.theta_cv for r in results])  # (N, K)
        elbo = sum(r.elbo_constant for r in results)

        return Z_NGK, theta_NK, theta_cv_NK, elbo

    def run_all_theta_only(
        self,
        X: np.ndarray,
        phi: np.ndarray,
        options: InferenceOptions,
        n_jobs: int = 1,
        progress: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        normalized = self.normalize_options(options)
        N = X.shape[0]

        def _run_one(n: int) -> SamplerResult:
            return _sample_theta_inner(X[n], phi, normalized, self._make_rng(normalized, n))

        results: list[SamplerResult] = Parallel(n_jobs=n_jobs, backend="loky")(
            delayed(_run_one)(n)
            for n in progress_mod.iter_progress(
                range(N), enabled=progress, total=N, desc="theta samples"
            )
        )

        theta_NK = np.stack([r.theta for r in results])
        theta_cv_NK = np.stack([r.theta_cv for r in results])
        return theta_NK, theta_cv_NK


assert isinstance(NumpyGibbsBackend(), SamplerBackend)
