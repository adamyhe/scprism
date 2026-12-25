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
from .conditional import _sample_dirichlet_scaled, sample_joint_conditional_gibbs
from .numba_gibbs import (
    run_joint_conditional_numba,
    run_joint_conditional_stats_numba,
    run_joint_merged_numba,
    run_joint_merged_stats_numba,
    run_joint_numba,
    run_theta_only_numba,
    run_theta_only_tumor_numba,
)
from .protocol import (
    InferenceOptions,
    NormalizedInferenceOptions,
    SamplerBackend,
    SamplerResult,
    dense_chunk_bounds,
    dense_rows,
    normalize_gibbs_options,
    prepare_theta_init,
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
    theta_init: np.ndarray | None = None,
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

    theta_i = (
        np.array(theta_init, dtype=np.float64, copy=True)
        if theta_init is not None
        else np.full(K, 1.0 / K)
    )
    Z_sum = np.zeros((G, K))
    theta_mean = np.zeros(K)
    theta_m2 = np.zeros(K)
    n_ret_seen = 0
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

        # --- sample theta_n: Dirichlet via Gamma trick (underflow-safe) ---
        Z_nk = Z_n.sum(axis=0)  # (K,)
        theta_i = _sample_dirichlet_scaled(rng, Z_nk + float(options["alpha"]), 1.0)

        if i in gibbs_idx:
            # Accumulate retained states via Welford online moments.
            Z_sum += Z_n
            n_ret_seen += 1
            delta = theta_i - theta_mean
            theta_mean += delta / n_ret_seen
            theta_m2 += delta * (theta_i - theta_mean)
            if allocation_sampler == "exact":
                # ELBO contribution: sum(lfactorial(Z_nk)) - sum(lfactorial(Z_n))
                elbo += gammaln(Z_nk + 1).sum() - gammaln(Z_n + 1).sum()

    var = np.maximum(theta_m2 / n_retained, 0.0)
    theta_cv = np.full(K, np.nan, dtype=np.float64)
    pos_m = theta_mean > 0.0
    theta_cv[pos_m] = np.sqrt(var[pos_m]) / theta_mean[pos_m]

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
    theta_init: np.ndarray | None = None,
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

    theta_i = (
        np.array(theta_init, dtype=np.float64, copy=True)
        if theta_init is not None
        else np.full(K, 1.0 / K)
    )
    theta_mean = np.zeros(K)
    theta_m2 = np.zeros(K)
    n_ret_seen = 0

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

        theta_i = _sample_dirichlet_scaled(rng, Z_nk + float(options["alpha"]), 1.0)

        if i in gibbs_idx:
            n_ret_seen += 1
            delta = theta_i - theta_mean
            theta_mean += delta / n_ret_seen
            theta_m2 += delta * (theta_i - theta_mean)

    var = np.maximum(theta_m2 / n_retained, 0.0)
    theta_cv = np.full(K, np.nan, dtype=np.float64)
    pos_m = theta_mean > 0.0
    theta_cv[pos_m] = np.sqrt(var[pos_m]) / theta_mean[pos_m]

    return SamplerResult(
        Z=np.zeros((G, K)),
        theta=theta_mean,
        theta_cv=theta_cv,
        elbo_constant=0.0,
    )


def _numba_kwargs(options: NormalizedInferenceOptions) -> dict[str, object]:
    seed_val = options["seed"]
    return {
        "chain_length": int(options["chain_length"]),  # type: ignore[arg-type]
        "burn_in": int(options["burn_in"]),  # type: ignore[arg-type]
        "thinning": int(options["thinning"]),  # type: ignore[arg-type]
        "alpha": float(options["alpha"]),  # type: ignore[arg-type]
        "use_poisson": str(options["allocation_sampler"]) == "poisson",
        "seed": None if seed_val is None else int(seed_val),  # type: ignore[arg-type]
    }


class NumpyGibbsBackend:
    """CPU Gibbs backend powered by fused SIMD-tiled Numba kernels.

    By default (``use_numba=True``) all Gibbs modes dispatch to the fused
    Numba kernels in :mod:`scprism.sampler.numba_gibbs`, which avoid
    per-iteration ``(N, G, K)`` temporaries, parallelize across samples with
    ``numba.prange``, and support merged cell-type ``Z`` accumulation and
    batched tumor/conditional passes. Pass ``use_numba=False`` to run the
    pure-NumPy reference implementation instead.
    """

    def __init__(self, *, use_numba: bool = True) -> None:
        self._use_numba = bool(use_numba)

    @property
    def uses_numba(self) -> bool:
        return self._use_numba

    @property
    def supports_merged_joint(self) -> bool:
        return self._use_numba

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
        *,
        compute_elbo: bool = False,
        theta_init: np.ndarray | None = None,
    ) -> SamplerResult:
        normalized = self.normalize_options(options)
        ti = prepare_theta_init(theta_init, 1, phi.shape[0])
        if self._use_numba:
            X_2d = np.asarray(X_n, dtype=np.float64)[np.newaxis, :]
            Z, theta, theta_cv, elbo = run_joint_numba(
                X_2d,
                phi,
                n_jobs=1,
                compute_elbo=compute_elbo,
                theta_init=ti,
                **_numba_kwargs(normalized),  # type: ignore[arg-type]
            )
            return SamplerResult(Z=Z[0], theta=theta[0], theta_cv=theta_cv[0], elbo_constant=elbo)
        return _sample_joint_inner(
            X_n,
            phi,
            normalized,
            self._make_rng(normalized, 0),
            theta_init=ti[0] if ti is not None else None,
        )

    def sample_theta_only(
        self,
        X_n: np.ndarray,
        phi: np.ndarray,
        options: InferenceOptions,
        *,
        theta_init: np.ndarray | None = None,
    ) -> SamplerResult:
        normalized = self.normalize_options(options)
        ti = prepare_theta_init(theta_init, 1, phi.shape[0])
        if self._use_numba:
            X_2d = np.asarray(X_n, dtype=np.float64)[np.newaxis, :]
            theta, theta_cv = run_theta_only_numba(
                X_2d,
                phi,
                n_jobs=1,
                theta_init=ti,
                **_numba_kwargs(normalized),  # type: ignore[arg-type]
            )
            K, G = phi.shape
            return SamplerResult(
                Z=np.zeros((G, K), dtype=np.float64),
                theta=theta[0],
                theta_cv=theta_cv[0],
                elbo_constant=0.0,
            )
        return _sample_theta_inner(
            X_n,
            phi,
            normalized,
            self._make_rng(normalized, 0),
            theta_init=ti[0] if ti is not None else None,
        )

    def sample_joint_conditional(
        self,
        X_n: np.ndarray,
        phi: np.ndarray,
        options: InferenceOptions,
        theta_fixed: np.ndarray,
        fixed_mask: np.ndarray,
        *,
        compute_elbo: bool = False,
        theta_init: np.ndarray | None = None,
    ) -> SamplerResult:
        normalized = self.normalize_options(options)
        ti = prepare_theta_init(
            theta_init, 1, phi.shape[0], theta_fixed=theta_fixed, fixed_mask=fixed_mask
        )
        if self._use_numba:
            X_2d = np.asarray(X_n, dtype=np.float64)[np.newaxis, :]
            tf_2d = np.asarray(theta_fixed, dtype=np.float64)[np.newaxis, :]
            Z, theta, theta_cv, elbo = run_joint_conditional_numba(
                X_2d,
                phi,
                tf_2d,
                fixed_mask,
                n_jobs=1,
                compute_elbo=compute_elbo,
                theta_init=ti,
                **_numba_kwargs(normalized),  # type: ignore[arg-type]
            )
            return SamplerResult(Z=Z[0], theta=theta[0], theta_cv=theta_cv[0], elbo_constant=elbo)
        return sample_joint_conditional_gibbs(
            X_n,
            phi,
            normalized,
            theta_fixed,
            fixed_mask,
            self._make_rng(normalized, 0),
            compute_elbo=compute_elbo,
            theta_init=ti[0] if ti is not None else None,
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
        compute_elbo: bool = False,
        theta_init: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        normalized = self.normalize_options(options)
        ti = prepare_theta_init(
            theta_init, X.shape[0], phi.shape[0], theta_fixed=theta_fixed, fixed_mask=fixed_mask
        )
        if self._use_numba:
            kw = _numba_kwargs(normalized)
            bounds = dense_chunk_bounds(X, itemsize=8)
            Z_parts: list[np.ndarray] = []
            th_parts: list[np.ndarray] = []
            cv_parts: list[np.ndarray] = []
            elbo_total = 0.0
            for start, end in progress_mod.iter_progress(
                bounds, enabled=progress, total=len(bounds), desc="conditional Gibbs"
            ):
                Z_c, th_c, cv_c, elbo_c = run_joint_conditional_numba(
                    dense_rows(X, start, end),
                    phi,
                    theta_fixed[start:end],
                    fixed_mask,
                    n_jobs=n_jobs,
                    sample_offset=start,
                    compute_elbo=compute_elbo,
                    theta_init=ti[start:end] if ti is not None else None,
                    **kw,  # type: ignore[arg-type]
                )
                Z_parts.append(Z_c)
                th_parts.append(th_c)
                cv_parts.append(cv_c)
                elbo_total += elbo_c
            if len(Z_parts) == 1:
                return Z_parts[0], th_parts[0], cv_parts[0], elbo_total
            return (
                np.concatenate(Z_parts, axis=0),
                np.concatenate(th_parts, axis=0),
                np.concatenate(cv_parts, axis=0),
                elbo_total,
            )

        def _run_one(n: int) -> SamplerResult:
            return sample_joint_conditional_gibbs(
                dense_rows(X, n, n + 1)[0],
                phi,
                normalized,
                theta_fixed[n],
                fixed_mask,
                self._make_rng(normalized, n),
                compute_elbo=compute_elbo,
                theta_init=ti[n] if ti is not None else None,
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

    def run_all_joint_conditional_stats(
        self,
        X: np.ndarray,
        phi: np.ndarray,
        options: InferenceOptions,
        theta_fixed: np.ndarray,
        fixed_mask: np.ndarray,
        n_jobs: int = 1,
        progress: bool = False,
        compute_elbo: bool = False,
        theta_init: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Conditional Gibbs returning reduced ``Z_gt`` ``(G, K)`` without ``(N, G, K)``."""
        normalized = self.normalize_options(options)
        ti = prepare_theta_init(
            theta_init, X.shape[0], phi.shape[0], theta_fixed=theta_fixed, fixed_mask=fixed_mask
        )
        if not self._use_numba:
            Z, theta, theta_cv, elbo = self.run_all_joint_conditional(
                X,
                phi,
                normalized,
                theta_fixed,
                fixed_mask,
                n_jobs=n_jobs,
                progress=progress,
                compute_elbo=compute_elbo,
                theta_init=ti,
            )
            return Z.sum(axis=0), theta, theta_cv, elbo
        kw = _numba_kwargs(normalized)
        bounds = dense_chunk_bounds(X, itemsize=8)
        Z_gt_acc: np.ndarray | None = None
        th_parts: list[np.ndarray] = []
        cv_parts: list[np.ndarray] = []
        elbo_total = 0.0
        for start, end in progress_mod.iter_progress(
            bounds, enabled=progress, total=len(bounds), desc="conditional Gibbs"
        ):
            Z_gt_c, th_c, cv_c, elbo_c = run_joint_conditional_stats_numba(
                dense_rows(X, start, end),
                phi,
                theta_fixed[start:end],
                fixed_mask,
                n_jobs=n_jobs,
                sample_offset=start,
                compute_elbo=compute_elbo,
                theta_init=ti[start:end] if ti is not None else None,
                **kw,  # type: ignore[arg-type]
            )
            Z_gt_acc = Z_gt_c if Z_gt_acc is None else Z_gt_acc + Z_gt_c
            th_parts.append(th_c)
            cv_parts.append(cv_c)
            elbo_total += elbo_c
        assert Z_gt_acc is not None
        if len(th_parts) == 1:
            return Z_gt_acc, th_parts[0], cv_parts[0], elbo_total
        return (
            Z_gt_acc,
            np.concatenate(th_parts, axis=0),
            np.concatenate(cv_parts, axis=0),
            elbo_total,
        )

    def run_all_joint(
        self,
        X: np.ndarray,
        phi: np.ndarray,
        options: InferenceOptions,
        n_jobs: int = 1,
        progress: bool = False,
        compute_elbo: bool = False,
        theta_init: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        normalized = self.normalize_options(options)
        ti = prepare_theta_init(theta_init, X.shape[0], phi.shape[0])
        if self._use_numba:
            kw = _numba_kwargs(normalized)
            bounds = dense_chunk_bounds(X, itemsize=8)
            Z_parts: list[np.ndarray] = []
            th_parts: list[np.ndarray] = []
            cv_parts: list[np.ndarray] = []
            elbo_total = 0.0
            for start, end in progress_mod.iter_progress(
                bounds, enabled=progress, total=len(bounds), desc="Gibbs samples"
            ):
                Z_c, th_c, cv_c, elbo_c = run_joint_numba(
                    dense_rows(X, start, end),
                    phi,
                    n_jobs=n_jobs,
                    sample_offset=start,
                    compute_elbo=compute_elbo,
                    theta_init=ti[start:end] if ti is not None else None,
                    **kw,  # type: ignore[arg-type]
                )
                Z_parts.append(Z_c)
                th_parts.append(th_c)
                cv_parts.append(cv_c)
                elbo_total += elbo_c
            if len(Z_parts) == 1:
                return Z_parts[0], th_parts[0], cv_parts[0], elbo_total
            return (
                np.concatenate(Z_parts, axis=0),
                np.concatenate(th_parts, axis=0),
                np.concatenate(cv_parts, axis=0),
                elbo_total,
            )

        N = X.shape[0]

        def _run_one(n: int) -> SamplerResult:
            return _sample_joint_inner(
                dense_rows(X, n, n + 1)[0],
                phi,
                normalized,
                self._make_rng(normalized, n),
                theta_init=ti[n] if ti is not None else None,
            )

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

    def run_all_joint_merged(
        self,
        X: np.ndarray,
        phi: np.ndarray,
        options: InferenceOptions,
        state_to_type: np.ndarray,
        n_types: int,
        n_jobs: int = 1,
        progress: bool = False,
        compute_elbo: bool = False,
        theta_init: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Joint Gibbs accumulating cell-type ``Z`` ``(N, G, n_types)`` directly."""
        if not self._use_numba:
            raise RuntimeError(
                "run_all_joint_merged is only supported when NumpyGibbsBackend(use_numba=True)"
            )
        normalized = self.normalize_options(options)
        ti = prepare_theta_init(theta_init, X.shape[0], phi.shape[0])
        kw = _numba_kwargs(normalized)
        bounds = dense_chunk_bounds(X, itemsize=8)
        Z_parts: list[np.ndarray] = []
        th_parts: list[np.ndarray] = []
        cv_parts: list[np.ndarray] = []
        elbo_total = 0.0
        for start, end in progress_mod.iter_progress(
            bounds, enabled=progress, total=len(bounds), desc="Gibbs samples"
        ):
            Z_c, th_c, cv_c, elbo_c = run_joint_merged_numba(
                dense_rows(X, start, end),
                phi,
                state_to_type,
                n_types,
                n_jobs=n_jobs,
                sample_offset=start,
                compute_elbo=compute_elbo,
                theta_init=ti[start:end] if ti is not None else None,
                **kw,  # type: ignore[arg-type]
            )
            Z_parts.append(Z_c)
            th_parts.append(th_c)
            cv_parts.append(cv_c)
            elbo_total += elbo_c
        if len(Z_parts) == 1:
            return Z_parts[0], th_parts[0], cv_parts[0], elbo_total
        return (
            np.concatenate(Z_parts, axis=0),
            np.concatenate(th_parts, axis=0),
            np.concatenate(cv_parts, axis=0),
            elbo_total,
        )

    def run_all_joint_merged_stats(
        self,
        X: np.ndarray,
        phi: np.ndarray,
        options: InferenceOptions,
        state_to_type: np.ndarray,
        n_types: int,
        mal_idx: int = -1,
        n_jobs: int = 1,
        progress: bool = False,
        compute_elbo: bool = False,
        theta_init: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, np.ndarray, float]:
        """Joint Gibbs accumulating cell-type ``Z_gt`` ``(G, n_types)`` (and optional
        ``Z_ng_mal`` ``(N, G)`` when ``mal_idx >= 0``) without materializing ``(N, G, n_types)``.
        """
        normalized = self.normalize_options(options)
        N = X.shape[0]
        K, G = phi.shape
        ti = prepare_theta_init(theta_init, N, K)
        save_mal = int(mal_idx) >= 0

        if self._use_numba:
            kw = _numba_kwargs(normalized)
            bounds = dense_chunk_bounds(X, itemsize=8)
            Z_gt_acc: np.ndarray | None = None
            Z_mal_parts: list[np.ndarray] = []
            th_parts: list[np.ndarray] = []
            cv_parts: list[np.ndarray] = []
            elbo_total = 0.0
            for start, end in progress_mod.iter_progress(
                bounds, enabled=progress, total=len(bounds), desc="Gibbs samples"
            ):
                Z_gt_c, Z_mal_c, th_c, cv_c, elbo_c = run_joint_merged_stats_numba(
                    dense_rows(X, start, end),
                    phi,
                    state_to_type,
                    n_types,
                    mal_idx=mal_idx,
                    n_jobs=n_jobs,
                    sample_offset=start,
                    compute_elbo=compute_elbo,
                    theta_init=ti[start:end] if ti is not None else None,
                    **kw,  # type: ignore[arg-type]
                )
                Z_gt_acc = Z_gt_c if Z_gt_acc is None else Z_gt_acc + Z_gt_c
                if save_mal and Z_mal_c is not None:
                    Z_mal_parts.append(Z_mal_c)
                th_parts.append(th_c)
                cv_parts.append(cv_c)
                elbo_total += elbo_c
            if Z_gt_acc is None:
                Z_gt_acc = np.zeros((G, n_types), dtype=np.float64)
            Z_ng_mal = (
                (
                    Z_mal_parts[0]
                    if len(Z_mal_parts) == 1
                    else (
                        np.concatenate(Z_mal_parts, axis=0)
                        if Z_mal_parts
                        else np.empty((0, G), dtype=np.float64)
                    )
                )
                if save_mal
                else None
            )
            if len(th_parts) == 1:
                return Z_gt_acc, Z_ng_mal, th_parts[0], cv_parts[0], elbo_total
            return (
                Z_gt_acc,
                Z_ng_mal,
                np.concatenate(th_parts, axis=0) if th_parts else np.empty((0, K)),
                np.concatenate(cv_parts, axis=0) if cv_parts else np.empty((0, K)),
                elbo_total,
            )

        # Pure-NumPy fallback: reduce each sample's Z (G, K) into (G, n_types)
        # in bounded batches so (N, G, n_types) is never allocated.
        s2t = np.asarray(state_to_type, dtype=np.int64)
        type_states = [np.flatnonzero(s2t == t) for t in range(n_types)]
        Z_gt_out = np.zeros((G, n_types), dtype=np.float64)
        Z_ng_mal_out = np.empty((N, G), dtype=np.float64) if save_mal else None
        theta_out = np.empty((N, K), dtype=np.float64)
        cv_out = np.empty((N, K), dtype=np.float64)
        elbo_total = 0.0

        def _run_one_merged(
            n: int,
        ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, np.ndarray, float]:
            res = _sample_joint_inner(
                dense_rows(X, n, n + 1)[0],
                phi,
                normalized,
                self._make_rng(normalized, n),
                theta_init=ti[n] if ti is not None else None,
            )
            z_ct = np.empty((G, n_types), dtype=np.float64)
            for t, idxs in enumerate(type_states):
                z_ct[:, t] = res.Z[:, idxs].sum(axis=1) if idxs.size else 0.0
            z_mal = z_ct[:, mal_idx].copy() if save_mal else None
            return z_ct, z_mal, res.theta, res.theta_cv, float(res.elbo_constant)

        # Process in modest batches so joblib never buffers N copies of (G, n_types).
        batch_step = max(1, min(N, max(int(n_jobs), 1) * 4)) if N > 0 else 1
        for start in progress_mod.iter_progress(
            range(0, N, batch_step),
            enabled=progress,
            total=(N + batch_step - 1) // batch_step if N > 0 else 0,
            desc="Gibbs samples",
        ):
            end = min(start + batch_step, N)
            batch_res: list[
                tuple[np.ndarray, np.ndarray | None, np.ndarray, np.ndarray, float]
            ] = Parallel(n_jobs=n_jobs, backend="loky")(
                delayed(_run_one_merged)(n) for n in range(start, end)
            )
            for offset, (z_ct, z_mal, th, cv, elbo_n) in enumerate(batch_res):
                n = start + offset
                Z_gt_out += z_ct
                if Z_ng_mal_out is not None and z_mal is not None:
                    Z_ng_mal_out[n] = z_mal
                theta_out[n] = th
                cv_out[n] = cv
                elbo_total += elbo_n

        return Z_gt_out, Z_ng_mal_out, theta_out, cv_out, elbo_total

    def run_all_theta_only(
        self,
        X: np.ndarray,
        phi: np.ndarray,
        options: InferenceOptions,
        n_jobs: int = 1,
        progress: bool = False,
        theta_init: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        normalized = self.normalize_options(options)
        ti = prepare_theta_init(theta_init, X.shape[0], phi.shape[0])
        if self._use_numba:
            kw = _numba_kwargs(normalized)
            bounds = dense_chunk_bounds(X, itemsize=8)
            th_parts: list[np.ndarray] = []
            cv_parts: list[np.ndarray] = []
            for start, end in progress_mod.iter_progress(
                bounds, enabled=progress, total=len(bounds), desc="theta samples"
            ):
                th_c, cv_c = run_theta_only_numba(
                    dense_rows(X, start, end),
                    phi,
                    n_jobs=n_jobs,
                    sample_offset=start,
                    theta_init=ti[start:end] if ti is not None else None,
                    **kw,  # type: ignore[arg-type]
                )
                th_parts.append(th_c)
                cv_parts.append(cv_c)
            if len(th_parts) == 1:
                return th_parts[0], cv_parts[0]
            return np.concatenate(th_parts, axis=0), np.concatenate(cv_parts, axis=0)

        N = X.shape[0]

        def _run_one(n: int) -> SamplerResult:
            return _sample_theta_inner(
                dense_rows(X, n, n + 1)[0],
                phi,
                normalized,
                self._make_rng(normalized, n),
                theta_init=ti[n] if ti is not None else None,
            )

        results: list[SamplerResult] = Parallel(n_jobs=n_jobs, backend="loky")(
            delayed(_run_one)(n)
            for n in progress_mod.iter_progress(
                range(N), enabled=progress, total=N, desc="theta samples"
            )
        )

        theta_NK = np.stack([r.theta for r in results])
        theta_cv_NK = np.stack([r.theta_cv for r in results])
        return theta_NK, theta_cv_NK

    def run_all_theta_only_tumor(
        self,
        mixture: np.ndarray,
        psi_mal: np.ndarray,
        psi_env: np.ndarray,
        options: InferenceOptions,
        n_jobs: int = 1,
        progress: bool = False,
        theta_init: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Batched tumor-mode final theta pass for ``[psi_mal[n]; psi_env]``."""
        normalized = self.normalize_options(options)
        K_tum = psi_env.shape[0] + 1
        ti = prepare_theta_init(theta_init, mixture.shape[0], K_tum)
        if self._use_numba:
            kw = _numba_kwargs(normalized)
            bounds = dense_chunk_bounds(mixture, itemsize=8)
            th_parts: list[np.ndarray] = []
            cv_parts: list[np.ndarray] = []
            for start, end in progress_mod.iter_progress(
                bounds, enabled=progress, total=len(bounds), desc="tumor theta samples"
            ):
                th_c, cv_c = run_theta_only_tumor_numba(
                    dense_rows(mixture, start, end),
                    psi_mal[start:end],
                    psi_env,
                    n_jobs=n_jobs,
                    sample_offset=start,
                    theta_init=ti[start:end] if ti is not None else None,
                    **kw,  # type: ignore[arg-type]
                )
                th_parts.append(th_c)
                cv_parts.append(cv_c)
            if len(th_parts) == 1:
                return th_parts[0], cv_parts[0]
            return np.concatenate(th_parts, axis=0), np.concatenate(cv_parts, axis=0)

        N = mixture.shape[0]

        def _run_one(n: int) -> SamplerResult:
            phi_n = np.vstack([psi_mal[n], psi_env])
            nonzero = phi_n.max(axis=0) > 0
            row_n = dense_rows(mixture, n, n + 1)[0]
            return _sample_theta_inner(
                row_n[nonzero],
                phi_n[:, nonzero],
                normalized,
                self._make_rng(normalized, n),
                theta_init=ti[n] if ti is not None else None,
            )

        results: list[SamplerResult] = Parallel(n_jobs=n_jobs, backend="loky")(
            delayed(_run_one)(n)
            for n in progress_mod.iter_progress(
                range(N), enabled=progress, total=N, desc="tumor theta samples"
            )
        )
        return np.stack([r.theta for r in results]), np.stack([r.theta_cv for r in results])


assert isinstance(NumpyGibbsBackend(), SamplerBackend)
