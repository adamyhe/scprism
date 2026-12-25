"""Conditional E-step samplers for tumor embedding.

Embedding updates hold already inferred non-malignant fractions fixed and
redistribute only the remaining tumor mass across malignant programs.  The
helpers here share validation and batching logic across backend implementations.
"""

from __future__ import annotations

import inspect

import numpy as np
from joblib import Parallel, delayed
from scipy.special import gammaln

from .. import progress as progress_mod
from .protocol import InferenceOptions, SamplerResult


def _get_gibbs_idx(options: InferenceOptions) -> frozenset[int]:
    """Return retained Gibbs iteration indices for conditional chains."""
    return frozenset(
        range(
            int(options["burn_in"]),
            int(options["chain_length"]),
            int(options["thinning"]),
        )
    )


def _validate_conditional_inputs(
    X_n: np.ndarray,
    phi: np.ndarray,
    theta_fixed: np.ndarray,
    fixed_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Validate conditional inputs and return free indices plus tumor mass.

    ``fixed_mask`` marks theta entries that must remain fixed.  The free entries
    are constrained to sum to ``tau = 1 - sum(theta_fixed[fixed_mask])``.
    """
    X_n = np.asarray(X_n, dtype=np.float64)
    phi = np.asarray(phi, dtype=np.float64)
    theta_fixed = np.asarray(theta_fixed, dtype=np.float64)
    fixed_mask = np.asarray(fixed_mask, dtype=bool)
    if phi.ndim != 2:
        raise ValueError("phi must be 2-D")
    K, G = phi.shape
    if X_n.shape != (G,):
        raise ValueError("X_n length must match phi columns")
    if theta_fixed.shape != (K,):
        raise ValueError("theta_fixed length must match phi rows")
    if fixed_mask.shape != (K,):
        raise ValueError("fixed_mask length must match phi rows")
    if not np.any(~fixed_mask):
        raise ValueError("at least one free theta entry is required")
    if np.any(theta_fixed[fixed_mask] < 0):
        raise ValueError("fixed theta entries must be non-negative")
    tau = 1.0 - float(theta_fixed[fixed_mask].sum())
    if tau < -1e-8:
        raise ValueError("fixed theta entries sum to more than one")
    tau = max(tau, 0.0)
    free_idx = np.flatnonzero(~fixed_mask)
    return X_n, phi, theta_fixed, fixed_mask, free_idx, tau


def _sample_dirichlet_scaled(
    rng: np.random.Generator,
    shapes: np.ndarray,
    scale: float,
) -> np.ndarray:
    """Sample ``scale * Dirichlet(shapes)`` without small-shape Gamma underflow."""
    theta, _ = _sample_dirichlet_scaled_with_log(rng, shapes, scale, need_log=False)
    return theta


def _sample_dirichlet_scaled_with_log(
    rng: np.random.Generator,
    shapes: np.ndarray,
    scale: float,
    *,
    need_log: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample ``scale * Dirichlet(shapes)`` and (when ``need_log``) exact ``log(theta)``."""
    shapes_arr = np.asarray(shapes, dtype=np.float64)
    if shapes_arr.size == 0 or scale <= 0.0:
        zeros = np.zeros_like(shapes_arr, dtype=np.float64)
        return zeros, np.full_like(shapes_arr, -np.inf, dtype=np.float64)
    pos = shapes_arr > 0.0
    if not np.any(pos):
        zeros = np.zeros_like(shapes_arr, dtype=np.float64)
        return zeros, np.full_like(shapes_arr, -np.inf, dtype=np.float64)
    if (not need_log) and np.any(shapes_arr >= 1.0):
        gammas = np.where(pos, rng.gamma(shape=np.where(pos, shapes_arr, 1.0)), 0.0)
        gamma_sum = float(gammas.sum())
        if gamma_sum > 0.0:
            return scale * (gammas / gamma_sum), np.empty(0, dtype=np.float64)
    # Exact log-space Marsaglia-Tsang boost: log G_a = log G_{a+1} + log(U) / a.
    # Avoids float64 underflow when shapes < 1 (e.g. zero free reads at alpha=1e-8)
    # and preserves finite log(theta) even when exp(log(theta)) underflows to 0.0.
    small = pos & (shapes_arr < 1.0)
    base_shape = np.where(small, shapes_arr + 1.0, np.where(pos, shapes_arr, 1.0))
    base = rng.gamma(shape=base_shape)
    u = 1.0 - rng.random(shapes_arr.shape)  # strictly in (0, 1]
    log_g = np.where(
        pos,
        np.log(np.maximum(base, 1e-300))
        + np.where(small, np.log(u) / np.where(small, shapes_arr, 1.0), 0.0),
        -np.inf,
    )
    max_lg = float(np.max(log_g))
    e = np.where(pos, np.exp(log_g - max_lg), 0.0)
    e_sum = float(e.sum())
    theta = scale * (e / e_sum)
    if need_log:
        log_norm = max_lg + float(np.log(e_sum))
        log_theta = np.where(pos, float(np.log(scale)) + log_g - log_norm, -np.inf)
        return theta, log_theta
    return theta, np.empty(0, dtype=np.float64)


def sample_joint_conditional_gibbs(
    X_n: np.ndarray,
    phi: np.ndarray,
    options: InferenceOptions,
    theta_fixed: np.ndarray,
    fixed_mask: np.ndarray,
    rng: np.random.Generator,
    *,
    compute_elbo: bool = False,
    theta_init: np.ndarray | None = None,
) -> SamplerResult:
    """Conditional Gibbs sampler with fixed theta entries.

    Free theta entries are sampled on the simplex and then scaled by the
    remaining mass ``tau = 1 - sum(theta_fixed[fixed_mask])``.  Exact mode
    samples constrained multinomial allocations; Poisson mode keeps the Gibbs
    chain but replaces each allocation draw with independent Poisson draws.
    """
    allocation_sampler = str(options["allocation_sampler"])
    X_n, phi, theta_fixed, fixed_mask, free_idx, tau = _validate_conditional_inputs(
        X_n, phi, theta_fixed, fixed_mask
    )
    K, G = phi.shape
    gibbs_idx = _get_gibbs_idx(options)
    n_retained = len(gibbs_idx)
    if n_retained == 0:
        raise ValueError("Gibbs control retains no samples")
    max_iter = max(gibbs_idx) + 1

    theta_i = np.zeros(K, dtype=np.float64)
    theta_i[fixed_mask] = theta_fixed[fixed_mask]
    if theta_init is not None:
        ti = np.asarray(theta_init, dtype=np.float64)
        free_sum = float(ti[free_idx].sum())
        if tau <= 0.0:
            theta_i[free_idx] = 0.0
        elif free_sum > 0.0:
            theta_i[free_idx] = ti[free_idx] * (tau / free_sum)
        else:
            theta_i[free_idx] = tau / len(free_idx)
    else:
        theta_i[free_idx] = tau / len(free_idx)
    Z_sum = np.zeros((G, K), dtype=np.float64)
    theta_mean = np.zeros(K, dtype=np.float64)
    theta_m2 = np.zeros(K, dtype=np.float64)
    n_ret_seen = 0
    elbo = 0.0
    alpha = float(options["alpha"])

    for i in range(max_iter):
        # Allocation probabilities include fixed and free components; only the
        # free component totals are used to resample theta below.
        prob_mat = phi * theta_i[:, np.newaxis]
        if allocation_sampler == "exact":
            Z_n = np.empty((G, K), dtype=np.float64)
            for g in range(G):
                p = prob_mat[:, g]
                s = p.sum()
                if s > 0:
                    Z_n[g] = rng.multinomial(int(X_n[g]), p / s)
                else:
                    Z_n[g] = 0.0
        else:
            denom = prob_mat.sum(axis=0, keepdims=True)
            probs = np.divide(prob_mat, denom, out=np.zeros_like(prob_mat), where=denom > 0.0)
            Z_n = rng.poisson(probs.T * X_n[:, np.newaxis]).astype(np.float64)

        track_elbo_step = (i in gibbs_idx) and compute_elbo and (allocation_sampler == "exact")
        if tau > 0:
            th_free, log_th_free = _sample_dirichlet_scaled_with_log(
                rng,
                Z_n[:, free_idx].sum(axis=0) + float(options["alpha"]),
                tau,
                need_log=track_elbo_step,
            )
            theta_i[free_idx] = th_free
        else:
            theta_i[free_idx] = 0.0
            log_th_free = np.empty(0, dtype=np.float64)
        theta_i[fixed_mask] = theta_fixed[fixed_mask]

        if i in gibbs_idx:
            # Retained states are averaged via Welford online moments (exact variance
            # without catastrophic cancellation at ultra-small CV).
            Z_sum += Z_n
            n_ret_seen += 1
            delta = theta_i - theta_mean
            theta_mean += delta / n_ret_seen
            theta_m2 += delta * (theta_i - theta_mean)
            if track_elbo_step:
                Z_nk = Z_n.sum(axis=0)
                elbo_terms = -float(gammaln(Z_n + 1.0).sum())
                if tau > 0.0:
                    elbo_terms += float(((Z_nk[free_idx] + (alpha - 1.0)) * log_th_free).sum())
                fixed_pos = fixed_mask & (theta_i > 0.0)
                if np.any(fixed_pos):
                    elbo_terms += float(
                        ((Z_nk[fixed_pos] + (alpha - 1.0)) * np.log(theta_i[fixed_pos])).sum()
                    )
                elbo += elbo_terms

    var = np.maximum(theta_m2 / n_retained, 0.0)
    theta_cv = np.full(K, np.nan, dtype=np.float64)
    pos_m = theta_mean > 0.0
    theta_cv[pos_m] = np.sqrt(var[pos_m]) / theta_mean[pos_m]
    theta_cv[fixed_mask] = 0.0
    if tau <= 0.0:
        theta_cv[free_idx] = 0.0

    elbo_out = (elbo / n_retained) if (compute_elbo and allocation_sampler == "exact") else 0.0
    return SamplerResult(
        Z=Z_sum / n_retained,
        theta=theta_mean,
        theta_cv=theta_cv,
        elbo_constant=elbo_out,
    )


def _accepts_kwarg(fn: object, name: str) -> bool:
    try:
        sig = inspect.signature(fn)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False
    for p in sig.parameters.values():
        if p.kind == inspect.Parameter.VAR_KEYWORD or p.name == name:
            return True
    return False


def run_all_joint_conditional(
    X: np.ndarray,
    phi: np.ndarray,
    options: InferenceOptions,
    theta_fixed: np.ndarray,
    fixed_mask: np.ndarray,
    backend: object,
    n_jobs: int = 1,
    progress: bool = False,
    compute_elbo: bool = False,
    theta_init: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Run an object's ``sample_joint_conditional`` over all samples."""
    batch = getattr(backend, "run_all_joint_conditional", None)
    if batch is not None:
        extra: dict[str, object] = {}
        if compute_elbo and _accepts_kwarg(batch, "compute_elbo"):
            extra["compute_elbo"] = True
        if theta_init is not None and _accepts_kwarg(batch, "theta_init"):
            extra["theta_init"] = theta_init
        return batch(
            X,
            phi,
            options,
            theta_fixed,
            fixed_mask,
            n_jobs=n_jobs,
            progress=progress,
            **extra,
        )
    if not hasattr(backend, "sample_joint_conditional"):
        raise NotImplementedError(
            f"{type(backend).__name__} does not implement sample_joint_conditional"
        )
    X = np.asarray(X, dtype=np.float64)
    theta_fixed = np.asarray(theta_fixed, dtype=np.float64)
    pass_elbo = compute_elbo and _accepts_kwarg(backend.sample_joint_conditional, "compute_elbo")  # type: ignore[attr-defined]
    pass_ti = theta_init is not None and _accepts_kwarg(
        backend.sample_joint_conditional, "theta_init"  # type: ignore[attr-defined]
    )

    def _run_one(n: int) -> SamplerResult:
        extra_one: dict[str, object] = {}
        if pass_elbo:
            extra_one["compute_elbo"] = True
        if pass_ti:
            assert theta_init is not None
            extra_one["theta_init"] = theta_init[n]
        return backend.sample_joint_conditional(  # type: ignore[attr-defined]
            X[n], phi, options, theta_fixed[n], fixed_mask, **extra_one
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
