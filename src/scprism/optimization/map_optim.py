"""MAP optimization for per-cell-type gamma — port of optim_functions_map.R."""

from __future__ import annotations

import math
from collections.abc import Mapping

import numba
import numpy as np
from joblib import Parallel, delayed
from numba import prange

from .. import progress as progress_mod
from .._threading import set_numba_threads
from ..sampler._allocation import _parallel_is_safe
from ._kernels import _exp_nonpos_f64, _fast_max_f64, _step_and_changed_nb, _update_dir_nb
from .rcgminu import rcgminu
from .transforms import transform_phi, transform_phi_t

_FLOAT64_EPS = float(np.finfo(np.float64).eps)
_FLOAT64_MAX = float(np.finfo(np.float64).max)

OptimizationOptions = Mapping[str, object]
NormalizedOptimizationOptions = dict[str, object]


def _integer(value: object, name: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer")
    result = int(value)
    if result < minimum:
        qualifier = "positive" if minimum == 1 else f"at least {minimum}"
        raise ValueError(f"{name} must be {qualifier}")
    return result


def _finite_float(value: object, name: str, *, minimum: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise TypeError(f"{name} must be a number")
    result = float(value)
    if not np.isfinite(result) or result < minimum:
        raise ValueError(f"{name} must be finite and at least {minimum}")
    return result


def normalize_optimization_options(
    options: OptimizationOptions | None,
) -> NormalizedOptimizationOptions:
    """Validate and copy reference-optimization options.

    ``max_iter`` defaults to 500, not R BayesPrism's ``maxit = 100000``: 500 is
    what the R equivalence fixtures run, and it keeps the reference update
    cheap, at the cost of usually stopping before convergence. See the
    ``optimization_options`` entry of ``run_prism``'s docstring for the
    measured trade-off.
    """
    defaults: NormalizedOptimizationOptions = {
        "max_iter": 500,
        "trace": 0,
        "tol": 0.0,
        "max_na": 500,
        "sigma": 2.0,
        "optimizer": "MAP",
        "n_jobs": 1,
    }
    supplied = {} if options is None else dict(options)
    unknown = sorted(set(supplied) - set(defaults))
    if unknown:
        supported = ", ".join(sorted(defaults))
        unknown_text = ", ".join(unknown)
        raise ValueError(
            f"unknown optimization option(s): {unknown_text}; supported options are: {supported}"
        )
    normalized = dict(defaults)
    normalized.update(supplied)
    optimizer = str(normalized["optimizer"]).upper()
    if optimizer not in {"MAP", "MLE"}:
        raise ValueError("optimizer must be 'MAP' or 'MLE'")
    sigma = _finite_float(normalized["sigma"], "sigma", minimum=0.0)
    if sigma == 0.0:
        raise ValueError("sigma must be positive")
    normalized.update(
        {
            "max_iter": _integer(normalized["max_iter"], "max_iter", minimum=1),
            "trace": _integer(normalized["trace"], "trace", minimum=0),
            "tol": _finite_float(normalized["tol"], "tol", minimum=0.0),
            "max_na": _integer(normalized["max_na"], "max_na", minimum=1),
            "sigma": sigma,
            "optimizer": optimizer,
            "n_jobs": _integer(normalized["n_jobs"], "n_jobs", minimum=1),
        }
    )
    return normalized


def rcgminu_options(options: OptimizationOptions) -> dict[str, object]:
    return {
        "maxit": options["max_iter"],
        "trace": options["trace"],
        "tol": options["tol"],
        "maxNA": options["max_na"],
    }


def _logsumexp(x: np.ndarray) -> float:
    y = float(x.max())
    return y + float(np.log(np.sum(np.exp(x - y))))


def log_posterior_gamma(
    gamma_t: np.ndarray,
    phi_t: np.ndarray,
    phi_t_log: np.ndarray,
    Z_gt_t: np.ndarray,
    Z_t_t: float,
    prior_num: float,
) -> float:
    """Negative log posterior for per-cell-type gamma_t (scalar per gene)."""
    x = phi_t_log + gamma_t
    psi_t_log = x - _logsumexp(x)
    log_likelihood = float(np.nansum(Z_gt_t * psi_t_log))
    log_prior = float(np.sum(prior_num * gamma_t**2))
    return -(log_likelihood + log_prior)


def log_posterior_gamma_grad(
    gamma_t: np.ndarray,
    phi_t: np.ndarray,
    phi_t_log: np.ndarray,
    Z_gt_t: np.ndarray,
    Z_t_t: float,
    prior_num: float,
) -> np.ndarray:
    """Gradient of negative log posterior w.r.t. gamma_t."""
    psi_t = transform_phi_t(phi_t, gamma_t)
    ll_grad = Z_gt_t - Z_t_t * psi_t
    prior_grad = 2.0 * prior_num * gamma_t
    return -(ll_grad + prior_grad)


@numba.njit(cache=True, fastmath={"reassoc", "contract"})
def _map_eval_with_softmax_nb(
    gamma_t: np.ndarray,
    phi_t: np.ndarray,
    Z_clean: np.ndarray,
    Z_sum_clean: float,
    z_dot_phi_log: float,
    prior_num: float,
    w_out: np.ndarray,
) -> tuple[float, float]:
    """Evaluate MAP negative log-posterior and cache unnormalized softmax ``w_out``.

    Uses ``lse = stab + log(sum_i phi_t[i] * exp(gamma_t[i] - stab))`` with
    ``stab = max_i gamma_t[i]``. That computes the exact ``w_out[i] =
    phi_t[i] * exp(gamma_t[i] - stab)`` vector that the gradient requires, so
    the next gradient evaluation at the accepted ``bvec`` needs zero ``exp()``
    calls. Both passes auto-vectorize with AVX-512/AVX2/NEON via
    ``_fast_max_f64`` and ``_exp_nonpos_f64``.
    """
    G = gamma_t.shape[0]
    stab = gamma_t[0]
    z_dot_gamma = Z_clean[0] * stab
    g_sq = stab * stab
    for i in range(1, G):
        gi = gamma_t[i]
        stab = _fast_max_f64(gi, stab)
        z_dot_gamma += Z_clean[i] * gi
        g_sq += gi * gi

    s = 0.0
    for i in range(G):
        v = phi_t[i] * _exp_nonpos_f64(gamma_t[i] - stab)
        w_out[i] = v
        s += v

    if s > 1e-300:
        lse = stab + math.log(s)
    else:
        # Fallback when gamma_t peaks on zero-phi entries (e.g. pseudo_min == 0):
        # shift by max_{phi_t > 0}(gamma_t + log(phi_t)) so softmax stays exact.
        stab_pos = -math.inf
        for i in range(G):
            if phi_t[i] > 0.0:
                v_log = gamma_t[i] + math.log(phi_t[i])
                if v_log > stab_pos:
                    stab_pos = v_log
        s = 0.0
        for i in range(G):
            if phi_t[i] > 0.0:
                v = _exp_nonpos_f64(gamma_t[i] + math.log(phi_t[i]) - stab_pos)
            else:
                v = 0.0
            w_out[i] = v
            s += v
        lse = stab_pos + math.log(s)
    log_likelihood = z_dot_phi_log + z_dot_gamma - Z_sum_clean * lse
    log_prior = prior_num * g_sq
    return -(log_likelihood + log_prior), s


@numba.njit(cache=True, fastmath={"reassoc", "contract"})
def _grad_and_dots_nb(
    Z_gt_t: np.ndarray,
    Z_t_t: float,
    w_cur: np.ndarray,
    inv_s: float,
    prior_num: float,
    bvec: np.ndarray,
    t: np.ndarray,
    c: np.ndarray,
    g: np.ndarray,
) -> tuple[float, float, float]:
    """Fused gradient + Dai-Yuan/Hestenes-Stiefel dot products + c = g (SIMD)."""
    n = bvec.shape[0]
    g1 = 0.0
    g2 = 0.0
    gradsqr = 0.0
    two_prior = 2.0 * prior_num
    z_inv_s = Z_t_t * inv_s
    for i in range(n):
        gi = -((Z_gt_t[i] - z_inv_s * w_cur[i]) + two_prior * bvec[i])
        g[i] = gi
        diff = gi - c[i]
        g1 += gi * diff
        g2 += t[i] * diff
        gradsqr += gi * gi
        c[i] = gi
    return g1, g2, gradsqr


@numba.njit(cache=True)
def _rcgminu_map_nb(
    phi_t: np.ndarray,
    phi_t_log: np.ndarray,
    Z_gt_t: np.ndarray,
    Z_t_t: float,
    prior_num: float,
    maxit: int,
    tol_ctrl: float,
    maxNA: int,
    eps: float,
    fmax: float,
) -> tuple[np.ndarray, float, int, int, int]:
    """Numba-jitted Dai-Yuan CG core, specialized to the MAP gamma objective.

    Line-for-line port of ``rcgminu`` (``rcgminu.py``) with the MAP objective
    and gradient inlined. Caches the unnormalized softmax ``w_cur`` / ``s_cur``
    produced by each function evaluation so the gradient at every accepted
    point needs zero ``exp()`` calls, fuses the gradient and CG inner-product
    pass, and uses zero-copy buffer swaps throughout the CG loop and line search.
    """
    n = phi_t.shape[0]
    maxfeval = round(math.sqrt(n + 1) * maxit)
    tol = n * (n * eps) if tol_ctrl == 0.0 else tol_ctrl
    cyclimit = min(2.5 * n, 10.0 + math.sqrt(n))

    stepredn = 0.15
    acctol = 1e-4
    reltest = 100.0

    # Clean NaNs once so the inner objective loop is branchless, and precompute
    # the constant sum_i Z_i * log(phi_i) term once per cell type.
    Z_clean = np.empty(n)
    Z_sum_clean = 0.0
    z_dot_phi_log = 0.0
    for i in range(n):
        z = Z_gt_t[i]
        if math.isnan(z):
            Z_clean[i] = 0.0
        else:
            Z_clean[i] = z
            Z_sum_clean += z
            if z > 0.0 and phi_t[i] > 0.0:
                z_dot_phi_log += z * phi_t_log[i]

    bvec = np.zeros(n)
    par_saved = np.zeros(n)
    t = np.zeros(n)
    c = np.zeros(n)
    g = np.zeros(n)
    trial = np.empty(n)
    bvec_f1 = np.empty(n)
    w_cur = np.empty(n)
    w_f1 = np.empty(n)
    w_trial = np.empty(n)

    f, s_cur = _map_eval_with_softmax_nb(
        bvec, phi_t, Z_clean, Z_sum_clean, z_dot_phi_log, prior_num, w_cur
    )
    fmin = f
    s_f1 = s_cur
    ifn = 1
    ig = 0
    oldstep = 0.8
    fdiff = np.nan
    cycle = 0
    nan_count = 0
    keepgoing = True
    convergence = 0

    while keepgoing and nan_count < maxNA:
        t[:] = 0.0
        c[:] = 0.0

        while keepgoing and cycle < cyclimit and nan_count < maxNA:
            cycle += 1
            fdiff_old = fdiff

            if ifn > maxfeval:
                convergence = 1
                return par_saved, fmin, ifn, ig, convergence

            # Zero-copy save of the current point; par_saved now holds the active iterate.
            par_saved, bvec = bvec, par_saved
            ig += 1
            if ig > maxit:
                convergence = 1
                return par_saved, fmin, ifn, ig, convergence

            # Fused gradient (reusing w_cur / s_cur from the last fn eval: zero
            # exp() calls) + Dai-Yuan / Hestenes-Stiefel dot products + c = g.
            g1, g2, gradsqr = _grad_and_dots_nb(
                Z_gt_t, Z_t_t, w_cur, 1.0 / s_cur, prior_num, par_saved, t, c, g
            )

            g3 = 1.0
            if gradsqr > tol * (abs(fmin) + reltest):
                if g2 > 0.0:
                    betaDY = gradsqr / g2
                    betaHS = g1 / g2
                    g3 = max(0.0, min(betaHS, betaDY))
            else:
                keepgoing = False
                break

            if g3 == 0.0 or cycle >= cyclimit:
                fdiff = np.nan
                cycle = 0
                bvec[:] = par_saved
                break

            gradproj = _update_dir_nb(t, g, g3)

            steplength = oldstep * 1.5
            f = fmin
            changed = True
            any_eval = False
            f1 = np.inf

            while f >= fmin and changed:
                changed = _step_and_changed_nb(par_saved, t, steplength, reltest, trial)
                if changed:
                    any_eval = True
                    bvec, trial = trial, bvec
                    f, s_try = _map_eval_with_softmax_nb(
                        bvec, phi_t, Z_clean, Z_sum_clean, z_dot_phi_log, prior_num, w_trial
                    )
                    w_cur, w_trial = w_trial, w_cur
                    s_cur = s_try
                    ifn += 1
                    if math.isnan(f) or not math.isfinite(f):
                        f = fmax
                    if f < fmin:
                        f1 = f
                        bvec_f1, bvec = bvec, bvec_f1
                        w_f1, w_cur = w_cur, w_f1
                        s_f1 = s_cur
                    else:
                        savestep = steplength
                        steplength *= stepredn
                        if steplength >= savestep:
                            changed = False

            changed1 = changed
            if changed1:
                newstep = 2.0 * (f - fmin - gradproj * steplength)
                if newstep > 0.0:
                    newstep = -(gradproj * steplength * steplength / newstep)
                changed = _step_and_changed_nb(par_saved, t, newstep, reltest, trial)
                if changed:
                    bvec, trial = trial, bvec
                    f, s_try = _map_eval_with_softmax_nb(
                        bvec, phi_t, Z_clean, Z_sum_clean, z_dot_phi_log, prior_num, w_trial
                    )
                    w_cur, w_trial = w_trial, w_cur
                    s_cur = s_try
                    ifn += 1

                if f < min(fmin, f1):
                    accpoint = f <= fmin + gradproj * newstep * acctol
                    fdiff = fmin - f
                    fmin = f
                    oldstep = newstep
                else:
                    if f1 < fmin:
                        bvec, bvec_f1 = bvec_f1, bvec
                        w_cur, w_f1 = w_f1, w_cur
                        s_cur = s_f1
                        accpoint = f1 <= fmin + gradproj * steplength * acctol
                        fdiff = fmin - f1
                        fmin = f1
                        oldstep = steplength
                    else:
                        fdiff = np.nan
                        accpoint = False

                if not accpoint:
                    keepgoing = False
                    break
            else:
                if not any_eval:
                    bvec[:] = par_saved
                if cycle == 1:
                    break

            if math.isnan(fdiff) and math.isnan(fdiff_old):
                nan_count += 1
            else:
                nan_count = 0

        oldstep = max(acctol, min(1.0, oldstep))

    return par_saved, fmin, ifn, ig, convergence


@numba.njit(cache=True)
def _optimize_psi_batch_serial_nb(
    phi: np.ndarray,
    phi_log: np.ndarray,
    Z_gt: np.ndarray,
    Z_t: np.ndarray,
    prior_num: float,
    maxit: int,
    tol_ctrl: float,
    maxNA: int,
    eps: float,
    fmax: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Serial twin of ``_optimize_psi_batch_nb`` when Numba OpenMP is unsafe."""
    T, G = phi.shape
    opt_gamma = np.empty((T, G))
    values = np.empty(T)
    for t in range(T):
        Z_gt_t = np.ascontiguousarray(Z_gt[:, t])
        par, value, _ifn, _ig, _convergence = _rcgminu_map_nb(
            phi[t],
            phi_log[t],
            Z_gt_t,
            Z_t[t],
            prior_num,
            maxit,
            tol_ctrl,
            maxNA,
            eps,
            fmax,
        )
        opt_gamma[t, :] = par
        values[t] = value
    return opt_gamma, values


@numba.njit(parallel=True, cache=True)
def _optimize_psi_batch_nb(
    phi: np.ndarray,
    phi_log: np.ndarray,
    Z_gt: np.ndarray,
    Z_t: np.ndarray,
    prior_num: float,
    maxit: int,
    tol_ctrl: float,
    maxNA: int,
    eps: float,
    fmax: float,
) -> tuple[np.ndarray, np.ndarray]:
    T, G = phi.shape
    opt_gamma = np.empty((T, G))
    values = np.empty(T)
    for t in prange(T):
        Z_gt_t = np.ascontiguousarray(Z_gt[:, t])
        par, value, _ifn, _ig, _convergence = _rcgminu_map_nb(
            phi[t],
            phi_log[t],
            Z_gt_t,
            Z_t[t],
            prior_num,
            maxit,
            tol_ctrl,
            maxNA,
            eps,
            fmax,
        )
        opt_gamma[t, :] = par
        values[t] = value
    return opt_gamma, values


def optimize_psi(
    phi: np.ndarray,
    Z_gt: np.ndarray,
    prior_num: float,
    optimization_options: OptimizationOptions,
    progress: bool = False,
) -> tuple[np.ndarray, float]:
    """MAP optimization of gamma for each cell type independently.

    Parameters
    ----------
    phi:
        (T, G) reference matrix, rows sum to 1.
    Z_gt:
        (G, T) expected count matrix from Gibbs.
    prior_num:
        Scalar = -1 / (2 * sigma^2).
    optimization_options:
        Normalized optimization options.

    Returns
    -------
    psi: (T, G) transformed phi, and total objective value.
    """
    normalized_options = normalize_optimization_options(optimization_options)
    T, G = phi.shape
    Z_t = Z_gt.sum(axis=0)  # (T,)
    ctrl = rcgminu_options(normalized_options)

    if int(ctrl["trace"]) == 0:
        n_jobs = int(normalized_options["n_jobs"])
        phi_c = np.ascontiguousarray(phi, dtype=np.float64)
        with np.errstate(divide="ignore"):
            phi_log_c = np.ascontiguousarray(
                np.where(phi_c > 0.0, np.log(np.where(phi_c > 0.0, phi_c, 1.0)), -np.inf),
                dtype=np.float64,
            )
        Z_gt_c = np.ascontiguousarray(Z_gt, dtype=np.float64)
        Z_t_c = np.ascontiguousarray(Z_t, dtype=np.float64)
        if n_jobs > 1 and not _parallel_is_safe():
            opt_gamma, values = _optimize_psi_batch_serial_nb(
                phi_c,
                phi_log_c,
                Z_gt_c,
                Z_t_c,
                float(prior_num),
                int(ctrl["maxit"]),
                float(ctrl["tol"]),
                int(ctrl["maxNA"]),
                _FLOAT64_EPS,
                _FLOAT64_MAX,
            )
        else:
            set_numba_threads(min(n_jobs, max(1, T)))
            opt_gamma, values = _optimize_psi_batch_nb(
                phi_c,
                phi_log_c,
                Z_gt_c,
                Z_t_c,
                float(prior_num),
                int(ctrl["maxit"]),
                float(ctrl["tol"]),
                int(ctrl["maxNA"]),
                _FLOAT64_EPS,
                _FLOAT64_MAX,
            )
        value = float(np.sum(values))
    else:

        def _run_one(t: int) -> dict:
            return rcgminu(
                par=np.zeros(G),
                fn=log_posterior_gamma,
                gr=log_posterior_gamma_grad,
                control=ctrl,
                phi_t=phi[t],
                phi_t_log=np.log(phi[t]),
                Z_gt_t=Z_gt[:, t],
                Z_t_t=float(Z_t[t]),
                prior_num=prior_num,
            )

        results = Parallel(n_jobs=int(normalized_options["n_jobs"]), backend="loky")(
            delayed(_run_one)(t)
            for t in progress_mod.iter_progress(
                range(T), enabled=progress, total=T, desc="optimize reference"
            )
        )

        opt_gamma = np.stack([r["par"] for r in results])  # (T, G)
        value = float(sum(r["value"] for r in results))

    # Clip unstable gamma rows (|max| > 20 → use MLE, i.e. gamma = 0)
    max_abs = np.abs(opt_gamma).max(axis=1)  # (T,)
    opt_gamma[max_abs > 20] = 0.0

    psi = transform_phi(phi, opt_gamma)
    return psi, value
