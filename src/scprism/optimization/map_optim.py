"""MAP optimization for per-cell-type gamma — port of optim_functions_map.R."""

from __future__ import annotations

import math
from collections.abc import Mapping

import numba
import numpy as np
from joblib import Parallel, delayed
from llvmlite import ir
from numba import prange
from numba.extending import intrinsic

from .. import progress as progress_mod
from .._threading import set_numba_threads
from ..sampler._allocation import _parallel_is_safe
from .rcgminu import rcgminu
from .transforms import transform_phi, transform_phi_t


@intrinsic
def _int64_to_float64(typingctx, val):  # type: ignore[no-untyped-def]
    """Bitcast an int64 IEEE-754 exponent word to float64 (for SIMD exp)."""
    sig = numba.types.float64(numba.types.int64)

    def codegen(context, builder, signature, args):  # type: ignore[no-untyped-def]
        return builder.bitcast(args[0], ir.DoubleType())

    return sig, codegen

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


@numba.njit(cache=True)
def _map_neg_log_posterior_nb(
    gamma_t: np.ndarray,
    phi_t_log: np.ndarray,
    Z_gt_t: np.ndarray,
    prior_num: float,
    scratch: np.ndarray,
) -> float:
    """Numba port of ``log_posterior_gamma`` (unused ``phi_t`` arg dropped).

    Written as explicit loops into caller-owned ``scratch`` (holding
    ``phi_t_log + gamma_t``) rather than NumPy-style array expressions:
    measured directly (see the numba-rcgminu-core review), array
    expressions here allocate a fresh (G,) array on every one of the
    ~500-1500 evaluations a single CG solve makes, which made that version
    no faster than the plain-NumPy fallback it was meant to replace.
    """
    G = gamma_t.shape[0]
    m = phi_t_log[0] + gamma_t[0]
    scratch[0] = m
    for i in range(1, G):
        v = phi_t_log[i] + gamma_t[i]
        scratch[i] = v
        if v > m:
            m = v
    s = 0.0
    for i in range(G):
        s += np.exp(scratch[i] - m)
    lse = m + np.log(s)
    log_likelihood = 0.0
    log_prior = 0.0
    for i in range(G):
        z = Z_gt_t[i]
        if not np.isnan(z):
            log_likelihood += z * (scratch[i] - lse)
        log_prior += prior_num * gamma_t[i] * gamma_t[i]
    return -(log_likelihood + log_prior)


@numba.njit(cache=True)
def _map_neg_log_posterior_grad_nb(
    gamma_t: np.ndarray,
    phi_t: np.ndarray,
    Z_gt_t: np.ndarray,
    Z_t_t: float,
    prior_num: float,
    out: np.ndarray,
    scratch: np.ndarray,
) -> None:
    """Numba port of ``log_posterior_gamma_grad`` (unused ``phi_t_log`` dropped).

    Writes into caller-owned ``out`` in place; ``scratch`` holds the
    unnormalized softmax numerator. Same no-fresh-allocation rationale as
    ``_map_neg_log_posterior_nb``.
    """
    G = gamma_t.shape[0]
    stab = gamma_t[0]
    for i in range(1, G):
        if gamma_t[i] > stab:
            stab = gamma_t[i]
    s = 0.0
    for i in range(G):
        v = phi_t[i] * np.exp(gamma_t[i] - stab)
        scratch[i] = v
        s += v
    for i in range(G):
        psi_t = scratch[i] / s
        out[i] = -((Z_gt_t[i] - Z_t_t * psi_t) + 2.0 * prior_num * gamma_t[i])


@numba.njit(cache=True)
def _arrays_differ_after_offset_nb(a: np.ndarray, b: np.ndarray, offset: float) -> bool:
    """Numba port of ``not np.array_equal(a + offset, b + offset)``."""
    for i in range(a.shape[0]):
        if (a[i] + offset) != (b[i] + offset):
            return True
    return False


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
    calls. Also fuses the ``Z . gamma`` and ``gamma . gamma`` passes into the
    max scan (2 passes over G instead of 3, and no ``isnan`` check in the loop).

    The ``exp(gamma_t[i] - stab)`` loop uses a branchless Cody-Waite range
    reduction + degree-13 polynomial (<1 ULP in float64 for non-positive
    inputs) so LLVM auto-vectorizes it with AVX-512/AVX2/NEON instead of
    emitting scalar ``libm`` calls (~8x faster than ``math.exp``).
    """
    G = gamma_t.shape[0]
    stab = gamma_t[0]
    z_dot_gamma = Z_clean[0] * stab
    g_sq = stab * stab
    for i in range(1, G):
        gi = gamma_t[i]
        if gi > stab:
            stab = gi
        z_dot_gamma += Z_clean[i] * gi
        g_sq += gi * gi

    INV_LN2 = 1.44269504088896340736
    LN2_HI = 6.93147180369123816490e-01
    LN2_LO = 1.90821492927058770002e-10
    s = 0.0
    for i in range(G):
        x = gamma_t[i] - stab
        valid = x > -708.0
        xc = x if valid else -708.0
        kf = np.floor(xc * INV_LN2 + 0.5)
        k = np.int64(kf)
        r = (xc - kf * LN2_HI) - kf * LN2_LO
        p = 1.0 + r * (
            1.0
            + r
            * (
                0.5
                + r
                * (
                    1.66666666666666657415e-01
                    + r
                    * (
                        4.16666666666666643537e-02
                        + r
                        * (
                            8.33333333333333321769e-03
                            + r
                            * (
                                1.38888888888888894190e-03
                                + r
                                * (
                                    1.98412698412698412698e-04
                                    + r
                                    * (
                                        2.48015873015873015873e-05
                                        + r
                                        * (
                                            2.75573192239858925107e-06
                                            + r
                                            * (
                                                2.75573192239858882747e-07
                                                + r
                                                * (
                                                    2.50521083854417202247e-08
                                                    + r
                                                    * (
                                                        2.08767569878680989792e-09
                                                        + r * 1.60590438368216145994e-10
                                                    )
                                                )
                                            )
                                        )
                                    )
                                )
                            )
                        )
                    )
                )
            )
        )
        scale = _int64_to_float64((k + np.int64(1023)) << np.int64(52))
        v = phi_t[i] * (p * scale) if valid else 0.0
        w_out[i] = v
        s += v
    lse = stab + math.log(s)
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


@numba.njit(cache=True, fastmath={"reassoc", "contract"})
def _update_dir_nb(t: np.ndarray, g: np.ndarray, g3: float) -> float:
    """Update search direction ``t = t * g3 - g`` and return ``t . g`` (SIMD)."""
    gradproj = 0.0
    for i in range(t.shape[0]):
        ti = t[i] * g3 - g[i]
        t[i] = ti
        gradproj += ti * g[i]
    return gradproj


@numba.njit(cache=True)
def _step_and_changed_nb(
    par_saved: np.ndarray,
    t: np.ndarray,
    steplength: float,
    reltest: float,
    trial: np.ndarray,
) -> bool:
    """Compute ``trial = par_saved + steplength * t`` and report whether it
    differs from ``par_saved`` after adding ``reltest``, in a single pass."""
    changed = False
    for i in range(par_saved.shape[0]):
        ps = par_saved[i]
        tr = ps + steplength * t[i]
        trial[i] = tr
        if (tr + reltest) != (ps + reltest):
            changed = True
    return changed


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
    pass, and uses pointer swaps in the line search to avoid array copies.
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

            par_saved[:] = bvec
            ig += 1
            if ig > maxit:
                convergence = 1
                return par_saved, fmin, ifn, ig, convergence

            # Fused gradient (reusing w_cur / s_cur from the last fn eval: zero
            # exp() calls) + Dai-Yuan / Hestenes-Stiefel dot products + c = g.
            g1, g2, gradsqr = _grad_and_dots_nb(
                Z_gt_t, Z_t_t, w_cur, 1.0 / s_cur, prior_num, bvec, t, c, g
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
                break

            gradproj = _update_dir_nb(t, g, g3)

            steplength = oldstep * 1.5
            f = fmin
            changed = True
            f1 = np.inf

            while f >= fmin and changed:
                changed = _step_and_changed_nb(par_saved, t, steplength, reltest, trial)
                if changed:
                    bvec, trial = trial, bvec
                    f, s_cur = _map_eval_with_softmax_nb(
                        bvec, phi_t, Z_clean, Z_sum_clean, z_dot_phi_log, prior_num, w_cur
                    )
                    ifn += 1
                    if math.isnan(f) or not math.isfinite(f):
                        f = fmax
                    if f < fmin:
                        f1 = f
                        bvec_f1[:] = bvec
                        w_f1[:] = w_cur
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
                    f, s_cur = _map_eval_with_softmax_nb(
                        bvec, phi_t, Z_clean, Z_sum_clean, z_dot_phi_log, prior_num, w_cur
                    )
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
        phi_log_c = np.ascontiguousarray(np.log(phi), dtype=np.float64)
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
