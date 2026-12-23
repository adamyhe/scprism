"""MLE optimization with single shared gamma — port of optim_functions_mle.R."""

from __future__ import annotations

import math

import numba
import numpy as np
from threadpoolctl import threadpool_limits

from ._kernels import _exp_nonpos_f64, _fast_max_f64, _step_and_changed_nb, _update_dir_nb
from .map_optim import (
    _FLOAT64_EPS,
    _FLOAT64_MAX,
    OptimizationOptions,
    _logsumexp,
    normalize_optimization_options,
    rcgminu_options,
)
from .rcgminu import rcgminu
from .transforms import transform_phi, transform_phi_t


def log_mle_gamma(
    gamma: np.ndarray,
    phi_transpose: np.ndarray,
    phi_log_transpose: np.ndarray,
    Z_tg: np.ndarray,
    Z_t: np.ndarray,
) -> float:
    """Negative log-likelihood for shared gamma across all cell types.

    Parameters
    ----------
    gamma:
        (G,) shared log fold-change vector.
    phi_transpose:
        (G, T) = phi.T
    phi_log_transpose:
        (G, T) = log(phi).T
    Z_tg:
        (T, G) = Z_gt.T
    Z_t:
        (T,) column sums of Z_gt.
    """
    x = phi_log_transpose + gamma[:, np.newaxis]  # (G, T)
    lse = np.array([_logsumexp(x[:, t]) for t in range(x.shape[1])])  # (T,)
    psi_log = x.T - lse[:, np.newaxis]  # (T, G)
    log_likelihood = float(np.nansum(Z_tg * psi_log))
    return -log_likelihood


def log_mle_gamma_grad(
    gamma: np.ndarray,
    phi_transpose: np.ndarray,
    phi_log_transpose: np.ndarray,
    Z_tg: np.ndarray,
    Z_t: np.ndarray,
) -> np.ndarray:
    """Gradient of negative log-likelihood w.r.t. shared gamma."""
    T = phi_transpose.shape[1]
    psi = np.empty((T, phi_transpose.shape[0]))  # (T, G)
    for t in range(T):
        psi[t] = transform_phi_t(phi_transpose[:, t], gamma)
    ll_grad = (Z_tg - Z_t[:, np.newaxis] * psi).sum(axis=0)  # (G,)
    return -ll_grad


@numba.njit(cache=True, fastmath={"reassoc", "contract"})
def _mle_eval_with_exp_nb(
    gamma: np.ndarray,
    phi: np.ndarray,
    Z_g_sum: np.ndarray,
    Z_t_clean: np.ndarray,
    z_dot_phi_log: float,
    exp_out: np.ndarray,
    s_out: np.ndarray,
) -> float:
    """Evaluate MLE negative log-likelihood and cache ``exp(gamma - stab)`` and ``s_t``."""
    T, G = phi.shape
    stab = gamma[0]
    z_dot_gamma = Z_g_sum[0] * stab
    for i in range(1, G):
        gi = gamma[i]
        stab = _fast_max_f64(gi, stab)
        z_dot_gamma += Z_g_sum[i] * gi

    for i in range(G):
        exp_out[i] = _exp_nonpos_f64(gamma[i] - stab)

    s_vec = phi @ exp_out
    lse_term = 0.0
    for t in range(T):
        st = s_vec[t]
        if st > 1e-300:
            s_out[t] = st
            lse_term += Z_t_clean[t] * (stab + math.log(st))
        else:
            # Fallback when gamma peaks on genes where phi[t, i] == 0
            stab_t = -math.inf
            for i in range(G):
                if phi[t, i] > 0.0:
                    vl = gamma[i] + math.log(phi[t, i])
                    if vl > stab_t:
                        stab_t = vl
            st_pos = 0.0
            for i in range(G):
                if phi[t, i] > 0.0:
                    st_pos += _exp_nonpos_f64(gamma[i] + math.log(phi[t, i]) - stab_t)
            s_out[t] = -1.0  # sentinel telling gradient to use log-stabilized row t
            lse_term += Z_t_clean[t] * (stab_t + math.log(st_pos))
    return -(z_dot_phi_log + z_dot_gamma - lse_term)


@numba.njit(cache=True, fastmath={"reassoc", "contract"})
def _mle_grad_and_dots_nb(
    phi: np.ndarray,
    gamma: np.ndarray,
    Z_g_sum: np.ndarray,
    Z_t: np.ndarray,
    exp_cur: np.ndarray,
    s_cur: np.ndarray,
    t_dir: np.ndarray,
    c: np.ndarray,
    g: np.ndarray,
    w_t: np.ndarray,
) -> tuple[float, float, float]:
    """Fused MLE gradient (reusing ``exp_cur`` and ``s_cur``) + CG dot products."""
    T, G = phi.shape
    has_fallback = False
    for t in range(T):
        if s_cur[t] > 0.0:
            w_t[t] = Z_t[t] / s_cur[t]
        else:
            w_t[t] = 0.0
            has_fallback = True
    acc = w_t @ phi
    g1 = 0.0
    g2 = 0.0
    gradsqr = 0.0
    if not has_fallback:
        for i in range(G):
            gi = -(Z_g_sum[i] - exp_cur[i] * acc[i])
            g[i] = gi
            diff = gi - c[i]
            g1 += gi * diff
            g2 += t_dir[i] * diff
            gradsqr += gi * gi
            c[i] = gi
    else:
        psi_acc = np.empty(G)
        for i in range(G):
            psi_acc[i] = exp_cur[i] * acc[i]
        for t in range(T):
            if s_cur[t] <= 0.0:
                stab_t = -math.inf
                for i in range(G):
                    if phi[t, i] > 0.0:
                        vl = gamma[i] + math.log(phi[t, i])
                        if vl > stab_t:
                            stab_t = vl
                st_pos = 0.0
                for i in range(G):
                    if phi[t, i] > 0.0:
                        st_pos += _exp_nonpos_f64(gamma[i] + math.log(phi[t, i]) - stab_t)
                scale_t = Z_t[t] / st_pos
                for i in range(G):
                    if phi[t, i] > 0.0:
                        psi_acc[i] += scale_t * _exp_nonpos_f64(
                            gamma[i] + math.log(phi[t, i]) - stab_t
                        )
        for i in range(G):
            gi = -(Z_g_sum[i] - psi_acc[i])
            g[i] = gi
            diff = gi - c[i]
            g1 += gi * diff
            g2 += t_dir[i] * diff
            gradsqr += gi * gi
            c[i] = gi
    return g1, g2, gradsqr


@numba.njit(cache=True)
def _rcgminu_mle_nb(
    phi: np.ndarray,
    phi_log: np.ndarray,
    Z_tg: np.ndarray,
    Z_t: np.ndarray,
    maxit: int,
    tol_ctrl: float,
    maxNA: int,
    eps: float,
    fmax: float,
) -> tuple[np.ndarray, float, int, int, int]:
    """Numba-jitted Dai-Yuan CG core specialized to the shared-gamma MLE objective."""
    T, n = phi.shape
    maxfeval = round(math.sqrt(n + 1) * maxit)
    tol = n * (n * eps) if tol_ctrl == 0.0 else tol_ctrl
    cyclimit = min(2.5 * n, 10.0 + math.sqrt(n))

    stepredn = 0.15
    acctol = 1e-4
    reltest = 100.0

    Z_g_sum = np.zeros(n)
    Z_t_clean = np.zeros(T)
    z_dot_phi_log = 0.0
    for t in range(T):
        zt = 0.0
        for i in range(n):
            z = Z_tg[t, i]
            if not math.isnan(z):
                Z_g_sum[i] += z
                zt += z
                if z > 0.0 and phi[t, i] > 0.0:
                    z_dot_phi_log += z * phi_log[t, i]
        Z_t_clean[t] = zt

    bvec = np.zeros(n)
    par_saved = np.zeros(n)
    t_dir = np.zeros(n)
    c = np.zeros(n)
    g = np.zeros(n)
    trial = np.empty(n)
    bvec_f1 = np.empty(n)
    exp_cur = np.empty(n)
    exp_f1 = np.empty(n)
    exp_trial = np.empty(n)
    s_cur = np.empty(T)
    s_f1 = np.empty(T)
    s_trial = np.empty(T)
    w_t = np.empty(T)

    f = _mle_eval_with_exp_nb(bvec, phi, Z_g_sum, Z_t_clean, z_dot_phi_log, exp_cur, s_cur)
    fmin = f
    s_f1[:] = s_cur
    ifn = 1
    ig = 0
    oldstep = 0.8
    fdiff = np.nan
    cycle = 0
    nan_count = 0
    keepgoing = True
    convergence = 0

    while keepgoing and nan_count < maxNA:
        t_dir[:] = 0.0
        c[:] = 0.0

        while keepgoing and cycle < cyclimit and nan_count < maxNA:
            cycle += 1
            fdiff_old = fdiff

            if ifn > maxfeval:
                convergence = 1
                return par_saved, fmin, ifn, ig, convergence

            par_saved, bvec = bvec, par_saved
            ig += 1
            if ig > maxit:
                convergence = 1
                return par_saved, fmin, ifn, ig, convergence

            g1, g2, gradsqr = _mle_grad_and_dots_nb(
                phi, par_saved, Z_g_sum, Z_t, exp_cur, s_cur, t_dir, c, g, w_t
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

            gradproj = _update_dir_nb(t_dir, g, g3)

            steplength = oldstep * 1.5
            f = fmin
            changed = True
            any_eval = False
            f1 = np.inf

            while f >= fmin and changed:
                changed = _step_and_changed_nb(par_saved, t_dir, steplength, reltest, trial)
                if changed:
                    any_eval = True
                    bvec, trial = trial, bvec
                    f = _mle_eval_with_exp_nb(
                        bvec, phi, Z_g_sum, Z_t_clean, z_dot_phi_log, exp_trial, s_trial
                    )
                    exp_cur, exp_trial = exp_trial, exp_cur
                    s_cur, s_trial = s_trial, s_cur
                    ifn += 1
                    if math.isnan(f) or not math.isfinite(f):
                        f = fmax
                    if f < fmin:
                        f1 = f
                        bvec_f1, bvec = bvec, bvec_f1
                        exp_f1, exp_cur = exp_cur, exp_f1
                        s_f1, s_cur = s_cur, s_f1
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
                changed = _step_and_changed_nb(par_saved, t_dir, newstep, reltest, trial)
                if changed:
                    bvec, trial = trial, bvec
                    f = _mle_eval_with_exp_nb(
                        bvec, phi, Z_g_sum, Z_t_clean, z_dot_phi_log, exp_trial, s_trial
                    )
                    exp_cur, exp_trial = exp_trial, exp_cur
                    s_cur, s_trial = s_trial, s_cur
                    ifn += 1

                if f < min(fmin, f1):
                    accpoint = f <= fmin + gradproj * newstep * acctol
                    fdiff = fmin - f
                    fmin = f
                    oldstep = newstep
                else:
                    if f1 < fmin:
                        bvec, bvec_f1 = bvec_f1, bvec
                        exp_cur, exp_f1 = exp_f1, exp_cur
                        s_cur, s_f1 = s_f1, s_cur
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


def optimize_psi_one_gamma(
    phi: np.ndarray,
    Z_gt: np.ndarray,
    optimization_options: OptimizationOptions,
) -> tuple[np.ndarray, float, np.ndarray]:
    """MLE optimization with single shared gamma for all cell types.

    Parameters
    ----------
    phi:
        (T, G) reference matrix.
    Z_gt:
        (G, T) expected count matrix from Gibbs.
    optimization_options:
        Normalized optimization options.

    Returns
    -------
    psi: (T, G), total objective value, optimal gamma (G,).
    """
    _G = phi.shape[1]
    Z_tg = np.ascontiguousarray(Z_gt.T, dtype=np.float64)  # (T, G)
    Z_t = np.ascontiguousarray(Z_gt.sum(axis=0), dtype=np.float64)  # (T,)
    normalized_options = normalize_optimization_options(optimization_options)
    ctrl = rcgminu_options(normalized_options)

    if int(ctrl["trace"]) == 0:
        phi_c = np.ascontiguousarray(phi, dtype=np.float64)
        with np.errstate(divide="ignore"):
            phi_log_c = np.ascontiguousarray(
                np.where(phi_c > 0.0, np.log(np.where(phi_c > 0.0, phi_c, 1.0)), -np.inf),
                dtype=np.float64,
            )
        n_jobs = max(1, int(normalized_options["n_jobs"]))
        with threadpool_limits(limits=n_jobs, user_api="blas"):
            opt_gamma, value, _ifn, _ig, _convergence = _rcgminu_mle_nb(
                phi_c,
                phi_log_c,
                Z_tg,
                Z_t,
                int(ctrl["maxit"]),
                float(ctrl["tol"]),
                int(ctrl["maxNA"]),
                _FLOAT64_EPS,
                _FLOAT64_MAX,
            )
    else:
        phi_T = phi.T  # (G, T)
        phi_log_T = np.log(phi).T  # (G, T)
        opt_res = rcgminu(
            par=np.zeros(_G),
            fn=log_mle_gamma,
            gr=log_mle_gamma_grad,
            control=ctrl,
            phi_transpose=phi_T,
            phi_log_transpose=phi_log_T,
            Z_tg=Z_tg,
            Z_t=Z_t,
        )
        opt_gamma = opt_res["par"]  # (G,)
        value = float(opt_res["value"])

    # Replicate gamma across all T cell types then transform
    gamma_matrix = np.tile(opt_gamma, (phi.shape[0], 1))  # (T, G)
    psi = transform_phi(phi, gamma_matrix)

    return psi, float(value), opt_gamma
