"""Dai-Yuan conjugate gradient minimizer — exact port of Rcgminu.R (J.C. Nash, 2009).

The algorithm is a modified CG method using the Dai-Yuan beta formula with a
hybrid Hestenes-Stiefel/Dai-Yuan step selection (Dai & Yuan 2001, eq 4.2).
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from ._kernels import _cg_dots_nb, _step_and_changed_nb, _update_dir_nb


def rcgminu(
    par: np.ndarray,
    fn: Callable[..., float],
    gr: Callable[..., np.ndarray],
    control: dict[str, Any] | None = None,
    **fn_kwargs: Any,
) -> dict[str, Any]:
    """Minimize fn using Dai-Yuan conjugate gradients.

    Parameters
    ----------
    par:
        Starting parameter vector.
    fn:
        Objective function f(par, **fn_kwargs) → float.
    gr:
        Gradient function gr(par, **fn_kwargs) → ndarray.
    control:
        Dict of control parameters:
          maxit (int, 500)   — max gradient evaluations
          trace (int, 0)     — verbosity level
          tol (float, 0)     — gradient convergence tolerance (0 → auto)
          maxNA (int, 500)   — max consecutive NA decreases before stopping
    **fn_kwargs:
        Extra keyword arguments forwarded to fn and gr unchanged.

    Returns
    -------
    Dict with keys: par, value, counts ([fn_evals, gr_evals]), convergence, message.
    convergence=0 → converged; convergence=1 → hit iteration limit.
    """
    ctrl: dict[str, Any] = {"maxit": 500, "trace": 0, "tol": 0.0, "maxNA": 500}
    if control:
        ctrl.update(control)

    maxit: int = ctrl["maxit"]
    trace: int = ctrl["trace"]
    ctrl_tol: float = float(ctrl["tol"])
    maxNA: int = ctrl["maxNA"]

    bvec = np.array(par, dtype=np.float64, copy=True, order="C")
    n = len(bvec)

    maxfeval = round(np.sqrt(n + 1) * maxit)
    tol = n * (n * np.finfo(float).eps) if ctrl_tol == 0.0 else ctrl_tol
    cyclimit = min(2.5 * n, 10.0 + np.sqrt(n))

    stepredn = 0.15
    acctol = 1e-4
    reltest = 100.0
    fmax = float(np.finfo(float).max)

    # --- initial function evaluation ---
    try:
        f = float(fn(bvec, **fn_kwargs))
    except Exception:
        msg = "Initial point is infeasible."
        return {"par": bvec, "value": np.nan, "counts": [1, 0], "convergence": 2, "message": msg}

    fmin = f
    ifn = 1
    ig = 0
    oldstep = 0.8
    fdiff = np.nan
    cycle = 0
    nan_count = 0
    keepgoing = True
    msg = "not finished"

    t = np.zeros(n, dtype=np.float64)
    c = np.zeros(n, dtype=np.float64)
    par_saved = bvec.copy()
    trial = np.empty(n, dtype=np.float64)
    bvec_f1 = np.empty(n, dtype=np.float64)

    while keepgoing and nan_count < maxNA:
        t.fill(0.0)
        c.fill(0.0)

        while keepgoing and cycle < cyclimit and nan_count < maxNA:
            cycle += 1
            fdiff_old = fdiff

            if trace > 0:
                print(f"{ifn}  {ig}  {cycle}  {fmin}  last decrease={fdiff}")

            if ifn > maxfeval:
                msg = f"Too many function evaluations (> {maxfeval})"
                return {
                    "par": par_saved,
                    "value": fmin,
                    "counts": [ifn, ig],
                    "convergence": 1,
                    "message": msg,
                }

            par_saved, bvec = bvec, par_saved
            ig += 1
            if ig > maxit:
                msg = f"Too many gradient evaluations (> {maxit})"
                return {
                    "par": par_saved,
                    "value": fmin,
                    "counts": [ifn, ig],
                    "convergence": 1,
                    "message": msg,
                }

            g = np.ascontiguousarray(gr(par_saved, **fn_kwargs), dtype=np.float64)
            g1, g2, gradsqr = _cg_dots_nb(g, t, c)

            g3 = 1.0  # default; updated below if g2 > 0
            if gradsqr > tol * (abs(fmin) + reltest):
                if g2 > 0.0:
                    betaDY = gradsqr / g2
                    betaHS = g1 / g2
                    g3 = max(0.0, min(betaHS, betaDY))
            else:
                msg = f"Very small gradient -- gradsqr = {gradsqr}"
                keepgoing = False
                break

            if g3 == 0.0 or cycle >= cyclimit:
                fdiff = np.nan
                cycle = 0
                bvec[:] = par_saved
                break

            # --- update search direction and do line search ---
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
                    f = float(fn(bvec, **fn_kwargs))
                    ifn += 1
                    if np.isnan(f) or not np.isfinite(f):
                        f = fmax
                    if f < fmin:
                        f1 = f
                        bvec_f1, bvec = bvec, bvec_f1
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
                    f = float(fn(bvec, **fn_kwargs))
                    ifn += 1

                if f < min(fmin, f1):
                    accpoint = f <= fmin + gradproj * newstep * acctol
                    fdiff = fmin - f
                    fmin = f
                    oldstep = newstep
                else:
                    if f1 < fmin:
                        bvec, bvec_f1 = bvec_f1, bvec
                        accpoint = f1 <= fmin + gradproj * steplength * acctol
                        fdiff = fmin - f1
                        fmin = f1
                        oldstep = steplength
                    else:
                        fdiff = np.nan
                        accpoint = False

                if not accpoint:
                    msg = "No acceptable point -- exit loop"
                    keepgoing = False
                    break
            else:
                if not any_eval:
                    bvec[:] = par_saved
                if cycle == 1:
                    msg = "Converged -- no progress on new CG cycle"
                    # Note: R has typo `keekpgoing` here — keepgoing intentionally NOT set
                    break

            # --- consecutive-NA counter (Tinyi addition) ---
            if np.isnan(fdiff) and np.isnan(fdiff_old):
                nan_count += 1
            else:
                nan_count = 0

        oldstep = max(acctol, min(1.0, oldstep))

    if nan_count == maxNA:
        msg = f"maxNA {nan_count} reached"
    else:
        msg = "Rcgmin seems to have converged"

    return {"par": par_saved, "value": fmin, "counts": [ifn, ig], "convergence": 0, "message": msg}
