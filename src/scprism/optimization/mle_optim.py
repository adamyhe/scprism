"""MLE optimization with single shared gamma — port of optim_functions_mle.R."""

from __future__ import annotations

import numpy as np

from .map_optim import (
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
    Z_tg = Z_gt.T  # (T, G)
    Z_t = Z_gt.sum(axis=0)  # (T,)
    phi_T = phi.T  # (G, T)
    phi_log_T = np.log(phi).T  # (G, T)

    ctrl = rcgminu_options(normalize_optimization_options(optimization_options))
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
    value = opt_res["value"]

    # Replicate gamma across all T cell types then transform
    gamma_matrix = np.tile(opt_gamma, (phi.shape[0], 1))  # (T, G)
    psi = transform_phi(phi, gamma_matrix)

    return psi, float(value), opt_gamma
