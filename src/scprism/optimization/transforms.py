"""Softmax phi transformation shared by MAP and MLE optimizers."""

from __future__ import annotations

import numpy as np


def transform_phi_t(phi_t: np.ndarray, gamma_t: np.ndarray) -> np.ndarray:
    """Softmax transform: psi_t = phi_t * exp(gamma_t - max(gamma_t)) / sum(...).

    Falls back to log-domain stabilization over positive ``phi_t`` entries if
    ``gamma_t`` peaks on zero-valued entries (possible when ``pseudo_min == 0``).
    """
    stab = float(np.max(gamma_t))
    psi_t = phi_t * np.exp(gamma_t - stab)
    s = float(psi_t.sum())
    if s > 1e-300:
        return psi_t / s
    pos = phi_t > 0.0
    if not np.any(pos):
        return np.full_like(phi_t, 1.0 / phi_t.size, dtype=np.float64)
    log_w = np.where(pos, gamma_t + np.log(np.where(pos, phi_t, 1.0)), -np.inf)
    m = float(np.max(log_w))
    w = np.where(pos, np.exp(log_w - m), 0.0)
    return w / float(w.sum())


def transform_phi(phi: np.ndarray, gamma: np.ndarray) -> np.ndarray:
    """Apply transform_phi_t row-wise to (T, G) phi and gamma matrices."""
    T = phi.shape[0]
    psi = np.empty_like(phi)
    for t in range(T):
        psi[t] = transform_phi_t(phi[t], gamma[t])
    return psi
