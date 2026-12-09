"""Softmax phi transformation shared by MAP and MLE optimizers."""

from __future__ import annotations

import numpy as np


def transform_phi_t(phi_t: np.ndarray, gamma_t: np.ndarray) -> np.ndarray:
    """Softmax transform: psi_t = phi_t * exp(gamma_t - max(gamma_t)) / sum(...)."""
    stab = gamma_t.max()
    psi_t = phi_t * np.exp(gamma_t - stab)
    return psi_t / psi_t.sum()


def transform_phi(phi: np.ndarray, gamma: np.ndarray) -> np.ndarray:
    """Apply transform_phi_t row-wise to (T, G) phi and gamma matrices."""
    T = phi.shape[0]
    psi = np.empty_like(phi)
    for t in range(T):
        psi[t] = transform_phi_t(phi[t], gamma[t])
    return psi
