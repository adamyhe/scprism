"""Reference update after initial Gibbs sampling — port of update_reference.R."""

from __future__ import annotations

import numpy as np

from .optimization.map_optim import (
    OptimizationOptions,
    normalize_optimization_options,
    optimize_psi,
)
from .optimization.mle_optim import optimize_psi_one_gamma
from .optimization.transforms import transform_phi, transform_phi_t  # noqa: F401 (re-exported)
from .preprocessing import norm_to_one
from .types import RefPhi, RefTumor


def get_mle_psi_mal(Z_ng_mal: np.ndarray, pseudo_min: float) -> np.ndarray:
    """Per-sample MLE for malignant cell reference (N, G) → normalized (N, G)."""
    return norm_to_one(Z_ng_mal, pseudo_min)


def update_reference(
    Z: np.ndarray | None,
    phi_prime: RefPhi,
    map: dict[str, tuple[str, ...]],
    key: str | None,
    optimization_options: OptimizationOptions,
    sample_names: tuple[str, ...] = (),
    progress: bool = False,
    *,
    Z_gt: np.ndarray | None = None,
    Z_ng_mal: np.ndarray | None = None,
) -> RefPhi | RefTumor:
    """Update reference matrix using MAP or MLE optimization.

    Parameters
    ----------
    Z:
        (N, G, K_type) posterior expected counts (cell-type level). May be
        ``None`` when ``Z_gt`` is supplied instead.
    phi_prime:
        RefPhi of cell-type-level reference, shape (K_type, G).
    map:
        Dict cell_type → cell_states (only keys matter here).
    key:
        Name of malignant cell type, or None if no tumor.
    Z_gt, Z_ng_mal:
        The only two things this function reads, supplied directly so the
        ``(N, G, K_type)`` block never has to exist: ``Z.sum(axis=0)``, and
        (tumor mode only) ``Z[:, :, mal_idx]``. See
        ``sampler._allocation.expected_z_stats``. When omitted they are taken
        from ``Z``.
    optimization_options:
        Normalized optimizer, sigma, and runtime settings.

    Returns
    -------
    RefPhi if key is None; RefTumor otherwise.
    """
    normalized_options = normalize_optimization_options(optimization_options)
    phi = phi_prime.phi
    cell_type_list = list(map.keys())
    prior_num = -1.0 / (2.0 * float(normalized_options["sigma"]) ** 2)
    mal_idx = cell_type_list.index(key) if key is not None else -1

    if Z_gt is None:
        if Z is None:
            raise ValueError("update_reference needs either Z or Z_gt")
        Z_gt = Z.sum(axis=0)  # (G, K_type)
        if key is not None:
            Z_ng_mal = Z[:, :, mal_idx]
    elif key is not None and Z_ng_mal is None:
        raise ValueError("tumor-mode update_reference needs Z_ng_mal alongside Z_gt")

    if key is None:
        if normalized_options["optimizer"] == "MAP":
            psi, _ = optimize_psi(phi, Z_gt, prior_num, normalized_options, progress=progress)
        else:
            psi, _, _ = optimize_psi_one_gamma(phi, Z_gt, normalized_options)
        return RefPhi(
            phi=psi,
            cell_names=phi_prime.cell_names,
            gene_names=phi_prime.gene_names,
            pseudo_min=phi_prime.pseudo_min,
        )

    # Tumor branch
    assert Z_ng_mal is not None  # guaranteed above
    if Z_ng_mal.ndim == 1:
        Z_ng_mal = Z_ng_mal[np.newaxis, :]
    psi_mal = get_mle_psi_mal(Z_ng_mal, phi_prime.pseudo_min)
    zero_mal = Z_ng_mal.sum(axis=1) <= 0.0
    if zero_mal.any():
        # Retain prior malignant profile when a sample has zero allocated tumor reads
        psi_mal[zero_mal] = phi[mal_idx]

    env_types = [ct for ct in cell_type_list if ct != key]
    env_idxs = [cell_type_list.index(ct) for ct in env_types]
    Z_gt_env = Z_gt[:, env_idxs]  # (G, len(env_types))
    phi_env = phi[env_idxs]

    if normalized_options["optimizer"] == "MAP":
        psi_env, _ = optimize_psi(
            phi_env,
            Z_gt_env,
            prior_num,
            normalized_options,
            progress=progress,
        )
    else:
        psi_env, _, _ = optimize_psi_one_gamma(phi_env, Z_gt_env, normalized_options)

    return RefTumor(
        psi_mal=psi_mal,
        psi_env=psi_env,
        key=key,
        sample_names=sample_names,
        cell_names=tuple(env_types),
        gene_names=phi_prime.gene_names,
        pseudo_min=phi_prime.pseudo_min,
    )
