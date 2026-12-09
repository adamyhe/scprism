from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np


@dataclass
class RefPhi:
    """Non-malignant (or no-tumor) reference matrix phi or psi. Shape: (K, G)."""

    phi: np.ndarray  # (K, G) float64, rows sum to 1
    cell_names: tuple[str, ...]
    gene_names: tuple[str, ...]
    pseudo_min: float

    def __post_init__(self) -> None:
        if self.phi.ndim != 2:
            raise ValueError("phi must be 2-D")
        K, G = self.phi.shape
        if len(self.cell_names) != K:
            raise ValueError(f"cell_names length {len(self.cell_names)} != phi rows {K}")
        if len(self.gene_names) != G:
            raise ValueError(f"gene_names length {len(self.gene_names)} != phi cols {G}")
        if self.phi.min() < 0:
            raise ValueError("phi contains negative values")


@dataclass
class RefTumor:
    """Malignant reference: sample-specific psi_mal (N, G) + shared psi_env (K-1, G)."""

    psi_mal: np.ndarray  # (N, G) float64 — sample-specific malignant profiles
    psi_env: np.ndarray  # (K_env, G) float64 — shared non-malignant profiles
    key: str
    sample_names: tuple[str, ...]  # psi_mal row labels
    cell_names: tuple[str, ...]  # psi_env row labels (non-malignant types)
    gene_names: tuple[str, ...]
    pseudo_min: float

    def __post_init__(self) -> None:
        if self.psi_mal.shape[1] != self.psi_env.shape[1]:
            raise ValueError("psi_mal and psi_env gene dimensions do not match")
        if min(float(self.psi_mal.min()), float(self.psi_env.min())) < 0:
            raise ValueError("reference contains negative values")
        if len(self.sample_names) != self.psi_mal.shape[0]:
            raise ValueError("sample_names length must match psi_mal rows")
        if len(self.cell_names) != self.psi_env.shape[0]:
            raise ValueError("cell_names length must match psi_env rows")
        if len(self.gene_names) != self.psi_mal.shape[1]:
            raise ValueError("gene_names length must match column count")


@dataclass
class Prism:
    """Input object for run_prism: reference matrices + bulk mixture."""

    phi_cell_state: RefPhi
    phi_cell_type: RefPhi
    map: dict[str, tuple[str, ...]]  # cell_type → cell_states
    key: str | None  # malignant cell type name; None if no tumor
    mixture: np.ndarray  # (N, G) float64 raw counts
    sample_names: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.phi_cell_state.gene_names != self.phi_cell_type.gene_names:
            raise ValueError("gene names of phi_cell_state and phi_cell_type do not match")
        if self.mixture.shape[1] != len(self.phi_cell_type.gene_names):
            raise ValueError("mixture gene count does not match reference")
        if len(self.sample_names) != self.mixture.shape[0]:
            raise ValueError("sample_names length must match mixture rows")
        if self.key is not None and self.key not in self.map:
            raise ValueError(f"key '{self.key}' not found in map")
        if set(self.map.keys()) != set(self.phi_cell_type.cell_names):
            raise ValueError("map keys must match phi_cell_type cell names")
        all_states = set(s for states in self.map.values() for s in states)
        if all_states != set(self.phi_cell_state.cell_names):
            raise ValueError("map values must match phi_cell_state cell names")

    @property
    def gene_names(self) -> tuple[str, ...]:
        return self.phi_cell_type.gene_names


@dataclass
class ThetaPost:
    """Posterior mean cell-type fractions from a theta-only Gibbs pass."""

    theta: np.ndarray  # (N, K) float64
    theta_cv: np.ndarray  # (N, K) float64 coefficient of variation
    sample_names: tuple[str, ...]
    cell_names: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.theta.shape != self.theta_cv.shape:
            raise ValueError("theta and theta_cv shape mismatch")
        N, K = self.theta.shape
        if len(self.sample_names) != N:
            raise ValueError("sample_names length must match theta rows")
        if len(self.cell_names) != K:
            raise ValueError("cell_names length must match theta cols")


@dataclass
class JointPost:
    """Joint posterior p(Z, theta | X, phi) from Gibbs sampling."""

    # (N, G, K) float64 posterior mean gene×cell counts, or None when the
    # caller asked not to keep it -- see run_prism's keep_cell_state_z. At
    # cell-state resolution this array is the largest object in the whole
    # pipeline (1.6 GB for the 169-sample GBM reference at K=73) and nothing
    # inside the library reads it; only get_exp(..., "state") does.
    Z: np.ndarray | None
    theta: np.ndarray  # (N, K) float64 posterior mean fractions
    theta_cv: np.ndarray  # (N, K) float64 coefficient of variation
    constant: float  # ELBO constant; 0.0 if not computed
    sample_names: tuple[str, ...]
    gene_names: tuple[str, ...]
    cell_names: tuple[str, ...]
    # Sufficient statistics of ``Z``, carried instead of the block itself for
    # the methods whose Z is a deterministic function of theta -- see
    # ``sampler._allocation.expected_z_stats``. ``update_reference`` reads
    # nothing else, so a cell-type posterior may have these and ``Z=None``.
    Z_gt: np.ndarray | None = None  # (G, K) sum over samples
    Z_ng_mal: np.ndarray | None = None  # (N, G) slice for cell type Z_ng_mal_idx
    Z_ng_mal_idx: int = -1  # which cell type Z_ng_mal is, or -1 if absent

    def z_gt(self) -> np.ndarray:
        """``Z.sum(axis=0)`` -- from the statistic when it was kept instead."""
        if self.Z_gt is not None:
            return self.Z_gt
        summed: np.ndarray = self.require_Z().sum(axis=0)
        return summed

    def z_ng(self, k: int) -> np.ndarray:
        """``Z[:, :, k]`` -- from the kept slice when that is what was stored.

        Only the one cell type recorded in ``Z_ng_mal_idx`` is available that
        way; it is the malignant type, which is the only slice
        ``update_reference`` reads. Anything else needs the full block.
        """
        if self.Z is not None:
            slice_: np.ndarray = self.Z[:, :, k]
            return slice_
        if self.Z_ng_mal is not None and k == self.Z_ng_mal_idx:
            return self.Z_ng_mal
        raise ValueError(
            f"this posterior carries no Z[:, :, {k}]: it kept only the cell-type "
            f"sums and slice {self.Z_ng_mal_idx}. Use get_exp(..., 'type'), which "
            "rebuilds the block."
        )

    def require_Z(self) -> np.ndarray:
        """The posterior Z, or a clear error if this posterior doesn't carry one.

        Missing whenever the block was not built: the *cell-state* posterior
        under ``run_prism``'s ``keep_cell_state_z``, and the *cell-type* one
        for the deterministic methods, which keep ``Z_gt``/``Z_ng_mal``
        instead. Callers that genuinely need the full array should go through
        ``extract.get_exp``, which rebuilds it on demand.
        """
        if self.Z is None:
            raise ValueError(
                "this posterior carries no Z block. For the cell-type level use "
                "get_exp(..., state_or_type='type'), which rebuilds it; for the "
                "cell-state level re-run with run_prism(..., keep_cell_state_z=True)"
            )
        return self.Z

    def __post_init__(self) -> None:
        N, K = self.theta.shape
        if self.theta_cv.shape != (N, K):
            raise ValueError(f"theta_cv shape {self.theta_cv.shape} inconsistent with theta")
        if len(self.sample_names) != N:
            raise ValueError("sample_names length must match theta rows")
        if len(self.cell_names) != K:
            raise ValueError("cell_names length must match theta cols")
        G = len(self.gene_names)
        if self.Z_gt is not None and self.Z_gt.shape != (G, K):
            raise ValueError(
                f"Z_gt shape {self.Z_gt.shape} inconsistent with {G} genes and theta cols {K}"
            )
        if self.Z_ng_mal is not None:
            if self.Z_ng_mal.shape != (N, G):
                raise ValueError(
                    f"Z_ng_mal shape {self.Z_ng_mal.shape} inconsistent with ({N},{G})"
                )
            if not 0 <= self.Z_ng_mal_idx < K:
                raise ValueError(
                    f"Z_ng_mal_idx {self.Z_ng_mal_idx} out of range for {K} cell types"
                )
        if self.Z is None:
            return
        if self.Z.shape != (N, G, K):
            raise ValueError(
                f"Z shape {self.Z.shape} inconsistent with theta ({N},{K}) and {G} genes"
            )


@dataclass
class SCPrism:
    """Full output of run_prism."""

    prism: Prism
    posterior_initial_cell_state: JointPost
    posterior_initial_cell_type: JointPost
    reference_update: RefPhi | RefTumor | None
    posterior_theta_f: ThetaPost | None
    control_param: dict[str, Any]


@dataclass
class EmbeddingResult:
    """Tumor embedding EM result."""

    eta_prior: np.ndarray
    eta: np.ndarray
    omega: np.ndarray
    elbo: np.ndarray | None
    sample_names: tuple[str, ...]
    gene_names: tuple[str, ...]
    program_names: tuple[str, ...]
    env_cell_names: tuple[str, ...]
    control_param: dict[str, Any]

    def __post_init__(self) -> None:
        if self.eta_prior.shape != self.eta.shape:
            raise ValueError("eta_prior and eta shape mismatch")
        K, G = self.eta.shape
        if self.omega.ndim != 2:
            raise ValueError("omega must be 2-D")
        N, K_omega = self.omega.shape
        if K_omega != K:
            raise ValueError("omega columns must match eta rows")
        if len(self.sample_names) != N:
            raise ValueError("sample_names length must match omega rows")
        if len(self.gene_names) != G:
            raise ValueError("gene_names length must match eta columns")
        if len(self.program_names) != K:
            raise ValueError("program_names length must match eta rows")
        if np.min(self.eta_prior) < 0 or np.min(self.eta) < 0:
            raise ValueError("eta matrices contain negative values")


@dataclass
class NMFControl:
    """Control parameters for NMF tumor embedding initialization."""

    nrun: int = 200
    seed: int | None = 123
    init: str = "nndsvda"
    max_iter: int = 1000
    solver: Literal["full", "minibatch"] = "full"
    batch_size: int = 1024

    def __post_init__(self) -> None:
        if self.nrun <= 0:
            raise ValueError("nrun must be positive")
        if self.max_iter <= 0:
            raise ValueError("max_iter must be positive")
        if self.solver not in {"full", "minibatch"}:
            raise ValueError("solver must be 'full' or 'minibatch'")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
