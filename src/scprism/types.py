from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

if TYPE_CHECKING:
    import pandas as pd
    import scipy.sparse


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

    @classmethod
    def from_counts(
        cls,
        reference: np.ndarray | scipy.sparse.spmatrix,
        cell_type_labels: Sequence[str],
        cell_state_labels: Sequence[str] | None,
        mixture: np.ndarray | scipy.sparse.spmatrix,
        ref_gene_names: Sequence[str],
        mixture_gene_names: Sequence[str],
        sample_names: Sequence[str] | None = None,
        key: str | None = None,
        outlier_cut: float = 0.01,
        outlier_fraction: float = 0.1,
        pseudo_min: float = 1e-8,
    ) -> Prism:
        """Construct a ``Prism`` from raw count matrices (dense or ``scipy.sparse``)."""
        from .new_prism import new_prism

        return new_prism(
            reference=reference,
            cell_type_labels=cell_type_labels,
            cell_state_labels=cell_state_labels,
            mixture=mixture,
            ref_gene_names=ref_gene_names,
            mixture_gene_names=mixture_gene_names,
            sample_names=sample_names,
            key=key,
            outlier_cut=outlier_cut,
            outlier_fraction=outlier_fraction,
            pseudo_min=pseudo_min,
        )

    @classmethod
    def from_adata(
        cls,
        reference_adata: Any,
        mixture_adata: Any,
        cell_type_key: str,
        cell_state_key: str | None = None,
        malignant_key: str | None = None,
        counts_layer: str | None = None,
        **kwargs: Any,
    ) -> Prism:
        """Construct a ``Prism`` directly from reference and mixture ``AnnData`` objects."""
        from .anndata_api import new_prism_from_adata

        return new_prism_from_adata(
            reference_adata=reference_adata,
            mixture_adata=mixture_adata,
            cell_type_key=cell_type_key,
            cell_state_key=cell_state_key,
            malignant_key=malignant_key,
            counts_layer=counts_layer,
            **kwargs,
        )

    def run(
        self,
        n_jobs: int = 1,
        update_gibbs: bool = True,
        inference_options: Mapping[str, object] | None = None,
        optimization_options: Mapping[str, object] | None = None,
        method: str = "bayesprism",
        backend: str | None = None,
        progress: bool = False,
        keep_cell_state_z: bool = False,
        keep_cell_type_z: bool = True,
        compute_cv: bool = False,
        cv_inference_options: Mapping[str, object] | None = None,
    ) -> SCPrism:
        """Run initial inference, optional reference update, and final theta estimation.

        When ``method="instaprism"`` and ``compute_cv=True`` (requires
        ``update_gibbs=True``), Stages 1--2 run fast deterministic InstaPrism
        inference and reference updating while Stage 3 runs a single
        MAP-warm-started BayesPrism Gibbs pass (defaulting to
        ``burn_in=50, chain_length=550, thinning=1``; pass
        ``cv_inference_options={"chain_length": 1000}`` for ~26% tighter CVs at
        the same runtime as standard 1,000-iteration uniform-start Gibbs) to
        emit final posterior ``theta_cv``.

        Set ``keep_cell_type_z=False`` on large-cohort ``method="bayesprism"``
        runs to stream Stage-1 Gibbs allocations directly into ``Z_gt`` (and
        ``Z_ng_mal`` in tumor mode) without allocating the ``(N, G, C)`` array.
        """
        from .run_prism import run_prism

        return run_prism(
            self,
            n_jobs=n_jobs,
            update_gibbs=update_gibbs,
            inference_options=inference_options,
            optimization_options=optimization_options,
            method=method,
            backend=backend,
            progress=progress,
            keep_cell_state_z=keep_cell_state_z,
            keep_cell_type_z=keep_cell_type_z,
            compute_cv=compute_cv,
            cv_inference_options=cv_inference_options,
        )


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
                "get_exp(..., state_or_type='type') (or re-run with "
                "run_prism(..., keep_cell_type_z=True) for BayesPrism Gibbs); for the "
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
    """Full output of ``Prism.run()``."""

    prism: Prism
    posterior_initial_cell_state: JointPost
    posterior_initial_cell_type: JointPost
    reference_update: RefPhi | RefTumor | None
    posterior_theta_f: ThetaPost | None
    control_param: dict[str, Any]

    def get_fraction(
        self,
        which_theta: str = "final",
        state_or_type: str = "type",
    ) -> pd.DataFrame:
        """Extract posterior cell fractions as a labeled ``DataFrame``."""
        from .extract import get_fraction

        return get_fraction(self, which_theta=which_theta, state_or_type=state_or_type)

    def get_exp(
        self,
        cell_name: str,
        state_or_type: str = "type",
    ) -> pd.DataFrame:
        """Extract allocated expression counts for one cell type or cell state."""
        from .extract import get_exp

        return get_exp(self, cell_name=cell_name, state_or_type=state_or_type)

    def rebuild_cell_type_z(
        self,
        cell_names: Sequence[str] | None = None,
        n_jobs: int = 1,
    ) -> np.ndarray:
        """Reconstruct cell-type expected ``Z`` slices on demand (InstaPrism results)."""
        from .run_prism import rebuild_cell_type_z

        return rebuild_cell_type_z(self, cell_names=cell_names, n_jobs=n_jobs)

    def update_theta(
        self,
        inference_options: Mapping[str, object] | None = None,
        optimization_options: Mapping[str, object] | None = None,
        method: str | None = None,
        backend: str | None = None,
        n_jobs: int = 1,
        progress: bool = False,
    ) -> SCPrism:
        """Reuse the initial posterior and re-run reference updating and final theta."""
        from .run_prism import update_theta

        return update_theta(
            self,
            inference_options=inference_options,
            optimization_options=optimization_options,
            method=method,
            backend=backend,
            n_jobs=n_jobs,
            progress=progress,
        )

    def learn_embedding(
        self,
        eta_prior: np.ndarray | pd.DataFrame | None = None,
        cycle: int = 50,
        inference_options: Mapping[str, object] | None = None,
        optimization_options: Mapping[str, object] | None = None,
        em_result: EmbeddingResult | None = None,
        compute_elbo: bool | int = False,
        compute_cv: bool = False,
        cv_inference_options: Mapping[str, object] | None = None,
        method: str | None = None,
        backend: str | None = None,
        n_jobs: int = 1,
        progress: bool = False,
    ) -> EmbeddingResult:
        """Learn shared malignant gene programs via conditional EM.

        Defaults to ``method="fixed_point"`` (deterministic constrained
        fixed-point E-step); pass ``compute_cv=True`` to estimate posterior
        coefficients of variation (``omega_cv``) via a single post-convergence
        MAP-warm-started conditional Gibbs pass (defaulting to
        ``burn_in=50, chain_length=550, thinning=1``; pass
        ``cv_inference_options={"chain_length": 1000}`` for ~26% tighter CVs at
        standard 1,000-iteration runtime), or ``method="gibbs"`` (alias
        ``"bayesprism"``) for BayesPrism-equivalent Monte Carlo EM.
        """
        from .embedding import learn_embedding

        return learn_embedding(
            self,
            eta_prior=eta_prior,
            cycle=cycle,
            inference_options=inference_options,
            optimization_options=optimization_options,
            em_result=em_result,
            compute_elbo=compute_elbo,
            compute_cv=compute_cv,
            cv_inference_options=cv_inference_options,
            method=method,
            backend=backend,
            n_jobs=n_jobs,
            progress=progress,
        )

    def learn_embedding_nmf(
        self,
        n_programs: int,
        cycle: int = 50,
        inference_options: Mapping[str, object] | None = None,
        optimization_options: Mapping[str, object] | None = None,
        nmf_control: NMFControl | None = None,
        em_result: EmbeddingResult | None = None,
        compute_elbo: bool | int = False,
        compute_cv: bool = False,
        cv_inference_options: Mapping[str, object] | None = None,
        method: str | None = None,
        backend: str | None = None,
        n_jobs: int = 1,
        progress: bool = False,
        **kwargs: Any,
    ) -> EmbeddingResult:
        """Initialize malignant programs with NMF and run conditional-EM embedding.

        Defaults to ``method="fixed_point"`` (deterministic constrained
        fixed-point E-step); pass ``compute_cv=True`` to estimate posterior
        coefficients of variation (``omega_cv``) via a single post-convergence
        MAP-warm-started conditional Gibbs pass (defaulting to
        ``burn_in=50, chain_length=550, thinning=1``; pass
        ``cv_inference_options={"chain_length": 1000}`` for ~26% tighter CVs at
        standard 1,000-iteration runtime), or ``method="gibbs"`` (alias
        ``"bayesprism"``) for BayesPrism-equivalent Monte Carlo EM.
        """
        from .embedding import learn_embedding_nmf

        return learn_embedding_nmf(
            self,
            n_programs=n_programs,
            cycle=cycle,
            inference_options=inference_options,
            optimization_options=optimization_options,
            nmf_control=nmf_control,
            em_result=em_result,
            compute_elbo=compute_elbo,
            compute_cv=compute_cv,
            cv_inference_options=cv_inference_options,
            method=method,
            backend=backend,
            n_jobs=n_jobs,
            progress=progress,
            **kwargs,
        )

    def to_adata(
        self,
        adata: Any,
        which_theta: str = "final",
        embedding_result: EmbeddingResult | None = None,
    ) -> Any:
        """Return a copy of ``adata`` annotated with scprism fractions, Z, and embeddings."""
        from .anndata_api import scprism_to_adata

        return scprism_to_adata(
            self,
            adata=adata,
            which_theta=which_theta,
            embedding_result=embedding_result,
        )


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
    omega_cv: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.eta_prior.shape != self.eta.shape:
            raise ValueError("eta_prior and eta shape mismatch")
        K, G = self.eta.shape
        if self.omega.ndim != 2:
            raise ValueError("omega must be 2-D")
        N, K_omega = self.omega.shape
        if K_omega != K:
            raise ValueError("omega columns must match eta rows")
        if self.omega_cv is not None and self.omega_cv.shape != (N, K):
            raise ValueError(
                f"omega_cv shape {self.omega_cv.shape} inconsistent with omega {(N, K)}"
            )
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
