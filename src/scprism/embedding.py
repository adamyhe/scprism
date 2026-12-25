"""Tumor embedding learning via BayesPrism-style conditional EM."""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import NMF, MiniBatchNMF

from . import progress as progress_mod
from .optimization.map_optim import normalize_optimization_options, optimize_psi
from .preprocessing import norm_to_one
from .run_prism import (
    _METHOD_BACKEND_LOADERS,
    _hybrid_cv_options,
    _method_options,
    _normalize_backend_options,
    _resolve_method_backend,
)
from .sampler.conditional import _accepts_kwarg, run_all_joint_conditional
from .sampler.protocol import SamplerBackend
from .types import EmbeddingResult, JointPost, NMFControl, RefTumor, SCPrism, ThetaPost


def _require_tumor_result(scp_result: SCPrism) -> tuple[RefTumor, ThetaPost]:
    reference = scp_result.reference_update
    if not isinstance(reference, RefTumor):
        raise ValueError(
            "learn_embedding requires a tumor-mode result with RefTumor reference_update"
        )
    if scp_result.posterior_theta_f is None:
        raise ValueError("learn_embedding requires final theta; run_prism(..., update_gibbs=True)")
    return reference, scp_result.posterior_theta_f


def _normalize_eta_prior(
    eta_prior: np.ndarray | pd.DataFrame,
    gene_names: tuple[str, ...],
    pseudo_min: float,
) -> tuple[np.ndarray, tuple[str, ...]]:
    if isinstance(eta_prior, pd.DataFrame):
        missing = [g for g in gene_names if g not in eta_prior.columns]
        extra = [g for g in eta_prior.columns if g not in gene_names]
        if missing or extra:
            raise ValueError("eta_prior DataFrame columns must match scprism gene names")
        program_names = tuple(str(v) for v in eta_prior.index)
        eta = eta_prior.loc[:, list(gene_names)].to_numpy(dtype=np.float64)
    else:
        eta = np.asarray(eta_prior, dtype=np.float64)
        if eta.ndim != 2:
            raise ValueError("eta_prior must be 2-D")
        program_names = tuple(f"program-{i + 1}" for i in range(eta.shape[0]))

    if eta.shape[1] != len(gene_names):
        raise ValueError("eta_prior gene dimension must match scprism result")
    if eta.shape[0] == 0:
        raise ValueError("eta_prior must contain at least one tumor program")
    if np.any(eta < 0):
        raise ValueError("eta_prior contains negative values")
    return norm_to_one(eta, pseudo_min), program_names


def _theta_env_from_result(theta_f: ThetaPost, reference: RefTumor) -> np.ndarray:
    theta_names = list(theta_f.cell_names)
    idxs: list[int] = []
    for cell_name in reference.cell_names:
        if cell_name not in theta_names:
            raise ValueError(f"final theta is missing non-malignant cell type {cell_name!r}")
        idxs.append(theta_names.index(cell_name))
    theta_env = theta_f.theta[:, idxs]
    row_sums = theta_env.sum(axis=1)
    if np.any(row_sums > 1.0 + 1e-8):
        raise ValueError("non-malignant theta rows sum to more than one")
    if np.any(row_sums > 1.0):
        theta_env = theta_env.copy()
        theta_env[row_sums > 1.0] /= row_sums[row_sums > 1.0, np.newaxis]
    return theta_env


_EMBEDDING_METHOD_MAP: dict[str, tuple[str, str]] = {
    "fixed_point": ("fixed_point", "instaprism"),
    "gibbs": ("gibbs", "bayesprism"),
    "bayesprism": ("gibbs", "bayesprism"),
}


def _normalize_embedding_method(method: str | None) -> tuple[str, str]:
    """Return ``(canonical_method, internal_backend_method)`` for ``learn_embedding``."""
    if method is None:
        return "fixed_point", "instaprism"
    key = method.strip().lower()
    if key not in _EMBEDDING_METHOD_MAP:
        raise ValueError(
            f"method must be one of 'fixed_point', 'gibbs' (alias 'bayesprism'), got {method!r}"
        )
    return _EMBEDDING_METHOD_MAP[key]


def _resolve_options(
    scp_result: SCPrism,
    backend: SamplerBackend,
    inference_options: Mapping[str, object] | None,
    optimization_options: Mapping[str, object] | None,
    n_jobs: int,
    *,
    reuse_stored_inference: bool,
) -> tuple[dict[str, object], dict[str, object]]:
    previous = scp_result.control_param.get("inference_options") if reuse_stored_inference else None
    selected = inference_options if inference_options is not None else previous
    normalized_inference = _normalize_backend_options(backend, selected)
    previous_opt = scp_result.control_param.get("optimization_options")
    selected_opt = optimization_options if optimization_options is not None else previous_opt
    normalized_optimization = normalize_optimization_options(selected_opt)
    normalized_optimization["optimizer"] = "MAP"
    normalized_optimization["n_jobs"] = n_jobs
    return normalized_inference, normalized_optimization


def _run_embedding_e_step(
    X: np.ndarray,
    eta: np.ndarray,
    psi_env: np.ndarray,
    theta_fixed: np.ndarray,
    fixed_mask: np.ndarray,
    sample_names: tuple[str, ...],
    gene_names: tuple[str, ...],
    program_names: tuple[str, ...],
    env_cell_names: tuple[str, ...],
    inference_options: Mapping[str, object],
    backend: SamplerBackend,
    n_jobs: int,
    progress: bool,
    compute_elbo: bool = False,
    theta_init: np.ndarray | None = None,
) -> JointPost:
    phi_hat = np.vstack([eta, psi_env])
    run_stats = getattr(backend, "run_all_joint_conditional_stats", None)
    if run_stats is not None:
        kwargs: dict[str, Any] = {}
        if compute_elbo and _accepts_kwarg(run_stats, "compute_elbo"):
            kwargs["compute_elbo"] = True
        if theta_init is not None and _accepts_kwarg(run_stats, "theta_init"):
            kwargs["theta_init"] = theta_init
        Z_gt, theta, theta_cv, constant = run_stats(
            X=X,
            phi=phi_hat,
            options=inference_options,
            theta_fixed=theta_fixed,
            fixed_mask=fixed_mask,
            n_jobs=n_jobs,
            progress=progress,
            **kwargs,
        )
    else:
        Z, theta, theta_cv, constant = run_all_joint_conditional(
            X=X,
            phi=phi_hat,
            options=inference_options,
            theta_fixed=theta_fixed,
            fixed_mask=fixed_mask,
            backend=backend,
            n_jobs=n_jobs,
            progress=progress,
            compute_elbo=compute_elbo,
            theta_init=theta_init,
        )
        Z_gt = Z.sum(axis=0)
    return JointPost(
        Z=None,
        Z_gt=Z_gt,
        theta=theta,
        theta_cv=theta_cv,
        constant=constant,
        sample_names=sample_names,
        gene_names=gene_names,
        cell_names=program_names + env_cell_names,
    )


def _update_eta(
    eta_prior: np.ndarray,
    Z_tumor: np.ndarray,
    optimization_options: Mapping[str, object],
    progress: bool,
) -> tuple[np.ndarray, float]:
    prior_num = -1.0 / (2.0 * float(optimization_options["sigma"]) ** 2)
    return optimize_psi(
        eta_prior,
        Z_tumor,
        prior_num,
        optimization_options,
        progress=progress,
    )


def _compute_embedding_elbo(opt_value: float, psi_env: np.ndarray, joint_post: JointPost) -> float:
    K_env = psi_env.shape[0]
    if K_env == 0:
        return opt_value - joint_post.constant
    Z_env = joint_post.z_gt()[:, -K_env:]  # (G, K_env)
    env_term = -float(np.nansum(np.log(np.maximum(psi_env, 1e-300)).T * Z_env))
    return float(opt_value + env_term - joint_post.constant)


def learn_embedding(
    scp_result: SCPrism,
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
    """Learn malignant tumor programs by conditional EM.

    Defaults to ``method="fixed_point"`` (deterministic constrained fixed-point
    E-step holding non-malignant fractions fixed and redistributing each
    sample's residual tumor mass across malignant programs); pass
    ``compute_cv=True`` to compute posterior coefficients of variation
    (``omega_cv``) via a single post-convergence MAP-warm-started conditional
    Gibbs pass on the converged programs ``eta``, or ``method="gibbs"`` (alias
    ``"bayesprism"``) for BayesPrism-equivalent Monte Carlo EM conditional Gibbs
    sampling (which always populates ``omega_cv``).

    In hybrid ``method="fixed_point", compute_cv=True`` mode, a finite
    conditional fixed-point fit to offset profiles on the final ``eta``
    (targeting a uniform-prior mode) initializes a conditional Gibbs pass on
    unshifted ``eta`` (default ``alpha=1e-8``, raised to ``>= 1`` when
    ``pseudo_min == 0``; ``burn_in=50, chain_length=550, thinning=1``,
    empirically assessed on TCGA-GBM). Returned ``omega`` comes from the final
    E-step at ``eta^(T-1)`` (matching R BayesPrism), whereas ``omega_cv`` is
    estimated conditionally at ``eta^T``. Pass
    ``cv_inference_options={"chain_length": 1000}`` for tighter CV estimates.

    ``omega`` in the returned result contains absolute malignant-program
    fractions; each row sums to the inferred tumor mass, not to one.

    ``n_jobs`` means what it does in :func:`scprism.run_prism`: it sets the
    sample-level workers of the conditional E-step (ignored by Torch backends)
    and the Numba threads of each cycle's eta update, which runs on the CPU
    for every backend.
    """
    if cycle <= 0:
        raise ValueError("cycle must be positive")
    reference, theta_f = _require_tumor_result(scp_result)
    canonical_method, internal_method = _normalize_embedding_method(method)
    if backend is None:
        stored_backend = scp_result.control_param.get("backend_requested")
        if (
            isinstance(stored_backend, str)
            and stored_backend.strip().lower() in _METHOD_BACKEND_LOADERS[internal_method]
        ):
            backend = stored_backend
    backend_resolution = _resolve_method_backend(internal_method, backend)
    backend_obj = backend_resolution.backend
    stored_method_used = scp_result.control_param.get(
        "method_used"
    ) or scp_result.control_param.get("method_requested")
    stored_backend_used = scp_result.control_param.get("backend_used")
    same_backend = (
        stored_backend_used is None or stored_backend_used == backend_resolution.backend_used
    )
    same_internal_method = stored_method_used == backend_resolution.method_used and same_backend
    if inference_options is None and not same_internal_method:
        inference_options = (
            _method_options(
                backend_resolution.method_used,
                None,
                reference.psi_env.shape[0] + 1,
            )
            or {}
        )
    normalized_inference, normalized_optimization = _resolve_options(
        scp_result,
        backend_obj,
        inference_options,
        optimization_options,
        n_jobs,
        reuse_stored_inference=same_internal_method,
    )

    if em_result is not None:
        eta_prior_arr = em_result.eta_prior
        eta_post = em_result.eta.copy()
        program_names = em_result.program_names
    else:
        if eta_prior is None:
            raise ValueError("eta_prior is required when em_result is not provided")
        eta_prior_arr, program_names = _normalize_eta_prior(
            eta_prior, reference.gene_names, reference.pseudo_min
        )
        eta_post = eta_prior_arr.copy()

    if eta_prior_arr.shape[1] != len(reference.gene_names):
        raise ValueError("eta_prior gene dimension must match reference_update genes")
    if eta_post.shape != eta_prior_arr.shape:
        raise ValueError("em_result eta shape must match eta_prior")

    theta_env = _theta_env_from_result(theta_f, reference)
    # Precomputed once and reused every cycle (only ``eta_post``/``phi_hat``
    # change per cycle) so Torch backends can cache their device transfer by
    # array identity instead of re-transferring the mixture/theta_fixed every
    # cycle of the EM loop.
    K_tumor = eta_prior_arr.shape[0]
    K_total = K_tumor + reference.psi_env.shape[0]
    fixed_mask = np.zeros(K_total, dtype=bool)
    fixed_mask[K_tumor:] = True
    theta_fixed = np.zeros((scp_result.prism.mixture.shape[0], K_total), dtype=np.float64)
    theta_fixed[:, K_tumor:] = theta_env
    elbo_values: list[float] = []
    if isinstance(compute_elbo, bool):
        elbo_every = 1 if compute_elbo else 0
    else:
        elbo_every = int(compute_elbo)
        if elbo_every <= 0:
            raise ValueError("compute_elbo interval must be positive")
    if elbo_every and normalized_inference.get("allocation_sampler") == "poisson":
        warnings.warn(
            "Exact embedding ELBO is disabled for allocation_sampler='poisson'; "
            "reported values are approximate diagnostics.",
            RuntimeWarning,
            stacklevel=2,
        )

    last_joint: JointPost | None = None
    for i in progress_mod.iter_progress(
        range(cycle), enabled=progress, total=cycle, desc="embedding EM"
    ):
        want_elbo = bool(elbo_every and ((i + 1) % elbo_every == 0))
        joint = _run_embedding_e_step(
            X=scp_result.prism.mixture,
            eta=eta_post,
            psi_env=reference.psi_env,
            theta_fixed=theta_fixed,
            fixed_mask=fixed_mask,
            sample_names=scp_result.prism.sample_names,
            gene_names=reference.gene_names,
            program_names=program_names,
            env_cell_names=reference.cell_names,
            inference_options=normalized_inference,
            backend=backend_obj,
            n_jobs=n_jobs,
            progress=progress,
            compute_elbo=want_elbo,
        )
        Z_tumor = joint.z_gt()[:, : eta_post.shape[0]]
        eta_post, opt_value = _update_eta(
            eta_prior_arr,
            Z_tumor,
            normalized_optimization,
            progress,
        )
        last_joint = joint
        if want_elbo:
            elbo_values.append(_compute_embedding_elbo(opt_value, reference.psi_env, joint))

    if last_joint is None:  # pragma: no cover - guarded by cycle validation
        raise RuntimeError("embedding EM produced no E-step result")
    omega = last_joint.theta[:, :K_tumor]
    omega_cv: np.ndarray | None = None
    cv_backend_used: str | None = None
    cv_options_used: dict[str, object] | None = None
    cv_warm_start: bool | None = None

    effective_method_used = "gibbs" if backend_resolution.fallback else canonical_method
    if effective_method_used == "gibbs" and cv_inference_options is None:
        omega_cv = last_joint.theta_cv[:, :K_tumor]
    elif compute_cv or cv_inference_options is not None:
        cv_backend_req = (
            backend_resolution.backend_requested
            if backend_resolution.backend_requested in _METHOD_BACKEND_LOADERS["bayesprism"]
            else "numpy"
        )
        cv_resolution = _resolve_method_backend("bayesprism", cv_backend_req)
        cv_backend_obj = cv_resolution.backend
        cv_warm_start = effective_method_used != "gibbs"
        theta_init_map: np.ndarray | None = None
        if cv_warm_start:
            selected_cv_opts: Mapping[str, object] | None = _hybrid_cv_options(
                cv_inference_options
            )
            # Solve the conditional fixed-point estimate on the final converged
            # ``eta_post`` (not the pre-M-step ``omega``) to tight tolerance to
            # warm-start the conditional Gibbs chain while leaving ``omega``
            # unchanged for R BayesPrism convention parity.
            map_opts = dict(normalized_inference)
            map_opts["max_iter"] = max(1000, int(map_opts.get("max_iter", 1000)))
            prev_tol = float(map_opts.get("tol", 0.0))
            map_opts["tol"] = 1e-6 if prev_tol <= 0.0 else min(prev_tol, 1e-6)
            map_joint = _run_embedding_e_step(
                X=scp_result.prism.mixture,
                eta=eta_post,
                psi_env=reference.psi_env,
                theta_fixed=theta_fixed,
                fixed_mask=fixed_mask,
                sample_names=scp_result.prism.sample_names,
                gene_names=reference.gene_names,
                program_names=program_names,
                env_cell_names=reference.cell_names,
                inference_options=map_opts,
                backend=backend_obj,
                n_jobs=n_jobs,
                progress=False,
            )
            theta_init_map = map_joint.theta
        elif cv_inference_options is not None:
            selected_cv_opts = cv_inference_options
        elif stored_method_used == "bayesprism" and (
            stored_backend_used is None or stored_backend_used == cv_resolution.backend_used
        ):
            selected_cv_opts = scp_result.control_param.get("inference_options")
        else:
            selected_cv_opts = _method_options("bayesprism", None, K_total)
        cv_options_used = _normalize_backend_options(cv_backend_obj, selected_cv_opts)
        if reference.pseudo_min == 0.0:
            cv_options_used = dict(cv_options_used)
            cv_options_used["alpha"] = max(1.0, float(cv_options_used["alpha"]))
        cv_joint = _run_embedding_e_step(
            X=scp_result.prism.mixture,
            eta=eta_post,
            psi_env=reference.psi_env,
            theta_fixed=theta_fixed,
            fixed_mask=fixed_mask,
            sample_names=scp_result.prism.sample_names,
            gene_names=reference.gene_names,
            program_names=program_names,
            env_cell_names=reference.cell_names,
            inference_options=cv_options_used,
            backend=cv_backend_obj,
            n_jobs=n_jobs,
            progress=progress,
            theta_init=theta_init_map,
        )
        omega_cv = cv_joint.theta_cv[:, :K_tumor]
        cv_backend_used = cv_resolution.backend_used

    ctrl: dict[str, Any] = {
        "inference_options": dict(normalized_inference),
        "optimization_options": dict(normalized_optimization),
        "method_requested": canonical_method,
        "method_used": effective_method_used,
        "backend_requested": backend_resolution.backend_requested,
        "backend_used": backend_resolution.backend_used,
        "backend_fallback": backend_resolution.fallback,
        "backend_uses_triton": bool(getattr(backend_resolution.backend, "uses_triton", False)),
        "cycle": cycle,
        "compute_cv": omega_cv is not None,
    }
    if cv_backend_used is not None:
        ctrl["cv_backend_used"] = cv_backend_used
    if cv_options_used is not None:
        ctrl["cv_inference_options"] = dict(cv_options_used)
    if cv_warm_start is not None:
        ctrl["cv_warm_start"] = cv_warm_start

    return EmbeddingResult(
        eta_prior=eta_prior_arr,
        eta=eta_post,
        omega=omega,
        omega_cv=omega_cv,
        elbo=np.asarray(elbo_values, dtype=np.float64) if elbo_every else None,
        sample_names=scp_result.prism.sample_names,
        gene_names=reference.gene_names,
        program_names=program_names,
        env_cell_names=reference.cell_names,
        control_param=ctrl,
    )


def learn_embedding_nmf(
    scp_result: SCPrism,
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
    """Initialize tumor programs with full or mini-batch NMF, then run EM."""
    if n_programs <= 0:
        raise ValueError("n_programs must be positive")
    reference, _ = _require_tumor_result(scp_result)
    ctrl = nmf_control if nmf_control is not None else NMFControl()
    nmf_cls = NMF if ctrl.solver == "full" else MiniBatchNMF
    nmf_kwargs = dict(kwargs)
    if ctrl.solver == "minibatch":
        nmf_kwargs.setdefault("batch_size", ctrl.batch_size)

    # NNDSVD and NNDSVDa are deterministic unless coordinate descent shuffling
    # is explicitly enabled, so repeating them with different seeds is wasted work.
    deterministic_init = ctrl.init in {"nndsvd", "nndsvda"}
    deterministic_full_fit = (
        ctrl.solver == "full" and deterministic_init and not nmf_kwargs.get("shuffle", False)
    )
    run_count = 1 if deterministic_full_fit else ctrl.nrun

    best_eta: np.ndarray | None = None
    best_error = np.inf
    seeds = [None if ctrl.seed is None else ctrl.seed + i for i in range(run_count)]
    for seed in progress_mod.iter_progress(
        seeds, enabled=progress, total=len(seeds), desc="NMF initialization"
    ):
        model = nmf_cls(
            n_components=n_programs,
            init=ctrl.init,
            random_state=seed,
            max_iter=ctrl.max_iter,
            **nmf_kwargs,
        )
        W = model.fit_transform(reference.psi_mal.T)
        if model.reconstruction_err_ < best_error:
            best_error = float(model.reconstruction_err_)
            best_eta = W.T
    if best_eta is None:  # pragma: no cover
        raise RuntimeError("NMF initialization produced no eta")
    eta_prior = norm_to_one(best_eta, reference.pseudo_min)
    return learn_embedding(
        scp_result=scp_result,
        eta_prior=eta_prior,
        cycle=cycle,
        method=method,
        backend=backend,
        inference_options=inference_options,
        optimization_options=optimization_options,
        em_result=em_result,
        compute_elbo=compute_elbo,
        compute_cv=compute_cv,
        cv_inference_options=cv_inference_options,
        n_jobs=n_jobs,
        progress=progress,
    )
