"""Main deconvolution workflow — port of run_prism.R."""

from __future__ import annotations

import dataclasses
import warnings
from collections.abc import Callable, Mapping, Sequence
from typing import NamedTuple, cast

import numpy as np
from joblib import Parallel, delayed

from . import progress as progress_mod
from .joint_post import merge_k, merge_plan
from .optimization.map_optim import normalize_optimization_options
from .sampler.conditional import _accepts_kwarg
from .sampler.numpy_backend import NumpyGibbsBackend
from .sampler.protocol import (
    InferenceOptions,
    NormalizedInferenceOptions,
    SamplerBackend,
    SamplerResult,
)
from .types import JointPost, Prism, RefPhi, RefTumor, SCPrism, ThetaPost
from .update_reference import update_reference


class _BackendResolution(NamedTuple):
    backend: SamplerBackend
    backend_requested: str
    backend_used: str
    fallback: bool
    method_requested: str
    method_used: str


def _load_numpy_backend() -> SamplerBackend:
    return NumpyGibbsBackend()


def _load_torch_backend() -> SamplerBackend:
    from .sampler.torch_backend import TorchGibbsBackend

    return TorchGibbsBackend()


def _load_torch_cpu_backend() -> SamplerBackend:
    from .sampler.torch_backend import TorchGibbsBackend

    return TorchGibbsBackend(device="cpu")


def _load_torch_cuda_backend() -> SamplerBackend:
    from .sampler.torch_backend import TorchGibbsBackend

    return TorchGibbsBackend(device="cuda")


def _load_instaprism_backend() -> SamplerBackend:
    from .sampler.instaprism_backend import InstaPrismBackend

    return InstaPrismBackend()


def _load_torch_instaprism_backend() -> SamplerBackend:
    from .sampler.torch_backend import TorchInstaPrismBackend

    return TorchInstaPrismBackend()


def _load_torch_instaprism_cpu_backend() -> SamplerBackend:
    from .sampler.torch_backend import TorchInstaPrismBackend

    return TorchInstaPrismBackend(device="cpu")


def _load_torch_instaprism_cuda_backend() -> SamplerBackend:
    from .sampler.torch_backend import TorchInstaPrismBackend

    return TorchInstaPrismBackend(device="cuda")


def _load_torch_instaprism_mps_backend() -> SamplerBackend:
    from .sampler.torch_backend import TorchInstaPrismBackend

    return TorchInstaPrismBackend(device="mps")


_METHOD_BACKEND_LOADERS: dict[str, dict[str, Callable[[], SamplerBackend]]] = {
    "bayesprism": {
        "numpy": _load_numpy_backend,
        "torch": _load_torch_backend,
        "torch_cpu": _load_torch_cpu_backend,
        "torch_cuda": _load_torch_cuda_backend,
    },
    "instaprism": {
        "numpy": _load_instaprism_backend,
        "torch": _load_torch_instaprism_backend,
        "torch_cpu": _load_torch_instaprism_cpu_backend,
        "torch_cuda": _load_torch_instaprism_cuda_backend,
        "torch_mps": _load_torch_instaprism_mps_backend,
    },
}


def _normalize_method(method: str | None) -> str:
    value = "bayesprism" if method is None else method.strip().lower()
    if value not in _METHOD_BACKEND_LOADERS:
        known = ", ".join(sorted(_METHOD_BACKEND_LOADERS))
        raise ValueError(f"method must be one of {known}, got {method!r}")
    return value


def _resolve_method_backend(
    method: str | None,
    backend: str | None,
) -> _BackendResolution:
    requested_method = _normalize_method(method)
    requested_backend = "numpy" if backend is None else backend.strip().lower()
    loaders = _METHOD_BACKEND_LOADERS[requested_method]
    if requested_backend not in loaders:
        known = ", ".join(sorted(loaders))
        raise ValueError(
            f"backend must be one of {known} for method={requested_method!r}, got {backend!r}"
        )

    try:
        resolved_backend = loaders[requested_backend]()
        return _BackendResolution(
            backend=resolved_backend,
            backend_requested=requested_backend,
            backend_used=type(resolved_backend).__name__,
            fallback=False,
            method_requested=requested_method,
            method_used=requested_method,
        )
    except Exception as exc:
        resolved_backend = NumpyGibbsBackend()
        warnings.warn(
            f"Falling back to NumpyGibbsBackend because method={requested_method!r}, "
            f"backend={requested_backend!r} could not be constructed: {exc}",
            RuntimeWarning,
            stacklevel=2,
        )
        return _BackendResolution(
            backend=resolved_backend,
            backend_requested=requested_backend,
            backend_used=type(resolved_backend).__name__,
            fallback=True,
            method_requested=requested_method,
            method_used="bayesprism",
        )


def rebuild_cell_type_z(
    scp_result: "SCPrism",
    cell_names: "Sequence[str] | None" = None,
    n_jobs: int = 1,
) -> np.ndarray:
    """Rebuild the ``(N, G, T)`` cell-type Z that ``run_prism`` no longer keeps.

    For the methods in ``_THETA_DETERMINES_Z`` the block is a deterministic
    function of the theta their own pass returned, so keeping it was never
    necessary -- ``run_prism`` keeps only the statistics ``update_reference``
    reads (Tier 8 item 1) and this reconstructs the rest when a caller
    actually wants it. That is InstaPrism's design too: ``get_Z_array()``
    reconstructs rather than storing, which is most of why their reported
    footprint is what it is.

    Rebuilt on the host regardless of which device did the fit, so a value
    here can differ from one a float32 GPU produced by that device's rounding
    (~1e-7); the formula and the inputs are the same.

    ``cell_names`` restricts the rebuild to those cell types, returning
    ``(N, G, len(cell_names))`` in the order given. That bounds *memory* --
    one type is 21.8 MB against the full block's 131 MB at the 169-sample GBM
    scale, which is why ``get_exp`` asks for a single type -- but it barely
    bounds *time*:

    ==================  ============
    types requested     one rebuild
    ==================  ============
    1                   43 ms
    2                   46 ms
    3                   46 ms
    6 (all)             52 ms
    ==================  ============

    **Nearly flat**, because the per-gene denominator ``sum_k phi[g, k] *
    theta[k]`` runs over all ``K`` cell states (73 here) whichever types are
    wanted; selecting types only changes which of those products get
    accumulated afterwards. So one type costs almost what all of them do.

    The consequence for callers: **ask for every type you need in one call.**
    Looping ``get_exp`` instead pays that shared denominator once per type --
    485 ms for the six above against 52 ms for one rebuild of all six, i.e.
    ~9x. A warm single ``get_exp`` is 57 ms at best and ~83 ms on average, of
    which the rebuild is ~48 ms and wrapping the DataFrame is ~1 ms.
    """
    method = cast("str", scp_result.control_param.get("method_used"))
    reference_for = _THETA_DETERMINES_Z.get(method)
    if reference_for is None:
        raise ValueError(
            f"method {method!r} does not determine Z from theta, so cell-type Z cannot be "
            "rebuilt; re-run with keep_cell_type_z=True to retain it"
        )
    from .sampler._allocation import expected_z_merged

    prism = scp_result.prism
    state_order, type_start, cell_types = merge_plan(prism.phi_cell_state.cell_names, prism.map)
    if cell_names is not None:
        unknown = [c for c in cell_names if c not in cell_types]
        if unknown:
            raise KeyError(
                f"unknown cell type(s) {', '.join(unknown)}; "
                f"expected some of: {', '.join(cell_types)}"
            )
        # Rebuild only the requested types by handing the kernel a plan that
        # covers just their cell states.
        picked = [cell_types.index(c) for c in cell_names]
        state_order = np.concatenate(
            [state_order[type_start[t] : type_start[t + 1]] for t in picked]
        )
        type_start = np.concatenate(
            [[0], np.cumsum([type_start[t + 1] - type_start[t] for t in picked])]
        ).astype(np.int64)
    rebuilt: np.ndarray = expected_z_merged(
        prism.mixture,
        reference_for(prism.phi_cell_state.phi),
        scp_result.posterior_initial_cell_state.theta,
        state_order,
        type_start,
        n_jobs=n_jobs,
    )
    return rebuilt


def _control_param(
    inference_options: Mapping[str, object],
    optimization_options: Mapping[str, object],
    update_gibbs: bool,
    backend_resolution: _BackendResolution,
    keep_cell_type_z: bool = True,
) -> dict[str, object]:
    control = {
        "inference_options": dict(inference_options),
        "optimization_options": dict(optimization_options),
        "update_gibbs": update_gibbs,
        "keep_cell_type_z": bool(keep_cell_type_z),
        "method_requested": backend_resolution.method_requested,
        "method_used": backend_resolution.method_used,
        "backend_requested": backend_resolution.backend_requested,
        "backend_used": backend_resolution.backend_used,
        "backend_fallback": backend_resolution.fallback,
        "backend_uses_triton": bool(getattr(backend_resolution.backend, "uses_triton", False)),
    }
    if backend_resolution.method_used == "instaprism":
        control["instaprism_scaler_available"] = False
    return control


def _joint_post_from_results(
    results: list[SamplerResult],
    sample_names: tuple[str, ...],
    gene_names: tuple[str, ...],
    cell_names: tuple[str, ...],
) -> JointPost:
    G, K = results[0].Z.shape
    Z_NGK = np.stack([r.Z for r in results])  # (N, G, K)
    theta_NK = np.stack([r.theta for r in results])  # (N, K)
    theta_cv_NK = np.stack([r.theta_cv for r in results])
    elbo = float(sum(r.elbo_constant for r in results))
    return JointPost(
        Z=Z_NGK,
        theta=theta_NK,
        theta_cv=theta_cv_NK,
        constant=elbo,
        sample_names=sample_names,
        gene_names=gene_names,
        cell_names=cell_names,
    )


def _normalize_backend_options(
    backend: SamplerBackend,
    inference_options: InferenceOptions | None,
) -> NormalizedInferenceOptions:
    normalize = getattr(backend, "normalize_options", None)
    if normalize is None:
        raise TypeError(f"{type(backend).__name__} must implement normalize_options(options)")
    return dict(normalize(inference_options))


def _method_options(
    method: str,
    inference_options: Mapping[str, object] | None,
    K: int,
) -> Mapping[str, object] | None:
    if method == "instaprism":
        options = {"max_iter": max(100, 2 * K), "tol": 0.0, "alpha": 1e-8}
        if inference_options is not None:
            options.update(inference_options)
        return options
    if inference_options is not None:
        return inference_options
    return None


# Default Gibbs schedule for MAP-warm-started hybrid ``compute_cv=True`` passes.
# Because fixed-point deconvolution / embedding solves for the MAP estimate of
# the log-concave unimodal posterior (Dirichlet alpha=1), initializing the Gibbs
# chain directly at the MAP eliminates the long uniform-start burn-in: 50 burn-in
# iterations plus 500 consecutive post-burn-in draws (550 total, thinning=1)
# matches the CV accuracy of a standard 1,000-iteration uniform-start chain
# (burn_in=500, thinning=2) in ~1.8x fewer iterations. Callers wanting tighter
# CVs (~26% lower relative error at the same 1,000-iteration runtime) can pass
# ``cv_inference_options={"chain_length": 1000}``.
HYBRID_CV_DEFAULT_OPTIONS: dict[str, object] = {
    "chain_length": 550,
    "burn_in": 50,
    "thinning": 1,
    "alpha": 1e-8,
    "seed": 123,
    "allocation_sampler": "exact",
}


def _hybrid_cv_options(
    cv_inference_options: Mapping[str, object] | None,
) -> dict[str, object]:
    opts = dict(HYBRID_CV_DEFAULT_OPTIONS)
    if cv_inference_options is not None:
        opts.update(cv_inference_options)
    return opts


def _run_final_inference(
    reference: RefPhi | RefTumor,
    mixture: np.ndarray,
    sample_names: tuple[str, ...],
    inference_options: Mapping[str, object],
    backend: SamplerBackend,
    n_jobs: int,
    progress: bool = False,
    theta_init: np.ndarray | None = None,
) -> ThetaPost:
    """Run theta-only inference with the updated reference."""
    N = mixture.shape[0]

    if isinstance(reference, RefPhi):
        if theta_init is not None and _accepts_kwarg(backend.run_all_theta_only, "theta_init"):
            theta_NK, theta_cv_NK = backend.run_all_theta_only(
                mixture,
                reference.phi,
                inference_options,
                n_jobs=n_jobs,
                progress=progress,
                theta_init=theta_init,
            )
        else:
            theta_NK, theta_cv_NK = backend.run_all_theta_only(
                mixture,
                reference.phi,
                inference_options,
                n_jobs=n_jobs,
                progress=progress,
            )
        cell_names = reference.cell_names
    else:
        # Tumor case: per-sample phi = [psi_mal[n], psi_env]. Backends that
        # can batch this (e.g. TorchGibbsBackend) expose
        # run_all_theta_only_tumor and get one call for all N samples instead
        # of a per-sample joblib loop.
        run_batched_tumor = getattr(backend, "run_all_theta_only_tumor", None)
        if run_batched_tumor is not None:
            if theta_init is not None and _accepts_kwarg(run_batched_tumor, "theta_init"):
                theta_NK, theta_cv_NK = run_batched_tumor(
                    mixture,
                    reference.psi_mal,
                    reference.psi_env,
                    inference_options,
                    n_jobs=n_jobs,
                    progress=progress,
                    theta_init=theta_init,
                )
            else:
                theta_NK, theta_cv_NK = run_batched_tumor(
                    mixture,
                    reference.psi_mal,
                    reference.psi_env,
                    inference_options,
                    n_jobs=n_jobs,
                    progress=progress,
                )
        else:
            pass_init = theta_init is not None and _accepts_kwarg(
                backend.sample_theta_only, "theta_init"
            )

            def _run_one(n: int) -> SamplerResult:
                phi_n = np.vstack([reference.psi_mal[n], reference.psi_env])
                nonzero = phi_n.max(axis=0) > 0
                if pass_init and theta_init is not None:
                    return backend.sample_theta_only(
                        mixture[n][nonzero],
                        phi_n[:, nonzero],
                        inference_options,
                        theta_init=theta_init[n],
                    )
                return backend.sample_theta_only(
                    mixture[n][nonzero], phi_n[:, nonzero], inference_options
                )

            results: list[SamplerResult] = Parallel(n_jobs=n_jobs, backend="loky")(
                delayed(_run_one)(n)
                for n in progress_mod.iter_progress(
                    range(N), enabled=progress, total=N, desc="tumor theta samples"
                )
            )
            theta_NK = np.stack([r.theta for r in results])
            theta_cv_NK = np.stack([r.theta_cv for r in results])
        cell_names = (reference.key,) + reference.cell_names

    return ThetaPost(
        theta=theta_NK,
        theta_cv=theta_cv_NK,
        sample_names=sample_names,
        cell_names=cell_names,
    )


def _expected_z_merged(
    backend_obj: SamplerBackend,
    X: np.ndarray,
    phi_gk: np.ndarray,
    theta_NK: np.ndarray,
    state_order: np.ndarray,
    type_start: np.ndarray,
    inference_options: Mapping[str, object],
    n_jobs: int,
) -> np.ndarray:
    """Build the cell-type-resolution Z, on whichever hardware ran the fit.

    The formula is one thing (see ``sampler._allocation``); where it runs is
    the choice here. A Torch backend keeps it on its own device, because the
    host alternative is not merely slower for it -- it is *serial*. Numba's
    parallel regions segfault alongside PyTorch's OpenMP runtime, so
    ``_parallel_is_safe`` refuses threads in a Torch process no matter what
    ``n_jobs`` says, and the device build recovers the parallelism that gate
    takes away: 213 ms -> 44 ms at the 169-sample GBM scale, matching what a
    parallel host build would have managed. Backends that never imported Torch
    have no such constraint and use the host kernel with the threads they were
    given.
    """
    device = getattr(backend_obj, "device", None)
    dtype = getattr(backend_obj, "dtype", None)
    if device is not None and dtype is not None:
        from .sampler.torch_backend import _expected_z_merged_torch

        options = backend_obj.normalize_options(inference_options)
        chunk_size = cast("int | None", options.get("chunk_size"))
        return _expected_z_merged_torch(
            X, phi_gk, theta_NK, state_order, type_start, device, dtype, chunk_size
        )

    from .sampler._allocation import expected_z_merged

    return expected_z_merged(X, phi_gk, theta_NK, state_order, type_start, n_jobs=n_jobs)


def _expected_z_stats(
    backend_obj: SamplerBackend,
    X: np.ndarray,
    phi_gk: np.ndarray,
    theta_NK: np.ndarray,
    state_order: np.ndarray,
    type_start: np.ndarray,
    inference_options: Mapping[str, object],
    n_jobs: int,
    mal_idx: int,
) -> "tuple[np.ndarray, np.ndarray | None]":
    """``_expected_z_merged``'s statistics-only twin -- see ``expected_z_stats``.

    Same device choice for the same reasons; the difference is that nothing of
    shape ``(N, G, T)`` is produced on either side. On a Torch backend that
    also shrinks the return leg, which is the larger effect there.
    """
    device = getattr(backend_obj, "device", None)
    dtype = getattr(backend_obj, "dtype", None)
    if device is not None and dtype is not None:
        from .sampler.torch_backend import _expected_z_stats_torch

        options = backend_obj.normalize_options(inference_options)
        chunk_size = cast("int | None", options.get("chunk_size"))
        get_cached = getattr(backend_obj, "_get_cached", None)
        X_t_cached = get_cached(X, "X") if get_cached is not None else None
        stage_fn = getattr(backend_obj, "_to", None)
        return _expected_z_stats_torch(
            X,
            phi_gk,
            theta_NK,
            state_order,
            type_start,
            device,
            dtype,
            mal_idx,
            chunk_size,
            X_t_cached=X_t_cached,
            stage_fn=stage_fn,
        )

    from .sampler._allocation import expected_z_stats

    return expected_z_stats(
        X,
        phi_gk,
        theta_NK,
        state_order,
        type_start,
        mal_idx=mal_idx,
        n_jobs=n_jobs,
    )


def _reduce_cell_state_z_to_stats(
    Z_NGK: np.ndarray,
    state_order: np.ndarray,
    type_start: np.ndarray,
    n_types: int,
    mal_idx: int,
) -> "tuple[np.ndarray, np.ndarray | None]":
    """Collapse ``(N, G, K_state)`` directly into ``Z_gt`` ``(G, T)`` and optional ``Z_ng_mal``."""
    Z_gk = Z_NGK.sum(axis=0)  # (G, K_state)
    Z_gt = np.empty((Z_gk.shape[0], n_types), dtype=np.float64)
    for t in range(n_types):
        idxs = state_order[type_start[t] : type_start[t + 1]]
        Z_gt[:, t] = Z_gk[:, idxs].sum(axis=1)
    Z_ng_mal: np.ndarray | None = None
    if mal_idx >= 0:
        mal_idxs = state_order[type_start[mal_idx] : type_start[mal_idx + 1]]
        Z_ng_mal = np.ascontiguousarray(Z_NGK[:, :, mal_idxs].sum(axis=2), dtype=np.float64)
    return Z_gt, Z_ng_mal


def _initial_posteriors(
    prism: Prism,
    backend_obj: SamplerBackend,
    method_used: str,
    inference_options: Mapping[str, object],
    n_jobs: int,
    progress: bool,
    keep_cell_state_z: bool,
    keep_cell_type_z: bool = True,
) -> "tuple[JointPost, JointPost]":
    """Run initial inference and return (cell-state, cell-type) posteriors.

    The cell-state Z is the largest object the pipeline can produce -- 1.6 GB
    for the 169-sample GBM reference at K=73 -- and the only thing that ever
    reads it is ``merge_k``, one line later, which sums it down to cell types.
    For the methods in ``_THETA_DETERMINES_Z`` it does not have to exist at all:
    their expected allocations are a deterministic function of the theta their
    own theta-only pass returns (bitwise the same theta their Z builders use),
    so asking for theta and summing straight into cell types via
    ``expected_z_merged`` produces the identical cell-type block -- measured
    4.1e-16 relative -- while transferring and allocating a twelfth as much.

    That matters most on a discrete GPU, where the block it avoids crosses PCIe:
    on an A100 the cell-state return leg was 1.153 s of a 1.238 s
    ``run_all_joint`` call, against 0.027 s of actual arithmetic.

    Everything else -- Gibbs or an explicit request to keep the
    cell-state Z -- goes through ``run_all_joint`` and merges on the host.
    """
    reference_for = _THETA_DETERMINES_Z.get(method_used)
    if reference_for is not None and not keep_cell_state_z:
        theta_NK, theta_cv_NK = backend_obj.run_all_theta_only(
            prism.mixture,
            prism.phi_cell_state.phi,
            inference_options,
            n_jobs=n_jobs,
            progress=progress,
        )
        state_order, type_start, cell_types = merge_plan(prism.phi_cell_state.cell_names, prism.map)
        # Only the statistics, not the block: update_reference reads
        # Z.sum(axis=0) plus, in tumor mode, one Z[:, :, mal_idx] slice, and
        # nothing else in the library reads more. 131 MB -> 0.8 MB, or
        # 22.6 MB with a tumor key, at the 169-sample GBM scale. get_exp
        # rebuilds the block on demand for the callers that want it.
        mal_idx = cell_types.index(prism.key) if prism.key is not None else -1
        Z_gt, Z_ng_mal = _expected_z_stats(
            backend_obj,
            prism.mixture,
            reference_for(prism.phi_cell_state.phi),
            theta_NK,
            state_order,
            type_start,
            inference_options,
            n_jobs,
            mal_idx,
        )
        Z_merged = None
        Z_NGK: np.ndarray | None = None
        elbo = 0.0
    else:
        Z_gt = None
        Z_ng_mal = None
        mal_idx = -1
        run_merged_stats = getattr(backend_obj, "run_all_joint_merged_stats", None)
        run_merged = getattr(backend_obj, "run_all_joint_merged", None)
        use_merged_stats = not keep_cell_state_z and not keep_cell_type_z and (
            run_merged_stats is not None
        )
        use_merged_joint = (
            not keep_cell_state_z
            and keep_cell_type_z
            and run_merged is not None
            and bool(
                getattr(
                    backend_obj,
                    "supports_merged_joint",
                    getattr(backend_obj, "uses_triton", False),
                )
            )
        )
        if use_merged_stats:
            assert run_merged_stats is not None
            state_order, type_start, cell_types = merge_plan(
                prism.phi_cell_state.cell_names, prism.map
            )
            state_to_type = np.empty(len(prism.phi_cell_state.cell_names), dtype=np.int32)
            for t in range(len(cell_types)):
                state_to_type[state_order[type_start[t] : type_start[t + 1]]] = t
            mal_idx = cell_types.index(prism.key) if prism.key is not None else -1
            Z_gt, Z_ng_mal, theta_NK, theta_cv_NK, elbo = run_merged_stats(
                prism.mixture,
                prism.phi_cell_state.phi,
                inference_options,
                state_to_type,
                len(cell_types),
                mal_idx=mal_idx,
                n_jobs=n_jobs,
                progress=progress,
            )
            Z_NGK = None
            Z_merged = None
        elif use_merged_joint:
            assert run_merged is not None
            state_order, type_start, cell_types = merge_plan(
                prism.phi_cell_state.cell_names, prism.map
            )
            state_to_type = np.empty(len(prism.phi_cell_state.cell_names), dtype=np.int32)
            for t in range(len(cell_types)):
                state_to_type[state_order[type_start[t] : type_start[t + 1]]] = t
            Z_merged, theta_NK, theta_cv_NK, elbo = run_merged(
                prism.mixture,
                prism.phi_cell_state.phi,
                inference_options,
                state_to_type,
                len(cell_types),
                n_jobs=n_jobs,
                progress=progress,
            )
            Z_NGK = None
        else:
            Z_NGK, theta_NK, theta_cv_NK, elbo = backend_obj.run_all_joint(
                prism.mixture,
                prism.phi_cell_state.phi,
                inference_options,
                n_jobs=n_jobs,
                progress=progress,
            )
            Z_merged = None
            if not keep_cell_type_z:
                state_order, type_start, cell_types = merge_plan(
                    prism.phi_cell_state.cell_names, prism.map
                )
                mal_idx = cell_types.index(prism.key) if prism.key is not None else -1
                Z_gt, Z_ng_mal = _reduce_cell_state_z_to_stats(
                    Z_NGK, state_order, type_start, len(cell_types), mal_idx
                )

    jp_cs = JointPost(
        Z=Z_NGK,
        theta=theta_NK,
        theta_cv=theta_cv_NK,
        constant=elbo,
        sample_names=prism.sample_names,
        gene_names=prism.gene_names,
        cell_names=prism.phi_cell_state.cell_names,
    )
    jp_ct = merge_k(
        jp_cs,
        prism.map,
        Z_merged=Z_merged,
        Z_gt=Z_gt,
        Z_ng_mal=Z_ng_mal,
        Z_ng_mal_idx=mal_idx,
        n_jobs=n_jobs,
    )
    if not keep_cell_state_z and jp_cs.Z is not None:
        # Built after all (Gibbs); free it now rather than carrying it
        # through the reference update, the final theta pass and the result.
        jp_cs = dataclasses.replace(jp_cs, Z=None)
    return jp_cs, jp_ct


# Methods whose expected allocations are a deterministic function of the theta
# their own theta-only pass returns, mapped to the (G, K) reference they
# allocate against. For these, run_prism can ask for theta alone and build the
# cell-type statistics directly, instead of having the backend produce a
# cell-state Z that merge_k immediately sums away -- see _initial_posteriors.
# Gibbs is excluded because its Z is a Monte Carlo average over sampled
# allocations, not a function of theta.
def _instaprism_reference(phi: np.ndarray) -> np.ndarray:
    from .sampler.instaprism_backend import _phi_positive_gk

    return _phi_positive_gk(phi)


_THETA_DETERMINES_Z: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "instaprism": _instaprism_reference,
}


def run_prism(
    prism: Prism,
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
    """Run the full scprism deconvolution workflow.

    Parameters
    ----------
    prism:
        Input object with reference and bulk mixture.
    n_jobs:
        CPU worker count. Its meaning depends on the stage and the backend:

        - Reference update (``update_reference``), for every backend,
          including Torch on CUDA: Numba threads over cell types. This runs
          on the CPU even when inference runs on a GPU, and with the default
          ``n_jobs=1`` it is serial. With fast GPU inference it can take most
          of the workflow's time, so raise ``n_jobs`` on GPU runs too.
        - NumPy Gibbs: ``joblib`` (loky) worker processes, one sample per
          task.
        - Numba InstaPrism: on dense input, the BLAS threads of the batched
          fixed point (capped with ``threadpoolctl`` for that call only), then
          Numba threads over samples for Z and the posterior summaries. On
          sparse input and in the tumor final pass: Numba threads over samples.
          Numba thread counts are capped at the number of samples.
        - Torch backends: ignored for inference. The device, or torch's own
          intra-op threads on CPU, does that parallel work.
        - Final theta pass with a tumor reference, on a backend with no
          batched tumor path: ``joblib`` processes over samples.

        Numba thread counts are capped at ``NUMBA_NUM_THREADS``. Apart from
        the batched fixed point, ``n_jobs`` does not limit BLAS or torch CPU
        threads; use ``threadpoolctl`` or ``torch.set_num_threads`` for
        those. It overrides any ``"n_jobs"`` in ``optimization_options``.
        Results do not depend on it, with one exception: InstaPrism on dense
        input can change in the last bit (~1e-16) with the BLAS thread count.
        The reference update often
        stops at its iteration limit rather than converging (it does on
        every GBM cell type), and then carries that to ~4e-5 in the final
        theta. Everywhere else each sample is seeded separately and each
        thread or process works on whole samples or whole cell types.

        Keep ``n_jobs`` at or below the number of cores: worker processes are
        not capped, so a larger value only adds contention. When running
        several fits at once, split the cores between them, and run them in
        separate processes rather than threads; Numba's ``workqueue``
        threading layer, used when torch is loaded, does not support
        concurrent parallel regions.
    update_gibbs:
        If False, stop after the initial Gibbs pass (no reference update or
        final theta sampling).
    inference_options:
        Backend-specific inference options.
    optimization_options:
        Reference-update optimization options: ``max_iter`` (default 500),
        ``sigma`` (2.0), ``optimizer`` (``"MAP"`` or ``"MLE"``), ``tol``,
        ``max_na``, ``trace``. ``n_jobs`` here is overridden by the argument
        above.

        ``max_iter`` caps the conjugate-gradient optimizer's gradient
        evaluations per cell type. The default of 500 differs from R
        BayesPrism, whose ``opt.control`` defaults to ``maxit = 100000``; it
        matches the ``maxit = 500`` the R equivalence fixtures run with. At
        500 the optimizer usually stops before converging (on the 169-sample
        GBM data every cell type does), so the updated reference, and with
        it the final theta, carries the truncation: last-bit changes upstream
        (BLAS thread count, summation order) move final theta by up to ~1e-4.
        ``max_iter=100000`` converges on that data, takes the final-theta
        drift between ``n_jobs`` values from 7.6e-5 to 6e-8, and moves final
        theta by up to 1.7e-4, but it makes the workflow 4-8x slower (0.83 s
        -> 6.6 s at ``n_jobs=16``, 4.0 s -> 18.6 s serial). Pass it to
        reproduce R's default behavior.
    method:
        Inference method family: ``"bayesprism"`` or ``"instaprism"``.
    backend:
        Implementation backend within the method family. Defaults to "numpy".
    keep_cell_state_z:
        Retain the cell-state-resolution posterior Z in
        ``posterior_initial_cell_state.Z``. Off by default: that array is the
        largest object the pipeline produces (1.6 GB for the 169-sample GBM
        reference at K=73) and nothing inside the library reads it -- the
        reference update and final theta pass both consume the cell-*type* Z.
        Leaving it off frees the block as soon as ``merge_k`` has consumed it,
        so it is not carried through the reference update, the final theta pass,
        or the returned result. Turn it on if you need
        ``get_exp(..., state_or_type="state")``; cell-state *fractions*
        (``get_fraction(..., "state")``) come from theta and are always
        available.
    keep_cell_type_z:
        Retain the full ``(N, G, C)`` cell-type posterior ``Z`` in
        ``posterior_initial_cell_type.Z`` under ``method="bayesprism"``
        (default ``True``). Set to ``False`` on large cohorts (many samples and
        cell types) to stream Stage-1 Gibbs allocations directly into the
        ``(G, C)`` sufficient statistic ``Z_gt`` (plus ``(N, G)`` ``Z_ng_mal``
        in tumor mode) without allocating ``(N, G, C)`` in host RAM or VRAM.
        Reference updating (Stage 2), final ``theta`` / ``theta_cv`` (Stage 3),
        and tumor embedding (``learn_embedding``) are unaffected; calling
        ``get_exp(..., state_or_type="type")`` for non-malignant cell types
        requires ``keep_cell_type_z=True`` under ``method="bayesprism"``
        (under ``method="instaprism"``, ``Z`` is always reconstructed on demand
        from ``theta`` regardless of this flag).
    compute_cv:
        When ``True`` with ``method="instaprism"`` (requires
        ``update_gibbs=True``), run Stages 1--2 with deterministic InstaPrism
        and Stage 3 with a single MAP-warm-started BayesPrism Gibbs pass on the
        matching compute backend to emit posterior ``theta_cv`` in
        ``posterior_theta_f``. Because the fixed-point solution on the updated
        reference is the MAP estimate of the log-concave unimodal posterior
        (uniform Dirichlet prior ``alpha=1``), warm-starting the Gibbs chain at
        that MAP eliminates the long uniform-start burn-in and defaults to
        ``burn_in=50, chain_length=550, thinning=1`` (500 consecutive
        post-burn-in draws, ~1.8x faster than a 1,000-iteration uniform-start
        chain at matching CV accuracy). Under ``method="bayesprism"``, Stage 3
        already runs Gibbs so ``compute_cv=True`` is a no-op unless
        ``cv_inference_options`` is provided.
    cv_inference_options:
        Optional Gibbs option dictionary (e.g., ``chain_length``, ``burn_in``,
        ``thinning``, ``seed``, ``allocation_sampler``) used for the Stage 3
        Gibbs pass when ``compute_cv=True`` (or to override Stage 3 Gibbs
        settings under ``method="bayesprism"``). In hybrid
        ``method="instaprism", compute_cv=True`` mode, omitted keys default to
        ``burn_in=50, chain_length=550, thinning=1``; pass
        ``cv_inference_options={"chain_length": 1000}`` (keeping ``burn_in=50,
        thinning=1``) for ~26% tighter CV estimates than standard
        1,000-iteration uniform-start BayesPrism at the same runtime.

    Returns
    -------
    SCPrism with all posterior fields populated.
    """
    backend_resolution = _resolve_method_backend(method, backend)
    backend_obj = backend_resolution.backend
    want_hybrid_cv = bool(compute_cv or cv_inference_options is not None)
    if want_hybrid_cv and backend_resolution.method_used != "bayesprism" and not update_gibbs:
        raise ValueError("compute_cv=True with method='instaprism' requires update_gibbs=True")

    selected_inference = _method_options(
        backend_resolution.method_used,
        inference_options,
        prism.phi_cell_state.phi.shape[0],
    )
    normalized_inference = _normalize_backend_options(backend_obj, selected_inference)
    normalized_optimization = normalize_optimization_options(optimization_options)
    normalized_optimization["n_jobs"] = n_jobs

    if prism.phi_cell_state.pseudo_min == 0.0:
        normalized_inference = dict(normalized_inference)
        normalized_inference["alpha"] = max(1.0, float(normalized_inference["alpha"]))

    final_backend_obj = backend_obj
    final_inference = normalized_inference
    final_resolution: _BackendResolution | None = None
    warm_start_cv = False
    if update_gibbs and want_hybrid_cv and (
        backend_resolution.method_used != "bayesprism" or cv_inference_options is not None
    ):
        cv_backend_req = (
            backend_resolution.backend_requested
            if backend_resolution.backend_requested in _METHOD_BACKEND_LOADERS["bayesprism"]
            else "numpy"
        )
        final_resolution = _resolve_method_backend("bayesprism", cv_backend_req)
        final_backend_obj = final_resolution.backend
        warm_start_cv = backend_resolution.method_used != "bayesprism"
        if warm_start_cv:
            selected_final: Mapping[str, object] | None = _hybrid_cv_options(cv_inference_options)
        else:
            selected_final = _method_options(
                "bayesprism",
                cv_inference_options,
                prism.phi_cell_type.phi.shape[0],
            )
        final_inference = _normalize_backend_options(final_backend_obj, selected_final)
        if prism.phi_cell_state.pseudo_min == 0.0:
            final_inference = dict(final_inference)
            final_inference["alpha"] = max(1.0, float(final_inference["alpha"]))

    phases = ["initial inference"]
    if update_gibbs:
        phases.extend(["reference update", "final theta"])

    jp_cs: JointPost | None = None
    jp_ct: JointPost | None = None
    psi: RefPhi | RefTumor | None = None
    theta_f: ThetaPost | None = None

    for phase in progress_mod.iter_progress(
        phases, enabled=progress, total=len(phases), desc="run_prism"
    ):
        if phase == "initial inference":
            jp_cs, jp_ct = _initial_posteriors(
                prism,
                backend_obj,
                backend_resolution.method_used,
                normalized_inference,
                n_jobs=n_jobs,
                progress=progress,
                keep_cell_state_z=keep_cell_state_z,
                keep_cell_type_z=keep_cell_type_z,
            )
        elif phase == "reference update":
            assert jp_ct is not None  # set by the initial-inference phase above
            psi = update_reference(
                Z=jp_ct.Z,
                Z_gt=jp_ct.Z_gt,
                Z_ng_mal=jp_ct.Z_ng_mal,
                phi_prime=prism.phi_cell_type,
                map=prism.map,
                key=prism.key,
                optimization_options=normalized_optimization,
                sample_names=prism.sample_names,
                progress=progress,
            )
        elif phase == "final theta":
            assert psi is not None
            theta_init_map: np.ndarray | None = None
            if warm_start_cv:
                # Solve the fixed-point MAP estimate on the updated reference
                # to tight tolerance (tol=1e-6, up to 1,000 iters) before
                # launching the Stage-3 Gibbs chain, eliminating uniform-start
                # burn-in even on correlated references.
                map_opts = dict(normalized_inference)
                map_opts["max_iter"] = max(1000, int(map_opts.get("max_iter", 1000)))
                prev_tol = float(map_opts.get("tol", 0.0))
                map_opts["tol"] = 1e-6 if prev_tol <= 0.0 else min(prev_tol, 1e-6)
                map_post = _run_final_inference(
                    reference=psi,
                    mixture=prism.mixture,
                    sample_names=prism.sample_names,
                    inference_options=map_opts,
                    backend=backend_obj,
                    n_jobs=n_jobs,
                    progress=False,
                )
                theta_init_map = map_post.theta
            theta_f = _run_final_inference(
                reference=psi,
                mixture=prism.mixture,
                sample_names=prism.sample_names,
                inference_options=final_inference,
                backend=final_backend_obj,
                n_jobs=n_jobs,
                progress=progress,
                theta_init=theta_init_map,
            )

    if jp_cs is None or jp_ct is None:  # pragma: no cover - phases always include initial pass
        raise RuntimeError("run_prism did not produce an initial posterior")

    ctrl = _control_param(
        normalized_inference,
        normalized_optimization,
        update_gibbs,
        backend_resolution,
        keep_cell_type_z=keep_cell_type_z,
    )
    if final_resolution is not None:
        ctrl["compute_cv"] = True
        ctrl["final_method_used"] = "bayesprism"
        ctrl["final_backend_used"] = final_resolution.backend_used
        ctrl["cv_inference_options"] = dict(final_inference)
        ctrl["cv_warm_start"] = warm_start_cv

    if not update_gibbs:
        return SCPrism(
            prism=prism,
            posterior_initial_cell_state=jp_cs,
            posterior_initial_cell_type=jp_ct,
            reference_update=None,
            posterior_theta_f=None,
            control_param=ctrl,
        )

    if psi is None or theta_f is None:  # pragma: no cover - guarded by update_gibbs phases
        raise RuntimeError("run_prism did not produce a final posterior")

    return SCPrism(
        prism=prism,
        posterior_initial_cell_state=jp_cs,
        posterior_initial_cell_type=jp_ct,
        reference_update=psi,
        posterior_theta_f=theta_f,
        control_param=ctrl,
    )


def update_theta(
    scp_result: SCPrism,
    inference_options: Mapping[str, object] | None = None,
    optimization_options: Mapping[str, object] | None = None,
    method: str | None = None,
    backend: str | None = None,
    n_jobs: int = 1,
    progress: bool = False,
) -> SCPrism:
    """Re-run the reference update and final inference pass.

    Reuses the initial inference results and stored normalized options.
    ``n_jobs`` means what it does in :func:`run_prism`. It is not read from the
    stored options, so the default of 1 runs the reference update serially
    even if the original run used more workers.
    """
    stored_backend = scp_result.control_param.get("backend_requested")
    stored_method_req = scp_result.control_param.get("method_requested")
    stored_method_used = scp_result.control_param.get("method_used") or stored_method_req
    if method is None and backend is None:
        if (
            isinstance(stored_method_req, str)
            and stored_method_req in _METHOD_BACKEND_LOADERS
            and isinstance(stored_backend, str)
        ):
            method = stored_method_req
            backend = stored_backend
    elif method is not None and backend is None:
        method_key = method.strip().lower()
        if (
            method_key in _METHOD_BACKEND_LOADERS
            and isinstance(stored_backend, str)
            and stored_backend.strip().lower() in _METHOD_BACKEND_LOADERS[method_key]
        ):
            backend = stored_backend
    backend_resolution = _resolve_method_backend(method, backend)
    backend_obj = backend_resolution.backend
    stored_backend_used = scp_result.control_param.get("backend_used")
    same_backend = (
        stored_backend_used is None or stored_backend_used == backend_resolution.backend_used
    )
    same_method = stored_method_used == backend_resolution.method_used and same_backend
    selected_inference = (
        inference_options
        if inference_options is not None
        else (scp_result.control_param.get("inference_options") if same_method else None)
    )
    if selected_inference is None:
        selected_inference = _method_options(
            backend_resolution.method_used,
            None,
            scp_result.prism.phi_cell_state.phi.shape[0],
        )
    normalized_inference = _normalize_backend_options(backend_obj, selected_inference)
    selected_optimization = (
        optimization_options
        if optimization_options is not None
        else scp_result.control_param.get("optimization_options")
    )
    normalized_optimization = normalize_optimization_options(selected_optimization)
    normalized_optimization["n_jobs"] = n_jobs

    psi = update_reference(
        Z=scp_result.posterior_initial_cell_type.Z,
        Z_gt=scp_result.posterior_initial_cell_type.Z_gt,
        Z_ng_mal=scp_result.posterior_initial_cell_type.Z_ng_mal,
        phi_prime=scp_result.prism.phi_cell_type,
        map=scp_result.prism.map,
        key=scp_result.prism.key,
        optimization_options=normalized_optimization,
        sample_names=scp_result.prism.sample_names,
        progress=progress,
    )

    theta_f = _run_final_inference(
        reference=psi,
        mixture=scp_result.prism.mixture,
        sample_names=scp_result.prism.sample_names,
        inference_options=normalized_inference,
        backend=backend_obj,
        n_jobs=n_jobs,
        progress=progress,
    )

    return SCPrism(
        prism=scp_result.prism,
        posterior_initial_cell_state=scp_result.posterior_initial_cell_state,
        posterior_initial_cell_type=scp_result.posterior_initial_cell_type,
        reference_update=psi,
        posterior_theta_f=theta_f,
        control_param=_control_param(
            normalized_inference,
            normalized_optimization,
            True,
            backend_resolution,
        ),
    )
