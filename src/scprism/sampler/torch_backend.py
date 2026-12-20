"""PyTorch sampler backends batched over samples, genes, and components.

Requires the ``torch`` optional dependency::

    python -m pip install 'scprism[torch]'

The Torch backends process all N bulk samples as a single batched tensor,
exposing parallelism across samples, genes, and components.  They are useful for
GPU runs and for CPU comparisons against NumPy implementations.

TorchGibbsBackend
-----------------
Batched Gibbs sampling for BayesPrism, with a fused Triton exact-multinomial
kernel on NVIDIA CUDA (compute capability >= 7.0, float32) and an optional
Poisson allocation approximation. ``torch.compile`` is supported, but left
opt-in because its startup cost can dominate stochastic kernels.

TorchInstaPrismBackend
----------------------
Uses the InstaPrism fixed-point update with a positive-offset reference matrix.
It returns expected allocations for workflow compatibility and NaN ``theta_cv``
because InstaPrism is a point estimator rather than a posterior approximation.

The deterministic backend keeps the convergence flag on the device and reads it
back only every ``check_every`` iterations — 10 on GPUs, 1 on CPU — freezing
updates after the first converging iteration so the result matches checking
every iteration. For maximum GPU throughput, cap ``max_iter`` and set
``tol=0.0`` to skip convergence checks entirely.

Reproducibility note (Gibbs)
-----------------------------
A single ``torch.manual_seed`` governs the entire batch, so results are
reproducible given the same seed and batch size. Draws are not reproducible
per-sample when the batch size changes.

Device support
--------------
CUDA and ROCm (AMD) GPUs: ``device="cuda"`` (the default when a GPU is
detected) works for both ``TorchGibbsBackend`` and ``TorchInstaPrismBackend``.

Apple GPUs via MPS: ``device="mps"`` is supported for ``TorchInstaPrismBackend``
(auto-detected after CUDA when no ``device`` is given), using a float32 default
since MPS has no float64 support. ``TorchGibbsBackend`` does **not** support
MPS because ``torch.poisson``, ``torch.binomial``, and ``torch._standard_gamma``
are unimplemented on MPS.
"""

from __future__ import annotations

import functools
import math
import warnings
from collections import OrderedDict
from collections.abc import Iterator, Sequence
from types import SimpleNamespace
from typing import Any, Callable, cast

import numpy as np

from ._torch_chunking import (
    _chunk_bounds,
    _combine_chunk_outputs,
    _run_pipelined,
    _static_chunk_size,
    _validate_chunk_size,
)
from ._torch_device import (
    _cuda_arch_supported,
    _default_check_every,
    _validate_cuda_device,
    cuda_is_available,
    mps_is_available,
)
from ._torch_optional import _TORCH_AVAILABLE, require_torch, torch
from .protocol import (
    InferenceOptions,
    NormalizedInferenceOptions,
    SamplerResult,
    dense_rows,
    normalize_deterministic_options,
    normalize_gibbs_options,
    prepare_theta_init,
)

# Compatibility re-export surface for helpers split out into private modules.
if _TORCH_AVAILABLE:
    from ._torch_chunking import (
        _DEFAULT_CHUNK_BYTES,
        _auto_chunk_size,
    )
    from ._torch_deterministic_kernels import (
        _compiled_inner_fns,
        _instaprism_joint_conditional_torch,
        _instaprism_joint_torch,
        _instaprism_phi_torch,
        _instaprism_stats_torch,
        _instaprism_theta_torch,
        _instaprism_theta_tumor_torch,
        _instaprism_theta_values_torch,
        _instaprism_tumor_offset,
        _live_gene_index,
        _mask_zero_mass_genes,
        _shared_phi_step,
        _tumor_eta_theta_torch,
        _tumor_step,
        _zero_mass_genes,
    )
    from ._torch_device import (
        _broadcast_phi_T,
        _denom_floor,
        _iterate_fixed_point,
        _numpy_dtype,
        _StopRule,
    )
    from ._torch_gibbs_kernels import (
        _conditional_free_setup,
        _gibbs_joint_batch,
        _gibbs_joint_batch_triton,
        _gibbs_joint_conditional_batch,
        _gibbs_joint_conditional_stats_batch_triton,
        _gibbs_joint_iteration,
        _gibbs_joint_merged_batch_triton,
        _gibbs_joint_merged_stats_batch_triton,
        _gibbs_theta_batch,
        _gibbs_theta_tumor_batch_triton,
    )
    from ._torch_z_stats import (
        _deterministic_z_ngk,
        _expected_z_merged_torch,
        _expected_z_stats_torch,
        _merged_z_device_chunks,
    )
    from .cuda_ext import (
        cuda_ext_shape_supported,
        cuda_ext_supported,
        cuda_gibbs_shared,
        cuda_gibbs_tumor,
    )
    from .triton_kernels import (
        triton_batch_size_supported,
        triton_fused_z,
        triton_kernels_supported,
        triton_shape_supported,
    )

    _MAX_PINNED_CACHE_ENTRIES = 8

    _PinnedCache = (
        "OrderedDict[tuple[tuple[int, ...], torch.dtype], "
        "list[tuple[torch.Tensor, torch.cuda.Event]]]"
    )

    def _stage_to_device(
        pinned_cache: "OrderedDict[tuple[tuple[int, ...], Any], list[tuple[Any, Any]]]",
        arr: np.ndarray,
        device: "torch.device",
        dtype: "torch.dtype",
    ) -> "torch.Tensor":
        """Upload ``arr`` to ``device`` via a bounded LRU cache of double-buffered pinned memory."""
        if device.type != "cuda":
            return torch.as_tensor(arr, dtype=dtype).to(device)
        np_arr = np.ascontiguousarray(arr)
        if not np_arr.flags.writeable:
            np_arr = np_arr.copy()
        src = torch.from_numpy(np_arr)
        key = (tuple(src.shape), dtype)
        slots = pinned_cache.get(key)
        if slots is None:
            while len(pinned_cache) >= _MAX_PINNED_CACHE_ENTRIES:
                _, old_slots = pinned_cache.popitem(last=False)
                for _, old_event in old_slots:
                    old_event.synchronize()
            pinned = torch.empty(src.shape, dtype=dtype, pin_memory=True)
            event = torch.cuda.Event()
            slots = [(pinned, event)]
            pinned_cache[key] = slots
        else:
            pinned_cache.move_to_end(key)
            chosen = None
            for idx, (_, ev) in enumerate(slots):
                if ev.query():
                    chosen = idx
                    break
            if chosen is not None:
                pinned, event = slots[chosen]
            elif len(slots) < 2:
                pinned = torch.empty(src.shape, dtype=dtype, pin_memory=True)
                event = torch.cuda.Event()
                slots.append((pinned, event))
            else:
                pinned, event = slots.pop(0)
                event.synchronize()
                slots.append((pinned, event))
        # Cast directly into pinned memory (avoids an intermediate pageable fp32 copy).
        pinned.copy_(src)
        device_tensor = pinned.to(device, non_blocking=True)
        event.record()
        return device_tensor

    def _copy_ntg_to_ngk(
        Z_ntg: "torch.Tensor",
        Z_out: np.ndarray,
        start: int,
        slice_bytes: int = 32 * 1024 * 1024,
    ) -> None:
        """Copy device ``(n, T, G)`` fp64 into host ``Z_out[start:start+n]`` ``(n, G, T)``.

        Slicing over ``n`` bounds the temporary host copy to ``slice_bytes`` and
        avoids any GPU cast or transpose allocation on the largest tensor.
        """
        n, t_out, g = Z_ntg.shape
        per_sample = max(1, t_out * g * 8)
        step = max(1, min(n, slice_bytes // per_sample))
        for s0 in range(0, n, step):
            s1 = min(n, s0 + step)
            Z_out[start + s0 : start + s1] = Z_ntg[s0:s1].cpu().numpy().transpose(0, 2, 1)

    def _is_rocm() -> bool:
        """Whether this torch build targets ROCm (HIP) rather than NVIDIA CUDA."""
        return getattr(torch.version, "hip", None) is not None


class TorchGibbsBackend:
    """PyTorch Gibbs backend — batches all N samples for GPU acceleration.

    Parameters
    ----------
    device:
        PyTorch device string.  Defaults to ``"cuda"`` when CUDA (including
        ROCm) is available, otherwise ``"cpu"``. ``"mps"`` is not supported —
        see the module-level "Device support" note — and raises ``ValueError``
        if requested.
    dtype:
        Tensor dtype.  Defaults to ``torch.float32`` on CUDA (faster on GPU),
        ``torch.float64`` on CPU (matches NumPy/Numba precision).
    compile:
        Wrap chain functions with ``torch.compile`` for op fusion (default
        False). Ignored on PyTorch < 2.0. The first call can incur a large
        compilation delay.
    use_triton:
        Whether to use the fused Triton Gibbs kernels
        (``sampler/triton_gibbs.py``) for exact-multinomial and Poisson
        allocation sampling. One launch per iteration instead of K-1
        sequential ``torch.binomial`` calls or materializing ``(N, G, K)``
        rate/draw buffers. Draws have the same distribution as the torch path
        but a different RNG stream, so results match statistically, not
        bitwise -- a fixed ``seed`` gives different numbers on the two paths.
        Covers the joint, merged-type, theta-only, tumor, and conditional
        (tumor embedding E-step) chains for both ``"exact"`` and ``"poisson"``
        allocation samplers.

        ``None`` (default) uses it whenever it is supported -- Triton on an
        NVIDIA CUDA device with compute capability >= 7.0, float32, and
        ``compile=False`` -- and silently uses the torch path otherwise. ROCm
        is excluded from the automatic choice because the kernel's
        precision-critical math is untested there. ``True`` requests it
        explicitly (ROCm included) and warns when it falls back; ``False``
        always uses the torch path, which reproduces seeded results from
        before the kernel existed. ``uses_triton`` reports which path runs.
    """

    def __init__(
        self,
        device: str | None = None,
        dtype: "torch.dtype | None" = None,
        compile: bool = False,
        use_triton: bool | None = None,
        use_cuda_ext: bool | None = None,
    ) -> None:
        require_torch("TorchGibbsBackend")
        if device is not None and torch.device(device).type == "mps":
            raise ValueError(
                "TorchGibbsBackend does not support device='mps': its Gibbs "
                "chain depends on torch.poisson, torch.binomial, and "
                "torch._standard_gamma, none of which have MPS kernels in "
                "current PyTorch releases. Use TorchInstaPrismBackend for Apple "
                "GPU acceleration instead."
            )
        self.device = torch.device(device or ("cuda" if cuda_is_available() else "cpu"))
        _validate_cuda_device(self.device)
        if dtype is None:
            self.dtype = torch.float32 if self.device.type == "cuda" else torch.float64
        else:
            self.dtype = dtype

        _compile = compile and hasattr(torch, "compile")
        self._use_cuda_ext = False
        if use_cuda_ext is True:
            ext_reason = None
            if _compile:
                ext_reason = "compile=True was also requested"
            elif not cuda_ext_supported(self.device):
                ext_reason = (
                    "it needs nvcc and an NVIDIA CUDA device with compute capability >= 6.0"
                )
            elif self.dtype not in (torch.float32, torch.float64):
                ext_reason = f"it computes in float32 or float64, not {self.dtype}"
            if ext_reason is None:
                self._use_cuda_ext = True
                if use_triton is True:
                    warnings.warn(
                        "TorchGibbsBackend received both use_triton=True and use_cuda_ext=True; "
                        "using the CUDA extension.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
            else:
                warnings.warn(
                    f"TorchGibbsBackend(use_cuda_ext=True) falls back to the torch path: "
                    f"{ext_reason}.",
                    RuntimeWarning,
                    stacklevel=2,
                )

        self._use_triton = False
        if not self._use_cuda_ext and use_triton is not False:
            reason = None
            if _compile:
                reason = "compile=True was also requested"
            elif not triton_kernels_supported(self.device):
                reason = "it needs Triton on a CUDA device with compute capability >= 7.0"
            elif self.dtype != torch.float32:
                reason = f"it computes in float32, not {self.dtype}"
            elif use_triton is None and _is_rocm():
                reason = "it is untested on ROCm"
            if reason is None:
                self._use_triton = True
            elif use_triton:
                warnings.warn(
                    f"TorchGibbsBackend(use_triton=True) falls back to the torch path: {reason}.",
                    RuntimeWarning,
                    stacklevel=2,
                )

        # Auto-enable the optional CUDA extension when Triton is unavailable
        # (e.g. float64 CUDA, Pascal/older glibc, or Triton not installed),
        # unless the caller explicitly disabled acceleration (use_triton=False).
        if (
            use_cuda_ext is None
            and use_triton is None
            and not self._use_triton
            and not _compile
            and self.dtype in (torch.float32, torch.float64)
            and cuda_ext_supported(self.device)
        ):
            self._use_cuda_ext = True

        if _compile:
            self._joint_fn = torch.compile(_gibbs_joint_batch)
            self._theta_fn = torch.compile(_gibbs_theta_batch)
        elif self._use_triton:
            self._joint_fn = functools.partial(_gibbs_joint_batch, use_triton=True)
            self._theta_fn = functools.partial(_gibbs_theta_batch, use_triton=True)
        else:
            self._joint_fn = _gibbs_joint_batch
            self._theta_fn = _gibbs_theta_batch
        self._conditional_cache: dict[str, "tuple[np.ndarray, torch.Tensor]"] = {}
        self._pinned_cache: OrderedDict[
            "tuple[tuple[int, ...], torch.dtype]", "list[tuple[torch.Tensor, torch.cuda.Event]]"
        ] = OrderedDict()

    @property
    def uses_triton(self) -> bool:
        """Whether this backend dispatches to its Triton kernels."""
        return self._use_triton

    @property
    def uses_cuda_ext(self) -> bool:
        """Whether this backend dispatches to the optional CUDA C++ extension."""
        return self._use_cuda_ext

    @property
    def supports_merged_joint(self) -> bool:
        """Whether ``run_all_joint_merged`` is active on this backend."""
        return True

    def _to(self, arr: np.ndarray) -> "torch.Tensor":
        return _stage_to_device(self._pinned_cache, arr, self.device, self.dtype)

    def _to_cached(self, arr: np.ndarray, key: str) -> "torch.Tensor":
        """Reuse a device tensor when the exact same array object recurs.

        Callers such as ``learn_embedding``'s EM loop invoke
        ``run_all_joint_conditional`` with the same mixture/theta_fixed array
        objects across many cycles; caching by identity avoids re-transferring
        them to device every call.
        """
        cached = self._conditional_cache.get(key)
        if cached is not None and cached[0] is arr:
            return cached[1]
        tensor = self._to(arr)
        self._conditional_cache[key] = (arr, tensor)
        return tensor

    def normalize_options(self, options: InferenceOptions | None) -> NormalizedInferenceOptions:
        normalized = normalize_gibbs_options(
            options,
            backend_name=type(self).__name__,
            extra_defaults={"chunk_size": None},
        )
        normalized["chunk_size"] = _validate_chunk_size(normalized["chunk_size"])
        return normalized

    def _seed(self, control: SimpleNamespace) -> None:
        if control.seed is not None:
            torch.manual_seed(control.seed)
            if self.device.type == "cuda":
                torch.cuda.manual_seed_all(control.seed)

    @torch.inference_mode()
    def sample_joint(
        self,
        X_n: np.ndarray,
        phi: np.ndarray,
        options: InferenceOptions,
        *,
        compute_elbo: bool = False,
        theta_init: np.ndarray | None = None,
    ) -> SamplerResult:
        control = SimpleNamespace(**self.normalize_options(options))
        allocation_sampler = control.allocation_sampler
        self._seed(control)
        X = self._to(X_n).unsqueeze(0)  # (1, G)
        phi_t = self._to(phi)
        ti_np = (
            prepare_theta_init(
                np.asarray(theta_init, dtype=np.float64)[None, :]
                if np.asarray(theta_init).ndim == 1
                else theta_init,
                1,
                phi.shape[0],
            )
            if theta_init is not None
            else None
        )
        ti_t = self._to(ti_np) if ti_np is not None else None
        if self._use_cuda_ext and cuda_ext_shape_supported(phi.shape[0]):
            Z, theta, theta_cv, elbo = cuda_gibbs_shared(
                X,
                phi_t,
                control.chain_length,
                control.burn_in,
                control.thinning,
                control.alpha,
                use_poisson=(allocation_sampler == "poisson"),
                accumulate_z=True,
                theta_init=ti_t,
                compute_elbo=compute_elbo,
            )
            assert Z is not None
        else:
            Z, theta, theta_cv, elbo = self._joint_fn(
                X,
                phi_t,
                control.chain_length,
                control.burn_in,
                control.thinning,
                control.alpha,
                allocation_sampler == "poisson",
                compute_elbo=compute_elbo,
                theta_init=ti_t,
            )
        return SamplerResult(
            Z=Z.squeeze(0).cpu().numpy().astype(np.float64),
            theta=theta.squeeze(0).cpu().numpy().astype(np.float64),
            theta_cv=theta_cv.squeeze(0).cpu().numpy().astype(np.float64),
            elbo_constant=float(elbo),
        )

    @torch.inference_mode()
    def sample_theta_only(
        self,
        X_n: np.ndarray,
        phi: np.ndarray,
        options: InferenceOptions,
        *,
        theta_init: np.ndarray | None = None,
    ) -> SamplerResult:
        control = SimpleNamespace(**self.normalize_options(options))
        allocation_sampler = control.allocation_sampler
        self._seed(control)
        X = self._to(X_n).unsqueeze(0)  # (1, G)
        phi_t = self._to(phi)
        G, K = phi.shape[1], phi.shape[0]
        ti_np = (
            prepare_theta_init(
                np.asarray(theta_init, dtype=np.float64)[None, :]
                if np.asarray(theta_init).ndim == 1
                else theta_init,
                1,
                K,
            )
            if theta_init is not None
            else None
        )
        ti_t = self._to(ti_np) if ti_np is not None else None
        if self._use_cuda_ext and cuda_ext_shape_supported(K):
            _, theta, theta_cv, _ = cuda_gibbs_shared(
                X,
                phi_t,
                control.chain_length,
                control.burn_in,
                control.thinning,
                control.alpha,
                use_poisson=(allocation_sampler == "poisson"),
                accumulate_z=False,
                theta_init=ti_t,
            )
        else:
            theta, theta_cv = self._theta_fn(
                X,
                phi_t,
                control.chain_length,
                control.burn_in,
                control.thinning,
                control.alpha,
                allocation_sampler == "poisson",
                theta_init=ti_t,
            )
        return SamplerResult(
            Z=np.zeros((G, K), dtype=np.float64),
            theta=theta.squeeze(0).cpu().numpy().astype(np.float64),
            theta_cv=theta_cv.squeeze(0).cpu().numpy().astype(np.float64),
            elbo_constant=0.0,
        )

    def sample_joint_conditional(
        self,
        X_n: np.ndarray,
        phi: np.ndarray,
        options: InferenceOptions,
        theta_fixed: np.ndarray,
        fixed_mask: np.ndarray,
        *,
        compute_elbo: bool = False,
        theta_init: np.ndarray | None = None,
    ) -> SamplerResult:
        ti_2d = (
            np.asarray(theta_init, dtype=np.float64)[None, :]
            if theta_init is not None and np.asarray(theta_init).ndim == 1
            else theta_init
        )
        Z, theta, theta_cv, elbo = self.run_all_joint_conditional(
            np.asarray(X_n, dtype=np.float64)[None, :],
            phi,
            options,
            np.asarray(theta_fixed, dtype=np.float64)[None, :],
            fixed_mask,
            n_jobs=1,
            compute_elbo=compute_elbo,
            theta_init=ti_2d,
        )
        return SamplerResult(
            Z=Z[0],
            theta=theta[0],
            theta_cv=theta_cv[0],
            elbo_constant=elbo,
        )

    @torch.inference_mode()
    def run_all_joint(
        self,
        X: np.ndarray,
        phi: np.ndarray,
        options: InferenceOptions,
        n_jobs: int = 1,
        progress: bool = False,
        compute_elbo: bool = False,
        theta_init: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        control = SimpleNamespace(**self.normalize_options(options))
        allocation_sampler = control.allocation_sampler
        self._seed(control)  # once for the whole call, not per chunk
        N = X.shape[0]
        K, G = phi.shape
        ti_all = prepare_theta_init(theta_init, N, K)
        phi_t = self._to(phi)
        itemsize = torch.finfo(self.dtype).bits // 8
        # Per-iteration working tensors (probs, Z_n, remaining, p_rem) at
        # compute dtype, plus the fp64 running-sum accumulators (Tier 1 item
        # 4) which are always float64 regardless of compute dtype.
        use_ext = self._use_cuda_ext and cuda_ext_shape_supported(K)
        bytes_per_sample = 2.0 * K * G * itemsize + 8.0 * K * G
        if self._use_triton or use_ext:
            # Fused path (exact or Poisson): only the fp64 (n, K, G) Z_sum
            # lives on device (copied out in host slices without GPU cast/transpose).
            bytes_per_sample = 8.0 * K * G + 2.0 * G * itemsize
        chunk_size = _static_chunk_size(control.chunk_size, self.device, N, bytes_per_sample)

        Z_out = np.empty((N, G, K), dtype=np.float64)
        theta_out = np.empty((N, K), dtype=np.float64)
        cv_out = np.empty((N, K), dtype=np.float64)
        elbo_total = 0.0
        for start, end in _chunk_bounds(N, chunk_size):
            X_t = self._to(dense_rows(X, start, end))
            ti_t = self._to(ti_all[start:end]) if ti_all is not None else None
            if use_ext:
                Z_c, theta_c, cv_c, elbo_c = cuda_gibbs_shared(
                    X_t,
                    phi_t,
                    control.chain_length,
                    control.burn_in,
                    control.thinning,
                    control.alpha,
                    use_poisson=(allocation_sampler == "poisson"),
                    accumulate_z=True,
                    theta_init=ti_t,
                    compute_elbo=compute_elbo,
                )
                assert Z_c is not None
                Z_out[start:end] = Z_c.cpu().numpy()
                del Z_c
            elif self._use_triton:
                Z_ntg, theta_c, cv_c, elbo_c = _gibbs_joint_batch_triton(
                    X_t,
                    phi_t,
                    control.chain_length,
                    control.burn_in,
                    control.thinning,
                    control.alpha,
                    use_poisson=(allocation_sampler == "poisson"),
                    return_ntg_fp64=True,
                    compute_elbo=compute_elbo,
                    theta_init=ti_t,
                )
                _copy_ntg_to_ngk(Z_ntg, Z_out, start)
                del Z_ntg
            else:
                Z_c, theta_c, cv_c, elbo_c = self._joint_fn(
                    X_t,
                    phi_t,
                    control.chain_length,
                    control.burn_in,
                    control.thinning,
                    control.alpha,
                    allocation_sampler == "poisson",
                    compute_elbo=compute_elbo,
                    theta_init=ti_t,
                )
                Z_out[start:end] = Z_c.cpu().numpy()
                del Z_c
            theta_out[start:end] = theta_c.cpu().numpy()
            cv_out[start:end] = cv_c.cpu().numpy()
            elbo_total += float(elbo_c)
        return Z_out, theta_out, cv_out, elbo_total

    @torch.inference_mode()
    def run_all_joint_merged(
        self,
        X: np.ndarray,
        phi: np.ndarray,
        options: InferenceOptions,
        state_to_type: np.ndarray,
        n_types: int,
        n_jobs: int = 1,
        progress: bool = False,
        compute_elbo: bool = False,
        theta_init: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Joint Gibbs accumulating cell-type ``Z`` ``(N, G, T)`` directly.

        Both the fused Triton path and the eager/compiled PyTorch path collapse
        retained draws on device into ``Z_sum`` of shape ``(chunk, G, n_types)``
        so the ``K_state / n_types``-larger ``(N, G, K_state)`` block never
        exists in host RAM (or in VRAM's fp64 accumulator).
        """
        control = SimpleNamespace(**self.normalize_options(options))
        allocation_sampler = control.allocation_sampler
        self._seed(control)
        N = X.shape[0]
        K, G = phi.shape
        ti_all = prepare_theta_init(theta_init, N, K)
        phi_t = self._to(phi)
        s2t_t = torch.as_tensor(state_to_type, dtype=torch.int32, device=self.device)
        itemsize = torch.finfo(self.dtype).bits // 8
        use_ext = self._use_cuda_ext and cuda_ext_shape_supported(K)
        if self._use_triton or use_ext:
            bytes_per_sample = 8.0 * float(n_types) * G + 2.0 * G * itemsize
        else:
            bytes_per_sample = (
                2.0 * K * G * itemsize
                + 8.0 * float(n_types) * G
                + float(n_types) * G * itemsize
            )
        chunk_size = _static_chunk_size(control.chunk_size, self.device, N, bytes_per_sample)

        Z_out = np.empty((N, G, n_types), dtype=np.float64)
        theta_out = np.empty((N, K), dtype=np.float64)
        cv_out = np.empty((N, K), dtype=np.float64)
        elbo_total = 0.0
        for start, end in _chunk_bounds(N, chunk_size):
            X_t = self._to(dense_rows(X, start, end))
            ti_t = self._to(ti_all[start:end]) if ti_all is not None else None
            if use_ext:
                Z_c, theta_NK, theta_cv_NK, elbo_c = cuda_gibbs_shared(
                    X_t,
                    phi_t,
                    control.chain_length,
                    control.burn_in,
                    control.thinning,
                    control.alpha,
                    use_poisson=(allocation_sampler == "poisson"),
                    accumulate_z=True,
                    state_to_type=s2t_t,
                    n_types=n_types,
                    theta_init=ti_t,
                    compute_elbo=compute_elbo,
                )
                assert Z_c is not None
                Z_out[start:end] = Z_c.cpu().numpy()
                del Z_c
            elif self._use_triton:
                Z_ntg, theta_NK, theta_cv_NK, elbo_c = _gibbs_joint_merged_batch_triton(
                    X_t,
                    phi_t,
                    s2t_t,
                    n_types,
                    control.chain_length,
                    control.burn_in,
                    control.thinning,
                    control.alpha,
                    use_poisson=(allocation_sampler == "poisson"),
                    return_ntg_fp64=True,
                    compute_elbo=compute_elbo,
                    theta_init=ti_t,
                )
                _copy_ntg_to_ngk(Z_ntg, Z_out, start)
                del Z_ntg
            else:
                Z_c, theta_NK, theta_cv_NK, elbo_c = self._joint_fn(
                    X_t,
                    phi_t,
                    control.chain_length,
                    control.burn_in,
                    control.thinning,
                    control.alpha,
                    allocation_sampler == "poisson",
                    state_to_type=s2t_t,
                    n_types=n_types,
                    compute_elbo=compute_elbo,
                    theta_init=ti_t,
                )
                Z_out[start:end] = Z_c.cpu().numpy()
                del Z_c
            theta_out[start:end] = theta_NK.cpu().numpy()
            cv_out[start:end] = theta_cv_NK.cpu().numpy()
            elbo_total += float(elbo_c)
        return Z_out, theta_out, cv_out, elbo_total

    @torch.inference_mode()
    def run_all_joint_merged_stats(
        self,
        X: np.ndarray,
        phi: np.ndarray,
        options: InferenceOptions,
        state_to_type: np.ndarray,
        n_types: int,
        mal_idx: int = -1,
        n_jobs: int = 1,
        progress: bool = False,
        compute_elbo: bool = False,
        theta_init: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, np.ndarray, float]:
        """Joint Gibbs accumulating cell-type ``Z_gt`` ``(G, T)`` directly.

        When ``mal_idx >= 0`` (tumor mode), also returns the malignant slice
        ``Z_ng_mal`` ``(N, G)`` without ever allocating ``(N, G, T)`` in host
        RAM (or in VRAM on the Triton / non-tumor CUDA-ext paths).
        """
        control = SimpleNamespace(**self.normalize_options(options))
        allocation_sampler = control.allocation_sampler
        self._seed(control)
        N = X.shape[0]
        K, G = phi.shape
        save_mal = int(mal_idx) >= 0
        if N == 0:
            return (
                np.zeros((G, n_types), dtype=np.float64),
                np.empty((0, G), dtype=np.float64) if save_mal else None,
                np.empty((0, K), dtype=np.float64),
                np.empty((0, K), dtype=np.float64),
                0.0,
            )
        ti_all = prepare_theta_init(theta_init, N, K)
        phi_t = self._to(phi)
        s2t_t = torch.as_tensor(state_to_type, dtype=torch.int32, device=self.device)
        itemsize = torch.finfo(self.dtype).bits // 8
        use_ext = self._use_cuda_ext and cuda_ext_shape_supported(K)
        if self._use_triton:
            # Triton RETAIN_MODE==2 writes directly to (n_types, G) + optional (n, G) Z_mal.
            bytes_per_sample = (8.0 * G if save_mal else 0.0) + 2.0 * G * itemsize
        elif use_ext:
            if not save_mal:
                bytes_per_sample = 2.0 * G * itemsize
            else:
                bytes_per_sample = 8.0 * float(n_types) * G + 2.0 * G * itemsize
        else:
            bytes_per_sample = (
                2.0 * K * G * itemsize
                + 8.0 * float(n_types) * G
                + float(n_types) * G * itemsize
            )
        chunk_size = _static_chunk_size(control.chunk_size, self.device, N, bytes_per_sample)

        Z_gt_acc = np.zeros((G, n_types), dtype=np.float64)
        Z_ng_mal_out = np.empty((N, G), dtype=np.float64) if save_mal else None
        theta_out = np.empty((N, K), dtype=np.float64)
        cv_out = np.empty((N, K), dtype=np.float64)
        elbo_total = 0.0
        for start, end in _chunk_bounds(N, chunk_size):
            X_t = self._to(dense_rows(X, start, end))
            ti_t = self._to(ti_all[start:end]) if ti_all is not None else None
            if use_ext:
                if not save_mal:
                    Z_gt_c, theta_NK, theta_cv_NK, elbo_c = cuda_gibbs_shared(
                        X_t,
                        phi_t,
                        control.chain_length,
                        control.burn_in,
                        control.thinning,
                        control.alpha,
                        use_poisson=(allocation_sampler == "poisson"),
                        accumulate_z=True,
                        state_to_type=s2t_t,
                        n_types=n_types,
                        z_gt_only=True,
                        theta_init=ti_t,
                        compute_elbo=compute_elbo,
                    )
                    assert Z_gt_c is not None
                    Z_gt_acc += Z_gt_c.cpu().numpy()
                    del Z_gt_c
                else:
                    Z_c, theta_NK, theta_cv_NK, elbo_c = cuda_gibbs_shared(
                        X_t,
                        phi_t,
                        control.chain_length,
                        control.burn_in,
                        control.thinning,
                        control.alpha,
                        use_poisson=(allocation_sampler == "poisson"),
                        accumulate_z=True,
                        state_to_type=s2t_t,
                        n_types=n_types,
                        theta_init=ti_t,
                        compute_elbo=compute_elbo,
                    )
                    assert Z_c is not None and Z_ng_mal_out is not None
                    Z_gt_acc += Z_c.sum(dim=0, dtype=torch.float64).cpu().numpy()
                    Z_ng_mal_out[start:end] = Z_c[:, :, mal_idx].cpu().numpy()
                    del Z_c
            elif self._use_triton:
                Z_gt_c, Z_mal_c, theta_NK, theta_cv_NK, elbo_c = (
                    _gibbs_joint_merged_stats_batch_triton(
                        X_t,
                        phi_t,
                        s2t_t,
                        n_types,
                        mal_idx,
                        control.chain_length,
                        control.burn_in,
                        control.thinning,
                        control.alpha,
                        use_poisson=(allocation_sampler == "poisson"),
                        compute_elbo=compute_elbo,
                        theta_init=ti_t,
                    )
                )
                Z_gt_acc += Z_gt_c.cpu().numpy()
                del Z_gt_c
                if Z_ng_mal_out is not None and Z_mal_c is not None:
                    Z_ng_mal_out[start:end] = Z_mal_c.cpu().numpy()
                    del Z_mal_c
            else:
                Z_c, theta_NK, theta_cv_NK, elbo_c = self._joint_fn(
                    X_t,
                    phi_t,
                    control.chain_length,
                    control.burn_in,
                    control.thinning,
                    control.alpha,
                    allocation_sampler == "poisson",
                    state_to_type=s2t_t,
                    n_types=n_types,
                    compute_elbo=compute_elbo,
                    theta_init=ti_t,
                )
                Z_gt_acc += Z_c.sum(dim=0, dtype=torch.float64).cpu().numpy()
                if Z_ng_mal_out is not None:
                    Z_ng_mal_out[start:end] = Z_c[:, :, mal_idx].cpu().numpy()
                del Z_c
            theta_out[start:end] = theta_NK.cpu().numpy()
            cv_out[start:end] = theta_cv_NK.cpu().numpy()
            elbo_total += float(elbo_c)
        return Z_gt_acc, Z_ng_mal_out, theta_out, cv_out, elbo_total

    @torch.inference_mode()
    def run_all_theta_only(
        self,
        X: np.ndarray,
        phi: np.ndarray,
        options: InferenceOptions,
        n_jobs: int = 1,
        progress: bool = False,
        theta_init: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        control = SimpleNamespace(**self.normalize_options(options))
        allocation_sampler = control.allocation_sampler
        self._seed(control)  # once for the whole call, not per chunk
        N = X.shape[0]
        K, G = phi.shape
        ti_all = prepare_theta_init(theta_init, N, K)
        phi_t = self._to(phi)
        itemsize = torch.finfo(self.dtype).bits // 8
        # Theta-only keeps no (N, G, K) fp64 Z_sum accumulator; only probs
        # (plus one transient in non-Triton Poisson mode) is (K, G) per sample.
        use_ext = self._use_cuda_ext and cuda_ext_shape_supported(K)
        bytes_per_sample = 2.0 * K * G * itemsize
        if self._use_triton or use_ext:
            # Fused theta-only path (exact or Poisson) keeps nothing (N, G, K)-shaped:
            # X plus its float32 copy is the per-sample footprint.
            bytes_per_sample = 2.0 * G * itemsize
        chunk_size = _static_chunk_size(control.chunk_size, self.device, N, bytes_per_sample)

        def _run_chunk(start: int, end: int) -> tuple[np.ndarray, np.ndarray]:
            X_t = self._to(dense_rows(X, start, end))
            ti_t = self._to(ti_all[start:end]) if ti_all is not None else None
            if use_ext:
                _, theta_NK, theta_cv_NK, _ = cuda_gibbs_shared(
                    X_t,
                    phi_t,
                    control.chain_length,
                    control.burn_in,
                    control.thinning,
                    control.alpha,
                    use_poisson=(allocation_sampler == "poisson"),
                    accumulate_z=False,
                    theta_init=ti_t,
                )
            else:
                theta_NK, theta_cv_NK = self._theta_fn(
                    X_t,
                    phi_t,
                    control.chain_length,
                    control.burn_in,
                    control.thinning,
                    control.alpha,
                    allocation_sampler == "poisson",
                    theta_init=ti_t,
                )
            return (
                theta_NK.cpu().numpy().astype(np.float64),
                theta_cv_NK.cpu().numpy().astype(np.float64),
            )

        pieces = [_run_chunk(start, end) for start, end in _chunk_bounds(N, chunk_size)]
        return cast(
            "tuple[np.ndarray, np.ndarray]",
            _combine_chunk_outputs(pieces, ("concat", "concat")),
        )

    @torch.inference_mode()
    def run_all_theta_only_tumor(
        self,
        mixture: np.ndarray,
        psi_mal: np.ndarray,
        psi_env: np.ndarray,
        options: InferenceOptions,
        n_jobs: int = 1,
        progress: bool = False,
        theta_init: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Batched tumor-mode final theta pass, chunked over N.

        Tumor mode's per-sample reference is ``[psi_mal[n]; psi_env]``, with
        genes that are all-zero across that stacked reference excluded from
        the sample's likelihood. The naive per-sample gene mask produces a
        ragged shape per sample, which defeats batching; instead, this zeros
        the excluded genes' bulk counts while keeping the full gene axis for
        every sample. A Gibbs draw with ``X_ng == 0`` always contributes zero
        counts regardless of ``phi_ng``, so this is exactly equivalent to
        dropping the gene for that sample only, and lets every sample share
        one ``(N, G)`` count tensor and one ``(N, K, G)`` reference tensor —
        or, chunked here, one ``(chunk_size, G)``/``(chunk_size, K, G)`` pair
        per chunk, rebuilt from a slice of ``psi_mal``/``mixture`` each time
        since ``psi_mal`` genuinely varies per sample.

        Chunking changes the exact Gibbs draw sequence vs. one unchunked
        call (the RNG is seeded once here, before the chunk loop, but a
        different-sized batch consumes randomness in a different order) —
        the same class of batch-size-dependent reproducibility caveat this
        backend already documents, not a statistical validity issue, since
        each sample's chain is independent of every other sample's.
        """
        control = SimpleNamespace(**self.normalize_options(options))
        allocation_sampler = control.allocation_sampler
        self._seed(control)  # once for the whole call, not per chunk
        N, G = mixture.shape
        K_env = psi_env.shape[0]
        K = K_env + 1
        ti_all = prepare_theta_init(theta_init, N, K)
        psi_env_t = self._to(psi_env)  # (K_env, G), shared across chunks
        env_has_mass = psi_env_t.amax(dim=0) > 0  # (G,)
        env_all_pos = bool(env_has_mass.all())
        itemsize = torch.finfo(self.dtype).bits // 8
        use_ext_tumor = self._use_cuda_ext and cuda_ext_shape_supported(K)
        use_fused_tumor = self._use_triton or use_ext_tumor
        # Fused tumor path reads psi_mal (n, G) + shared psi_env (K_env, G)
        # directly without materializing (n, K, G) phi_t.
        bytes_per_sample = (
            3.0 * G * itemsize if use_fused_tumor else (3.0 * K * G * itemsize)
        )
        chunk_size = _static_chunk_size(control.chunk_size, self.device, N, bytes_per_sample)
        use_cached_X = chunk_size >= N and isinstance(mixture, np.ndarray)

        def _run_chunk(start: int, end: int) -> tuple[np.ndarray, np.ndarray]:
            n = end - start
            X_t = (
                self._to_cached(mixture, "X")
                if use_cached_X
                else self._to(dense_rows(mixture, start, end))
            )
            psi_mal_t = self._to(psi_mal[start:end])  # (n, G)
            ti_t = self._to(ti_all[start:end]) if ti_all is not None else None
            if not env_all_pos:
                nonzero = (psi_mal_t > 0) | env_has_mass  # (n, G)
                X_t = torch.where(nonzero, X_t, 0.0)
            if use_ext_tumor:
                theta_NK, theta_cv_NK = cuda_gibbs_tumor(
                    X_t,
                    psi_mal_t,
                    psi_env_t,
                    control.chain_length,
                    control.burn_in,
                    control.thinning,
                    control.alpha,
                    use_poisson=(allocation_sampler == "poisson"),
                    theta_init=ti_t,
                )
            elif self._use_triton:
                theta_NK, theta_cv_NK = _gibbs_theta_tumor_batch_triton(
                    X_t,
                    psi_mal_t,
                    psi_env_t,
                    control.chain_length,
                    control.burn_in,
                    control.thinning,
                    control.alpha,
                    use_poisson=(allocation_sampler == "poisson"),
                    theta_init=ti_t,
                )
            else:
                phi_t = torch.cat(
                    [psi_mal_t.unsqueeze(1), psi_env_t.unsqueeze(0).expand(n, -1, -1)],
                    dim=1,
                )  # (n, K, G)
                theta_NK, theta_cv_NK = self._theta_fn(
                    X_t,
                    phi_t,
                    control.chain_length,
                    control.burn_in,
                    control.thinning,
                    control.alpha,
                    allocation_sampler == "poisson",
                    theta_init=ti_t,
                )
            return (
                theta_NK.cpu().numpy().astype(np.float64),
                theta_cv_NK.cpu().numpy().astype(np.float64),
            )

        pieces = [_run_chunk(start, end) for start, end in _chunk_bounds(N, chunk_size)]
        return cast(
            "tuple[np.ndarray, np.ndarray]",
            _combine_chunk_outputs(pieces, ("concat", "concat")),
        )

    @torch.inference_mode()
    def run_all_joint_conditional(
        self,
        X: np.ndarray,
        phi: np.ndarray,
        options: InferenceOptions,
        theta_fixed: np.ndarray,
        fixed_mask: np.ndarray,
        n_jobs: int = 1,
        progress: bool = False,
        compute_elbo: bool = False,
        theta_init: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        control = SimpleNamespace(**self.normalize_options(options))
        allocation_sampler = control.allocation_sampler
        self._seed(control)
        N = X.shape[0]
        K = phi.shape[0]
        ti_all = prepare_theta_init(
            theta_init, N, K, theta_fixed=theta_fixed, fixed_mask=fixed_mask
        )
        X_t = self._to_cached(X, "X")
        phi_t = self._to(phi)
        theta_fixed_t = self._to_cached(theta_fixed, "theta_fixed")
        fixed_mask_t = torch.as_tensor(fixed_mask, dtype=torch.bool, device=self.device)
        ti_t = self._to(ti_all) if ti_all is not None else None
        if self._use_cuda_ext and cuda_ext_shape_supported(phi.shape[0]):
            _conditional_free_setup(X_t, phi_t, theta_fixed_t, fixed_mask_t)
            Z_NGK, theta_NK, theta_cv_NK, elbo = cuda_gibbs_shared(
                X_t,
                phi_t,
                control.chain_length,
                control.burn_in,
                control.thinning,
                control.alpha,
                use_poisson=(allocation_sampler == "poisson"),
                accumulate_z=True,
                theta_fixed=theta_fixed_t,
                fixed_mask=fixed_mask_t,
                theta_init=ti_t,
                compute_elbo=compute_elbo,
            )
            assert Z_NGK is not None
        else:
            Z_NGK, theta_NK, theta_cv_NK, elbo = _gibbs_joint_conditional_batch(
                X_t,
                phi_t,
                theta_fixed_t,
                fixed_mask_t,
                control.chain_length,
                control.burn_in,
                control.thinning,
                control.alpha,
                allocation_sampler == "poisson",
                use_triton=self._use_triton,
                compute_elbo=compute_elbo,
                theta_init=ti_t,
            )
        return (
            Z_NGK.cpu().numpy().astype(np.float64),
            theta_NK.cpu().numpy().astype(np.float64),
            theta_cv_NK.cpu().numpy().astype(np.float64),
            float(elbo),
        )

    @torch.inference_mode()
    def run_all_joint_conditional_stats(
        self,
        X: np.ndarray,
        phi: np.ndarray,
        options: InferenceOptions,
        theta_fixed: np.ndarray,
        fixed_mask: np.ndarray,
        n_jobs: int = 1,
        progress: bool = False,
        compute_elbo: bool = False,
        theta_init: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Embedding E-step returning ``Z_gt`` ``(G, K)`` directly on device.

        Avoids allocating or transferring ``(N, G, K)`` over PCIe each EM cycle.
        """
        control = SimpleNamespace(**self.normalize_options(options))
        allocation_sampler = control.allocation_sampler
        self._seed(control)
        N, G = X.shape
        K = phi.shape[0]
        ti_all = prepare_theta_init(
            theta_init, N, K, theta_fixed=theta_fixed, fixed_mask=fixed_mask
        )
        phi_t = self._to(phi)
        fixed_mask_t = torch.as_tensor(fixed_mask, dtype=torch.bool, device=self.device)
        itemsize = torch.finfo(self.dtype).bits // 8
        use_ext = self._use_cuda_ext and cuda_ext_shape_supported(K)
        bytes_per_sample = (
            2.0 * G * itemsize
            if (self._use_triton or use_ext)
            else (2.0 * K * G * itemsize + 8.0 * K * G)
        )
        chunk_size = _static_chunk_size(control.chunk_size, self.device, N, bytes_per_sample)
        if chunk_size >= N:
            X_t = self._to_cached(X, "X")
            theta_fixed_t = self._to_cached(theta_fixed, "theta_fixed")
            ti_t = self._to(ti_all) if ti_all is not None else None
            if use_ext:
                _conditional_free_setup(X_t, phi_t, theta_fixed_t, fixed_mask_t)
                Z_gt, theta_NK, theta_cv_NK, elbo = cuda_gibbs_shared(
                    X_t,
                    phi_t,
                    control.chain_length,
                    control.burn_in,
                    control.thinning,
                    control.alpha,
                    use_poisson=(allocation_sampler == "poisson"),
                    accumulate_z=True,
                    z_gt_only=True,
                    theta_fixed=theta_fixed_t,
                    fixed_mask=fixed_mask_t,
                    theta_init=ti_t,
                    compute_elbo=compute_elbo,
                )
                assert Z_gt is not None
            elif self._use_triton:
                Z_gt, theta_NK, theta_cv_NK, elbo = _gibbs_joint_conditional_stats_batch_triton(
                    X_t,
                    phi_t,
                    theta_fixed_t,
                    fixed_mask_t,
                    control.chain_length,
                    control.burn_in,
                    control.thinning,
                    control.alpha,
                    use_poisson=(allocation_sampler == "poisson"),
                    compute_elbo=compute_elbo,
                    theta_init=ti_t,
                )
            else:
                Z_NGK, theta_NK, theta_cv_NK, elbo = _gibbs_joint_conditional_batch(
                    X_t,
                    phi_t,
                    theta_fixed_t,
                    fixed_mask_t,
                    control.chain_length,
                    control.burn_in,
                    control.thinning,
                    control.alpha,
                    allocation_sampler == "poisson",
                    use_triton=False,
                    compute_elbo=compute_elbo,
                    theta_init=ti_t,
                )
                Z_gt = Z_NGK.sum(dim=0, dtype=torch.float64)
            return (
                Z_gt.cpu().numpy().astype(np.float64),
                theta_NK.cpu().numpy().astype(np.float64),
                theta_cv_NK.cpu().numpy().astype(np.float64),
                float(elbo),
            )

        Z_gt_out = np.zeros((G, K), dtype=np.float64)
        theta_out = np.empty((N, K), dtype=np.float64)
        cv_out = np.empty((N, K), dtype=np.float64)
        elbo_total = 0.0
        for start, end in _chunk_bounds(N, chunk_size):
            X_t = self._to(dense_rows(X, start, end))
            theta_fixed_t = self._to(theta_fixed[start:end])
            ti_t = self._to(ti_all[start:end]) if ti_all is not None else None
            if use_ext:
                _conditional_free_setup(X_t, phi_t, theta_fixed_t, fixed_mask_t)
                Z_gt_c, theta_c, cv_c, elbo_c = cuda_gibbs_shared(
                    X_t,
                    phi_t,
                    control.chain_length,
                    control.burn_in,
                    control.thinning,
                    control.alpha,
                    use_poisson=(allocation_sampler == "poisson"),
                    accumulate_z=True,
                    z_gt_only=True,
                    theta_fixed=theta_fixed_t,
                    fixed_mask=fixed_mask_t,
                    theta_init=ti_t,
                    compute_elbo=compute_elbo,
                )
                assert Z_gt_c is not None
            elif self._use_triton:
                Z_gt_c, theta_c, cv_c, elbo_c = _gibbs_joint_conditional_stats_batch_triton(
                    X_t,
                    phi_t,
                    theta_fixed_t,
                    fixed_mask_t,
                    control.chain_length,
                    control.burn_in,
                    control.thinning,
                    control.alpha,
                    use_poisson=(allocation_sampler == "poisson"),
                    compute_elbo=compute_elbo,
                    theta_init=ti_t,
                )
            else:
                Z_NGK, theta_c, cv_c, elbo_c = _gibbs_joint_conditional_batch(
                    X_t,
                    phi_t,
                    theta_fixed_t,
                    fixed_mask_t,
                    control.chain_length,
                    control.burn_in,
                    control.thinning,
                    control.alpha,
                    allocation_sampler == "poisson",
                    use_triton=False,
                    compute_elbo=compute_elbo,
                    theta_init=ti_t,
                )
                Z_gt_c = Z_NGK.sum(dim=0, dtype=torch.float64)
                del Z_NGK
            Z_gt_out += Z_gt_c.cpu().numpy().astype(np.float64)
            theta_out[start:end] = theta_c.cpu().numpy()
            cv_out[start:end] = cv_c.cpu().numpy()
            elbo_total += float(elbo_c)
        return Z_gt_out, theta_out, cv_out, elbo_total




class TorchInstaPrismBackend:
    """PyTorch InstaPrism-style fixed-point backend.

    This backend batches samples in Torch tensors and supports CPU, CUDA
    (including ROCm), or Apple GPUs via MPS. It mirrors
    :class:`InstaPrismBackend` semantics: final theta is a deterministic
    point estimate, returned ``Z`` is the expected allocation, and
    ``theta_cv`` is NaN-filled by convention.

    Parameters
    ----------
    device:
        PyTorch device string. Defaults to ``"cuda"`` when available, then
        ``"mps"`` on Apple GPUs, otherwise ``"cpu"``.
    dtype:
        Tensor dtype. Defaults to ``torch.float32`` on CUDA or MPS and
        ``torch.float64`` on CPU.
    compile:
        Wrap core functions with ``torch.compile`` for op fusion (default False).
    use_triton:
        Use hand-tuned Triton batched matvec and persistent fixed-point
        kernels on Volta+ CUDA GPUs (default ``None`` / ``True`` to auto-enable
        when supported; ``False`` disables Triton).
    tol:
        Convergence tolerance on max absolute change in theta per iteration.
        ``0.0`` (default, matching R InstaPrism's fixed iteration count) runs
        all ``max_iter`` iterations and never syncs the device.
    check_every:
        Read the convergence flag back to the host only every
        ``check_every`` iterations. The result does not depend on it -- see
        ``_StopRule``. ``None`` picks ``_default_check_every(device)``.
    """

    def __init__(
        self,
        device: str | None = None,
        dtype: "torch.dtype | None" = None,
        compile: bool = False,
        use_triton: bool | None = None,
        tol: float = 0.0,
        check_every: int | None = None,
        use_cuda_ext: bool | None = None,
    ) -> None:
        require_torch("TorchInstaPrismBackend")
        self.device = torch.device(
            device or ("cuda" if cuda_is_available() else "mps" if mps_is_available() else "cpu")
        )
        _validate_cuda_device(self.device)
        if dtype is None:
            self.dtype = torch.float32 if self.device.type in ("cuda", "mps") else torch.float64
        else:
            self.dtype = dtype
        self.tol = tol

        _compile = compile and hasattr(torch, "compile")
        self._use_cuda_ext = False
        if use_cuda_ext is True:
            ext_reason = None
            if _compile:
                ext_reason = "compile=True was also requested"
            elif not cuda_ext_supported(self.device):
                ext_reason = (
                    "it needs nvcc and an NVIDIA CUDA device with compute capability >= 6.0"
                )
            elif self.dtype not in (torch.float32, torch.float64):
                ext_reason = f"it computes in float32 or float64, not {self.dtype}"
            if ext_reason is None:
                self._use_cuda_ext = True
            else:
                warnings.warn(
                    f"TorchInstaPrismBackend(use_cuda_ext=True) falls back to the torch path: "
                    f"{ext_reason}.",
                    RuntimeWarning,
                    stacklevel=2,
                )

        use_triton_enabled = True if use_triton is None else bool(use_triton)
        self._use_triton = (
            not self._use_cuda_ext
            and use_triton_enabled
            and not _compile
            and triton_kernels_supported(self.device)
        )
        if (
            use_cuda_ext is None
            and use_triton_enabled
            and not _compile
            and self.dtype in (torch.float32, torch.float64)
            and cuda_ext_supported(self.device)
            and (not self._use_triton or self.dtype == torch.float64)
        ):
            self._use_cuda_ext = True

        self.check_every = (
            _default_check_every(self.device) if check_every is None else int(check_every)
        )
        if self.check_every < 1:
            raise ValueError("check_every must be >= 1")
        step_fn, z_fn, tumor_step_fn = _compiled_inner_fns(_compile)
        self._theta_fn = functools.partial(
            _instaprism_theta_torch,
            use_triton=self._use_triton,
            check_every=self.check_every,
            step_fn=step_fn,
            z_fn=z_fn,
            use_cuda_ext=self._use_cuda_ext,
        )
        self._theta_tumor_fn = functools.partial(
            _instaprism_theta_tumor_torch,
            check_every=self.check_every,
            step_fn=tumor_step_fn,
            use_triton=self._use_triton,
            use_cuda_ext=self._use_cuda_ext,
        )
        self._joint_fn = functools.partial(
            _instaprism_joint_torch,
            use_triton=self._use_triton,
            check_every=self.check_every,
            step_fn=step_fn,
            z_fn=z_fn,
            use_cuda_ext=self._use_cuda_ext,
        )
        self._conditional_fn = functools.partial(
            _instaprism_joint_conditional_torch, check_every=self.check_every
        )
        self._conditional_cache: dict[str, "tuple[np.ndarray, torch.Tensor]"] = {}
        self._pinned_cache: OrderedDict[
            "tuple[tuple[int, ...], torch.dtype]", "list[tuple[torch.Tensor, torch.cuda.Event]]"
        ] = OrderedDict()

    @property
    def uses_triton(self) -> bool:
        """Whether this backend dispatches to its Triton kernels."""
        return self._use_triton

    @property
    def uses_cuda_ext(self) -> bool:
        """Whether this backend dispatches to the optional CUDA C++ extension."""
        return self._use_cuda_ext

    def _to(self, arr: np.ndarray) -> "torch.Tensor":
        return _stage_to_device(self._pinned_cache, arr, self.device, self.dtype)

    def _to_cached(self, arr: np.ndarray, key: str) -> "torch.Tensor":
        """Reuse a device tensor when the exact same array object recurs."""
        cached = self._conditional_cache.get(key)
        if cached is not None and cached[0] is arr:
            return cached[1]
        tensor = self._to(arr)
        self._conditional_cache[key] = (arr, tensor)
        return tensor

    def _get_cached(self, arr: np.ndarray, key: str) -> "torch.Tensor | None":
        cached = self._conditional_cache.get(key)
        if cached is not None and cached[0] is arr:
            return cached[1]
        return None

    def normalize_options(self, options: InferenceOptions | None) -> NormalizedInferenceOptions:
        normalized = normalize_deterministic_options(
            options,
            backend_name=type(self).__name__,
            default_tol=self.tol,
            default_max_iter=100,
            extra_defaults={"chunk_size": None},
        )
        normalized["chunk_size"] = _validate_chunk_size(normalized["chunk_size"])
        return normalized

    @torch.inference_mode()
    def sample_joint(
        self,
        X_n: np.ndarray,
        phi: np.ndarray,
        options: InferenceOptions,
    ) -> SamplerResult:
        control = SimpleNamespace(**self.normalize_options(options))
        X = self._to(X_n).unsqueeze(0)
        Z_NGK, theta_NK, theta_cv_NK, elbo = self._joint_fn(
            X, self._to(phi), control.max_iter, control.tol, control.alpha
        )
        return SamplerResult(
            Z=Z_NGK.squeeze(0).cpu().numpy().astype(np.float64),
            theta=theta_NK.squeeze(0).cpu().numpy().astype(np.float64),
            theta_cv=theta_cv_NK.squeeze(0).cpu().numpy().astype(np.float64),
            elbo_constant=elbo,
        )

    @torch.inference_mode()
    def sample_theta_only(
        self,
        X_n: np.ndarray,
        phi: np.ndarray,
        options: InferenceOptions,
    ) -> SamplerResult:
        control = SimpleNamespace(**self.normalize_options(options))
        X = self._to(X_n).unsqueeze(0)
        G, K = phi.shape[1], phi.shape[0]
        theta_NK, theta_cv_NK = self._theta_fn(
            X, self._to(phi), control.max_iter, control.tol, control.alpha
        )
        return SamplerResult(
            Z=np.zeros((G, K), dtype=np.float64),
            theta=theta_NK.squeeze(0).cpu().numpy().astype(np.float64),
            theta_cv=theta_cv_NK.squeeze(0).cpu().numpy().astype(np.float64),
            elbo_constant=0.0,
        )

    def sample_joint_conditional(
        self,
        X_n: np.ndarray,
        phi: np.ndarray,
        options: InferenceOptions,
        theta_fixed: np.ndarray,
        fixed_mask: np.ndarray,
    ) -> SamplerResult:
        Z, theta, theta_cv, elbo = self.run_all_joint_conditional(
            np.asarray(X_n, dtype=np.float64)[None, :],
            phi,
            options,
            np.asarray(theta_fixed, dtype=np.float64)[None, :],
            fixed_mask,
            n_jobs=1,
        )
        return SamplerResult(
            Z=Z[0],
            theta=theta[0],
            theta_cv=theta_cv[0],
            elbo_constant=elbo,
        )

    @torch.inference_mode()
    def run_all_joint(
        self,
        X: np.ndarray,
        phi: np.ndarray,
        options: InferenceOptions,
        n_jobs: int = 1,
        progress: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        control = SimpleNamespace(**self.normalize_options(options))
        N = X.shape[0]
        K, G = phi.shape
        phi_t = self._to(phi)
        itemsize = torch.finfo(self.dtype).bits // 8
        bytes_per_sample = (K * G + 5.0 * (G + K)) * itemsize
        chunk_size = _static_chunk_size(control.chunk_size, self.device, N, bytes_per_sample)

        Z_out = np.empty((N, G, K), dtype=np.float64)
        theta_out = np.empty((N, K), dtype=np.float64)
        cv_out = np.empty((N, K), dtype=np.float64)
        elbo_total = 0.0
        for start, end in _chunk_bounds(N, chunk_size):
            X_t = self._to(dense_rows(X, start, end))
            Z_c, theta_c, cv_c, elbo_c = self._joint_fn(
                X_t, phi_t, control.max_iter, control.tol, control.alpha
            )
            Z_out[start:end] = Z_c.cpu().numpy()
            theta_out[start:end] = theta_c.cpu().numpy()
            cv_out[start:end] = cv_c.cpu().numpy()
            elbo_total += elbo_c
        return Z_out, theta_out, cv_out, elbo_total

    @torch.inference_mode()
    def run_all_theta_only(
        self,
        X: np.ndarray,
        phi: np.ndarray,
        options: InferenceOptions,
        n_jobs: int = 1,
        progress: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        control = SimpleNamespace(**self.normalize_options(options))
        N = X.shape[0]
        K, G = phi.shape
        phi_t = self._to(phi)
        itemsize = torch.finfo(self.dtype).bits // 8
        bytes_per_sample = 5.0 * (G + K) * itemsize
        chunk_size = _static_chunk_size(control.chunk_size, self.device, N, bytes_per_sample)
        if chunk_size >= N and isinstance(X, np.ndarray):
            X_t = self._to_cached(X, "X")
            theta_NK, theta_cv_NK = self._theta_fn(
                X_t, phi_t, control.max_iter, control.tol, control.alpha
            )
            return (theta_NK.cpu().numpy(), theta_cv_NK.cpu().numpy())

        def _stage(start: int, end: int) -> "torch.Tensor":
            return self._to(dense_rows(X, start, end))

        def _compute(X_t: "torch.Tensor") -> "tuple[torch.Tensor, torch.Tensor]":
            return self._theta_fn(X_t, phi_t, control.max_iter, control.tol, control.alpha)

        def _fetch(out: "tuple[torch.Tensor, torch.Tensor]") -> tuple[np.ndarray, np.ndarray]:
            theta_NK, theta_cv_NK = out
            return (theta_NK.cpu().numpy(), theta_cv_NK.cpu().numpy())

        pieces = _run_pipelined(_stage, _compute, _fetch, list(_chunk_bounds(N, chunk_size)))
        return cast(
            "tuple[np.ndarray, np.ndarray]",
            _combine_chunk_outputs(pieces, ("concat", "concat")),
        )

    @torch.inference_mode()
    def run_all_theta_only_tumor(
        self,
        mixture: np.ndarray,
        psi_mal: np.ndarray,
        psi_env: np.ndarray,
        options: InferenceOptions,
        n_jobs: int = 1,
        progress: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Batched tumor-mode final theta pass, chunked over N."""
        control = SimpleNamespace(**self.normalize_options(options))
        N, G = mixture.shape
        psi_env_t = self._to(psi_env)
        env_has_mass = psi_env_t.amax(dim=0) > 0
        env_all_pos = bool(env_has_mass.all())

        itemsize = torch.finfo(self.dtype).bits // 8
        # Both the factored Triton kernel (N >= 500) and factored GEMM tumor
        # step read (psi_mal, psi_env) directly without building (n, K, G).
        chunk_size = _static_chunk_size(control.chunk_size, self.device, N, 5.0 * G * itemsize)
        use_cached_X = chunk_size >= N and isinstance(mixture, np.ndarray)

        def _run_chunk(start: int, end: int) -> tuple[np.ndarray, np.ndarray]:
            X_t = (
                self._to_cached(mixture, "X")
                if use_cached_X
                else self._to(dense_rows(mixture, start, end))
            )
            psi_mal_t = self._to(psi_mal[start:end])
            if not env_all_pos:
                nonzero = (psi_mal_t > 0) | env_has_mass
                X_t = torch.where(nonzero, X_t, 0.0)
            theta_NK, theta_cv_NK = self._theta_tumor_fn(
                X_t,
                psi_mal_t,
                psi_env_t,
                control.max_iter,
                control.tol,
                control.alpha,
                use_triton=self._use_triton,
            )
            return (
                theta_NK.cpu().numpy().astype(np.float64),
                theta_cv_NK.cpu().numpy().astype(np.float64),
            )

        pieces = [_run_chunk(start, end) for start, end in _chunk_bounds(N, chunk_size)]
        return cast(
            "tuple[np.ndarray, np.ndarray]",
            _combine_chunk_outputs(pieces, ("concat", "concat")),
        )

    @torch.inference_mode()
    def run_all_joint_conditional(
        self,
        X: np.ndarray,
        phi: np.ndarray,
        options: InferenceOptions,
        theta_fixed: np.ndarray,
        fixed_mask: np.ndarray,
        n_jobs: int = 1,
        progress: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        control = SimpleNamespace(**self.normalize_options(options))
        X_t = self._to_cached(X, "X")
        phi_t = self._to(phi)
        theta_fixed_t = self._to_cached(theta_fixed, "theta_fixed")
        fixed_mask_t = torch.as_tensor(fixed_mask, dtype=torch.bool, device=self.device)
        Z_NGK, theta_NK, theta_cv_NK, elbo = self._conditional_fn(
            X_t,
            phi_t,
            theta_fixed_t,
            fixed_mask_t,
            control.max_iter,
            control.tol,
            control.alpha,
            use_triton=self._use_triton,
            use_cuda_ext=self._use_cuda_ext,
        )
        return (
            Z_NGK.cpu().numpy().astype(np.float64),
            theta_NK.cpu().numpy().astype(np.float64),
            theta_cv_NK.cpu().numpy().astype(np.float64),
            elbo,
        )

    @torch.inference_mode()
    def run_all_joint_conditional_stats(
        self,
        X: np.ndarray,
        phi: np.ndarray,
        options: InferenceOptions,
        theta_fixed: np.ndarray,
        fixed_mask: np.ndarray,
        n_jobs: int = 1,
        progress: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Conditional E-step returning ``Z_gt`` ``(G, K)`` on device without ``(N, G, K)``."""
        control = SimpleNamespace(**self.normalize_options(options))
        N, G = X.shape
        K = phi.shape[0]
        phi_t = self._to(phi)
        fixed_mask_t = torch.as_tensor(fixed_mask, dtype=torch.bool, device=self.device)
        itemsize = torch.finfo(self.dtype).bits // 8
        chunk_size = _static_chunk_size(control.chunk_size, self.device, N, 5.0 * G * itemsize)
        if chunk_size >= N:
            X_t = self._to_cached(X, "X")
            theta_fixed_t = self._to_cached(theta_fixed, "theta_fixed")
            Z_gt, theta_NK, theta_cv_NK, elbo = self._conditional_fn(
                X_t,
                phi_t,
                theta_fixed_t,
                fixed_mask_t,
                control.max_iter,
                control.tol,
                control.alpha,
                z_gt_only=True,
                use_triton=self._use_triton,
                use_cuda_ext=self._use_cuda_ext,
            )
            return (
                Z_gt.cpu().numpy().astype(np.float64),
                theta_NK.cpu().numpy().astype(np.float64),
                theta_cv_NK.cpu().numpy().astype(np.float64),
                elbo,
            )

        Z_gt_out = np.zeros((G, K), dtype=np.float64)
        theta_out = np.empty((N, K), dtype=np.float64)
        cv_out = np.empty((N, K), dtype=np.float64)
        elbo_total = 0.0
        for start, end in _chunk_bounds(N, chunk_size):
            X_t = self._to(dense_rows(X, start, end))
            theta_fixed_t = self._to(theta_fixed[start:end])
            Z_gt_c, theta_c, cv_c, elbo_c = self._conditional_fn(
                X_t,
                phi_t,
                theta_fixed_t,
                fixed_mask_t,
                control.max_iter,
                control.tol,
                control.alpha,
                z_gt_only=True,
                use_triton=self._use_triton,
                use_cuda_ext=self._use_cuda_ext,
            )
            Z_gt_out += Z_gt_c.cpu().numpy().astype(np.float64)
            theta_out[start:end] = theta_c.cpu().numpy()
            cv_out[start:end] = cv_c.cpu().numpy()
            elbo_total += elbo_c
        return Z_gt_out, theta_out, cv_out, elbo_total
