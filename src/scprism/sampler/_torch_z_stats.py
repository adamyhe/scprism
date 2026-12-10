"""Posterior expected-count (``Z``) statistics on the device.

Split out of ``torch_backend.py``. Grouped by what they produce rather than by
which backend calls them: everything here turns ``(X, phi, theta)`` into either
the full ``(N, G, T)`` block or -- far more usefully at spatial scale -- the
reduced ``Z_gt`` statistics the M-step actually reads.

``torch_backend`` re-exports these, so import sites (including
``run_prism._expected_z_stats``) are unchanged.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import numpy as np

from ._torch_chunking import _auto_chunk_size, _chunk_bounds
from ._torch_device import _denom_floor
from ._torch_optional import _TORCH_AVAILABLE, torch
from .protocol import dense_rows

if _TORCH_AVAILABLE:
    def _deterministic_z_ngk(
        phi_T: "torch.Tensor",  # (G, K) shared, or (N, G, K) per-sample
        theta: "torch.Tensor",  # (N, K)
        X: "torch.Tensor",  # (N, G)
    ) -> "torch.Tensor":
        """Expected allocations ``Z[n, g, k]``, in as few passes over (N, G, K)
        as eager Torch allows.

        The definition is
        ``Z[n, g, k] = X[n, g] * phi[k, g] * theta[n, k] / sum_k' phi[k', g] * theta[n, k']``.
        Written literally, the denominator is a reduction over a materialized
        ``(N, G, K)`` product, which costs three passes over the largest tensor
        in the whole pipeline (write the product, read it to reduce, then
        read-modify-write to divide and rescale). But ``theta[n, k]`` doesn't
        depend on ``g``, so that denominator is exactly ``theta @ phi`` — the
        same GEMM the fixed-point loop above already runs every iteration,
        costing ``(N, G)`` instead of ``(N, G, K)``. Folding ``X`` into it as
        well leaves one ``(N, G)`` scale factor and two passes over ``(N, G, K)``.

        Measured on MPS at the 169-sample GBM cell-state scale (G=16,145,
        K=73, float32): 112 ms -> 73 ms. Torch CPU float64 at N=60: 53 ms ->
        37 ms. Agreement with the reduction form is at rounding level
        (1.6e-14 absolute on float64 values up to 18; 1.5e-5 on float32,
        i.e. ~4e-7 relative).

        A single fused kernel would need just one pass, which is available via
        ``compile=True``.
        """
        if phi_T.ndim == 2:
            denom = torch.matmul(theta, phi_T.transpose(-2, -1))  # (N, G)
        else:
            denom = torch.matmul(theta.unsqueeze(1), phi_T.transpose(-2, -1)).squeeze(1)
        # Runs once, so the explicit guard is affordable here; the iterative
        # paths use ``_mask_zero_mass_genes`` instead. See ``_zero_mass_genes``
        # for why a bare clamp is not enough on float32.
        scale = torch.where(
            denom > 0, X / denom.clamp(min=_denom_floor(X.dtype)), 0.0
        )
        # Broadcasts for both phi_T shapes: (G, K) aligns against the trailing
        # two dims of (N, 1, K), and (N, G, K) is already per-sample.
        Z_NGK = phi_T * theta.unsqueeze(1)
        Z_NGK.mul_(scale.unsqueeze(2))
        return Z_NGK

    @torch.inference_mode()
    def _merged_z_device_chunks(
        X: np.ndarray,  # (N, G) host counts
        phi_gk: np.ndarray,  # (G, K), the reference this method allocates against
        theta_NK: np.ndarray,  # (N, K) host, as returned by run_all_theta_only
        state_order: np.ndarray,  # (K,) from joint_post.merge_plan
        type_start: np.ndarray,  # (T + 1,) from joint_post.merge_plan
        device: "torch.device",
        dtype: "torch.dtype",
        chunk_size: "int | None" = None,
    ) -> "Iterator[tuple[int, int, torch.Tensor]]":
        """Yield ``(start, end, Z_t)`` per chunk, ``Z_t`` type-major on device.

        Shared by ``_expected_z_merged_torch``, which copies each chunk out,
        and ``_expected_z_stats_torch``, which reduces it instead. Everything
        expensive -- the per-type reference gather and the chunk sizing -- is
        set up once here so the two cannot drift apart.

        Same formula and same output as the Numba kernel; the reason to have a
        second implementation is that the Numba one cannot use threads here.
        ``_allocation._parallel_is_safe`` forces it serial in any process that
        has imported PyTorch -- two OpenMP runtimes in one process segfault --
        and a Torch backend is by definition such a process. Measured at the
        169-sample GBM scale (G=16,145, K=73, T=6): 213 ms for the serial host
        kernel against 44 ms on MPS and 42 ms on Torch CPU here, both including
        the copy back and the widening to float64. Against a *parallel* host
        build (44 ms) it is a wash, so this exists for the configuration that
        cannot have one.

        Summing per cell type is what keeps the (N, G, K) block from ever being
        allocated, and it costs nothing extra: one GEMM per type,
        ``theta[:, states] @ phi[:, states].T``, totals the same ``N*G*K``
        multiply-adds the denominator alone would, so the denominator comes out
        as the running sum of those GEMMs rather than a separate reduction.
        """
        N, G = X.shape
        n_types = int(type_start.shape[0]) - 1
        order = np.asarray(state_order, dtype=np.int64)
        starts = np.asarray(type_start, dtype=np.int64)
        phi_t = torch.as_tensor(np.ascontiguousarray(phi_gk), dtype=dtype, device=device)
        # Each type's slice of the reference, gathered once and reused across
        # chunks: (K_t, G) so the per-chunk GEMM is (n, K_t) @ (K_t, G).
        type_idx = [
            torch.as_tensor(order[starts[t] : starts[t + 1]], dtype=torch.long, device=device)
            for t in range(n_types)
        ]
        phi_by_type = [phi_t[:, idx].transpose(0, 1).contiguous() for idx in type_idx]
        del phi_t
        floor = _denom_floor(dtype)
        itemsize = torch.finfo(dtype).bits // 8
        # Per sample: the (G, T) output, one (G,) GEMM result, and the (G,)
        # denominator and scale.
        bytes_per_sample = float(G * (n_types + 3)) * itemsize
        if chunk_size is None:
            chunk_size = _auto_chunk_size(device, N, bytes_per_sample)

        for start, end in _chunk_bounds(N, chunk_size):
            X_t = torch.as_tensor(dense_rows(X, start, end), dtype=dtype, device=device)
            theta_t = torch.as_tensor(theta_NK[start:end], dtype=dtype, device=device)
            # Type-major, so each GEMM writes a contiguous plane and the
            # transpose to the caller's (n, G, T) happens on the host. Writing
            # (n, G, T) directly instead makes every GEMM a stride-T scatter:
            # measured 36.9 ms against 27.2 ms here at the GBM scale on MPS,
            # host transpose included.
            Z_t = torch.empty((n_types, end - start, G), dtype=dtype, device=device)
            denom = torch.zeros((end - start, G), dtype=dtype, device=device)
            for t, idx in enumerate(type_idx):
                torch.matmul(theta_t[:, idx], phi_by_type[t], out=Z_t[t])
                denom += Z_t[t]
            # Genes with no reference mass give denom == 0; see _zero_mass_genes
            # for why clamping alone does not reproduce the Numba kernel's 0
            # there on float32.
            zero_denom = denom <= 0
            denom.clamp_(min=floor)
            scale = torch.div(X_t, denom, out=denom)
            scale.masked_fill_(zero_denom, 0.0)
            Z_t.mul_(scale)
            yield start, end, Z_t

    @torch.inference_mode()
    def _expected_z_merged_torch(
        X: np.ndarray,
        phi_gk: np.ndarray,
        theta_NK: np.ndarray,
        state_order: np.ndarray,
        type_start: np.ndarray,
        device: "torch.device",
        dtype: "torch.dtype",
        chunk_size: "int | None" = None,
    ) -> np.ndarray:
        """``_allocation.expected_z_merged`` on the device: (N, G, T) float64."""
        N, G = X.shape
        n_types = int(type_start.shape[0]) - 1
        out = np.empty((N, G, n_types), dtype=np.float64)
        for start, end, Z_t in _merged_z_device_chunks(
            X, phi_gk, theta_NK, state_order, type_start, device, dtype, chunk_size
        ):
            # Assigning into the float64 destination widens during the copy,
            # instead of allocating a second host block for an .astype().
            out[start:end] = Z_t.cpu().numpy().transpose(1, 2, 0)
        return out

    @torch.inference_mode()
    def _expected_z_stats_torch(
        X: np.ndarray,
        phi_gk: np.ndarray,
        theta_NK: np.ndarray,
        state_order: np.ndarray,
        type_start: np.ndarray,
        device: "torch.device",
        dtype: "torch.dtype",
        mal_idx: int = -1,
        chunk_size: "int | None" = None,
        *,
        X_t_cached: "torch.Tensor | None" = None,
        stage_fn: "Any | None" = None,
    ) -> "tuple[np.ndarray, np.ndarray | None]":
        """``_allocation.expected_z_stats`` on the device, in factored two-GEMM form.

        Uses ``Z_gt[g, t] = sum_{k in t} phi[k, g] * (Y.T @ theta)[g, k]`` with
        ``Y = X / (theta @ phi)``, so neither ``(N, G, K)`` nor ``(T, n, G)``
        ever exists on the device: per-sample VRAM drops from ``(T + 3) * G`` to
        ``3 * G`` (or ``4 * G`` with ``mal_idx >= 0``), allowing larger chunks
        and eliminating ``T`` separate per-type GEMMs.
        """
        N, G = X.shape
        n_types = int(type_start.shape[0]) - 1
        order = np.asarray(state_order, dtype=np.int64)
        starts = np.asarray(type_start, dtype=np.int64)
        to_dev = stage_fn if stage_fn is not None else (
            lambda arr: torch.as_tensor(np.ascontiguousarray(arr), dtype=dtype, device=device)
        )
        phi_gk_t = to_dev(phi_gk)
        phi_kg = phi_gk_t.t().contiguous()  # (K, G)
        del phi_gk_t
        K = int(phi_kg.shape[0])
        type_idx = [
            torch.as_tensor(order[starts[t] : starts[t + 1]], dtype=torch.long, device=device)
            for t in range(n_types)
        ]
        mal_states = type_idx[mal_idx] if mal_idx >= 0 else None
        phi_mal_kg = phi_kg[mal_states].contiguous() if mal_states is not None else None

        floor = _denom_floor(dtype)
        itemsize = torch.finfo(dtype).bits // 8
        bytes_per_sample = float(G * (3 if mal_idx >= 0 else 2)) * itemsize
        if chunk_size is None:
            chunk_size = _auto_chunk_size(device, N, bytes_per_sample)

        # Accumulate W = sum_n Y_n^T @ theta_n in float64 across chunks (MPS has
        # no float64, so accumulate in device dtype there and widen on host).
        acc_dtype = dtype if device.type == "mps" else torch.float64
        W_gk = torch.zeros((G, K), dtype=acc_dtype, device=device)
        Z_ng_mal = np.empty((N, G), dtype=np.float64) if mal_idx >= 0 else None
        use_cached_X = (
            X_t_cached is not None
            and X_t_cached.shape == (N, G)
            and X_t_cached.device == device
            and X_t_cached.dtype == dtype
        )

        for start, end in _chunk_bounds(N, chunk_size):
            X_t = X_t_cached[start:end] if use_cached_X else to_dev(dense_rows(X, start, end))
            theta_t = torch.as_tensor(theta_NK[start:end], dtype=dtype, device=device)
            denom = torch.matmul(theta_t, phi_kg)  # (n, G)
            zero_denom = denom <= 0
            denom.clamp_(min=floor)
            scale = torch.div(X_t, denom, out=denom)
            scale.masked_fill_(zero_denom, 0.0)
            del zero_denom
            if not use_cached_X:
                del X_t
            W_gk.add_(torch.matmul(scale.t(), theta_t))
            if Z_ng_mal is not None and mal_states is not None and phi_mal_kg is not None:
                mal_num = torch.matmul(theta_t[:, mal_states], phi_mal_kg)
                mal_num.mul_(scale)
                Z_ng_mal[start:end] = mal_num.cpu().numpy()
                del mal_num
            del scale

        W_gk_cpu = W_gk.cpu().numpy().astype(np.float64, copy=False)
        Z_gk = W_gk_cpu * np.asarray(phi_gk, dtype=np.float64)
        Z_gt = np.empty((G, n_types), dtype=np.float64)
        for t in range(n_types):
            Z_gt[:, t] = Z_gk[:, order[starts[t] : starts[t + 1]]].sum(axis=1)
        return Z_gt, Z_ng_mal

