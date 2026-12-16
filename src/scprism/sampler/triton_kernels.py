"""Hand-tuned Triton kernels for the per-sample-phi batched skinny matvec.

``TorchInstaPrismBackend``'s tumor-mode inference
(``run_all_theta_only_tumor``) runs a per-sample reference ``phi`` of shape
``(N, K, G)`` through two batched matrix-vector products per EM iteration.
Because ``K`` (cell-type count, ~10-73) is small relative to ``G`` (thousands
to 18K+ genes), ``torch.matmul`` dispatches these to cuBLAS's generic
batched-GEMV kernels rather than real GEMM -- and since each
sample's ``phi`` genuinely differs, there's no cross-sample reuse a plain
GEMM reformulation (unlike the shared-``phi`` case) could recover. The
kernels here are hand-tuned for this specific "many independent skinny
GEMVs, batched" shape instead.

Triton requires CUDA compute capability >= 7.0 (Volta+) -- a real Triton
compiler-backend limitation, not a ``torch.compile``/Inductor artifact -- and
is only ever present on Linux/CUDA ``torch`` wheels. This module is
import-safe everywhere (macOS, CPU-only wheels, Pascal-era GPUs, Triton not
installed at all) via the ``_TRITON_AVAILABLE`` gate below, mirroring
``sampler/_warnings.py``'s numba-optional pattern. Callers MUST check
``triton_kernels_supported(device)`` (and ``triton_shape_supported(K)``)
before calling ``triton_denom_y``/``triton_z``/``triton_fused_z`` -- those
wrappers assume both checks have already passed and will raise ``NameError``
if Triton isn't importable at all.

``triton_fused_z`` is what production code (``torch_backend.py``) actually
calls -- it computes ``Z`` in one kernel launch without ever writing the
intermediate ``Y`` to global memory, faster than the two-launch
``triton_denom_y``/``triton_z`` composition. The two-kernel version is kept as
a correctness/performance reference the fused kernel is tested against.
"""

from __future__ import annotations

from ._torch_optional import torch

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except ImportError:
    _TRITON_AVAILABLE = False

_MIN_TRITON_CC = (7, 0)
# K is documented to be ~10-73 (cell-type counts) for every real caller of
# run_all_theta_only_tumor; this is a defensive cap on the single-tile K
# assumption below, not a tuning knob.
_MAX_TRITON_K = 1024
# _z_kernel/_fused_z_kernel use grid=(N,) -- one thread block per sample,
# looping over G internally -- betting on N alone for GPU occupancy. Measured
# on a real A100 (benchmark_tumor_final_theta.py --use-triton/--no-use-triton,
# G=16145, K=6): Triton loses to torch.matmul at N=100 (1.28x slower) but wins
# clearly by N=500 (1.86x faster) and above. Set at the smallest N with a
# confirmed win rather than extrapolating into the untested 100-500 gap.
_MIN_TRITON_N = 500


def triton_kernels_supported(device: torch.device) -> bool:
    """Whether it's safe to dispatch to the Triton batched-matvec kernels.

    Unlike ``_cuda_arch_supported``'s fail-open convention in
    ``torch_backend.py`` (scoped to one known ROCm-naming edge case), this
    fails CLOSED on any detection error: an old GPU isn't something a user
    can ``pip install`` their way out of, so silently assuming compatibility
    here risks a hard Triton compiler crash instead of a graceful
    ``torch.matmul`` fallback.
    """
    if not _TRITON_AVAILABLE or device.type != "cuda":
        return False
    try:
        major, minor = torch.cuda.get_device_capability(device)
    except Exception:
        return False
    return (major, minor) >= _MIN_TRITON_CC


def triton_shape_supported(k: int) -> bool:
    """Whether ``K`` fits this module's single-tile-over-K assumption."""
    return 0 < k <= _MAX_TRITON_K


def triton_batch_size_supported(n: int) -> bool:
    """Whether ``N`` is large enough for the Triton kernels to actually win.

    A performance gate, not a correctness one -- below ``_MIN_TRITON_N`` the
    matmul path is faster, not unsafe, so this exists purely to keep
    ``use_triton=True`` from regressing typical bulk-scale (small-N)
    deconvolution while still winning at the larger N spatial/ST workloads
    profile at.
    """
    return n >= _MIN_TRITON_N


if _TRITON_AVAILABLE:

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_G": 128}, num_warps=2),
            triton.Config({"BLOCK_G": 256}, num_warps=4),
            triton.Config({"BLOCK_G": 512}, num_warps=4),
            triton.Config({"BLOCK_G": 1024}, num_warps=8),
            triton.Config({"BLOCK_G": 2048}, num_warps=8),
        ],
        key=["G", "K"],
    )
    @triton.jit
    def _denom_y_kernel(
        phi_ptr,
        theta_ptr,
        x_ptr,
        y_ptr,
        K,
        G,
        stride_phi_n,
        stride_phi_k,
        stride_phi_g,
        stride_theta_n,
        stride_theta_k,
        stride_x_n,
        stride_x_g,
        stride_y_n,
        stride_y_g,
        eps,
        BLOCK_K: tl.constexpr,
        BLOCK_G: tl.constexpr,
    ):
        """denom[n,g] = sum_k phi[n,k,g] * theta[n,k]; y[n,g] = x[n,g] / max(denom, eps).

        Grid is (N, cdiv(G, BLOCK_G)); the whole K dimension is a single
        tile (BLOCK_K = next_power_of_2(K), see triton_shape_supported) held
        in registers per program, since K is always small. Fusing the
        elementwise divide/clamp here avoids a separate kernel launch and
        round-trip of the (N, G) denom tensor through global memory.
        """
        pid_n = tl.program_id(0)
        pid_g = tl.program_id(1)
        g_offsets = pid_g * BLOCK_G + tl.arange(0, BLOCK_G)
        g_mask = g_offsets < G
        k_offsets = tl.arange(0, BLOCK_K)
        k_mask = k_offsets < K

        theta = tl.load(
            theta_ptr + pid_n * stride_theta_n + k_offsets * stride_theta_k,
            mask=k_mask,
            other=0.0,
        )
        phi_ptrs = (
            phi_ptr
            + pid_n * stride_phi_n
            + k_offsets[:, None] * stride_phi_k
            + g_offsets[None, :] * stride_phi_g
        )
        phi_tile = tl.load(phi_ptrs, mask=k_mask[:, None] & g_mask[None, :], other=0.0)

        denom = tl.sum(phi_tile * theta[:, None], axis=0)
        x = tl.load(x_ptr + pid_n * stride_x_n + g_offsets * stride_x_g, mask=g_mask, other=0.0)
        y = x / tl.maximum(denom, eps)
        tl.store(y_ptr + pid_n * stride_y_n + g_offsets * stride_y_g, y, mask=g_mask)

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_G": 512}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_G": 1024}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_G": 2048}, num_warps=8, num_stages=3),
            triton.Config({"BLOCK_G": 4096}, num_warps=8, num_stages=3),
        ],
        key=["G", "K"],
    )
    @triton.jit
    def _z_kernel(
        y_ptr,
        phi_ptr,
        z_ptr,
        K,
        G,
        stride_y_n,
        stride_y_g,
        stride_phi_n,
        stride_phi_k,
        stride_phi_g,
        stride_z_n,
        stride_z_k,
        BLOCK_K: tl.constexpr,
        BLOCK_G: tl.constexpr,
    ):
        """z[n,k] = sum_g y[n,g] * phi[n,k,g].

        Grid is (N,) -- one program per sample, looping over G internally in
        BLOCK_G-sized chunks and accumulating a (BLOCK_K,) vector in
        registers. K is small enough to be a single tile; N supplies all the
        grid-level parallelism. Accumulates in float32, matching the only
        dtype this kernel is ever dispatched with (see torch_backend.py's
        dtype convention: CUDA devices -- the only devices Triton runs on --
        always use float32 unless a caller explicitly overrides dtype).
        """
        pid_n = tl.program_id(0)
        k_offsets = tl.arange(0, BLOCK_K)
        k_mask = k_offsets < K
        acc = tl.zeros((BLOCK_K,), dtype=tl.float32)
        for g_start in range(0, G, BLOCK_G):
            g_offsets = g_start + tl.arange(0, BLOCK_G)
            g_mask = g_offsets < G
            y = tl.load(y_ptr + pid_n * stride_y_n + g_offsets * stride_y_g, mask=g_mask, other=0.0)
            phi_ptrs = (
                phi_ptr
                + pid_n * stride_phi_n
                + k_offsets[:, None] * stride_phi_k
                + g_offsets[None, :] * stride_phi_g
            )
            phi_tile = tl.load(phi_ptrs, mask=k_mask[:, None] & g_mask[None, :], other=0.0)
            acc += tl.sum(phi_tile * y[None, :], axis=1)
        tl.store(z_ptr + pid_n * stride_z_n + k_offsets * stride_z_k, acc, mask=k_mask)

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_G": 512}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_G": 1024}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_G": 2048}, num_warps=8, num_stages=3),
            triton.Config({"BLOCK_G": 4096}, num_warps=8, num_stages=3),
        ],
        key=["G", "K"],
    )
    @triton.jit
    def _fused_z_kernel(
        phi_ptr,
        theta_ptr,
        x_ptr,
        z_ptr,
        K,
        G,
        stride_phi_n,
        stride_phi_k,
        stride_phi_g,
        stride_theta_n,
        stride_theta_k,
        stride_x_n,
        stride_x_g,
        stride_z_n,
        stride_z_k,
        eps,
        BLOCK_K: tl.constexpr,
        BLOCK_G: tl.constexpr,
    ):
        """z[n,k] = sum_g (x[n,g] / max(sum_k' phi[n,k',g]*theta[n,k'], eps)) * phi[n,k,g].

        The single-pass fusion of _denom_y_kernel + _z_kernel: each program
        owns one sample and, per BLOCK_G-sized chunk of G, computes denom and
        y locally and immediately folds y's contribution into the running Z
        accumulator -- y is never written to (or read back from) global
        memory at all, unlike calling triton_denom_y then triton_z. Each
        phi tile is loaded once per chunk (for the denom contraction) and
        reused directly for the Z contraction in the same iteration, instead
        of being re-read from global memory a second time by a separate
        kernel launch.
        """
        pid_n = tl.program_id(0)
        k_offsets = tl.arange(0, BLOCK_K)
        k_mask = k_offsets < K
        theta = tl.load(
            theta_ptr + pid_n * stride_theta_n + k_offsets * stride_theta_k,
            mask=k_mask,
            other=0.0,
        )
        acc = tl.zeros((BLOCK_K,), dtype=tl.float32)
        for g_start in range(0, G, BLOCK_G):
            g_offsets = g_start + tl.arange(0, BLOCK_G)
            g_mask = g_offsets < G
            phi_ptrs = (
                phi_ptr
                + pid_n * stride_phi_n
                + k_offsets[:, None] * stride_phi_k
                + g_offsets[None, :] * stride_phi_g
            )
            phi_tile = tl.load(phi_ptrs, mask=k_mask[:, None] & g_mask[None, :], other=0.0)
            denom = tl.sum(phi_tile * theta[:, None], axis=0)
            x = tl.load(x_ptr + pid_n * stride_x_n + g_offsets * stride_x_g, mask=g_mask, other=0.0)
            y = x / tl.maximum(denom, eps)
            acc += tl.sum(phi_tile * y[None, :], axis=1)
        tl.store(z_ptr + pid_n * stride_z_n + k_offsets * stride_z_k, acc, mask=k_mask)

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_G": 128}, num_warps=2),
            triton.Config({"BLOCK_G": 256}, num_warps=4),
            triton.Config({"BLOCK_G": 512}, num_warps=4),
            triton.Config({"BLOCK_G": 1024}, num_warps=8),
            triton.Config({"BLOCK_G": 2048}, num_warps=8),
        ],
        key=["G", "K_env"],
    )
    @triton.jit
    def _fused_z_tumor_kernel(
        psi_mal_ptr,  # (N, G)
        psi_env_ptr,  # (K_env, G) shared
        offset_ptr,  # (N,) per-sample InstaPrism positive offset
        theta_ptr,  # (N, K_env + 1)
        x_ptr,  # (N, G)
        z_ptr,  # (N, K_env + 1)
        K_env,
        G,
        stride_mal_n,
        stride_mal_g,
        stride_env_k,
        stride_env_g,
        stride_theta_n,
        stride_theta_k,
        stride_x_n,
        stride_x_g,
        stride_z_n,
        stride_z_k,
        eps,
        BLOCK_K_ENV: tl.constexpr,
        BLOCK_G: tl.constexpr,
    ):
        """Factored tumor-mode fused Z kernel: avoids materializing ``(N, K, G)`` ``phi``.

        Row 0 of sample ``n``'s reference is ``psi_mal[n, g] + offset[n]``;
        rows ``1..K_env`` are the shared ``psi_env[k, g] + offset[n]`` (which
        stay resident in L2 across samples instead of streaming N copies).
        """
        pid_n = tl.program_id(0)
        off_n = tl.load(offset_ptr + pid_n)
        th_mal = tl.load(theta_ptr + pid_n * stride_theta_n)
        k_offsets = tl.arange(0, BLOCK_K_ENV)
        k_mask = k_offsets < K_env
        th_env = tl.load(
            theta_ptr + pid_n * stride_theta_n + (k_offsets + 1) * stride_theta_k,
            mask=k_mask,
            other=0.0,
        )
        acc_mal = 0.0
        acc_env = tl.zeros((BLOCK_K_ENV,), dtype=tl.float32)
        for g_start in range(0, G, BLOCK_G):
            g_offsets = g_start + tl.arange(0, BLOCK_G)
            g_mask = g_offsets < G
            mal_g = tl.load(
                psi_mal_ptr + pid_n * stride_mal_n + g_offsets * stride_mal_g,
                mask=g_mask,
                other=0.0,
            )
            mal_g = tl.where(g_mask, mal_g + off_n, 0.0)
            env_ptrs = (
                psi_env_ptr
                + k_offsets[:, None] * stride_env_k
                + g_offsets[None, :] * stride_env_g
            )
            valid_kg = k_mask[:, None] & g_mask[None, :]
            env_tile = tl.load(env_ptrs, mask=valid_kg, other=0.0)
            env_tile = tl.where(valid_kg, env_tile + off_n, 0.0)
            denom = mal_g * th_mal + tl.sum(env_tile * th_env[:, None], axis=0)
            x = tl.load(
                x_ptr + pid_n * stride_x_n + g_offsets * stride_x_g,
                mask=g_mask,
                other=0.0,
            )
            y = x / tl.maximum(denom, eps)
            acc_mal += tl.sum(mal_g * y, axis=0)
            acc_env += tl.sum(env_tile * y[None, :], axis=1)
        tl.store(z_ptr + pid_n * stride_z_n, acc_mal)
        tl.store(
            z_ptr + pid_n * stride_z_n + (k_offsets + 1) * stride_z_k,
            acc_env,
            mask=k_mask,
        )

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_G": 128}, num_warps=2, num_stages=2),
            triton.Config({"BLOCK_G": 256}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_G": 512}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_G": 1024}, num_warps=8, num_stages=2),
            triton.Config({"BLOCK_G": 2048}, num_warps=8, num_stages=3),
        ],
        key=["G", "K_env"],
    )
    @triton.jit
    def _fused_tumor_fixed_point_kernel(
        psi_mal_ptr,  # (N, G)
        psi_env_ptr,  # (K_env, G) shared
        offset_ptr,  # (N,) per-sample InstaPrism positive offset
        x_ptr,  # (N, G)
        theta_out_ptr,  # (N, K_env + 1)
        K_env,
        G,
        stride_mal_n,
        stride_mal_g,
        stride_env_k,
        stride_env_g,
        stride_x_n,
        stride_x_g,
        stride_th_n,
        stride_th_k,
        max_iter,
        tol,
        eps,
        CHECK_TOL: tl.constexpr,
        BLOCK_K_ENV: tl.constexpr,
        BLOCK_G: tl.constexpr,
    ):
        """Single-launch persistent tumor-mode InstaPrism fixed-point solver.

        Runs the full EM loop for sample ``n`` in one CTA with ``theta`` held in
        registers and per-sample early convergence (``CHECK_TOL=True``),
        eliminating per-iteration kernel launches and host syncs.
        """
        pid_n = tl.program_id(0).to(tl.int64)
        off_n = tl.load(offset_ptr + pid_n).to(tl.float32)
        k_offsets = tl.arange(0, BLOCK_K_ENV)
        k_mask = k_offsets < K_env
        inv_k = 1.0 / (K_env + 1)
        th_mal = inv_k
        th_env = tl.where(k_mask, inv_k, 0.0)

        mal_row = psi_mal_ptr + pid_n * stride_mal_n
        x_row = x_ptr + pid_n * stride_x_n

        if CHECK_TOL:
            it = 0
            active = 1
            while (it < max_iter) & (active != 0):
                acc_mal = 0.0
                acc_env = tl.zeros((BLOCK_K_ENV,), dtype=tl.float32)
                for g_start in range(0, G, BLOCK_G):
                    g_offsets = g_start + tl.arange(0, BLOCK_G)
                    g_mask = g_offsets < G
                    mal_g = tl.load(mal_row + g_offsets * stride_mal_g, mask=g_mask, other=0.0)
                    mal_g = tl.where(g_mask, mal_g + off_n, 0.0)
                    env_ptrs = (
                        psi_env_ptr
                        + k_offsets[:, None] * stride_env_k
                        + g_offsets[None, :] * stride_env_g
                    )
                    valid_kg = k_mask[:, None] & g_mask[None, :]
                    env_tile = tl.load(env_ptrs, mask=valid_kg, other=0.0)
                    env_tile = tl.where(valid_kg, env_tile + off_n, 0.0)
                    denom = mal_g * th_mal + tl.sum(env_tile * th_env[:, None], axis=0)
                    x = tl.load(x_row + g_offsets * stride_x_g, mask=g_mask, other=0.0)
                    y = x / tl.maximum(denom, eps)
                    acc_mal += tl.sum(mal_g * y, axis=0)
                    acc_env += tl.sum(env_tile * y[None, :], axis=1)
                eta_mal = th_mal * acc_mal
                eta_env = th_env * acc_env
                eta_sum = tl.maximum(eta_mal + tl.sum(eta_env, axis=0), eps)
                new_mal = eta_mal / eta_sum
                new_env = tl.where(k_mask, eta_env / eta_sum, 0.0)
                diff_mal = tl.abs(new_mal - th_mal)
                diff_env = tl.max(tl.abs(new_env - th_env), axis=0)
                if tl.maximum(diff_mal, diff_env) < tol:
                    active = 0
                th_mal = new_mal
                th_env = new_env
                it += 1
        else:
            for _ in range(max_iter):
                acc_mal = 0.0
                acc_env = tl.zeros((BLOCK_K_ENV,), dtype=tl.float32)
                for g_start in range(0, G, BLOCK_G):
                    g_offsets = g_start + tl.arange(0, BLOCK_G)
                    g_mask = g_offsets < G
                    mal_g = tl.load(mal_row + g_offsets * stride_mal_g, mask=g_mask, other=0.0)
                    mal_g = tl.where(g_mask, mal_g + off_n, 0.0)
                    env_ptrs = (
                        psi_env_ptr
                        + k_offsets[:, None] * stride_env_k
                        + g_offsets[None, :] * stride_env_g
                    )
                    valid_kg = k_mask[:, None] & g_mask[None, :]
                    env_tile = tl.load(env_ptrs, mask=valid_kg, other=0.0)
                    env_tile = tl.where(valid_kg, env_tile + off_n, 0.0)
                    denom = mal_g * th_mal + tl.sum(env_tile * th_env[:, None], axis=0)
                    x = tl.load(x_row + g_offsets * stride_x_g, mask=g_mask, other=0.0)
                    y = x / tl.maximum(denom, eps)
                    acc_mal += tl.sum(mal_g * y, axis=0)
                    acc_env += tl.sum(env_tile * y[None, :], axis=1)
                eta_mal = th_mal * acc_mal
                eta_env = th_env * acc_env
                eta_sum = tl.maximum(eta_mal + tl.sum(eta_env, axis=0), eps)
                th_mal = eta_mal / eta_sum
                th_env = tl.where(k_mask, eta_env / eta_sum, 0.0)

        tl.store(theta_out_ptr + pid_n * stride_th_n, th_mal)
        tl.store(
            theta_out_ptr + pid_n * stride_th_n + (k_offsets + 1) * stride_th_k,
            th_env,
            mask=k_mask,
        )

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_G": 128}, num_warps=2, num_stages=2),
            triton.Config({"BLOCK_G": 256}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_G": 512}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_G": 1024}, num_warps=8, num_stages=2),
            triton.Config({"BLOCK_G": 2048}, num_warps=8, num_stages=3),
        ],
        key=["G", "K_free"],
    )
    @triton.jit
    def _fused_conditional_fixed_point_kernel(
        phi_free_ptr,  # (K_free, G)
        denom_fix_ptr,  # (N, G)
        x_ptr,  # (N, G)
        tau_ptr,  # (N,)
        theta_out_ptr,  # (N, K_free)
        K_free,
        G,
        stride_pf_k,
        stride_pf_g,
        stride_df_n,
        stride_df_g,
        stride_x_n,
        stride_x_g,
        stride_th_n,
        stride_th_k,
        max_iter,
        tol,
        eps,
        CHECK_TOL: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_G: tl.constexpr,
    ):
        """Single-launch persistent conditional fixed-point solver (tumor embedding E-step)."""
        pid_n = tl.program_id(0).to(tl.int64)
        k_offsets = tl.arange(0, BLOCK_K)
        k_mask = k_offsets < K_free
        tau_n = tl.load(tau_ptr + pid_n).to(tl.float32)
        if tau_n <= 0.0:
            tl.store(
                theta_out_ptr + pid_n * stride_th_n + k_offsets * stride_th_k,
                tl.zeros((BLOCK_K,), dtype=tl.float32),
                mask=k_mask,
            )
            return

        th = tl.where(k_mask, tau_n / K_free, 0.0)
        df_row = denom_fix_ptr + pid_n * stride_df_n
        x_row = x_ptr + pid_n * stride_x_n

        if CHECK_TOL:
            it = 0
            active = 1
            while (it < max_iter) & (active != 0):
                acc = tl.zeros((BLOCK_K,), dtype=tl.float32)
                for g_start in range(0, G, BLOCK_G):
                    g_offsets = g_start + tl.arange(0, BLOCK_G)
                    g_mask = g_offsets < G
                    df = tl.load(df_row + g_offsets * stride_df_g, mask=g_mask, other=0.0)
                    pf = tl.load(
                        phi_free_ptr
                        + k_offsets[:, None] * stride_pf_k
                        + g_offsets[None, :] * stride_pf_g,
                        mask=k_mask[:, None] & g_mask[None, :],
                        other=0.0,
                    )
                    denom = df + tl.sum(pf * th[:, None], axis=0)
                    x = tl.load(x_row + g_offsets * stride_x_g, mask=g_mask, other=0.0)
                    y = x / tl.maximum(denom, eps)
                    acc += tl.sum(pf * y[None, :], axis=1)
                eta = th * acc
                eta_sum = tl.maximum(tl.sum(eta, axis=0), eps)
                new_th = tl.where(k_mask, tau_n * (eta / eta_sum), 0.0)
                if tl.max(tl.abs(new_th - th), axis=0) < tol:
                    active = 0
                th = new_th
                it += 1
        else:
            for _ in range(max_iter):
                acc = tl.zeros((BLOCK_K,), dtype=tl.float32)
                for g_start in range(0, G, BLOCK_G):
                    g_offsets = g_start + tl.arange(0, BLOCK_G)
                    g_mask = g_offsets < G
                    df = tl.load(df_row + g_offsets * stride_df_g, mask=g_mask, other=0.0)
                    pf = tl.load(
                        phi_free_ptr
                        + k_offsets[:, None] * stride_pf_k
                        + g_offsets[None, :] * stride_pf_g,
                        mask=k_mask[:, None] & g_mask[None, :],
                        other=0.0,
                    )
                    denom = df + tl.sum(pf * th[:, None], axis=0)
                    x = tl.load(x_row + g_offsets * stride_x_g, mask=g_mask, other=0.0)
                    y = x / tl.maximum(denom, eps)
                    acc += tl.sum(pf * y[None, :], axis=1)
                eta = th * acc
                eta_sum = tl.maximum(tl.sum(eta, axis=0), eps)
                th = tl.where(k_mask, tau_n * (eta / eta_sum), 0.0)

        tl.store(
            theta_out_ptr + pid_n * stride_th_n + k_offsets * stride_th_k,
            th,
            mask=k_mask,
        )


def triton_denom_y(
    phi: torch.Tensor, theta: torch.Tensor, x: torch.Tensor, eps: float = 1e-40
) -> torch.Tensor:
    """Fused ``denom = phi @ theta`` (contract over K) + ``Y = X / denom.clamp(min=eps)``.

    ``phi`` is ``(N, K, G)``, ``theta`` is ``(N, K)``, ``x`` is ``(N, G)``.
    Caller must have already verified ``triton_kernels_supported(device)``
    and ``triton_shape_supported(K)``, and must pass a contiguous ``phi``.
    Defined at module level (not inside the ``_TRITON_AVAILABLE`` guard) so
    the name always exists for ``torch_backend.py`` to import unconditionally;
    calling this without Triton installed raises ``NameError`` on
    ``_denom_y_kernel``/``triton``, which is fine since callers are required
    to check ``triton_kernels_supported`` first.
    """
    n, k, g = phi.shape
    y = torch.empty((n, g), device=phi.device, dtype=phi.dtype)
    block_k = triton.next_power_of_2(k)
    grid = lambda meta: (n, triton.cdiv(g, meta["BLOCK_G"]))  # noqa: E731
    _denom_y_kernel[grid](
        phi,
        theta,
        x,
        y,
        k,
        g,
        phi.stride(0),
        phi.stride(1),
        phi.stride(2),
        theta.stride(0),
        theta.stride(1),
        x.stride(0),
        x.stride(1),
        y.stride(0),
        y.stride(1),
        eps,
        BLOCK_K=block_k,
    )
    return y


def triton_z(y: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
    """``Z = Y @ phi`` (contract over G). ``phi`` is ``(N, K, G)``, ``y`` is ``(N, G)``.

    See ``triton_denom_y`` for why this is defined outside the
    ``_TRITON_AVAILABLE`` guard.
    """
    n, k, g = phi.shape
    z = torch.empty((n, k), device=phi.device, dtype=phi.dtype)
    block_k = triton.next_power_of_2(k)
    grid = (n,)
    _z_kernel[grid](
        y,
        phi,
        z,
        k,
        g,
        y.stride(0),
        y.stride(1),
        phi.stride(0),
        phi.stride(1),
        phi.stride(2),
        z.stride(0),
        z.stride(1),
        BLOCK_K=block_k,
    )
    return z


def triton_fused_z(
    phi: torch.Tensor, theta: torch.Tensor, x: torch.Tensor, eps: float = 1e-40
) -> torch.Tensor:
    """Single-pass fusion of ``triton_denom_y`` + ``triton_z``: computes
    ``Z`` directly from ``phi``/``theta``/``x`` without ever materializing
    ``Y`` in global memory. Same inputs/contract as ``triton_denom_y``, but
    skips returning ``Y`` since callers of this fused path only need ``Z``
    (see ``_instaprism_theta_values_torch``, where ``Y`` was never used for
    anything past the ``Z`` reduction).
    """
    n, k, g = phi.shape
    z = torch.empty((n, k), device=phi.device, dtype=phi.dtype)
    block_k = triton.next_power_of_2(k)
    grid = (n,)
    _fused_z_kernel[grid](
        phi,
        theta,
        x,
        z,
        k,
        g,
        phi.stride(0),
        phi.stride(1),
        phi.stride(2),
        theta.stride(0),
        theta.stride(1),
        x.stride(0),
        x.stride(1),
        z.stride(0),
        z.stride(1),
        eps,
        BLOCK_K=block_k,
    )
    return z


def triton_fused_z_tumor(
    psi_mal: torch.Tensor,
    psi_env: torch.Tensor,
    offset: torch.Tensor,
    theta: torch.Tensor,
    x: torch.Tensor,
    eps: float = 1e-40,
) -> torch.Tensor:
    """Factored tumor-mode single-pass Z kernel reading ``psi_mal`` + shared ``psi_env``.

    Avoids materializing a dense ``(N, K, G)`` reference tensor on GPU.
    """
    n, g = psi_mal.shape
    k_env = psi_env.shape[0]
    k = k_env + 1
    z = torch.empty((n, k), device=psi_mal.device, dtype=psi_mal.dtype)
    block_k_env = max(1, triton.next_power_of_2(k_env))
    off_1d = offset.reshape(n).contiguous()
    grid = (n,)
    _fused_z_tumor_kernel[grid](
        psi_mal,
        psi_env,
        off_1d,
        theta,
        x,
        z,
        k_env,
        g,
        psi_mal.stride(0),
        psi_mal.stride(1),
        psi_env.stride(0),
        psi_env.stride(1),
        theta.stride(0),
        theta.stride(1),
        x.stride(0),
        x.stride(1),
        z.stride(0),
        z.stride(1),
        eps,
        BLOCK_K_ENV=block_k_env,
    )
    return z


def triton_tumor_fixed_point(
    psi_mal: torch.Tensor,
    psi_env: torch.Tensor,
    offset: torch.Tensor,
    x: torch.Tensor,
    max_iter: int,
    tol: float = 0.0,
    eps: float = 1e-40,
) -> torch.Tensor:
    """Single-launch persistent tumor-mode InstaPrism fixed-point solver.

    Returns ``theta`` of shape ``(N, K_env + 1)`` directly from ``psi_mal``,
    shared ``psi_env``, per-sample ``offset``, and ``x`` without intermediate
    kernel launches or host synchronization.
    """
    n, g = psi_mal.shape
    k_env = psi_env.shape[0]
    k = k_env + 1
    theta = torch.empty((n, k), device=psi_mal.device, dtype=psi_mal.dtype)
    if n == 0:
        return theta
    block_k_env = max(1, triton.next_power_of_2(k_env))
    off_1d = offset.reshape(n).contiguous()
    grid = (n,)
    _fused_tumor_fixed_point_kernel[grid](
        psi_mal,
        psi_env,
        off_1d,
        x,
        theta,
        k_env,
        g,
        psi_mal.stride(0),
        psi_mal.stride(1),
        psi_env.stride(0),
        psi_env.stride(1),
        x.stride(0),
        x.stride(1),
        theta.stride(0),
        theta.stride(1),
        int(max_iter),
        float(tol),
        float(eps),
        CHECK_TOL=tol > 0.0,
        BLOCK_K_ENV=block_k_env,
    )
    return theta


def triton_conditional_fixed_point(
    phi_free: torch.Tensor,
    denom_fixed: torch.Tensor,
    x: torch.Tensor,
    tau: torch.Tensor,
    max_iter: int,
    tol: float = 0.0,
    eps: float = 1e-40,
) -> torch.Tensor:
    """Single-launch persistent conditional InstaPrism fixed-point solver.

    Returns ``theta_free`` of shape ``(N, K_free)`` directly from shared
    ``phi_free`` ``(K_free, G)``, loop-invariant ``denom_fixed`` ``(N, G)``,
    ``x`` ``(N, G)``, and per-sample free mass ``tau`` ``(N,)``.
    """
    n, g = x.shape
    k_free = phi_free.shape[0]
    theta_free = torch.empty((n, k_free), device=x.device, dtype=x.dtype)
    if n == 0 or k_free == 0:
        return theta_free
    block_k = max(1, triton.next_power_of_2(k_free))
    tau_1d = tau.reshape(n).contiguous()
    grid = (n,)
    _fused_conditional_fixed_point_kernel[grid](
        phi_free,
        denom_fixed,
        x,
        tau_1d,
        theta_free,
        k_free,
        g,
        phi_free.stride(0),
        phi_free.stride(1),
        denom_fixed.stride(0),
        denom_fixed.stride(1),
        x.stride(0),
        x.stride(1),
        theta_free.stride(0),
        theta_free.stride(1),
        int(max_iter),
        float(tol),
        float(eps),
        CHECK_TOL=tol > 0.0,
        BLOCK_K=block_k,
    )
    return theta_free
