"""Fused exact-multinomial Gibbs Z step in Triton.

``_gibbs_joint_batch``/``_gibbs_theta_batch``'s torch path builds a
``(N, G, K)`` ``probs`` tensor every iteration and then makes ``K - 1``
*sequential* ``torch.binomial`` launches over ``(N, G)``. At the GBM
cell-state shape (N=169, G=16,145, K=73) that is ~290 ms per iteration on an
RTX 3080, and the ``(N, G, K)`` buffers dominate VRAM.

This kernel computes the same draw with one launch per iteration. Each lane is
one ``(n, g)`` pair: it forms ``w_k = phi[k, g] * theta[n, k]`` on the fly,
draws the multinomial over K by sequential conditional binomials in
registers, and

* reduces ``Z_nk = sum_g Z_ngk`` per program, then one fp64 ``atomic_add``
  per ``(n, k)`` (counts are integers, exact in fp64 up to 2**53);
* on retained iterations only, adds the draws straight into the caller's fp64
  ``Z_sum`` accumulator, so no per-iteration ``Z_n`` exists at all.

Zero-count genes skip the K loop entirely, and a block stops early once every
lane's remaining count is exhausted -- which is why the gain grows with
sparsity (measured 3.8x on a 10%-dense ST-like input vs 5.3x on dense GBM).

**The binomial sampler is a port of ATen's ``sample_binomial``** (BTRS for
``n * p >= 10``, geometric-waiting-time inversion otherwise, both on the
smaller of p and 1-p), so every draw has the same *distribution* as
``torch.binomial``. The *stream* differs: RNG is Philox via ``tl.rand``, so
results agree with the torch path statistically, not bitwise.

Three precision traps, each found as a real bias or hang on hardware:

1. ``tl.log`` and ``/`` lower to approximate PTX (``lg2.approx``,
   ``div.full``). BTRS's acceptance bound multiplies ``n`` into differences
   of logs, so at ``n = 3e6`` the approximations biased draws by +3 standard
   errors. Every log here is ``libdevice.log``, every division ``tl.div_rn``,
   the sqrt ``tl.sqrt_rn``.
2. ``log(1 - p)`` rounds to 0 in fp32 for tiny p, so the inversion loop's
   waiting time is ``-inf`` and it never terminates. ``libdevice.log1p``.
3. A uniform of exactly 1 gives a waiting time of 0 -- a phantom success that
   can push a draw above the remaining count. Waits are clamped to >= 1
   (ATen has the same latent hole at probability 2**-32 per draw).

Rejection loops are block-wide masked ``while any(active)`` loops: a program
runs until its slowest lane accepts.

Import-safe everywhere via ``_TRITON_AVAILABLE``, like ``triton_kernels``.
Callers must check ``triton_kernels_supported(device)`` first.
"""

from __future__ import annotations

from ._torch_optional import torch
from .triton_kernels import _TRITON_AVAILABLE

# Philox key layout: iteration i, sample n, category k get key
# ``seed_i + (n * K + k) * _KEY_STRIDE + round``. A binomial draw consumes
# one key per rejection/inversion round; _KEY_STRIDE bounds the rounds per
# draw before keys could collide with the next (n, k). BTRS accepts ~80% per
# round and inversion runs ~n*p + 1 < 12 rounds on average, so 2**20 is
# unreachable in practice. The per-lane counter is the gene index g.
_KEY_STRIDE = 1 << 20
# One measured setting on an RTX 3080 (GBM shape; 32: 188 ms, 64: 113 ms,
# 128: 66 ms, 256: 77 ms per iteration). It changes speed only, never the
# answer's distribution.
_BLOCK_G = 128

_INT64_MOD = 1 << 64


def _wrap_int64(x: int) -> int:
    """Map an arbitrary Python int onto the signed int64 range (mod 2**64)."""
    x %= _INT64_MOD
    return x - _INT64_MOD if x >= (1 << 63) else x


if _TRITON_AVAILABLE:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    # Globals read inside @triton.jit must be constexpr.
    _KEY_STRIDE_C = tl.constexpr(_KEY_STRIDE)

    @triton.jit
    def _stirling_tail(k):
        kp1 = k + 1.0
        kp1sq = kp1 * kp1
        big = tl.div_rn(
            1.0 / 12.0 - tl.div_rn(1.0 / 360.0 - tl.div_rn(1.0 / 1260.0, kp1sq), kp1sq), kp1
        )
        r = tl.where(k == 0.0, 0.0810614667953272, big)
        r = tl.where(k == 1.0, 0.0413406959554092, r)
        r = tl.where(k == 2.0, 0.0276779256849983, r)
        r = tl.where(k == 3.0, 0.02079067210376509, r)
        r = tl.where(k == 4.0, 0.0166446911898211, r)
        r = tl.where(k == 5.0, 0.0138761288230707, r)
        r = tl.where(k == 6.0, 0.0118967099458917, r)
        r = tl.where(k == 7.0, 0.0104112652619720, r)
        r = tl.where(k == 8.0, 0.00925546218271273, r)
        r = tl.where(k == 9.0, 0.00833056343336287, r)
        return r

    @triton.jit
    def _binomial(n, p, key, offs):
        """Per-lane binomial(n, p). ``key`` is a scalar Philox key, ``offs`` per lane."""
        n = n.to(tl.float32)
        p = p.to(tl.float32)
        flip = p > 0.5
        pp = tl.where(flip, 1.0 - p, p)
        trivial = (n <= 0.0) | (p <= 0.0) | (p >= 1.0)
        use_btrs = (n * pp >= 10.0) & (~trivial)
        use_inv = (n * pp < 10.0) & (~trivial)
        pp = tl.where(trivial, 0.25, pp)  # keep masked lanes' math finite

        # Inversion: count geometric waiting times until they exceed n.
        logq = libdevice.log1p(-pp)
        geom_sum = tl.zeros_like(n)
        num = tl.zeros_like(n)
        active = use_inv
        rnd = 0
        while tl.max(active.to(tl.int32), axis=0) > 0:
            u = 1.0 - tl.rand(key + rnd, offs)  # (0, 1]
            wait = tl.maximum(tl.ceil(tl.div_rn(libdevice.log(u), logq)), 1.0)
            geom_sum = tl.where(active, geom_sum + wait, geom_sum)
            done = active & (geom_sum > n)
            num = tl.where(active & ~done, num + 1.0, num)
            active = active & ~done
            rnd += 1

        # BTRS (Hormann 1993), exactly as ATen writes it.
        spq = tl.sqrt_rn(n * pp * (1.0 - pp))
        b = 1.15 + 2.53 * spq
        a = -0.0873 + 0.0248 * b + 0.01 * pp
        c = n * pp + 0.5
        v_r = 0.92 - tl.div_rn(4.2, b)
        r = tl.div_rn(pp, 1.0 - pp)
        alpha = (2.83 + tl.div_rn(5.1, b)) * spq
        m = tl.floor((n + 1.0) * pp)
        res = tl.zeros_like(n)
        active = use_btrs
        while tl.max(active.to(tl.int32), axis=0) > 0:
            U = tl.rand(key + rnd, offs) - 0.5
            V = tl.rand(key + rnd + 1, offs)
            rnd += 2
            us = 0.5 - tl.abs(U)
            k = tl.floor((tl.div_rn(2.0 * a, us) + b) * U + c)
            valid = (k >= 0.0) & (k <= n)
            quick = valid & (us >= 0.07) & (V <= v_r)
            ks = tl.where(valid, k, 0.0)
            lv = libdevice.log(tl.div_rn(V * alpha, tl.div_rn(a, us * us) + b))
            ub = (
                (m + 0.5) * libdevice.log(tl.div_rn(m + 1.0, r * (n - m + 1.0)))
                + (n + 1.0) * libdevice.log(tl.div_rn(n - m + 1.0, n - ks + 1.0))
                + (ks + 0.5) * libdevice.log(tl.div_rn(r * (n - ks + 1.0), ks + 1.0))
                + _stirling_tail(m)
                + _stirling_tail(n - m)
                - _stirling_tail(ks)
                - _stirling_tail(n - ks)
            )
            acc = active & (quick | (valid & (lv <= ub)))
            res = tl.where(acc, k, res)
            active = active & ~acc

        out = tl.where(use_inv, num, res)
        out = tl.where(flip & ~trivial, n - out, out)
        out = tl.where(trivial, tl.where((p >= 1.0) & (n > 0.0), n, 0.0), out)
        return out

    @triton.jit
    def _gibbs_z_kernel(
        phi_ptr,  # (K, G) shared, (N, K, G) per-sample, or (K-1, G) env if SEPARATE_MAL
        psi_mal_ptr,  # (N, G) malignant row when SEPARATE_MAL else unused
        theta_ptr,  # (N, K) contiguous
        x_ptr,  # (N, G) contiguous
        znk_ptr,  # (N, K) fp64, zeroed by the caller
        zsum_ptr,  # (N, G, T_OUT) fp64 if RETAIN_MODE==1; (K, G) fp64 if RETAIN_MODE==2
        state_to_type_ptr,  # (K,) int32 when MAP_TYPES else unused
        G,
        K,
        T_OUT,
        phi_stride_n,  # 0 for a shared phi, K * G for per-sample
        seed,
        RETAIN_MODE: tl.constexpr,  # 0=none, 1=(N,G,T_OUT), 2=(K,G) atomic sum over N
        MAP_TYPES: tl.constexpr,
        SEPARATE_MAL: tl.constexpr,
        BLOCK_G: tl.constexpr,
    ):
        n = tl.program_id(1).to(tl.int64)
        g = tl.program_id(0) * BLOCK_G + tl.arange(0, BLOCK_G)
        gm = g < G
        row = n * G + g
        phi_row = phi_ptr + n * phi_stride_n + g
        rem = tl.load(x_ptr + row, mask=gm, other=0.0).to(tl.float32)
        total = tl.zeros((BLOCK_G,), tl.float32)
        if tl.max(rem, axis=0) > 0.0:
            for k in range(0, K):
                th = tl.load(theta_ptr + n * K + k).to(tl.float32)
                if SEPARATE_MAL:
                    phi_k = tl.load(
                        psi_mal_ptr + row if k == 0 else phi_ptr + (k - 1) * G + g,
                        mask=gm,
                        other=0.0,
                    ).to(tl.float32)
                else:
                    phi_k = tl.load(phi_row + k * G, mask=gm, other=0.0).to(tl.float32)
                total += phi_k * th
        # Zero-mass genes carry no likelihood and contribute zero counts
        # (matches NumpyGibbsBackend instead of dumping counts into K - 1).
        rem = tl.where(total > 0.0, rem, 0.0)
        p_rem = total
        zrow = zsum_ptr + row * T_OUT
        key_n = seed + n * K * _KEY_STRIDE_C
        for k in range(0, K - 1):
            if tl.max(rem, axis=0) > 0.0:  # whole block exhausted -> nothing left to draw
                th = tl.load(theta_ptr + n * K + k).to(tl.float32)
                if SEPARATE_MAL:
                    phi_k = tl.load(
                        psi_mal_ptr + row if k == 0 else phi_ptr + (k - 1) * G + g,
                        mask=gm,
                        other=0.0,
                    ).to(tl.float32)
                else:
                    phi_k = tl.load(phi_row + k * G, mask=gm, other=0.0).to(tl.float32)
                w = phi_k * th
                pk = tl.minimum(tl.maximum(tl.div_rn(w, tl.maximum(p_rem, 1e-30)), 0.0), 1.0)
                d = _binomial(rem, pk, key_n + k * _KEY_STRIDE_C, g)
                tl.atomic_add(znk_ptr + n * K + k, tl.sum(d, axis=0).to(tl.float64))
                if RETAIN_MODE == 1:
                    hit = gm & (d > 0.0)
                    dst_col = tl.load(state_to_type_ptr + k) if MAP_TYPES else k
                    old = tl.load(zrow + dst_col, mask=hit, other=0.0)
                    tl.store(zrow + dst_col, old + d.to(tl.float64), mask=hit)
                elif RETAIN_MODE == 2:
                    hit = gm & (d > 0.0)
                    tl.atomic_add(zsum_ptr + k * G + g, d.to(tl.float64), mask=hit)
                rem -= d
                p_rem -= w
        tl.atomic_add(znk_ptr + n * K + K - 1, tl.sum(rem, axis=0).to(tl.float64))
        if RETAIN_MODE == 1:
            hit = gm & (rem > 0.0)
            dst_col = tl.load(state_to_type_ptr + K - 1) if MAP_TYPES else (K - 1)
            old = tl.load(zrow + dst_col, mask=hit, other=0.0)
            tl.store(zrow + dst_col, old + rem.to(tl.float64), mask=hit)
        elif RETAIN_MODE == 2:
            hit = gm & (rem > 0.0)
            tl.atomic_add(zsum_ptr + (K - 1) * G + g, rem.to(tl.float64), mask=hit)


def triton_gibbs_z(
    phi: "torch.Tensor",
    theta: "torch.Tensor",
    X: "torch.Tensor",
    Z_nk: "torch.Tensor",
    Z_sum: "torch.Tensor | None",
    seed: int,
    *,
    state_to_type: "torch.Tensor | None" = None,
    z_gt_mode: bool = False,
    psi_mal: "torch.Tensor | None" = None,
) -> None:
    """One fused exact-multinomial Z draw for every (n, g).

    Adds ``sum_g Z_ngk`` into ``Z_nk`` (fp64, caller zeroes it). When ``Z_sum``
    is given:

    - default (``state_to_type=None, z_gt_mode=False``): adds ``Z_ngk`` into
      ``Z_sum`` of shape ``(N, G, K)`` fp64.
    - ``state_to_type`` provided (``(K,)`` int32): accumulates directly into
      merged cell-type ``Z_sum`` of shape ``(N, G, T)`` fp64.
    - ``z_gt_mode=True``: atomically adds ``sum_n Z_ngk`` into ``Z_sum`` of
      shape ``(K, G)`` fp64 (coalesced along ``G``).

    When ``psi_mal`` (``(N, G)``) is given, ``phi`` is the shared ``(K-1, G)``
    environment reference and row 0 is read directly from ``psi_mal`` without
    materializing a dense ``(N, K, G)`` tensor.
    """
    N, G = X.shape
    separate_mal = psi_mal is not None
    K = (phi.shape[0] + 1) if separate_mal else phi.shape[-2]
    phi_stride_n = 0 if (separate_mal or phi.ndim == 2) else K * G
    if Z_sum is None:
        retain_mode = 0
        t_out = K
        map_types = False
    elif z_gt_mode:
        retain_mode = 2
        t_out = K
        map_types = False
    else:
        retain_mode = 1
        map_types = state_to_type is not None
        t_out = int(Z_sum.shape[2]) if map_types else K
    grid = (triton.cdiv(G, _BLOCK_G), N)
    _gibbs_z_kernel[grid](
        phi,
        psi_mal if separate_mal else phi,
        theta,
        X,
        Z_nk,
        Z_sum if retain_mode > 0 else Z_nk,  # never dereferenced when RETAIN_MODE == 0
        state_to_type if map_types else Z_nk,
        G,
        K,
        t_out,
        phi_stride_n,
        _wrap_int64(seed),
        RETAIN_MODE=retain_mode,
        MAP_TYPES=map_types,
        SEPARATE_MAL=separate_mal,
        BLOCK_G=_BLOCK_G,
        num_warps=4,
    )


def _iteration_seeds(N: int, K: int):
    """Per-iteration Philox base keys for one chain, drawn from torch's CPU RNG.

    Drawing the base from ``torch.randint`` ties the stream to the
    ``torch.manual_seed`` call ``TorchGibbsBackend._seed`` already makes, so a
    seeded run is reproducible. Iteration ``i`` gets ``base + i * N * K *
    _KEY_STRIDE``, disjoint from every other iteration's keys.
    """
    base = int(torch.randint(0, 2**62, (1,)).item())
    stride = N * K * _KEY_STRIDE
    i = 0
    while True:
        yield base + i * stride
        i += 1
