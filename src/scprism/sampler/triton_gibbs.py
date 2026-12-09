"""Fused Gibbs Z steps (exact-multinomial and Poisson) in Triton.

``_gibbs_joint_batch``/``_gibbs_theta_batch``'s torch path builds a
``(N, G, K)`` ``probs`` (or Poisson rate) tensor every iteration and launches
``K - 1`` sequential ``torch.binomial`` kernels (or a full ``(N, G, K)``
``torch.poisson``). At the GBM cell-state shape (N=169, G=16,145, K=73),
materializing ``(N, G, K)`` dominates both memory bandwidth and VRAM.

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
# one key per 4-uniform Philox block; _KEY_STRIDE bounds the blocks per
# draw before keys could collide with the next (n, k). BTRS accepts ~80% per
# attempt and inversion runs ~n*p + 1 < 12 steps on average, so 2**20 is
# unreachable in practice. The per-lane counter is the gene index g.
_KEY_STRIDE = 1 << 20
# One warp (32 lanes) per CTA eliminates cross-warp bar.sync on every
# rejection/inversion check and cuts 4x the worst-case tail latency across
# lanes in the same block (measured ~1.5x faster than 128/4 on RTX 5080).
_BLOCK_G = 32
_NUM_WARPS = 1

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
    # Philox-4x32-7 passes all of TestU01 BigCrush (Salmon et al. SC'11; standard
    # in cuRAND/JAX) and runs ~1.4-1.5x faster than 10 rounds on 1-warp CTAs.
    _PHILOX_ROUNDS = tl.constexpr(7)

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
        np_prod = n * pp
        use_btrs = (np_prod >= 10.0) & (~trivial)
        use_inv = (np_prod < 10.0) & (~trivial)
        pp = tl.where(trivial, 0.25, pp)  # keep masked lanes' math finite

        # Inversion: count geometric waiting times until they exceed n.
        # Consume all 4 uniforms from each Philox-4x32 call before refilling.
        num = tl.zeros_like(n)
        if tl.max(use_inv.to(tl.int32), axis=0) > 0:
            logq = libdevice.log1p(-pp)
            geom_sum = tl.zeros_like(n)
            active = use_inv
            rnd = 0
            while tl.max(active.to(tl.int32), axis=0) > 0:
                u0, u1, u2, u3 = tl.rand4x(key + rnd, offs, n_rounds=_PHILOX_ROUNDS)
                rnd += 1
                wait = tl.maximum(tl.ceil(tl.div_rn(libdevice.log(1.0 - u0), logq)), 1.0)
                geom_sum = tl.where(active, geom_sum + wait, geom_sum)
                done = active & (geom_sum > n)
                num = tl.where(active & ~done, num + 1.0, num)
                active = active & ~done
                if tl.max(active.to(tl.int32), axis=0) > 0:
                    wait = tl.maximum(tl.ceil(tl.div_rn(libdevice.log(1.0 - u1), logq)), 1.0)
                    geom_sum = tl.where(active, geom_sum + wait, geom_sum)
                    done = active & (geom_sum > n)
                    num = tl.where(active & ~done, num + 1.0, num)
                    active = active & ~done
                    if tl.max(active.to(tl.int32), axis=0) > 0:
                        wait = tl.maximum(tl.ceil(tl.div_rn(libdevice.log(1.0 - u2), logq)), 1.0)
                        geom_sum = tl.where(active, geom_sum + wait, geom_sum)
                        done = active & (geom_sum > n)
                        num = tl.where(active & ~done, num + 1.0, num)
                        active = active & ~done
                        if tl.max(active.to(tl.int32), axis=0) > 0:
                            wait = tl.maximum(
                                tl.ceil(tl.div_rn(libdevice.log(1.0 - u3), logq)), 1.0
                            )
                            geom_sum = tl.where(active, geom_sum + wait, geom_sum)
                            done = active & (geom_sum > n)
                            num = tl.where(active & ~done, num + 1.0, num)
                            active = active & ~done

        # BTRS (Hormann 1993), exactly as ATen writes it, with loop-invariant
        # constants hoisted and the slow log/Stirling path skipped when all
        # active lanes pass the quick squeeze test.
        res = tl.zeros_like(n)
        if tl.max(use_btrs.to(tl.int32), axis=0) > 0:
            spq = tl.sqrt_rn(n * pp * (1.0 - pp))
            b = 1.15 + 2.53 * spq
            a = -0.0873 + 0.0248 * b + 0.01 * pp
            c = np_prod + 0.5
            v_r = 0.92 - tl.div_rn(4.2, b)
            r = tl.div_rn(pp, 1.0 - pp)
            alpha = (2.83 + tl.div_rn(5.1, b)) * spq
            m = tl.floor((n + 1.0) * pp)
            n_m_1 = n - m + 1.0
            btrs_const = (
                (m + 0.5) * libdevice.log(tl.div_rn(m + 1.0, r * n_m_1))
                + _stirling_tail(m)
                + _stirling_tail(n - m)
            )
            active = use_btrs
            rnd = 0
            while tl.max(active.to(tl.int32), axis=0) > 0:
                u0, u1, u2, u3 = tl.rand4x(key + rnd, offs, n_rounds=_PHILOX_ROUNDS)
                rnd += 1
                U = u0 - 0.5
                V = u1
                us = 0.5 - tl.abs(U)
                k = tl.floor((tl.div_rn(2.0 * a, us) + b) * U + c)
                valid = (k >= 0.0) & (k <= n)
                quick = valid & (us >= 0.07) & (V <= v_r)
                acc = active & quick
                need_slow = active & valid & (~quick)
                if tl.max(need_slow.to(tl.int32), axis=0) > 0:
                    ks = tl.where(valid, k, 0.0)
                    lv = libdevice.log(tl.div_rn(V * alpha, tl.div_rn(a, us * us) + b))
                    ub = (
                        btrs_const
                        + (n + 1.0) * libdevice.log(tl.div_rn(n_m_1, n - ks + 1.0))
                        + (ks + 0.5) * libdevice.log(tl.div_rn(r * (n - ks + 1.0), ks + 1.0))
                        - _stirling_tail(ks)
                        - _stirling_tail(n - ks)
                    )
                    acc = acc | (need_slow & (lv <= ub))
                res = tl.where(acc, k, res)
                active = active & ~acc
                if tl.max(active.to(tl.int32), axis=0) > 0:
                    U = u2 - 0.5
                    V = u3
                    us = 0.5 - tl.abs(U)
                    k = tl.floor((tl.div_rn(2.0 * a, us) + b) * U + c)
                    valid = (k >= 0.0) & (k <= n)
                    quick = valid & (us >= 0.07) & (V <= v_r)
                    acc = active & quick
                    need_slow = active & valid & (~quick)
                    if tl.max(need_slow.to(tl.int32), axis=0) > 0:
                        ks = tl.where(valid, k, 0.0)
                        lv = libdevice.log(tl.div_rn(V * alpha, tl.div_rn(a, us * us) + b))
                        ub = (
                            btrs_const
                            + (n + 1.0) * libdevice.log(tl.div_rn(n_m_1, n - ks + 1.0))
                            + (ks + 0.5) * libdevice.log(tl.div_rn(r * (n - ks + 1.0), ks + 1.0))
                            - _stirling_tail(ks)
                            - _stirling_tail(n - ks)
                        )
                        acc = acc | (need_slow & (lv <= ub))
                    res = tl.where(acc, k, res)
                    active = active & ~acc

        out = tl.where(use_inv, num, res)
        out = tl.where(flip & ~trivial, n - out, out)
        out = tl.where(trivial, tl.where((p >= 1.0) & (n > 0.0), n, 0.0), out)
        return out

    @triton.jit
    def _poisson(lam, key, offs):
        """Per-lane Poisson(lam): Knuth for ``lam < 10``, PTRS (Hormann 1993) for ``lam >= 10``.

        Mirrors ATen's ``sample_poisson`` in pure float32 (no fp64 ``lgamma``,
        which stalls consumer GPUs). The PTRS slow-path log-PMF
        ``-lam + k*log(lam) - lgamma(k + 1)`` is rewritten via Stirling's
        series as ``[d - (k + 1)*log((k + 1)/lam)] + 0.5*log((k + 1)/lam) -
        0.5*log(2*pi*lam) - _stirling_tail(k)`` where ``d = k + 1 - lam``,
        using the cancellation-free Taylor series in ``t = d / lam`` for
        ``|t| < 0.15`` so accuracy stays < 1e-4 up to ``lam = 1e7``.
        """
        lam = lam.to(tl.float32)
        use_knuth = (lam > 0.0) & (lam < 10.0)
        use_ptrs = lam >= 10.0
        lam_safe = tl.where(lam > 0.0, lam, 1.0)

        k_small = tl.zeros_like(lam)
        if tl.max(use_knuth.to(tl.int32), axis=0) > 0:
            L = libdevice.exp(-lam_safe)
            prod = tl.full(lam.shape, 1.0, tl.float32)
            active = use_knuth
            rnd = 0
            while tl.max(active.to(tl.int32), axis=0) > 0:
                u0, u1, u2, u3 = tl.rand4x(key + rnd, offs, n_rounds=_PHILOX_ROUNDS)
                rnd += 1
                prod = tl.where(active, prod * (1.0 - u0), prod)
                still = active & (prod > L)
                k_small = tl.where(still, k_small + 1.0, k_small)
                active = still
                if tl.max(active.to(tl.int32), axis=0) > 0:
                    prod = tl.where(active, prod * (1.0 - u1), prod)
                    still = active & (prod > L)
                    k_small = tl.where(still, k_small + 1.0, k_small)
                    active = still
                    if tl.max(active.to(tl.int32), axis=0) > 0:
                        prod = tl.where(active, prod * (1.0 - u2), prod)
                        still = active & (prod > L)
                        k_small = tl.where(still, k_small + 1.0, k_small)
                        active = still
                        if tl.max(active.to(tl.int32), axis=0) > 0:
                            prod = tl.where(active, prod * (1.0 - u3), prod)
                            still = active & (prod > L)
                            k_small = tl.where(still, k_small + 1.0, k_small)
                            active = still

        k_large = tl.zeros_like(lam)
        if tl.max(use_ptrs.to(tl.int32), axis=0) > 0:
            slam = tl.sqrt_rn(lam_safe)
            b = 0.931 + 2.53 * slam
            a = -0.059 + 0.02483 * b
            invalpha = 1.1239 + tl.div_rn(1.1328, b - 3.4)
            v_r = 0.9277 - tl.div_rn(3.6224, b - 2.0)
            half_log_2pi_lam = 0.5 * (1.8378770664093453 + libdevice.log(lam_safe))
            active = use_ptrs
            rnd = 0
            while tl.max(active.to(tl.int32), axis=0) > 0:
                u0, u1, u2, u3 = tl.rand4x(key + rnd, offs, n_rounds=_PHILOX_ROUNDS)
                rnd += 1
                U = u0 - 0.5
                V = u1
                us = 0.5 - tl.abs(U)
                k = tl.floor((tl.div_rn(2.0 * a, us) + b) * U + lam_safe + 0.43)
                valid = (k >= 0.0) & (us > 0.0) & ~((us < 0.013) & (V > us))
                quick = valid & (us >= 0.07) & (V <= v_r)
                acc = active & quick
                need_slow = active & valid & (~quick)
                if tl.max(need_slow.to(tl.int32), axis=0) > 0:
                    ks = tl.where(valid, k, 0.0)
                    us_s = tl.where(valid, us, 0.25)
                    lhs = libdevice.log(tl.div_rn(V * invalpha, tl.div_rn(a, us_s * us_s) + b))
                    kp1 = ks + 1.0
                    d = kp1 - lam_safe
                    t = tl.div_rn(d, lam_safe)
                    small = tl.abs(t) < 0.15
                    poly = -d * t * (
                        0.5
                        + t
                        * (
                            -1.0 / 6.0
                            + t
                            * (
                                1.0 / 12.0
                                + t * (-1.0 / 20.0 + t * (1.0 / 30.0 + t * (-1.0 / 42.0)))
                            )
                        )
                    )
                    log_ratio = tl.where(
                        small, libdevice.log1p(t), libdevice.log(tl.div_rn(kp1, lam_safe))
                    )
                    main = tl.where(small, poly, d - kp1 * log_ratio)
                    rhs = main + 0.5 * log_ratio - half_log_2pi_lam - _stirling_tail(ks)
                    acc = acc | (need_slow & (lhs <= rhs))
                k_large = tl.where(acc, k, k_large)
                active = active & ~acc
                if tl.max(active.to(tl.int32), axis=0) > 0:
                    U = u2 - 0.5
                    V = u3
                    us = 0.5 - tl.abs(U)
                    k = tl.floor((tl.div_rn(2.0 * a, us) + b) * U + lam_safe + 0.43)
                    valid = (k >= 0.0) & (us > 0.0) & ~((us < 0.013) & (V > us))
                    quick = valid & (us >= 0.07) & (V <= v_r)
                    acc = active & quick
                    need_slow = active & valid & (~quick)
                    if tl.max(need_slow.to(tl.int32), axis=0) > 0:
                        ks = tl.where(valid, k, 0.0)
                        us_s = tl.where(valid, us, 0.25)
                        lhs = libdevice.log(tl.div_rn(V * invalpha, tl.div_rn(a, us_s * us_s) + b))
                        kp1 = ks + 1.0
                        d = kp1 - lam_safe
                        t = tl.div_rn(d, lam_safe)
                        small = tl.abs(t) < 0.15
                        poly = -d * t * (
                            0.5
                            + t
                            * (
                                -1.0 / 6.0
                                + t
                                * (
                                    1.0 / 12.0
                                    + t * (-1.0 / 20.0 + t * (1.0 / 30.0 + t * (-1.0 / 42.0)))
                                )
                            )
                        )
                        log_ratio = tl.where(
                            small, libdevice.log1p(t), libdevice.log(tl.div_rn(kp1, lam_safe))
                        )
                        main = tl.where(small, poly, d - kp1 * log_ratio)
                        rhs = main + 0.5 * log_ratio - half_log_2pi_lam - _stirling_tail(ks)
                        acc = acc | (need_slow & (lhs <= rhs))
                    k_large = tl.where(acc, k, k_large)
                    active = active & ~acc

        return tl.where(use_knuth, k_small, tl.where(use_ptrs, k_large, 0.0))

    @triton.jit
    def _gibbs_z_poisson_kernel(
        phi_ptr,
        psi_mal_ptr,
        theta_ptr,
        x_ptr,
        total_ptr,
        znk_ptr,
        zsum_ptr,
        state_to_type_ptr,
        G,
        K,
        T_OUT,
        phi_stride_n,
        zsum_stride_n,
        zsum_stride_g,
        zsum_stride_k,
        seed,
        RETAIN_MODE: tl.constexpr,
        MAP_TYPES: tl.constexpr,
        SEPARATE_MAL: tl.constexpr,
        HAS_TOTAL: tl.constexpr,
        BLOCK_G: tl.constexpr,
    ):
        n = tl.program_id(1).to(tl.int64)
        g = tl.program_id(0) * BLOCK_G + tl.arange(0, BLOCK_G)
        gm = g < G
        row = n * G + g
        x_val = tl.load(x_ptr + row, mask=gm, other=0.0).to(tl.float32)
        if tl.max(x_val, axis=0) <= 0.0:
            return
        phi_row = phi_ptr + n * phi_stride_n + g
        if HAS_TOTAL:
            total = tl.load(total_ptr + row, mask=gm, other=0.0).to(tl.float32)
        else:
            total = tl.zeros((BLOCK_G,), tl.float32)
            for k in range(0, K):
                th = tl.load(theta_ptr + n * K + k).to(tl.float32)
                if th > 0.0:
                    if SEPARATE_MAL:
                        phi_k = tl.load(
                            psi_mal_ptr + row if k == 0 else phi_ptr + (k - 1) * G + g,
                            mask=gm,
                            other=0.0,
                        ).to(tl.float32)
                    else:
                        phi_k = tl.load(phi_row + k * G, mask=gm, other=0.0).to(tl.float32)
                    total += phi_k * th
        x_over_tot = tl.where(total > 0.0, tl.div_rn(x_val, tl.maximum(total, 1e-30)), 0.0)
        if tl.max(x_over_tot, axis=0) <= 0.0:
            return
        zbase = zsum_ptr + n * zsum_stride_n + g * zsum_stride_g
        key_n = seed + n * K * _KEY_STRIDE_C
        for k in range(0, K):
            th = tl.load(theta_ptr + n * K + k).to(tl.float32)
            if th > 0.0:
                if SEPARATE_MAL:
                    phi_k = tl.load(
                        psi_mal_ptr + row if k == 0 else phi_ptr + (k - 1) * G + g,
                        mask=gm,
                        other=0.0,
                    ).to(tl.float32)
                else:
                    phi_k = tl.load(phi_row + k * G, mask=gm, other=0.0).to(tl.float32)
                lam = phi_k * (th * x_over_tot)
                if tl.max(lam, axis=0) > 0.0:
                    d = _poisson(lam, key_n + k * _KEY_STRIDE_C, g)
                    d_sum = tl.sum(d.to(tl.int64), axis=0)
                    if d_sum > 0:
                        tl.atomic_add(znk_ptr + n * K + k, d_sum.to(tl.float64))
                        if RETAIN_MODE == 1:
                            hit = gm & (d > 0.0)
                            dst_col = tl.load(state_to_type_ptr + k) if MAP_TYPES else k
                            zptr = zbase + dst_col * zsum_stride_k
                            old = tl.load(zptr, mask=hit, other=0.0)
                            tl.store(zptr, old + d.to(tl.float64), mask=hit)
                        elif RETAIN_MODE == 2:
                            hit = gm & (d > 0.0)
                            tl.atomic_add(zsum_ptr + k * G + g, d.to(tl.float64), mask=hit)

    @triton.jit
    def _gibbs_z_kernel(
        phi_ptr,  # (K, G) shared, (N, K, G) per-sample, or (K-1, G) env if SEPARATE_MAL
        psi_mal_ptr,  # (N, G) malignant row when SEPARATE_MAL else unused
        theta_ptr,  # (N, K) contiguous
        order_ptr,  # (N, K) int32 permutation of k when SORTED else unused
        x_ptr,  # (N, G) contiguous
        total_ptr,  # (N, G) precomputed sum_k phi[k, g] * theta[n, k] when HAS_TOTAL
        znk_ptr,  # (N, K) fp64, zeroed by the caller
        zsum_ptr,  # (N, G, T_OUT) strided fp64 if RETAIN_MODE==1; (K, G) fp64 if RETAIN_MODE==2
        state_to_type_ptr,  # (K,) int32 when MAP_TYPES else unused
        G,
        K,
        T_OUT,
        phi_stride_n,  # 0 for a shared phi, K * G for per-sample
        zsum_stride_n,
        zsum_stride_g,
        zsum_stride_k,
        seed,
        RETAIN_MODE: tl.constexpr,  # 0=none, 1=(N,G,T_OUT), 2=(K,G) atomic sum over N
        MAP_TYPES: tl.constexpr,
        SEPARATE_MAL: tl.constexpr,
        HAS_TOTAL: tl.constexpr,
        SORTED: tl.constexpr,
        BLOCK_G: tl.constexpr,
    ):
        n = tl.program_id(1).to(tl.int64)
        g = tl.program_id(0) * BLOCK_G + tl.arange(0, BLOCK_G)
        gm = g < G
        row = n * G + g
        rem = tl.load(x_ptr + row, mask=gm, other=0.0).to(tl.float32)
        if tl.max(rem, axis=0) <= 0.0:
            return
        phi_row = phi_ptr + n * phi_stride_n + g
        if HAS_TOTAL:
            total = tl.load(total_ptr + row, mask=gm, other=0.0).to(tl.float32)
        else:
            total = tl.zeros((BLOCK_G,), tl.float32)
            for k in range(0, K):
                th = tl.load(theta_ptr + n * K + k).to(tl.float32)
                if th > 0.0:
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
        if tl.max(rem, axis=0) <= 0.0:
            return
        p_rem = total
        zbase = zsum_ptr + n * zsum_stride_n + g * zsum_stride_g
        key_n = seed + n * K * _KEY_STRIDE_C
        idx = 0
        while (idx < K - 1) & (tl.max(rem, axis=0) > 0.0):
            k = tl.load(order_ptr + n * K + idx).to(tl.int32) if SORTED else idx
            th = tl.load(theta_ptr + n * K + k).to(tl.float32)
            if th > 0.0:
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
                d_sum = tl.sum(d, axis=0)
                if d_sum > 0.0:
                    tl.atomic_add(znk_ptr + n * K + k, d_sum.to(tl.float64))
                    if RETAIN_MODE == 1:
                        hit = gm & (d > 0.0)
                        dst_col = tl.load(state_to_type_ptr + k) if MAP_TYPES else k
                        zptr = zbase + dst_col * zsum_stride_k
                        old = tl.load(zptr, mask=hit, other=0.0)
                        tl.store(zptr, old + d.to(tl.float64), mask=hit)
                    elif RETAIN_MODE == 2:
                        hit = gm & (d > 0.0)
                        tl.atomic_add(zsum_ptr + k * G + g, d.to(tl.float64), mask=hit)
                    rem -= d
                p_rem -= w
            idx += 1
        rem_sum = tl.sum(rem, axis=0)
        if rem_sum > 0.0:
            last_k = tl.load(order_ptr + n * K + K - 1).to(tl.int32) if SORTED else (K - 1)
            tl.atomic_add(znk_ptr + n * K + last_k, rem_sum.to(tl.float64))
            if RETAIN_MODE == 1:
                hit = gm & (rem > 0.0)
                dst_col = tl.load(state_to_type_ptr + last_k) if MAP_TYPES else last_k
                zptr = zbase + dst_col * zsum_stride_k
                old = tl.load(zptr, mask=hit, other=0.0)
                tl.store(zptr, old + rem.to(tl.float64), mask=hit)
            elif RETAIN_MODE == 2:
                hit = gm & (rem > 0.0)
                tl.atomic_add(zsum_ptr + last_k * G + g, rem.to(tl.float64), mask=hit)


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
    total: "torch.Tensor | None" = None,
    order: "torch.Tensor | None" = None,
    poisson: bool = False,
) -> None:
    """One fused Z draw (exact multinomial or independent Poisson) for every (n, g).

    Adds ``sum_g Z_ngk`` into ``Z_nk`` (fp64, caller zeroes it). When ``Z_sum``
    is given:

    - default (``state_to_type=None, z_gt_mode=False``): adds ``Z_ngk`` into
      ``Z_sum`` of shape ``(N, G, K)`` fp64 (supports arbitrary strides, e.g.
      a coalesced ``(N, K, G).permute(0, 2, 1)`` view).
    - ``state_to_type`` provided (``(K,)`` int32): accumulates directly into
      merged cell-type ``Z_sum`` of shape ``(N, G, T)`` fp64.
    - ``z_gt_mode=True``: atomically adds ``sum_n Z_ngk`` into ``Z_sum`` of
      shape ``(K, G)`` fp64 (coalesced along ``G``).

    When ``psi_mal`` (``(N, G)``) is given, ``phi`` is the shared ``(K-1, G)``
    environment reference and row 0 is read directly from ``psi_mal`` without
    materializing a dense ``(N, K, G)`` tensor.

    Optional ``total`` (``(N, G)`` fp32) supplies a precomputed ``theta @ phi``
    denominator so the kernel skips its first pass over ``phi``. Optional
    ``order`` (``(N, K)`` int32) supplies a per-sample category permutation
    (e.g. descending ``theta``) for exact multinomial draws. Set
    ``poisson=True`` to draw independent ``Poisson(X_ng * pi_ngk)`` allocations.
    """
    N, G = X.shape
    separate_mal = psi_mal is not None
    K = (phi.shape[0] + 1) if separate_mal else phi.shape[-2]
    phi_stride_n = 0 if (separate_mal or phi.ndim == 2) else K * G
    has_total = total is not None
    sorted_k = (order is not None) and not poisson
    if Z_sum is None:
        retain_mode = 0
        t_out = K
        map_types = False
        zsum_stride_n = zsum_stride_g = zsum_stride_k = 0
    elif z_gt_mode:
        retain_mode = 2
        t_out = K
        map_types = False
        zsum_stride_n = zsum_stride_g = zsum_stride_k = 0
    else:
        retain_mode = 1
        map_types = state_to_type is not None
        t_out = int(Z_sum.shape[2]) if map_types else K
        zsum_stride_n = int(Z_sum.stride(0))
        zsum_stride_g = int(Z_sum.stride(1))
        zsum_stride_k = int(Z_sum.stride(2))
    grid = (triton.cdiv(G, _BLOCK_G), N)
    if poisson:
        _gibbs_z_poisson_kernel[grid](
            phi,
            psi_mal if separate_mal else phi,
            theta,
            X,
            total if has_total else X,
            Z_nk,
            Z_sum if retain_mode > 0 else Z_nk,
            state_to_type if map_types else Z_nk,
            G,
            K,
            t_out,
            phi_stride_n,
            zsum_stride_n,
            zsum_stride_g,
            zsum_stride_k,
            _wrap_int64(seed),
            RETAIN_MODE=retain_mode,
            MAP_TYPES=map_types,
            SEPARATE_MAL=separate_mal,
            HAS_TOTAL=has_total,
            BLOCK_G=_BLOCK_G,
            num_warps=_NUM_WARPS,
        )
    else:
        _gibbs_z_kernel[grid](
            phi,
            psi_mal if separate_mal else phi,
            theta,
            order if sorted_k else Z_nk,
            X,
            total if has_total else X,
            Z_nk,
            Z_sum if retain_mode > 0 else Z_nk,  # never dereferenced when RETAIN_MODE == 0
            state_to_type if map_types else Z_nk,
            G,
            K,
            t_out,
            phi_stride_n,
            zsum_stride_n,
            zsum_stride_g,
            zsum_stride_k,
            _wrap_int64(seed),
            RETAIN_MODE=retain_mode,
            MAP_TYPES=map_types,
            SEPARATE_MAL=separate_mal,
            HAS_TOTAL=has_total,
            SORTED=sorted_k,
            BLOCK_G=_BLOCK_G,
            num_warps=_NUM_WARPS,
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
