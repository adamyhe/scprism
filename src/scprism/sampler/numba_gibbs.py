"""Fused SIMD-tiled Numba CPU Gibbs samplers (exact multinomial and Poisson).

Implements all five Gibbs deconvolution modes on CPU with zero ``(N, G, K)``
intermediate allocations per sweep:

* ``run_joint_numba`` -- full ``(N, G, K)`` posterior mean allocations.
* ``run_joint_merged_numba`` -- cell-type ``(N, G, n_types)`` allocations
  directly (skips the ``(N, G, K_state)`` block altogether).
* ``run_theta_only_numba`` -- shared-reference theta-only pass.
* ``run_theta_only_tumor_numba`` -- per-patient ``[psi_mal[n]; psi_env]``
  tumor-mode theta-only pass without materializing ``(N, K, G)``.
* ``run_joint_conditional_numba`` / ``run_joint_conditional_stats_numba`` --
  fixed-non-malignant conditional Gibbs for tumor embedding (full ``(N, G, K)``
  or reduced ``Z_gt`` ``(G, K)`` via ``O(n_workers * K * G)`` worker buffers).

Design highlights
-----------------
* **Native ``(K, G)`` reference layout tiled by ``B = 64`` genes**: every
  inner vector pass streams unit-stride along ``g`` so LLVM auto-vectorizes
  across AVX-512, AVX2, and ARM64 NEON with architecture-independent IR.
* **Lane-parallel Xoshiro256++ PRNG**: uses only shifts, XORs, adds, and
  rotates (zero integer multiplies), vectorizing cleanly on both AVX2 and
  AVX-512. Each sample ``n`` is seeded deterministically from ``(seed, n)``,
  making results bitwise identical across any ``n_jobs`` or row chunking.
* **Exact zero-squeeze + branchless 64-bit bitmasks**: for a complementary
  uniform ``V ~ Uniform(0, 1)``, ``V > n * p`` guarantees ``Binomial(n, p) = 0``
  (Bernoulli's inequality) and ``V > lam`` guarantees ``Poisson(lam) = 0``
  with zero ``log``/``exp`` calls and no cancellation near 1. Surviving lanes
  are packed into single ``uint64`` bitmasks per 64-gene tile and unpacked via
  hardware trailing-zero count (``llvm.cttz.i64``).
* **Vectorized BTRS / PTRS fast and slow attempt-1 checks**: Hörmann (1993)
  BTRS (``n * p >= 10``) and PTRS (``lam >= 10``) evaluate their quick-squeeze
  and first-attempt slow acceptance tests in contiguous SIMD batches using
  inlined polynomial ``exp`` / ``log`` and Stirling's tail; only the ~0.6%
  second-attempt draws call a compact scalar retry loop.
"""

from __future__ import annotations

import math

import numba
import numpy as np
from llvmlite import ir
from numba import prange
from numba.core import types as nb_types
from numba.extending import intrinsic

from .._threading import set_numba_threads
from ..optimization._kernels import _exp_nonpos_f64
from ._allocation import _parallel_is_safe

# Tile width B = 64 so every bucket mask fits in a single uint64 register.
_TILE_B = 64
_INV_2_53 = 1.0 / 9007199254740992.0
_HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)
_LN2 = math.log(2.0)

# Precomputed 1.0 / k lookup table for BINV / Poisson CDF inner loops.
_INV_INT = np.zeros(128, dtype=np.float64)
for _k in range(1, 128):
    _INV_INT[_k] = 1.0 / float(_k)


# ---------------------------------------------------------------------------
# Architecture-independent LLVM intrinsics & tiny math/PRNG primitives
# ---------------------------------------------------------------------------


@intrinsic
def _cttz_u64(typingctx, x):  # type: ignore[no-untyped-def]
    """Count trailing zeros of a nonzero uint64 (emits tzcnt/bsf/rbit+clz)."""
    sig = nb_types.int64(nb_types.uint64)

    def codegen(context, builder, signature, args):  # type: ignore[no-untyped-def]
        i64 = ir.IntType(64)
        i1 = ir.IntType(1)
        fnty = ir.FunctionType(i64, [i64, i1])
        fn = builder.module.declare_intrinsic("llvm.cttz", [i64], fnty=fnty)
        return builder.call(fn, [args[0], ir.Constant(i1, 1)])

    return sig, codegen


@intrinsic
def _f64_to_u64(typingctx, x):  # type: ignore[no-untyped-def]
    sig = nb_types.uint64(nb_types.float64)

    def codegen(context, builder, signature, args):  # type: ignore[no-untyped-def]
        return builder.bitcast(args[0], ir.IntType(64))

    return sig, codegen


@intrinsic
def _u64_to_f64(typingctx, x):  # type: ignore[no-untyped-def]
    sig = nb_types.float64(nb_types.uint64)

    def codegen(context, builder, signature, args):  # type: ignore[no-untyped-def]
        return builder.bitcast(args[0], ir.DoubleType())

    return sig, codegen


@numba.njit(inline="always")
def _rotl64(x: np.uint64, k: np.uint64) -> np.uint64:
    return np.uint64((x << k) | (x >> (np.uint64(64) - k)))


@numba.njit(inline="always")
def _splitmix64(state: np.uint64) -> tuple[np.uint64, np.uint64]:
    state = np.uint64(state + np.uint64(0x9E3779B97F4A7C15))
    z = state
    z = np.uint64((z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9))
    z = np.uint64((z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB))
    return state, np.uint64(z ^ (z >> np.uint64(31)))


@numba.njit(inline="always")
def _rng_init(seed: np.uint64) -> tuple[np.uint64, np.uint64, np.uint64, np.uint64]:
    st, s0 = _splitmix64(seed)
    st, s1 = _splitmix64(st)
    st, s2 = _splitmix64(st)
    _, s3 = _splitmix64(st)
    return s0, s1, s2, s3


@numba.njit(inline="always")
def _rng_u01_pos(
    s0: np.uint64, s1: np.uint64, s2: np.uint64, s3: np.uint64
) -> tuple[float, np.uint64, np.uint64, np.uint64, np.uint64]:
    """One Xoshiro256++ draw strictly in (0, 1)."""
    res = np.uint64(_rotl64(np.uint64(s0 + s3), np.uint64(23)) + s0)
    t = np.uint64(s1 << np.uint64(17))
    s2 ^= s0
    s3 ^= s1
    s1 ^= s2
    s0 ^= s3
    s2 ^= t
    s3 = _rotl64(s3, np.uint64(45))
    u = (np.float64(res >> np.uint64(11)) + 0.5) * _INV_2_53
    return u, s0, s1, s2, s3


@numba.njit(inline="always")
def _fast_log_f64(x: float) -> float:
    """Inlined SIMD-vectorizable natural log for finite x > 0 (max error < 5e-13)."""
    bits = _f64_to_u64(x)
    # Bias exponent so reduced mantissa m lies in [sqrt(0.5), sqrt(2)).
    adj = np.uint64(bits + np.uint64(0x3FF0000000000000 - 0x3FE6A09E667F3BCD))
    exp_i = np.int64(adj >> np.uint64(52)) - np.int64(1023)
    m_bits = np.uint64((adj & np.uint64(0x000FFFFFFFFFFFFF)) + np.uint64(0x3FE6A09E667F3BCD))
    m = _u64_to_f64(m_bits)
    s = (m - 1.0) / (m + 1.0)
    s2 = s * s
    s4 = s2 * s2
    p01 = 1.0 + s2 * (1.0 / 3.0)
    p23 = 0.2 + s2 * (1.0 / 7.0)
    p45 = (1.0 / 9.0) + s2 * (1.0 / 11.0)
    poly = p01 + s4 * (p23 + s4 * (p45 + s4 * (1.0 / 13.0)))
    return float(exp_i) * _LN2 + (2.0 * s) * poly


@numba.njit(inline="always")
def _fast_log1p_neg_vec(pp: float) -> float:
    """Branchless, libm-free accurate log(1 - pp) for pp in (0, 0.5]."""
    p2 = pp * pp
    c01 = 1.0 + pp * 0.5
    c23 = (1.0 / 3.0) + pp * 0.25
    c45 = 0.2 + pp * (1.0 / 6.0)
    c67 = (1.0 / 7.0) + pp * 0.125
    poly = -pp * ((c01 + p2 * c23) + (p2 * p2) * (c45 + p2 * c67))
    big = _fast_log_f64(1.0 - pp)
    return poly if pp < 0.06 else big


@numba.njit(inline="always")
def _stirling_tail_vec(k: float) -> float:
    """Branchless Stirling tail ``lgamma(k+1) - ((k+0.5)*log(k+1) - (k+1) + 0.5*log(2*pi))``."""
    kp1 = k + 1.0
    kp1sq = kp1 * kp1
    big = (1.0 / 12.0 - (1.0 / 360.0 - 1.0 / (1260.0 * kp1sq)) / kp1sq) / kp1
    r = 0.08106146679532726 if k == 0.0 else big
    r = 0.04134069595540929 if k == 1.0 else r
    r = 0.02767792568499834 if k == 2.0 else r
    r = 0.02079067210376509 if k == 3.0 else r
    r = 0.01664469118982119 if k == 4.0 else r
    r = 0.01387612882307075 if k == 5.0 else r
    r = 0.01189670994589177 if k == 6.0 else r
    r = 0.01041126526197210 if k == 7.0 else r
    r = 0.00925546218271273 if k == 8.0 else r
    r = 0.00833056343336287 if k == 9.0 else r
    return r


# ---------------------------------------------------------------------------
# Modular SIMD batch helpers (NOT force-inlined -> fast JIT, full AVX2/512)
# ---------------------------------------------------------------------------


@numba.njit(inline="always")
def _vec_u01_batch(
    st0: np.ndarray,
    st1: np.ndarray,
    st2: np.ndarray,
    st3: np.ndarray,
    out: np.ndarray,
    m: int,
) -> None:
    """Generate ``m`` independent Uniform(0, 1) draws via lane-parallel Xoshiro256++."""
    for b in range(m):
        s0 = st0[b]
        s1 = st1[b]
        s2 = st2[b]
        s3 = st3[b]
        sm = np.uint64(s0 + s3)
        rot = np.uint64((sm << np.uint64(23)) | (sm >> np.uint64(41)))
        res = np.uint64(rot + s0)
        t = np.uint64(s1 << np.uint64(17))
        s2 ^= s0
        s3 ^= s1
        s1 ^= s2
        s0 ^= s3
        s2 ^= t
        s3 = np.uint64((s3 << np.uint64(45)) | (s3 >> np.uint64(19)))
        st0[b] = s0
        st1[b] = s1
        st2[b] = s2
        st3[b] = s3
        out[b] = (np.float64(res >> np.uint64(11)) + 0.5) * _INV_2_53


@numba.njit(inline="always")
def _ptrs_accept_vec(
    lam: float, slam: float, bb: float, aa: float, fk: float, u0: float, v0: float
) -> bool:
    """Branchless (SIMD-vectorizable) PTRS slow acceptance test."""
    us = 0.5 - abs(u0 - 0.5)
    valid = (fk >= 0.0) & (~((us < 0.013) & (v0 > us)))
    fks = fk if fk >= 0.0 else 0.0
    uss = us if us > 1e-12 else 1e-12
    invalpha = 1.1239 + 1.1328 / (bb - 3.4)
    lhs = _fast_log_f64(v0 * invalpha * slam / (aa / (uss * uss) + bb))
    kp1 = fks + 1.0
    rhs = (
        (kp1 - lam)
        - (fks + 0.5) * _fast_log_f64(kp1 / lam)
        - _HALF_LOG_2PI
        - _stirling_tail_vec(fks)
    )
    return valid & (lhs <= rhs)


@numba.njit(inline="always")
def _btrs_accept_vec(
    nf: float, pp: float, spq: float, bb: float, aa: float, kf: float, u0: float, v0: float
) -> bool:
    """Branchless (SIMD-vectorizable) BTRS slow acceptance test."""
    q = 1.0 - pp
    us = 0.5 - abs(u0 - 0.5)
    valid = (kf >= 0.0) & (kf <= nf)
    kfs = kf if valid else 0.0
    uss = us if us > 1e-12 else 1e-12
    r = pp / q
    alp = (2.83 + 5.1 / bb) * spq
    mm = math.floor((nf + 1.0) * pp)
    n_m_1 = nf - mm + 1.0
    btrs_const = (
        (mm + 0.5) * _fast_log_f64((mm + 1.0) / (r * n_m_1))
        + _stirling_tail_vec(mm)
        + _stirling_tail_vec(nf - mm)
    )
    lv = _fast_log_f64(v0 * alp / (aa / (uss * uss) + bb))
    ub = (
        btrs_const
        + (nf + 1.0) * _fast_log_f64(n_m_1 / (nf - kfs + 1.0))
        + (kfs + 0.5) * _fast_log_f64(r * (nf - kfs + 1.0) / (kfs + 1.0))
        - _stirling_tail_vec(kfs)
        - _stirling_tail_vec(nf - kfs)
    )
    return valid & (lv <= ub)


@numba.njit(cache=True, error_model="numpy")
def _ptrs_retry_scalar(
    lam: float,
    slam: float,
    bb: float,
    aa: float,
    s0: np.uint64,
    s1: np.uint64,
    s2: np.uint64,
    s3: np.uint64,
) -> tuple[float, np.uint64, np.uint64, np.uint64, np.uint64]:
    two_a = 2.0 * aa
    bm2 = bb - 2.0
    while True:
        u0, s0, s1, s2, s3 = _rng_u01_pos(s0, s1, s2, s3)
        v0, s0, s1, s2, s3 = _rng_u01_pos(s0, s1, s2, s3)
        U = u0 - 0.5
        us = 0.5 - abs(U)
        kf = math.floor((two_a / us + bb) * U + lam + 0.43)
        if kf < 0.0:
            continue
        if (us >= 0.07 and bm2 * (0.9277 - v0) >= 3.6224) or _ptrs_accept_vec(
            lam, slam, bb, aa, kf, u0, v0
        ):
            return kf, s0, s1, s2, s3


@numba.njit(cache=True, error_model="numpy")
def _btrs_retry_scalar(
    nf: float,
    pp: float,
    spq: float,
    bb: float,
    aa: float,
    s0: np.uint64,
    s1: np.uint64,
    s2: np.uint64,
    s3: np.uint64,
) -> tuple[int, np.uint64, np.uint64, np.uint64, np.uint64]:
    two_a = 2.0 * aa
    cc = nf * pp + 0.5
    while True:
        u0, s0, s1, s2, s3 = _rng_u01_pos(s0, s1, s2, s3)
        v0, s0, s1, s2, s3 = _rng_u01_pos(s0, s1, s2, s3)
        U = u0 - 0.5
        us = 0.5 - abs(U)
        kf = math.floor((two_a / us + bb) * U + cc)
        if kf < 0.0 or kf > nf:
            continue
        if (us >= 0.07 and bb * (0.92 - v0) >= 4.2) or _btrs_accept_vec(
            nf, pp, spq, bb, aa, kf, u0, v0
        ):
            return int(kf), s0, s1, s2, s3


@numba.njit(cache=True, error_model="numpy")
def _log_gamma_nb(
    shape: float,
    s0: np.uint64,
    s1: np.uint64,
    s2: np.uint64,
    s3: np.uint64,
) -> tuple[float, np.uint64, np.uint64, np.uint64, np.uint64]:
    """Marsaglia-Tsang exact log Gamma(shape, 1) draw (underflow-free for shape < 1)."""
    if shape <= 0.0:
        return -math.inf, s0, s1, s2, s3
    boost = shape < 1.0
    sh = shape + 1.0 if boost else shape
    d = sh - 1.0 / 3.0
    c = 1.0 / math.sqrt(9.0 * d)
    while True:
        # Marsaglia polar standard normal
        while True:
            u1, s0, s1, s2, s3 = _rng_u01_pos(s0, s1, s2, s3)
            u2, s0, s1, s2, s3 = _rng_u01_pos(s0, s1, s2, s3)
            x = 2.0 * u1 - 1.0
            y = 2.0 * u2 - 1.0
            r2 = x * x + y * y
            if 0.0 < r2 < 1.0:
                x = x * math.sqrt(-2.0 * math.log(r2) / r2)
                break
        v = 1.0 + c * x
        if v <= 0.0:
            continue
        v3 = v * v * v
        u, s0, s1, s2, s3 = _rng_u01_pos(s0, s1, s2, s3)
        x2 = x * x
        if u < 1.0 - 0.0331 * x2 * x2 or math.log(u) < 0.5 * x2 + d * (1.0 - v3 + math.log(v3)):
            lg = math.log(d * v3)
            if boost:
                u2, s0, s1, s2, s3 = _rng_u01_pos(s0, s1, s2, s3)
                lg += math.log(u2) / shape
            return lg, s0, s1, s2, s3


# ---------------------------------------------------------------------------
# Single-sample core chains (shared by serial and parallel batch drivers)
# ---------------------------------------------------------------------------


@numba.njit(cache=True, error_model="numpy")
def _gibbs_exact_sample_nb(
    X_n: np.ndarray,  # (G,) int64 (nonnegative)
    phi_kg: np.ndarray,  # (K, G) float64, C-contiguous (or env rows in tumor mode)
    phi_mal_n: np.ndarray,  # (G,) if tumor_mode else empty(0)
    tumor_mode: bool,
    col_map: np.ndarray,  # (K,) int32 mapping k -> row of Z_acc (unused if not store_z)
    Z_acc: np.ndarray,  # (M_out, G) float64 accumulator (unused if not store_z)
    store_z: bool,
    theta_fixed_n: np.ndarray,  # (K,) if conditional else empty(0)
    fixed_mask: np.ndarray,  # (K,) bool if conditional else empty(0)
    conditional: bool,
    max_iter: int,
    burn_in: int,
    thinning: int,
    inv_ret: float,
    alpha: float,
    inv_int: np.ndarray,
    seed_u64: np.uint64,
    theta_out_n: np.ndarray,  # (K,)
    theta_cv_out_n: np.ndarray,  # (K,)
    compute_elbo: bool,
    theta_init_n: np.ndarray,  # (K,) if has_theta_init else empty(0)
    has_theta_init: bool,
) -> float:
    """Run one exact-multinomial Gibbs chain (joint, merged, theta-only, tumor, or conditional)."""
    G = X_n.shape[0]
    K = (phi_kg.shape[0] + 1) if tumor_mode else phi_kg.shape[0]
    B = _TILE_B

    s0, s1, s2, s3 = _rng_init(seed_u64)
    st0 = np.empty(B, dtype=np.uint64)
    st1 = np.empty(B, dtype=np.uint64)
    st2 = np.empty(B, dtype=np.uint64)
    st3 = np.empty(B, dtype=np.uint64)
    sm_st = np.uint64(seed_u64 ^ np.uint64(0xBF58476D1CE4E5B9))
    for b in range(B):
        sm_st, st0[b] = _splitmix64(sm_st)
        sm_st, st1[b] = _splitmix64(sm_st)
        sm_st, st2[b] = _splitmix64(sm_st)
        sm_st, st3[b] = _splitmix64(sm_st)

    theta = np.empty(K, dtype=np.float64)
    theta_mean = np.zeros(K, dtype=np.float64)
    theta_m2 = np.zeros(K, dtype=np.float64)
    n_ret_seen = 0
    Z_nk = np.empty(K, dtype=np.float64)
    order = np.arange(K, dtype=np.int32)

    tau = 1.0
    n_free = K
    if conditional:
        fixed_sum = 0.0
        n_free = 0
        for k in range(K):
            if fixed_mask[k]:
                fixed_sum += theta_fixed_n[k]
            else:
                n_free += 1
        tau = 1.0 - fixed_sum
        if tau < 0.0:
            tau = 0.0
        init_free = tau / float(n_free) if n_free > 0 else 0.0
        for k in range(K):
            if has_theta_init:
                theta[k] = theta_fixed_n[k] if fixed_mask[k] else theta_init_n[k]
            else:
                theta[k] = theta_fixed_n[k] if fixed_mask[k] else init_free
    elif has_theta_init:
        for k in range(K):
            theta[k] = theta_init_n[k]
    else:
        inv_k0 = 1.0 / float(K)
        for k in range(K):
            theta[k] = inv_k0
    if has_theta_init and K > 8:
        for i_s in range(1, K):
            key = order[i_s]
            th_key = theta[key]
            j_s = i_s - 1
            while j_s >= 0 and theta[order[j_s]] < th_key:
                order[j_s + 1] = order[j_s]
                j_s -= 1
            order[j_s + 1] = key

    # Tile scratch buffers (all L1-resident at B = 64 -> ~512 bytes each).
    s_rem = np.empty(B, dtype=np.float64)
    n_rem = np.empty(B, dtype=np.int64)
    pp_buf = np.empty(B, dtype=np.float64)
    np_buf = np.empty(B, dtype=np.float64)
    flip_buf = np.empty(B, dtype=np.uint8)
    u_buf = np.empty(B, dtype=np.float64)
    v_buf = np.empty(B, dtype=np.float64)

    med_idx = np.empty(B, dtype=np.int32)
    med_n = np.empty(B, dtype=np.int64)
    med_pp = np.empty(B, dtype=np.float64)
    med_pk = np.empty(B, dtype=np.float64)
    med_u = np.empty(B, dtype=np.float64)
    med_flip = np.empty(B, dtype=np.uint8)

    big_idx = np.empty(B, dtype=np.int32)
    big_n = np.empty(B, dtype=np.int64)
    big_pp = np.empty(B, dtype=np.float64)
    big_spq = np.empty(B, dtype=np.float64)
    big_bb = np.empty(B, dtype=np.float64)
    big_aa = np.empty(B, dtype=np.float64)
    big_u0 = np.empty(B, dtype=np.float64)
    big_v0 = np.empty(B, dtype=np.float64)
    big_kf = np.empty(B, dtype=np.float64)
    big_ok = np.empty(B, dtype=np.uint8)
    big_flip = np.empty(B, dtype=np.uint8)

    slow_idx = np.empty(B + 1, dtype=np.int32)
    slow_nf = np.empty(B, dtype=np.float64)
    slow_pp = np.empty(B, dtype=np.float64)
    slow_spq = np.empty(B, dtype=np.float64)
    slow_bb = np.empty(B, dtype=np.float64)
    slow_aa = np.empty(B, dtype=np.float64)
    slow_kf = np.empty(B, dtype=np.float64)
    slow_u0 = np.empty(B, dtype=np.float64)
    slow_v0 = np.empty(B, dtype=np.float64)
    slow_ok = np.empty(B, dtype=np.uint8)

    elbo_acc = 0.0
    for it in range(max_iter):
        retain = it >= burn_in and ((it - burn_in) % thinning == 0)
        write_z = store_z and retain
        track_elbo = compute_elbo and retain
        elbo_lfact = 0.0
        for k in range(K):
            Z_nk[k] = 0.0

        # Insertion sort states by descending theta so dominant states exhaust n_rem first.
        for i in range(1, K):
            key = order[i]
            th_key = theta[key]
            j = i - 1
            while j >= 0 and theta[order[j]] < th_key:
                order[j + 1] = order[j]
                j -= 1
            order[j + 1] = key

        for g0 in range(0, G, B):
            m = G - g0
            if m > B:
                m = B

            for b in range(m):
                s_rem[b] = 0.0
                n_rem[b] = X_n[g0 + b]

            if tumor_mode:
                tk0 = theta[0]
                for b in range(m):
                    s_rem[b] += phi_mal_n[g0 + b] * tk0
                for k in range(1, K):
                    tk = theta[k]
                    row = phi_kg[k - 1]
                    for b in range(m):
                        s_rem[b] += row[g0 + b] * tk
            else:
                for k in range(K):
                    tk = theta[k]
                    row = phi_kg[k]
                    for b in range(m):
                        s_rem[b] += row[g0 + b] * tk

            for j in range(K):
                k = order[j]
                tk = theta[k]
                col = col_map[k] if write_z else 0

                any_alive = 0
                for b in range(m):
                    if n_rem[b] > 0:
                        any_alive = 1
                        break
                if any_alive == 0:
                    break

                if j == K - 1:
                    zk_sum = 0.0
                    for b in range(m):
                        nr = n_rem[b]
                        if nr > 0:
                            fk = float(nr)
                            zk_sum += fk
                            n_rem[b] = 0
                            if write_z:
                                Z_acc[col, g0 + b] += fk * inv_ret
                            if track_elbo and nr > 1:
                                elbo_lfact += math.lgamma(fk + 1.0)
                    Z_nk[k] += zk_sum
                    break

                # Compute conditional p = wk / s_rem, fold to pp <= 0.5, and update s_rem.
                if tumor_mode and k == 0:
                    for b in range(m):
                        wk = phi_mal_n[g0 + b] * tk
                        sr = s_rem[b]
                        s_rem[b] = sr - wk
                        nr = n_rem[b]
                        valid = (nr > 0) & (sr > 0.0) & (wk > 0.0)
                        p = wk / sr if valid else 0.0
                        take_all = valid & (p >= 1.0)
                        fl = p > 0.5
                        pp = (1.0 - p) if fl else p
                        pp_buf[b] = 0.0 if (take_all or not valid) else pp
                        np_buf[b] = -1.0 if take_all else (float(nr) * pp if valid else 0.0)
                        flip_buf[b] = np.uint8(1) if (fl or take_all) else np.uint8(0)
                else:
                    row = phi_kg[k - 1 if tumor_mode else k]
                    for b in range(m):
                        wk = row[g0 + b] * tk
                        sr = s_rem[b]
                        s_rem[b] = sr - wk
                        nr = n_rem[b]
                        valid = (nr > 0) & (sr > 0.0) & (wk > 0.0)
                        p = wk / sr if valid else 0.0
                        take_all = valid & (p >= 1.0)
                        fl = p > 0.5
                        pp = (1.0 - p) if fl else p
                        pp_buf[b] = 0.0 if (take_all or not valid) else pp
                        np_buf[b] = -1.0 if take_all else (float(nr) * pp if valid else 0.0)
                        flip_buf[b] = np.uint8(1) if (fl or take_all) else np.uint8(0)

                _vec_u01_batch(st0, st1, st2, st3, u_buf, m)

                # Branchless single-uint64 bucket bitmasks.
                ma = np.uint64(0)
                mt = np.uint64(0)
                mm = np.uint64(0)
                mb = np.uint64(0)
                for b in range(m):
                    npp = np_buf[b]
                    ub = u_buf[b]
                    bit = np.uint64(1) << np.uint64(b)
                    is_all = (npp < 0.0) | ((npp > 0.0) & (ub > npp) & (flip_buf[b] != 0))
                    surv = (npp > 0.0) & (ub <= npp)
                    lt1 = npp < 1.0
                    lt10 = npp < 10.0
                    ma |= bit if is_all else np.uint64(0)
                    mt |= bit if (surv & lt1) else np.uint64(0)
                    mm |= bit if (surv & (not lt1) & lt10) else np.uint64(0)
                    mb |= bit if (surv & (not lt10)) else np.uint64(0)

                zk_sum = 0.0

                # 0) Take-all lanes (p >= 1 or zero-squeezed flipped draws)
                while ma != np.uint64(0):
                    b = _cttz_u64(ma)
                    ma &= ma - np.uint64(1)
                    nr = n_rem[b]
                    n_rem[b] = 0
                    fk = float(nr)
                    zk_sum += fk
                    if write_z:
                        Z_acc[col, g0 + b] += fk * inv_ret
                    if track_elbo and nr > 1:
                        elbo_lfact += math.lgamma(fk + 1.0)

                # 1) Tiny survivors (n * pp < 1 and v <= n * pp)
                while mt != np.uint64(0):
                    b = _cttz_u64(mt)
                    mt &= mt - np.uint64(1)
                    nr = n_rem[b]
                    nf = float(nr)
                    pp = pp_buf[b]
                    v = u_buf[b]
                    x = nf * _fast_log1p_neg_vec(pp)
                    p_gt0 = (
                        -x * (1.0 + x * (0.5 + x * ((1.0 / 6.0) + x * (1.0 / 24.0))))
                        if x > -1e-4
                        else 1.0 - _exp_nonpos_f64(x)
                    )
                    if v > p_gt0:
                        x_draw = 0
                    else:
                        rem = p_gt0 - v
                        pk = 1.0 - p_gt0
                        r = pp / (1.0 - pp)
                        kk = 1
                        x_draw = nr
                        while kk < nr:
                            inv_k = inv_int[kk] if kk < 128 else 1.0 / float(kk)
                            pk *= (nf - float(kk) + 1.0) * r * inv_k
                            if rem < pk:
                                x_draw = kk
                                break
                            rem -= pk
                            kk += 1
                    zk = nr - x_draw if flip_buf[b] != 0 else x_draw
                    if zk > 0:
                        n_rem[b] = nr - zk
                        fk = float(zk)
                        zk_sum += fk
                        if write_z:
                            Z_acc[col, g0 + b] += fk * inv_ret
                        if track_elbo and zk > 1:
                            elbo_lfact += math.lgamma(fk + 1.0)

                # 2) Medium (1 <= n * pp < 10): SIMD p0 + BINV
                n_med = 0
                while mm != np.uint64(0):
                    b = _cttz_u64(mm)
                    mm &= mm - np.uint64(1)
                    med_idx[n_med] = b
                    med_n[n_med] = n_rem[b]
                    med_pp[n_med] = pp_buf[b]
                    med_u[n_med] = u_buf[b]
                    med_flip[n_med] = flip_buf[b]
                    n_med += 1

                if n_med > 0:
                    for i in range(n_med):
                        med_pk[i] = _exp_nonpos_f64(
                            float(med_n[i]) * _fast_log1p_neg_vec(med_pp[i])
                        )
                    for i in range(n_med):
                        b = med_idx[i]
                        nr = med_n[i]
                        nf = float(nr)
                        pp = med_pp[i]
                        u = med_u[i]
                        pk = med_pk[i]
                        r = pp / (1.0 - pp)
                        kk = 0
                        x_draw = nr
                        while kk < nr:
                            if u <= pk:
                                x_draw = kk
                                break
                            u -= pk
                            kp1 = kk + 1
                            inv_kp1 = inv_int[kp1] if kp1 < 128 else 1.0 / float(kp1)
                            pk *= (nf - float(kk)) * r * inv_kp1
                            kk = kp1
                        zk = nr - x_draw if med_flip[i] != 0 else x_draw
                        if zk > 0:
                            n_rem[b] = nr - zk
                            fk = float(zk)
                            zk_sum += fk
                            if write_z:
                                Z_acc[col, g0 + b] += fk * inv_ret
                            if track_elbo and zk > 1:
                                elbo_lfact += math.lgamma(fk + 1.0)

                # 3) Large (n * pp >= 10): SIMD BTRS fast + SIMD attempt-1 slow + scalar retry
                n_big = 0
                while mb != np.uint64(0):
                    b = _cttz_u64(mb)
                    mb &= mb - np.uint64(1)
                    big_idx[n_big] = b
                    big_n[n_big] = n_rem[b]
                    big_pp[n_big] = pp_buf[b]
                    big_u0[n_big] = u_buf[b]
                    big_flip[n_big] = flip_buf[b]
                    n_big += 1

                if n_big > 0:
                    _vec_u01_batch(st0, st1, st2, st3, v_buf, n_big)
                    for i in range(n_big):
                        nf = float(big_n[i])
                        pp = big_pp[i]
                        u0 = big_u0[i]
                        v0 = v_buf[i]
                        big_v0[i] = v0
                        spq = math.sqrt(nf * pp * (1.0 - pp))
                        big_spq[i] = spq
                        bb = 1.15 + 2.53 * spq
                        aa = -0.0873 + 0.0248 * bb + 0.01 * pp
                        big_bb[i] = bb
                        big_aa[i] = aa
                        cc = nf * pp + 0.5
                        U = u0 - 0.5
                        us = 0.5 - abs(U)
                        kf = math.floor((2.0 * aa / us + bb) * U + cc)
                        big_kf[i] = kf
                        ok = (kf >= 0.0) & (kf <= nf) & (us >= 0.07) & (bb * (0.92 - v0) >= 4.2)
                        big_ok[i] = np.uint8(1) if ok else np.uint8(0)
                    n_slow = 0
                    for i in range(n_big):
                        if big_ok[i] != 0:
                            b = big_idx[i]
                            nr = big_n[i]
                            x_draw = int(big_kf[i])
                            zk = nr - x_draw if big_flip[i] != 0 else x_draw
                            if zk > 0:
                                n_rem[b] = nr - zk
                                fk = float(zk)
                                zk_sum += fk
                                if write_z:
                                    Z_acc[col, g0 + b] += fk * inv_ret
                                if track_elbo and zk > 1:
                                    elbo_lfact += math.lgamma(fk + 1.0)
                        else:
                            slow_idx[n_slow] = i
                            n_slow += 1

                    if n_slow > 0:
                        for jj in range(n_slow):
                            i = slow_idx[jj]
                            slow_nf[jj] = float(big_n[i])
                            slow_pp[jj] = big_pp[i]
                            slow_spq[jj] = big_spq[i]
                            slow_bb[jj] = big_bb[i]
                            slow_aa[jj] = big_aa[i]
                            slow_kf[jj] = big_kf[i]
                            slow_u0[jj] = big_u0[i]
                            slow_v0[jj] = big_v0[i]
                        for jj in range(n_slow):
                            ok = _btrs_accept_vec(
                                slow_nf[jj],
                                slow_pp[jj],
                                slow_spq[jj],
                                slow_bb[jj],
                                slow_aa[jj],
                                slow_kf[jj],
                                slow_u0[jj],
                                slow_v0[jj],
                            )
                            slow_ok[jj] = np.uint8(1) if ok else np.uint8(0)
                        for jj in range(n_slow):
                            i = slow_idx[jj]
                            b = big_idx[i]
                            nr = big_n[i]
                            if slow_ok[jj] != 0:
                                x_draw = int(slow_kf[jj])
                            else:
                                x_draw, s0, s1, s2, s3 = _btrs_retry_scalar(
                                    slow_nf[jj],
                                    slow_pp[jj],
                                    slow_spq[jj],
                                    slow_bb[jj],
                                    slow_aa[jj],
                                    s0,
                                    s1,
                                    s2,
                                    s3,
                                )
                            zk = nr - x_draw if big_flip[i] != 0 else x_draw
                            if zk > 0:
                                n_rem[b] = nr - zk
                                fk = float(zk)
                                zk_sum += fk
                                if write_z:
                                    Z_acc[col, g0 + b] += fk * inv_ret
                                if track_elbo and zk > 1:
                                    elbo_lfact += math.lgamma(fk + 1.0)

                Z_nk[k] += zk_sum

        # Dirichlet draw via Gamma
        cond_elbo_log = 0.0
        if conditional:
            if tau > 0.0 and n_free > 0:
                max_lg = -math.inf
                for k in range(K):
                    if not fixed_mask[k]:
                        lg, s0, s1, s2, s3 = _log_gamma_nb(Z_nk[k] + alpha, s0, s1, s2, s3)
                        theta[k] = lg
                        if lg > max_lg:
                            max_lg = lg
                g_sum = 0.0
                for k in range(K):
                    if not fixed_mask[k]:
                        g_sum += _exp_nonpos_f64(theta[k] - max_lg)
                if track_elbo:
                    log_norm = max_lg + math.log(g_sum)
                    log_tau = math.log(tau)
                    for k in range(K):
                        if not fixed_mask[k]:
                            ltk = log_tau + theta[k] - log_norm
                            cond_elbo_log += (Z_nk[k] + (alpha - 1.0)) * ltk
                        else:
                            tfk = theta_fixed_n[k]
                            if tfk > 0.0:
                                cond_elbo_log += (Z_nk[k] + (alpha - 1.0)) * math.log(tfk)
                scale_g = tau / g_sum
                for k in range(K):
                    if not fixed_mask[k]:
                        theta[k] = _exp_nonpos_f64(theta[k] - max_lg) * scale_g
                    else:
                        theta[k] = theta_fixed_n[k]
            else:
                for k in range(K):
                    tfk = theta_fixed_n[k] if fixed_mask[k] else 0.0
                    theta[k] = tfk
                    if track_elbo and fixed_mask[k] and tfk > 0.0:
                        cond_elbo_log += (Z_nk[k] + (alpha - 1.0)) * math.log(tfk)
        else:
            max_lg = -math.inf
            for k in range(K):
                lg, s0, s1, s2, s3 = _log_gamma_nb(Z_nk[k] + alpha, s0, s1, s2, s3)
                theta[k] = lg
                if lg > max_lg:
                    max_lg = lg
            g_sum = 0.0
            for k in range(K):
                ek = _exp_nonpos_f64(theta[k] - max_lg)
                theta[k] = ek
                g_sum += ek
            inv_g = 1.0 / g_sum
            for k in range(K):
                theta[k] *= inv_g

        if retain:
            n_ret_seen += 1
            inv_nr = 1.0 / float(n_ret_seen)
            for k in range(K):
                tk = theta[k]
                delta = tk - theta_mean[k]
                nm = theta_mean[k] + delta * inv_nr
                theta_mean[k] = nm
                theta_m2[k] += delta * (tk - nm)
            if track_elbo:
                if conditional:
                    elbo_acc += -elbo_lfact + cond_elbo_log
                else:
                    lfact_znk = 0.0
                    for k in range(K):
                        znk = Z_nk[k]
                        if znk > 1.0:
                            lfact_znk += math.lgamma(znk + 1.0)
                    elbo_acc += lfact_znk - elbo_lfact

    for k in range(K):
        tm = theta_mean[k]
        theta_out_n[k] = tm
        if conditional and (fixed_mask[k] or tau <= 0.0):
            theta_cv_out_n[k] = 0.0
        elif tm > 0.0:
            var = theta_m2[k] * inv_ret
            theta_cv_out_n[k] = math.sqrt(var) / tm if var > 0.0 else 0.0
        else:
            theta_cv_out_n[k] = math.nan
    return elbo_acc * inv_ret if compute_elbo else 0.0


@numba.njit(cache=True, error_model="numpy")
def _gibbs_poisson_sample_nb(
    X_n: np.ndarray,  # (G,) float64 (nonnegative)
    phi_kg: np.ndarray,  # (K, G) float64, C-contiguous (or env rows in tumor mode)
    phi_mal_n: np.ndarray,  # (G,) if tumor_mode else empty(0)
    tumor_mode: bool,
    col_map: np.ndarray,  # (K,) int32
    Z_acc: np.ndarray,  # (M_out, G) float64
    store_z: bool,
    theta_fixed_n: np.ndarray,
    fixed_mask: np.ndarray,
    conditional: bool,
    max_iter: int,
    burn_in: int,
    thinning: int,
    inv_ret: float,
    alpha: float,
    inv_int: np.ndarray,
    seed_u64: np.uint64,
    theta_out_n: np.ndarray,
    theta_cv_out_n: np.ndarray,
    theta_init_n: np.ndarray,
    has_theta_init: bool,
) -> None:
    """Run one Poisson-allocation Gibbs chain (joint, merged, theta-only, tumor, or conditional)."""
    G = X_n.shape[0]
    K = (phi_kg.shape[0] + 1) if tumor_mode else phi_kg.shape[0]
    B = _TILE_B

    s0, s1, s2, s3 = _rng_init(seed_u64)
    st0 = np.empty(B, dtype=np.uint64)
    st1 = np.empty(B, dtype=np.uint64)
    st2 = np.empty(B, dtype=np.uint64)
    st3 = np.empty(B, dtype=np.uint64)
    sm_st = np.uint64(seed_u64 ^ np.uint64(0x94D049BB133111EB))
    for b in range(B):
        sm_st, st0[b] = _splitmix64(sm_st)
        sm_st, st1[b] = _splitmix64(sm_st)
        sm_st, st2[b] = _splitmix64(sm_st)
        sm_st, st3[b] = _splitmix64(sm_st)

    theta = np.empty(K, dtype=np.float64)
    theta_mean = np.zeros(K, dtype=np.float64)
    theta_m2 = np.zeros(K, dtype=np.float64)
    n_ret_seen = 0
    Z_nk = np.empty(K, dtype=np.float64)

    tau = 1.0
    n_free = K
    if conditional:
        fixed_sum = 0.0
        n_free = 0
        for k in range(K):
            if fixed_mask[k]:
                fixed_sum += theta_fixed_n[k]
            else:
                n_free += 1
        tau = 1.0 - fixed_sum
        if tau < 0.0:
            tau = 0.0
        init_free = tau / float(n_free) if n_free > 0 else 0.0
        for k in range(K):
            if has_theta_init:
                theta[k] = theta_fixed_n[k] if fixed_mask[k] else theta_init_n[k]
            else:
                theta[k] = theta_fixed_n[k] if fixed_mask[k] else init_free
    elif has_theta_init:
        for k in range(K):
            theta[k] = theta_init_n[k]
    else:
        inv_k0 = 1.0 / float(K)
        for k in range(K):
            theta[k] = inv_k0

    s_tot = np.empty(B, dtype=np.float64)
    scale = np.empty(B, dtype=np.float64)
    lam_buf = np.empty(B, dtype=np.float64)
    u_buf = np.empty(B, dtype=np.float64)
    v_buf = np.empty(B, dtype=np.float64)

    med_idx = np.empty(B, dtype=np.int32)
    med_lam = np.empty(B, dtype=np.float64)
    med_pk = np.empty(B, dtype=np.float64)
    med_u = np.empty(B, dtype=np.float64)

    big_idx = np.empty(B, dtype=np.int32)
    big_lam = np.empty(B, dtype=np.float64)
    big_slam = np.empty(B, dtype=np.float64)
    big_u0 = np.empty(B, dtype=np.float64)
    big_v0 = np.empty(B, dtype=np.float64)
    big_kf = np.empty(B, dtype=np.float64)
    big_bb = np.empty(B, dtype=np.float64)
    big_aa = np.empty(B, dtype=np.float64)
    big_ok = np.empty(B, dtype=np.uint8)

    slow_idx = np.empty(B + 1, dtype=np.int32)
    slow_lam = np.empty(B, dtype=np.float64)
    slow_slam = np.empty(B, dtype=np.float64)
    slow_bb = np.empty(B, dtype=np.float64)
    slow_aa = np.empty(B, dtype=np.float64)
    slow_kf = np.empty(B, dtype=np.float64)
    slow_u0 = np.empty(B, dtype=np.float64)
    slow_v0 = np.empty(B, dtype=np.float64)
    slow_ok = np.empty(B, dtype=np.uint8)

    for it in range(max_iter):
        retain = it >= burn_in and ((it - burn_in) % thinning == 0)
        write_z = store_z and retain
        for k in range(K):
            Z_nk[k] = 0.0

        for g0 in range(0, G, B):
            m = G - g0
            if m > B:
                m = B

            for b in range(m):
                s_tot[b] = 0.0
            if tumor_mode:
                tk0 = theta[0]
                for b in range(m):
                    s_tot[b] += phi_mal_n[g0 + b] * tk0
                for k in range(1, K):
                    tk = theta[k]
                    row = phi_kg[k - 1]
                    for b in range(m):
                        s_tot[b] += row[g0 + b] * tk
            else:
                for k in range(K):
                    tk = theta[k]
                    row = phi_kg[k]
                    for b in range(m):
                        s_tot[b] += row[g0 + b] * tk

            for b in range(m):
                st = s_tot[b]
                scale[b] = X_n[g0 + b] / st if st > 0.0 else 0.0

            for k in range(K):
                tk = theta[k]
                col = col_map[k] if write_z else 0

                if tumor_mode and k == 0:
                    for b in range(m):
                        lam_buf[b] = phi_mal_n[g0 + b] * tk * scale[b]
                else:
                    row = phi_kg[k - 1 if tumor_mode else k]
                    for b in range(m):
                        lam_buf[b] = row[g0 + b] * tk * scale[b]
                _vec_u01_batch(st0, st1, st2, st3, u_buf, m)

                mt = np.uint64(0)
                mm = np.uint64(0)
                mb = np.uint64(0)
                for b in range(m):
                    lam = lam_buf[b]
                    alive = u_buf[b] <= lam
                    bit = np.uint64(1) << np.uint64(b)
                    lt1 = lam < 1.0
                    lt10 = lam < 10.0
                    mt |= bit if (alive & lt1) else np.uint64(0)
                    mm |= bit if (alive & (not lt1) & lt10) else np.uint64(0)
                    mb |= bit if (not lt10) else np.uint64(0)

                zk_sum = 0.0

                # 1) Tiny (< 1 and v <= lam)
                while mt != np.uint64(0):
                    b = _cttz_u64(mt)
                    mt &= mt - np.uint64(1)
                    lam = lam_buf[b]
                    v = u_buf[b]
                    p_gt0 = (
                        lam * (1.0 - lam * (0.5 - lam * ((1.0 / 6.0) - lam * (1.0 / 24.0))))
                        if lam < 1e-4
                        else 1.0 - _exp_nonpos_f64(-lam)
                    )
                    if v > p_gt0:
                        continue
                    rem = p_gt0 - v
                    pk = 1.0 - p_gt0
                    kk = 1
                    while True:
                        inv_k = inv_int[kk] if kk < 128 else 1.0 / float(kk)
                        pk *= lam * inv_k
                        if rem < pk or pk == 0.0:
                            break
                        rem -= pk
                        kk += 1
                    fk = float(kk)
                    zk_sum += fk
                    if write_z:
                        Z_acc[col, g0 + b] += fk * inv_ret

                # 2) Medium (1 <= lam < 10)
                n_med = 0
                while mm != np.uint64(0):
                    b = _cttz_u64(mm)
                    mm &= mm - np.uint64(1)
                    med_idx[n_med] = b
                    med_lam[n_med] = lam_buf[b]
                    med_u[n_med] = u_buf[b]
                    n_med += 1

                if n_med > 0:
                    for i in range(n_med):
                        med_pk[i] = _exp_nonpos_f64(-med_lam[i])
                    for i in range(n_med):
                        u = med_u[i]
                        pk = med_pk[i]
                        lam = med_lam[i]
                        kk = 0
                        while u > pk and pk > 0.0:
                            u -= pk
                            kk += 1
                            inv_k = inv_int[kk] if kk < 128 else 1.0 / float(kk)
                            pk *= lam * inv_k
                        if kk > 0:
                            fk = float(kk)
                            zk_sum += fk
                            if write_z:
                                Z_acc[col, g0 + med_idx[i]] += fk * inv_ret

                # 3) Large (lam >= 10): SIMD PTRS fast + SIMD attempt-1 slow + scalar retry
                n_big = 0
                while mb != np.uint64(0):
                    b = _cttz_u64(mb)
                    mb &= mb - np.uint64(1)
                    big_idx[n_big] = b
                    big_lam[n_big] = lam_buf[b]
                    big_u0[n_big] = u_buf[b]
                    n_big += 1

                if n_big > 0:
                    _vec_u01_batch(st0, st1, st2, st3, v_buf, n_big)
                    for i in range(n_big):
                        lam = big_lam[i]
                        u0 = big_u0[i]
                        v0 = v_buf[i]
                        big_v0[i] = v0
                        slam = math.sqrt(lam)
                        big_slam[i] = slam
                        bb = 0.931 + 2.53 * slam
                        aa = -0.059 + 0.02483 * bb
                        big_bb[i] = bb
                        big_aa[i] = aa
                        U = u0 - 0.5
                        us = 0.5 - abs(U)
                        kf = math.floor((2.0 * aa / us + bb) * U + lam + 0.43)
                        big_kf[i] = kf
                        ok = (kf >= 0.0) & (us >= 0.07) & ((bb - 2.0) * (0.9277 - v0) >= 3.6224)
                        big_ok[i] = np.uint8(1) if ok else np.uint8(0)
                    n_slow = 0
                    if not write_z:
                        for i in range(n_big):
                            ok = big_ok[i] != 0
                            zk_sum += big_kf[i] if ok else 0.0
                            slow_idx[n_slow] = i
                            n_slow += 0 if ok else 1
                    else:
                        for i in range(n_big):
                            if big_ok[i] != 0:
                                fk = big_kf[i]
                                zk_sum += fk
                                Z_acc[col, g0 + big_idx[i]] += fk * inv_ret
                            else:
                                slow_idx[n_slow] = i
                                n_slow += 1

                    if n_slow > 0:
                        for jj in range(n_slow):
                            i = slow_idx[jj]
                            slow_lam[jj] = big_lam[i]
                            slow_slam[jj] = big_slam[i]
                            slow_bb[jj] = big_bb[i]
                            slow_aa[jj] = big_aa[i]
                            slow_kf[jj] = big_kf[i]
                            slow_u0[jj] = big_u0[i]
                            slow_v0[jj] = big_v0[i]
                        for jj in range(n_slow):
                            ok = _ptrs_accept_vec(
                                slow_lam[jj],
                                slow_slam[jj],
                                slow_bb[jj],
                                slow_aa[jj],
                                slow_kf[jj],
                                slow_u0[jj],
                                slow_v0[jj],
                            )
                            slow_ok[jj] = np.uint8(1) if ok else np.uint8(0)
                        for jj in range(n_slow):
                            i = slow_idx[jj]
                            if slow_ok[jj] != 0:
                                fk = slow_kf[jj]
                            else:
                                fk, s0, s1, s2, s3 = _ptrs_retry_scalar(
                                    slow_lam[jj],
                                    slow_slam[jj],
                                    slow_bb[jj],
                                    slow_aa[jj],
                                    s0,
                                    s1,
                                    s2,
                                    s3,
                                )
                            zk_sum += fk
                            if write_z:
                                Z_acc[col, g0 + big_idx[i]] += fk * inv_ret

                Z_nk[k] += zk_sum

        if conditional:
            if tau > 0.0 and n_free > 0:
                max_lg = -math.inf
                for k in range(K):
                    if not fixed_mask[k]:
                        lg, s0, s1, s2, s3 = _log_gamma_nb(Z_nk[k] + alpha, s0, s1, s2, s3)
                        theta[k] = lg
                        if lg > max_lg:
                            max_lg = lg
                g_sum = 0.0
                for k in range(K):
                    if not fixed_mask[k]:
                        ek = _exp_nonpos_f64(theta[k] - max_lg)
                        theta[k] = ek
                        g_sum += ek
                scale_g = tau / g_sum
                for k in range(K):
                    if not fixed_mask[k]:
                        theta[k] *= scale_g
                    else:
                        theta[k] = theta_fixed_n[k]
            else:
                for k in range(K):
                    theta[k] = theta_fixed_n[k] if fixed_mask[k] else 0.0
        else:
            max_lg = -math.inf
            for k in range(K):
                lg, s0, s1, s2, s3 = _log_gamma_nb(Z_nk[k] + alpha, s0, s1, s2, s3)
                theta[k] = lg
                if lg > max_lg:
                    max_lg = lg
            g_sum = 0.0
            for k in range(K):
                ek = _exp_nonpos_f64(theta[k] - max_lg)
                theta[k] = ek
                g_sum += ek
            inv_g = 1.0 / g_sum
            for k in range(K):
                theta[k] *= inv_g

        if retain:
            n_ret_seen += 1
            inv_nr = 1.0 / float(n_ret_seen)
            for k in range(K):
                tk = theta[k]
                delta = tk - theta_mean[k]
                nm = theta_mean[k] + delta * inv_nr
                theta_mean[k] = nm
                theta_m2[k] += delta * (tk - nm)

    for k in range(K):
        tm = theta_mean[k]
        theta_out_n[k] = tm
        if conditional and (fixed_mask[k] or tau <= 0.0):
            theta_cv_out_n[k] = 0.0
        elif tm > 0.0:
            var = theta_m2[k] * inv_ret
            theta_cv_out_n[k] = math.sqrt(var) / tm if var > 0.0 else 0.0
        else:
            theta_cv_out_n[k] = math.nan


# ---------------------------------------------------------------------------
# Compact serial & parallel batch drivers
# ---------------------------------------------------------------------------


@numba.njit(cache=True)
def _sample_seed(base_seed: np.uint64, sample_idx: int) -> np.uint64:
    return np.uint64(base_seed ^ np.uint64((sample_idx + 1) * 0x9E3779B97F4A7C15))


@numba.njit(cache=True)
def _run_batch_per_sample_z_serial_nb(
    X_i64: np.ndarray,
    X_f64: np.ndarray,
    phi_kg: np.ndarray,
    col_map: np.ndarray,
    M_out: int,
    theta_fixed: np.ndarray,
    fixed_mask: np.ndarray,
    conditional: bool,
    use_poisson: bool,
    max_iter: int,
    burn_in: int,
    thinning: int,
    inv_ret: float,
    alpha: float,
    inv_int: np.ndarray,
    base_seed: np.uint64,
    sample_offset: int,
    Z_out: np.ndarray,  # (N, G, M_out)
    theta_out: np.ndarray,  # (N, K)
    theta_cv_out: np.ndarray,  # (N, K)
    compute_elbo: bool,
    elbo_out: np.ndarray,  # (N,)
    theta_init: np.ndarray,  # (N, K) if has_theta_init else (0, 0)
    has_theta_init: bool,
) -> None:
    N = X_f64.shape[0] if use_poisson else X_i64.shape[0]
    G = phi_kg.shape[1]
    empty_1d = np.empty(0, dtype=np.float64)
    Z_acc = np.empty((M_out, G), dtype=np.float64)
    for n in range(N):
        Z_acc[:, :] = 0.0
        tf_n = theta_fixed[n] if conditional else empty_1d
        ti_n = theta_init[n] if has_theta_init else empty_1d
        s_u64 = _sample_seed(base_seed, sample_offset + n)
        if use_poisson:
            _gibbs_poisson_sample_nb(
                X_f64[n],
                phi_kg,
                empty_1d,
                False,
                col_map,
                Z_acc,
                True,
                tf_n,
                fixed_mask,
                conditional,
                max_iter,
                burn_in,
                thinning,
                inv_ret,
                alpha,
                inv_int,
                s_u64,
                theta_out[n],
                theta_cv_out[n],
                ti_n,
                has_theta_init,
            )
            elbo_out[n] = 0.0
        else:
            elbo_out[n] = _gibbs_exact_sample_nb(
                X_i64[n],
                phi_kg,
                empty_1d,
                False,
                col_map,
                Z_acc,
                True,
                tf_n,
                fixed_mask,
                conditional,
                max_iter,
                burn_in,
                thinning,
                inv_ret,
                alpha,
                inv_int,
                s_u64,
                theta_out[n],
                theta_cv_out[n],
                compute_elbo,
                ti_n,
                has_theta_init,
            )
        for c in range(M_out):
            for g in range(G):
                Z_out[n, g, c] = Z_acc[c, g]


@numba.njit(parallel=True, cache=True)
def _run_batch_per_sample_z_parallel_nb(
    X_i64: np.ndarray,
    X_f64: np.ndarray,
    phi_kg: np.ndarray,
    col_map: np.ndarray,
    M_out: int,
    theta_fixed: np.ndarray,
    fixed_mask: np.ndarray,
    conditional: bool,
    use_poisson: bool,
    max_iter: int,
    burn_in: int,
    thinning: int,
    inv_ret: float,
    alpha: float,
    inv_int: np.ndarray,
    base_seed: np.uint64,
    sample_offset: int,
    n_workers: int,
    Z_out: np.ndarray,
    theta_out: np.ndarray,
    theta_cv_out: np.ndarray,
    compute_elbo: bool,
    elbo_out: np.ndarray,
    theta_init: np.ndarray,
    has_theta_init: bool,
) -> None:
    N = X_f64.shape[0] if use_poisson else X_i64.shape[0]
    G = phi_kg.shape[1]
    W = n_workers if n_workers < N else N
    empty_1d = np.empty(0, dtype=np.float64)
    for wid in prange(W):
        Z_acc = np.empty((M_out, G), dtype=np.float64)
        for n in range(wid, N, W):
            Z_acc[:, :] = 0.0
            tf_n = theta_fixed[n] if conditional else empty_1d
            ti_n = theta_init[n] if has_theta_init else empty_1d
            s_u64 = _sample_seed(base_seed, sample_offset + n)
            if use_poisson:
                _gibbs_poisson_sample_nb(
                    X_f64[n],
                    phi_kg,
                    empty_1d,
                    False,
                    col_map,
                    Z_acc,
                    True,
                    tf_n,
                    fixed_mask,
                    conditional,
                    max_iter,
                    burn_in,
                    thinning,
                    inv_ret,
                    alpha,
                    inv_int,
                    s_u64,
                    theta_out[n],
                    theta_cv_out[n],
                    ti_n,
                    has_theta_init,
                )
                elbo_out[n] = 0.0
            else:
                elbo_out[n] = _gibbs_exact_sample_nb(
                    X_i64[n],
                    phi_kg,
                    empty_1d,
                    False,
                    col_map,
                    Z_acc,
                    True,
                    tf_n,
                    fixed_mask,
                    conditional,
                    max_iter,
                    burn_in,
                    thinning,
                    inv_ret,
                    alpha,
                    inv_int,
                    s_u64,
                    theta_out[n],
                    theta_cv_out[n],
                    compute_elbo,
                    ti_n,
                    has_theta_init,
                )
            for c in range(M_out):
                for g in range(G):
                    Z_out[n, g, c] = Z_acc[c, g]


@numba.njit(cache=True)
def _run_batch_merged_stats_serial_nb(
    X_i64: np.ndarray,
    X_f64: np.ndarray,
    phi_kg: np.ndarray,
    col_map: np.ndarray,
    M_out: int,
    mal_idx: int,
    use_poisson: bool,
    max_iter: int,
    burn_in: int,
    thinning: int,
    inv_ret: float,
    alpha: float,
    inv_int: np.ndarray,
    base_seed: np.uint64,
    sample_offset: int,
    Z_gt_out: np.ndarray,  # (G, M_out)
    Z_ng_mal_out: np.ndarray,  # (N, G) if mal_idx >= 0 else (0, 0)
    theta_out: np.ndarray,
    theta_cv_out: np.ndarray,
    compute_elbo: bool,
    elbo_out: np.ndarray,
    theta_init: np.ndarray,
    has_theta_init: bool,
) -> None:
    N = X_f64.shape[0] if use_poisson else X_i64.shape[0]
    G = phi_kg.shape[1]
    empty_1d = np.empty(0, dtype=np.float64)
    empty_bool = np.empty(0, dtype=np.bool_)
    save_mal = mal_idx >= 0
    Z_gt_acc = np.zeros((M_out, G), dtype=np.float64)
    Z_acc = np.empty((M_out, G), dtype=np.float64) if save_mal else Z_gt_acc
    for n in range(N):
        if save_mal:
            Z_acc[:, :] = 0.0
        ti_n = theta_init[n] if has_theta_init else empty_1d
        s_u64 = _sample_seed(base_seed, sample_offset + n)
        if use_poisson:
            _gibbs_poisson_sample_nb(
                X_f64[n],
                phi_kg,
                empty_1d,
                False,
                col_map,
                Z_acc,
                True,
                empty_1d,
                empty_bool,
                False,
                max_iter,
                burn_in,
                thinning,
                inv_ret,
                alpha,
                inv_int,
                s_u64,
                theta_out[n],
                theta_cv_out[n],
                ti_n,
                has_theta_init,
            )
            elbo_out[n] = 0.0
        else:
            elbo_out[n] = _gibbs_exact_sample_nb(
                X_i64[n],
                phi_kg,
                empty_1d,
                False,
                col_map,
                Z_acc,
                True,
                empty_1d,
                empty_bool,
                False,
                max_iter,
                burn_in,
                thinning,
                inv_ret,
                alpha,
                inv_int,
                s_u64,
                theta_out[n],
                theta_cv_out[n],
                compute_elbo,
                ti_n,
                has_theta_init,
            )
        if save_mal:
            for g in range(G):
                Z_ng_mal_out[n, g] = Z_acc[mal_idx, g]
            for c in range(M_out):
                for g in range(G):
                    Z_gt_acc[c, g] += Z_acc[c, g]
    for c in range(M_out):
        for g in range(G):
            Z_gt_out[g, c] = Z_gt_acc[c, g]


@numba.njit(parallel=True, cache=True)
def _run_batch_merged_stats_parallel_nb(
    X_i64: np.ndarray,
    X_f64: np.ndarray,
    phi_kg: np.ndarray,
    col_map: np.ndarray,
    M_out: int,
    mal_idx: int,
    use_poisson: bool,
    max_iter: int,
    burn_in: int,
    thinning: int,
    inv_ret: float,
    alpha: float,
    inv_int: np.ndarray,
    base_seed: np.uint64,
    sample_offset: int,
    n_workers: int,
    Z_gt_out: np.ndarray,  # (G, M_out)
    Z_ng_mal_out: np.ndarray,  # (N, G) if mal_idx >= 0 else (0, 0)
    theta_out: np.ndarray,
    theta_cv_out: np.ndarray,
    compute_elbo: bool,
    elbo_out: np.ndarray,
    theta_init: np.ndarray,
    has_theta_init: bool,
) -> None:
    N = X_f64.shape[0] if use_poisson else X_i64.shape[0]
    G = phi_kg.shape[1]
    W = n_workers if n_workers < N else N
    empty_1d = np.empty(0, dtype=np.float64)
    empty_bool = np.empty(0, dtype=np.bool_)
    save_mal = mal_idx >= 0
    Z_workers = np.zeros((W, M_out, G), dtype=np.float64)
    for wid in prange(W):
        Z_gt_w = Z_workers[wid]
        Z_acc = np.empty((M_out, G), dtype=np.float64) if save_mal else Z_gt_w
        for n in range(wid, N, W):
            if save_mal:
                Z_acc[:, :] = 0.0
            ti_n = theta_init[n] if has_theta_init else empty_1d
            s_u64 = _sample_seed(base_seed, sample_offset + n)
            if use_poisson:
                _gibbs_poisson_sample_nb(
                    X_f64[n],
                    phi_kg,
                    empty_1d,
                    False,
                    col_map,
                    Z_acc,
                    True,
                    empty_1d,
                    empty_bool,
                    False,
                    max_iter,
                    burn_in,
                    thinning,
                    inv_ret,
                    alpha,
                    inv_int,
                    s_u64,
                    theta_out[n],
                    theta_cv_out[n],
                    ti_n,
                    has_theta_init,
                )
                elbo_out[n] = 0.0
            else:
                elbo_out[n] = _gibbs_exact_sample_nb(
                    X_i64[n],
                    phi_kg,
                    empty_1d,
                    False,
                    col_map,
                    Z_acc,
                    True,
                    empty_1d,
                    empty_bool,
                    False,
                    max_iter,
                    burn_in,
                    thinning,
                    inv_ret,
                    alpha,
                    inv_int,
                    s_u64,
                    theta_out[n],
                    theta_cv_out[n],
                    compute_elbo,
                    ti_n,
                    has_theta_init,
                )
            if save_mal:
                for g in range(G):
                    Z_ng_mal_out[n, g] = Z_acc[mal_idx, g]
                for c in range(M_out):
                    for g in range(G):
                        Z_gt_w[c, g] += Z_acc[c, g]
    Z_gt_out[:, :] = 0.0
    for wid in range(W):
        for c in range(M_out):
            for g in range(G):
                Z_gt_out[g, c] += Z_workers[wid, c, g]


@numba.njit(cache=True)
def _run_batch_conditional_stats_serial_nb(
    X_i64: np.ndarray,
    X_f64: np.ndarray,
    phi_kg: np.ndarray,
    col_map: np.ndarray,
    theta_fixed: np.ndarray,
    fixed_mask: np.ndarray,
    use_poisson: bool,
    max_iter: int,
    burn_in: int,
    thinning: int,
    inv_ret: float,
    alpha: float,
    inv_int: np.ndarray,
    base_seed: np.uint64,
    sample_offset: int,
    Z_gt_out: np.ndarray,  # (G, K)
    theta_out: np.ndarray,
    theta_cv_out: np.ndarray,
    compute_elbo: bool,
    elbo_out: np.ndarray,
    theta_init: np.ndarray,
    has_theta_init: bool,
) -> None:
    N = X_f64.shape[0] if use_poisson else X_i64.shape[0]
    K, G = phi_kg.shape
    empty_1d = np.empty(0, dtype=np.float64)
    Z_acc = np.zeros((K, G), dtype=np.float64)
    for n in range(N):
        ti_n = theta_init[n] if has_theta_init else empty_1d
        s_u64 = _sample_seed(base_seed, sample_offset + n)
        if use_poisson:
            _gibbs_poisson_sample_nb(
                X_f64[n],
                phi_kg,
                empty_1d,
                False,
                col_map,
                Z_acc,
                True,
                theta_fixed[n],
                fixed_mask,
                True,
                max_iter,
                burn_in,
                thinning,
                inv_ret,
                alpha,
                inv_int,
                s_u64,
                theta_out[n],
                theta_cv_out[n],
                ti_n,
                has_theta_init,
            )
            elbo_out[n] = 0.0
        else:
            elbo_out[n] = _gibbs_exact_sample_nb(
                X_i64[n],
                phi_kg,
                empty_1d,
                False,
                col_map,
                Z_acc,
                True,
                theta_fixed[n],
                fixed_mask,
                True,
                max_iter,
                burn_in,
                thinning,
                inv_ret,
                alpha,
                inv_int,
                s_u64,
                theta_out[n],
                theta_cv_out[n],
                compute_elbo,
                ti_n,
                has_theta_init,
            )
    for k in range(K):
        for g in range(G):
            Z_gt_out[g, k] = Z_acc[k, g]


@numba.njit(parallel=True, cache=True)
def _run_batch_conditional_stats_parallel_nb(
    X_i64: np.ndarray,
    X_f64: np.ndarray,
    phi_kg: np.ndarray,
    col_map: np.ndarray,
    theta_fixed: np.ndarray,
    fixed_mask: np.ndarray,
    use_poisson: bool,
    max_iter: int,
    burn_in: int,
    thinning: int,
    inv_ret: float,
    alpha: float,
    inv_int: np.ndarray,
    base_seed: np.uint64,
    sample_offset: int,
    n_workers: int,
    Z_gt_out: np.ndarray,  # (G, K)
    theta_out: np.ndarray,
    theta_cv_out: np.ndarray,
    compute_elbo: bool,
    elbo_out: np.ndarray,
    theta_init: np.ndarray,
    has_theta_init: bool,
) -> None:
    N = X_f64.shape[0] if use_poisson else X_i64.shape[0]
    K, G = phi_kg.shape
    W = n_workers if n_workers < N else N
    empty_1d = np.empty(0, dtype=np.float64)
    Z_workers = np.zeros((W, K, G), dtype=np.float64)
    for wid in prange(W):
        Z_acc = Z_workers[wid]
        for n in range(wid, N, W):
            ti_n = theta_init[n] if has_theta_init else empty_1d
            s_u64 = _sample_seed(base_seed, sample_offset + n)
            if use_poisson:
                _gibbs_poisson_sample_nb(
                    X_f64[n],
                    phi_kg,
                    empty_1d,
                    False,
                    col_map,
                    Z_acc,
                    True,
                    theta_fixed[n],
                    fixed_mask,
                    True,
                    max_iter,
                    burn_in,
                    thinning,
                    inv_ret,
                    alpha,
                    inv_int,
                    s_u64,
                    theta_out[n],
                    theta_cv_out[n],
                    ti_n,
                    has_theta_init,
                )
                elbo_out[n] = 0.0
            else:
                elbo_out[n] = _gibbs_exact_sample_nb(
                    X_i64[n],
                    phi_kg,
                    empty_1d,
                    False,
                    col_map,
                    Z_acc,
                    True,
                    theta_fixed[n],
                    fixed_mask,
                    True,
                    max_iter,
                    burn_in,
                    thinning,
                    inv_ret,
                    alpha,
                    inv_int,
                    s_u64,
                    theta_out[n],
                    theta_cv_out[n],
                    compute_elbo,
                    ti_n,
                    has_theta_init,
                )
    Z_gt_out[:, :] = 0.0
    for wid in range(W):
        for k in range(K):
            for g in range(G):
                Z_gt_out[g, k] += Z_workers[wid, k, g]


@numba.njit(cache=True)
def _run_batch_theta_only_serial_nb(
    X_i64: np.ndarray,
    X_f64: np.ndarray,
    phi_kg: np.ndarray,
    psi_mal: np.ndarray,  # (N, G) if tumor_mode else (0, 0)
    tumor_mode: bool,
    use_poisson: bool,
    max_iter: int,
    burn_in: int,
    thinning: int,
    inv_ret: float,
    alpha: float,
    inv_int: np.ndarray,
    base_seed: np.uint64,
    sample_offset: int,
    theta_out: np.ndarray,
    theta_cv_out: np.ndarray,
    theta_init: np.ndarray,
    has_theta_init: bool,
) -> None:
    N = X_f64.shape[0] if use_poisson else X_i64.shape[0]
    empty_1d = np.empty(0, dtype=np.float64)
    empty_i32 = np.empty(0, dtype=np.int32)
    empty_bool = np.empty(0, dtype=np.bool_)
    empty_2d = np.empty((0, 0), dtype=np.float64)
    for n in range(N):
        mal_n = psi_mal[n] if tumor_mode else empty_1d
        ti_n = theta_init[n] if has_theta_init else empty_1d
        s_u64 = _sample_seed(base_seed, sample_offset + n)
        if use_poisson:
            _gibbs_poisson_sample_nb(
                X_f64[n],
                phi_kg,
                mal_n,
                tumor_mode,
                empty_i32,
                empty_2d,
                False,
                empty_1d,
                empty_bool,
                False,
                max_iter,
                burn_in,
                thinning,
                inv_ret,
                alpha,
                inv_int,
                s_u64,
                theta_out[n],
                theta_cv_out[n],
                ti_n,
                has_theta_init,
            )
        else:
            _gibbs_exact_sample_nb(
                X_i64[n],
                phi_kg,
                mal_n,
                tumor_mode,
                empty_i32,
                empty_2d,
                False,
                empty_1d,
                empty_bool,
                False,
                max_iter,
                burn_in,
                thinning,
                inv_ret,
                alpha,
                inv_int,
                s_u64,
                theta_out[n],
                theta_cv_out[n],
                False,
                ti_n,
                has_theta_init,
            )


@numba.njit(parallel=True, cache=True)
def _run_batch_theta_only_parallel_nb(
    X_i64: np.ndarray,
    X_f64: np.ndarray,
    phi_kg: np.ndarray,
    psi_mal: np.ndarray,
    tumor_mode: bool,
    use_poisson: bool,
    max_iter: int,
    burn_in: int,
    thinning: int,
    inv_ret: float,
    alpha: float,
    inv_int: np.ndarray,
    base_seed: np.uint64,
    sample_offset: int,
    n_workers: int,
    theta_out: np.ndarray,
    theta_cv_out: np.ndarray,
    theta_init: np.ndarray,
    has_theta_init: bool,
) -> None:
    N = X_f64.shape[0] if use_poisson else X_i64.shape[0]
    W = n_workers if n_workers < N else N
    empty_1d = np.empty(0, dtype=np.float64)
    empty_i32 = np.empty(0, dtype=np.int32)
    empty_bool = np.empty(0, dtype=np.bool_)
    empty_2d = np.empty((0, 0), dtype=np.float64)
    for wid in prange(W):
        for n in range(wid, N, W):
            mal_n = psi_mal[n] if tumor_mode else empty_1d
            ti_n = theta_init[n] if has_theta_init else empty_1d
            s_u64 = _sample_seed(base_seed, sample_offset + n)
            if use_poisson:
                _gibbs_poisson_sample_nb(
                    X_f64[n],
                    phi_kg,
                    mal_n,
                    tumor_mode,
                    empty_i32,
                    empty_2d,
                    False,
                    empty_1d,
                    empty_bool,
                    False,
                    max_iter,
                    burn_in,
                    thinning,
                    inv_ret,
                    alpha,
                    inv_int,
                    s_u64,
                    theta_out[n],
                    theta_cv_out[n],
                    ti_n,
                    has_theta_init,
                )
            else:
                _gibbs_exact_sample_nb(
                    X_i64[n],
                    phi_kg,
                    mal_n,
                    tumor_mode,
                    empty_i32,
                    empty_2d,
                    False,
                    empty_1d,
                    empty_bool,
                    False,
                    max_iter,
                    burn_in,
                    thinning,
                    inv_ret,
                    alpha,
                    inv_int,
                    s_u64,
                    theta_out[n],
                    theta_cv_out[n],
                    False,
                    ti_n,
                    has_theta_init,
                )


# ---------------------------------------------------------------------------
# Python entrypoints
# ---------------------------------------------------------------------------


def _chain_schedule(chain_length: int, burn_in: int, thinning: int) -> tuple[int, float]:
    n_retained = len(range(burn_in, chain_length, thinning))
    if n_retained == 0:
        raise ValueError("Gibbs control retains no samples")
    max_iter = burn_in + (n_retained - 1) * thinning + 1
    return max_iter, 1.0 / float(n_retained)


def _normalize_seed(seed: int | None) -> np.uint64:
    if seed is None:
        val = int(np.random.default_rng().integers(0, (1 << 63) - 1))
    else:
        val = int(seed) & ((1 << 64) - 1)
    return np.uint64(val)


def _prepare_counts(
    X: np.ndarray,
    *,
    use_poisson: bool,
) -> tuple[np.ndarray, np.ndarray]:
    X_arr = np.ascontiguousarray(X, dtype=np.float64)
    if use_poisson:
        X_f64 = np.maximum(X_arr, 0.0) if np.any(X_arr < 0.0) else X_arr
        return np.empty((X_arr.shape[0], 0), dtype=np.int64), X_f64
    X_i64 = np.ascontiguousarray(np.maximum(X_arr, 0.0).astype(np.int64))
    return X_i64, np.empty((X_arr.shape[0], 0), dtype=np.float64)


def _use_parallel(n_jobs: int, n_samples: int) -> tuple[bool, int]:
    if n_jobs <= 1 or n_samples <= 1 or not _parallel_is_safe():
        return False, 1
    workers = set_numba_threads(min(int(n_jobs), n_samples))
    numba.set_parallel_chunksize(1)
    return workers > 1, workers


def _pack_theta_init(theta_init: np.ndarray | None) -> tuple[np.ndarray, bool]:
    if theta_init is None:
        return np.empty((0, 0), dtype=np.float64), False
    return np.ascontiguousarray(theta_init, dtype=np.float64), True


def run_joint_numba(
    X: np.ndarray,
    phi: np.ndarray,
    *,
    chain_length: int,
    burn_in: int,
    thinning: int,
    alpha: float,
    use_poisson: bool,
    seed: int | None,
    n_jobs: int = 1,
    sample_offset: int = 0,
    compute_elbo: bool = False,
    theta_init: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Run joint Gibbs returning ``(Z_NGK, theta_NK, theta_cv_NK, elbo)``."""
    phi_kg = np.ascontiguousarray(phi, dtype=np.float64)
    K, G = phi_kg.shape
    N = X.shape[0]
    if N == 0:
        return (
            np.empty((0, G, K), dtype=np.float64),
            np.empty((0, K), dtype=np.float64),
            np.empty((0, K), dtype=np.float64),
            0.0,
        )
    max_iter, inv_ret = _chain_schedule(chain_length, burn_in, thinning)
    X_i64, X_f64 = _prepare_counts(X, use_poisson=use_poisson)
    col_map = np.arange(K, dtype=np.int32)
    Z_out = np.empty((N, G, K), dtype=np.float64)
    theta_out = np.empty((N, K), dtype=np.float64)
    theta_cv_out = np.empty((N, K), dtype=np.float64)
    elbo_out = np.zeros(N, dtype=np.float64)
    empty_2d = np.empty((0, 0), dtype=np.float64)
    empty_bool = np.empty(0, dtype=np.bool_)
    ti_arr, has_ti = _pack_theta_init(theta_init)
    base_seed = _normalize_seed(seed)
    track_elbo = bool(compute_elbo and not use_poisson)

    is_par, workers = _use_parallel(n_jobs, N)
    if is_par:
        _run_batch_per_sample_z_parallel_nb(
            X_i64,
            X_f64,
            phi_kg,
            col_map,
            K,
            empty_2d,
            empty_bool,
            False,
            use_poisson,
            max_iter,
            burn_in,
            thinning,
            inv_ret,
            float(alpha),
            _INV_INT,
            base_seed,
            int(sample_offset),
            workers,
            Z_out,
            theta_out,
            theta_cv_out,
            track_elbo,
            elbo_out,
            ti_arr,
            has_ti,
        )
    else:
        _run_batch_per_sample_z_serial_nb(
            X_i64,
            X_f64,
            phi_kg,
            col_map,
            K,
            empty_2d,
            empty_bool,
            False,
            use_poisson,
            max_iter,
            burn_in,
            thinning,
            inv_ret,
            float(alpha),
            _INV_INT,
            base_seed,
            int(sample_offset),
            Z_out,
            theta_out,
            theta_cv_out,
            track_elbo,
            elbo_out,
            ti_arr,
            has_ti,
        )
    return Z_out, theta_out, theta_cv_out, float(elbo_out.sum()) if track_elbo else 0.0


def run_joint_merged_numba(
    X: np.ndarray,
    phi: np.ndarray,
    state_to_type: np.ndarray,
    n_types: int,
    *,
    chain_length: int,
    burn_in: int,
    thinning: int,
    alpha: float,
    use_poisson: bool,
    seed: int | None,
    n_jobs: int = 1,
    sample_offset: int = 0,
    compute_elbo: bool = False,
    theta_init: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Run joint Gibbs accumulating cell-type ``Z_merged`` ``(N, G, n_types)`` directly."""
    phi_kg = np.ascontiguousarray(phi, dtype=np.float64)
    K, G = phi_kg.shape
    N = X.shape[0]
    if N == 0:
        return (
            np.empty((0, G, n_types), dtype=np.float64),
            np.empty((0, K), dtype=np.float64),
            np.empty((0, K), dtype=np.float64),
            0.0,
        )
    max_iter, inv_ret = _chain_schedule(chain_length, burn_in, thinning)
    X_i64, X_f64 = _prepare_counts(X, use_poisson=use_poisson)
    col_map = np.ascontiguousarray(state_to_type, dtype=np.int32)
    Z_out = np.empty((N, G, n_types), dtype=np.float64)
    theta_out = np.empty((N, K), dtype=np.float64)
    theta_cv_out = np.empty((N, K), dtype=np.float64)
    elbo_out = np.zeros(N, dtype=np.float64)
    empty_2d = np.empty((0, 0), dtype=np.float64)
    empty_bool = np.empty(0, dtype=np.bool_)
    ti_arr, has_ti = _pack_theta_init(theta_init)
    base_seed = _normalize_seed(seed)
    track_elbo = bool(compute_elbo and not use_poisson)

    is_par, workers = _use_parallel(n_jobs, N)
    if is_par:
        _run_batch_per_sample_z_parallel_nb(
            X_i64,
            X_f64,
            phi_kg,
            col_map,
            int(n_types),
            empty_2d,
            empty_bool,
            False,
            use_poisson,
            max_iter,
            burn_in,
            thinning,
            inv_ret,
            float(alpha),
            _INV_INT,
            base_seed,
            int(sample_offset),
            workers,
            Z_out,
            theta_out,
            theta_cv_out,
            track_elbo,
            elbo_out,
            ti_arr,
            has_ti,
        )
    else:
        _run_batch_per_sample_z_serial_nb(
            X_i64,
            X_f64,
            phi_kg,
            col_map,
            int(n_types),
            empty_2d,
            empty_bool,
            False,
            use_poisson,
            max_iter,
            burn_in,
            thinning,
            inv_ret,
            float(alpha),
            _INV_INT,
            base_seed,
            int(sample_offset),
            Z_out,
            theta_out,
            theta_cv_out,
            track_elbo,
            elbo_out,
            ti_arr,
            has_ti,
        )
    return Z_out, theta_out, theta_cv_out, float(elbo_out.sum()) if track_elbo else 0.0


def run_joint_merged_stats_numba(
    X: np.ndarray,
    phi: np.ndarray,
    state_to_type: np.ndarray,
    n_types: int,
    *,
    mal_idx: int = -1,
    chain_length: int,
    burn_in: int,
    thinning: int,
    alpha: float,
    use_poisson: bool,
    seed: int | None,
    n_jobs: int = 1,
    sample_offset: int = 0,
    compute_elbo: bool = False,
    theta_init: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, np.ndarray, float]:
    """Run joint Gibbs accumulating cell-type ``Z_gt`` ``(G, n_types)`` directly.

    When ``mal_idx >= 0``, also returns ``Z_ng_mal`` ``(N, G)`` for the
    malignant cell type without ever materializing ``(N, G, n_types)``.
    """
    phi_kg = np.ascontiguousarray(phi, dtype=np.float64)
    K, G = phi_kg.shape
    N = X.shape[0]
    save_mal = int(mal_idx) >= 0
    if N == 0:
        return (
            np.zeros((G, n_types), dtype=np.float64),
            np.empty((0, G), dtype=np.float64) if save_mal else None,
            np.empty((0, K), dtype=np.float64),
            np.empty((0, K), dtype=np.float64),
            0.0,
        )
    max_iter, inv_ret = _chain_schedule(chain_length, burn_in, thinning)
    X_i64, X_f64 = _prepare_counts(X, use_poisson=use_poisson)
    col_map = np.ascontiguousarray(state_to_type, dtype=np.int32)
    Z_gt_out = np.zeros((G, int(n_types)), dtype=np.float64)
    Z_ng_mal_out = (
        np.empty((N, G), dtype=np.float64) if save_mal else np.empty((0, 0), dtype=np.float64)
    )
    theta_out = np.empty((N, K), dtype=np.float64)
    theta_cv_out = np.empty((N, K), dtype=np.float64)
    elbo_out = np.zeros(N, dtype=np.float64)
    ti_arr, has_ti = _pack_theta_init(theta_init)
    base_seed = _normalize_seed(seed)
    track_elbo = bool(compute_elbo and not use_poisson)

    is_par, workers = _use_parallel(n_jobs, N)
    if is_par:
        _run_batch_merged_stats_parallel_nb(
            X_i64,
            X_f64,
            phi_kg,
            col_map,
            int(n_types),
            int(mal_idx),
            use_poisson,
            max_iter,
            burn_in,
            thinning,
            inv_ret,
            float(alpha),
            _INV_INT,
            base_seed,
            int(sample_offset),
            workers,
            Z_gt_out,
            Z_ng_mal_out,
            theta_out,
            theta_cv_out,
            track_elbo,
            elbo_out,
            ti_arr,
            has_ti,
        )
    else:
        _run_batch_merged_stats_serial_nb(
            X_i64,
            X_f64,
            phi_kg,
            col_map,
            int(n_types),
            int(mal_idx),
            use_poisson,
            max_iter,
            burn_in,
            thinning,
            inv_ret,
            float(alpha),
            _INV_INT,
            base_seed,
            int(sample_offset),
            Z_gt_out,
            Z_ng_mal_out,
            theta_out,
            theta_cv_out,
            track_elbo,
            elbo_out,
            ti_arr,
            has_ti,
        )
    return (
        Z_gt_out,
        Z_ng_mal_out if save_mal else None,
        theta_out,
        theta_cv_out,
        float(elbo_out.sum()) if track_elbo else 0.0,
    )


def run_theta_only_numba(
    X: np.ndarray,
    phi: np.ndarray,
    *,
    chain_length: int,
    burn_in: int,
    thinning: int,
    alpha: float,
    use_poisson: bool,
    seed: int | None,
    n_jobs: int = 1,
    sample_offset: int = 0,
    theta_init: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Run shared-reference theta-only Gibbs returning ``(theta_NK, theta_cv_NK)``."""
    phi_kg = np.ascontiguousarray(phi, dtype=np.float64)
    K = phi_kg.shape[0]
    N = X.shape[0]
    if N == 0:
        return np.empty((0, K), dtype=np.float64), np.empty((0, K), dtype=np.float64)
    max_iter, inv_ret = _chain_schedule(chain_length, burn_in, thinning)
    X_i64, X_f64 = _prepare_counts(X, use_poisson=use_poisson)
    theta_out = np.empty((N, K), dtype=np.float64)
    theta_cv_out = np.empty((N, K), dtype=np.float64)
    empty_2d = np.empty((0, 0), dtype=np.float64)
    ti_arr, has_ti = _pack_theta_init(theta_init)
    base_seed = _normalize_seed(seed)

    is_par, workers = _use_parallel(n_jobs, N)
    if is_par:
        _run_batch_theta_only_parallel_nb(
            X_i64,
            X_f64,
            phi_kg,
            empty_2d,
            False,
            use_poisson,
            max_iter,
            burn_in,
            thinning,
            inv_ret,
            float(alpha),
            _INV_INT,
            base_seed,
            int(sample_offset),
            workers,
            theta_out,
            theta_cv_out,
            ti_arr,
            has_ti,
        )
    else:
        _run_batch_theta_only_serial_nb(
            X_i64,
            X_f64,
            phi_kg,
            empty_2d,
            False,
            use_poisson,
            max_iter,
            burn_in,
            thinning,
            inv_ret,
            float(alpha),
            _INV_INT,
            base_seed,
            int(sample_offset),
            theta_out,
            theta_cv_out,
            ti_arr,
            has_ti,
        )
    return theta_out, theta_cv_out


def run_theta_only_tumor_numba(
    X: np.ndarray,
    psi_mal: np.ndarray,
    psi_env: np.ndarray,
    *,
    chain_length: int,
    burn_in: int,
    thinning: int,
    alpha: float,
    use_poisson: bool,
    seed: int | None,
    n_jobs: int = 1,
    sample_offset: int = 0,
    theta_init: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Run per-patient tumor-mode theta-only Gibbs without materializing ``(N, K, G)``."""
    psi_env_kg = np.ascontiguousarray(psi_env, dtype=np.float64)
    psi_mal_ng = np.ascontiguousarray(psi_mal, dtype=np.float64)
    K = psi_env_kg.shape[0] + 1
    N = X.shape[0]
    if N == 0:
        return np.empty((0, K), dtype=np.float64), np.empty((0, K), dtype=np.float64)
    max_iter, inv_ret = _chain_schedule(chain_length, burn_in, thinning)

    # Zero counts on genes where both psi_mal[n, g] and all psi_env[:, g] are <= 0,
    # matching the reference per-sample gene exclusion identically.
    X_arr = np.ascontiguousarray(X, dtype=np.float64)
    env_pos = (
        psi_env_kg.max(axis=0) > 0.0
        if psi_env_kg.shape[0] > 0
        else np.zeros(X_arr.shape[1], dtype=bool)
    )
    if not bool(env_pos.all()):
        active = env_pos[np.newaxis, :] | (psi_mal_ng > 0.0)
        X_arr = np.where(active, X_arr, 0.0)
    X_i64, X_f64 = _prepare_counts(X_arr, use_poisson=use_poisson)

    theta_out = np.empty((N, K), dtype=np.float64)
    theta_cv_out = np.empty((N, K), dtype=np.float64)
    ti_arr, has_ti = _pack_theta_init(theta_init)
    base_seed = _normalize_seed(seed)

    is_par, workers = _use_parallel(n_jobs, N)
    if is_par:
        _run_batch_theta_only_parallel_nb(
            X_i64,
            X_f64,
            psi_env_kg,
            psi_mal_ng,
            True,
            use_poisson,
            max_iter,
            burn_in,
            thinning,
            inv_ret,
            float(alpha),
            _INV_INT,
            base_seed,
            int(sample_offset),
            workers,
            theta_out,
            theta_cv_out,
            ti_arr,
            has_ti,
        )
    else:
        _run_batch_theta_only_serial_nb(
            X_i64,
            X_f64,
            psi_env_kg,
            psi_mal_ng,
            True,
            use_poisson,
            max_iter,
            burn_in,
            thinning,
            inv_ret,
            float(alpha),
            _INV_INT,
            base_seed,
            int(sample_offset),
            theta_out,
            theta_cv_out,
            ti_arr,
            has_ti,
        )
    return theta_out, theta_cv_out


def _validate_conditional_batch(
    X: np.ndarray,
    phi: np.ndarray,
    theta_fixed: np.ndarray,
    fixed_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    phi_kg = np.ascontiguousarray(phi, dtype=np.float64)
    if phi_kg.ndim != 2:
        raise ValueError("phi must be 2-D")
    K, G = phi_kg.shape
    N = X.shape[0]
    if X.shape[1] != G:
        raise ValueError("X columns must match phi columns")
    tf = np.ascontiguousarray(theta_fixed, dtype=np.float64)
    if tf.shape != (N, K):
        raise ValueError("theta_fixed shape must match (N, K)")
    fm = np.ascontiguousarray(fixed_mask, dtype=np.bool_)
    if fm.shape != (K,):
        raise ValueError("fixed_mask length must match phi rows")
    if not bool(np.any(~fm)):
        raise ValueError("at least one free theta entry is required")
    if N > 0:
        fixed_vals = tf[:, fm]
        if bool(np.any(fixed_vals < 0.0)):
            raise ValueError("fixed theta entries must be non-negative")
        if bool(np.any(fixed_vals.sum(axis=1) > 1.0 + 1e-8)):
            raise ValueError("fixed theta entries sum to more than one")
    return phi_kg, tf, fm


def run_joint_conditional_numba(
    X: np.ndarray,
    phi: np.ndarray,
    theta_fixed: np.ndarray,
    fixed_mask: np.ndarray,
    *,
    chain_length: int,
    burn_in: int,
    thinning: int,
    alpha: float,
    use_poisson: bool,
    seed: int | None,
    n_jobs: int = 1,
    sample_offset: int = 0,
    compute_elbo: bool = False,
    theta_init: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Run conditional Gibbs returning ``(Z_NGK, theta_NK, theta_cv_NK, elbo)``."""
    phi_kg, tf, fm = _validate_conditional_batch(X, phi, theta_fixed, fixed_mask)
    K, G = phi_kg.shape
    N = X.shape[0]
    if N == 0:
        return (
            np.empty((0, G, K), dtype=np.float64),
            np.empty((0, K), dtype=np.float64),
            np.empty((0, K), dtype=np.float64),
            0.0,
        )
    max_iter, inv_ret = _chain_schedule(chain_length, burn_in, thinning)
    X_i64, X_f64 = _prepare_counts(X, use_poisson=use_poisson)
    col_map = np.arange(K, dtype=np.int32)
    Z_out = np.empty((N, G, K), dtype=np.float64)
    theta_out = np.empty((N, K), dtype=np.float64)
    theta_cv_out = np.empty((N, K), dtype=np.float64)
    elbo_out = np.zeros(N, dtype=np.float64)
    ti_arr, has_ti = _pack_theta_init(theta_init)
    base_seed = _normalize_seed(seed)
    track_elbo = bool(compute_elbo and not use_poisson)

    is_par, workers = _use_parallel(n_jobs, N)
    if is_par:
        _run_batch_per_sample_z_parallel_nb(
            X_i64,
            X_f64,
            phi_kg,
            col_map,
            K,
            tf,
            fm,
            True,
            use_poisson,
            max_iter,
            burn_in,
            thinning,
            inv_ret,
            float(alpha),
            _INV_INT,
            base_seed,
            int(sample_offset),
            workers,
            Z_out,
            theta_out,
            theta_cv_out,
            track_elbo,
            elbo_out,
            ti_arr,
            has_ti,
        )
    else:
        _run_batch_per_sample_z_serial_nb(
            X_i64,
            X_f64,
            phi_kg,
            col_map,
            K,
            tf,
            fm,
            True,
            use_poisson,
            max_iter,
            burn_in,
            thinning,
            inv_ret,
            float(alpha),
            _INV_INT,
            base_seed,
            int(sample_offset),
            Z_out,
            theta_out,
            theta_cv_out,
            track_elbo,
            elbo_out,
            ti_arr,
            has_ti,
        )
    return Z_out, theta_out, theta_cv_out, float(elbo_out.sum()) if track_elbo else 0.0


def run_joint_conditional_stats_numba(
    X: np.ndarray,
    phi: np.ndarray,
    theta_fixed: np.ndarray,
    fixed_mask: np.ndarray,
    *,
    chain_length: int,
    burn_in: int,
    thinning: int,
    alpha: float,
    use_poisson: bool,
    seed: int | None,
    n_jobs: int = 1,
    sample_offset: int = 0,
    compute_elbo: bool = False,
    theta_init: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Run conditional Gibbs returning ``(Z_gt (G, K), theta_NK, theta_cv_NK, elbo)``."""
    phi_kg, tf, fm = _validate_conditional_batch(X, phi, theta_fixed, fixed_mask)
    K, G = phi_kg.shape
    N = X.shape[0]
    if N == 0:
        return (
            np.zeros((G, K), dtype=np.float64),
            np.empty((0, K), dtype=np.float64),
            np.empty((0, K), dtype=np.float64),
            0.0,
        )
    max_iter, inv_ret = _chain_schedule(chain_length, burn_in, thinning)
    X_i64, X_f64 = _prepare_counts(X, use_poisson=use_poisson)
    col_map = np.arange(K, dtype=np.int32)
    Z_gt_out = np.zeros((G, K), dtype=np.float64)
    theta_out = np.empty((N, K), dtype=np.float64)
    theta_cv_out = np.empty((N, K), dtype=np.float64)
    elbo_out = np.zeros(N, dtype=np.float64)
    ti_arr, has_ti = _pack_theta_init(theta_init)
    base_seed = _normalize_seed(seed)
    track_elbo = bool(compute_elbo and not use_poisson)

    is_par, workers = _use_parallel(n_jobs, N)
    if is_par:
        _run_batch_conditional_stats_parallel_nb(
            X_i64,
            X_f64,
            phi_kg,
            col_map,
            tf,
            fm,
            use_poisson,
            max_iter,
            burn_in,
            thinning,
            inv_ret,
            float(alpha),
            _INV_INT,
            base_seed,
            int(sample_offset),
            workers,
            Z_gt_out,
            theta_out,
            theta_cv_out,
            track_elbo,
            elbo_out,
            ti_arr,
            has_ti,
        )
    else:
        _run_batch_conditional_stats_serial_nb(
            X_i64,
            X_f64,
            phi_kg,
            col_map,
            tf,
            fm,
            use_poisson,
            max_iter,
            burn_in,
            thinning,
            inv_ret,
            float(alpha),
            _INV_INT,
            base_seed,
            int(sample_offset),
            Z_gt_out,
            theta_out,
            theta_cv_out,
            track_elbo,
            elbo_out,
            ti_arr,
            has_ti,
        )
    return Z_gt_out, theta_out, theta_cv_out, float(elbo_out.sum()) if track_elbo else 0.0
