"""Shared Numba SIMD primitives and conjugate-gradient vector kernels."""

from __future__ import annotations

import math

import numba
import numpy as np
from llvmlite import ir
from numba.extending import intrinsic

# Cody-Waite range-reduction constants for exp(x) on x <= 0:
# _LN2_HI holds the leading 32 mantissa bits of ln(2) (21 trailing zero bits),
# so k * _LN2_HI is exact in float64 for every integer |k| <= 1024, and _LN2_LO
# carries the extended-precision remainder ln(2) - _LN2_HI.
_EXP_UNDERFLOW_LIMIT = -708.0  # exp(-708) ~ 3.3e-308, above float64 subnormals
_INV_LN2 = 1.0 / math.log(2.0)
_LN2_HI = float.fromhex("0x1.62e42fee00000p-1")
_LN2_LO = 1.90821492927058770002e-10

# IEEE-754 float64 exponent packing for ldexp(1.0, k) = 2**k.
_IEEE754_EXP_BIAS = np.int64(1023)
_IEEE754_MANTISSA_BITS = np.int64(52)

# Degree-12 Taylor coefficients 1/k! for exp(r) on |r| <= ln(2) / 2.
_EXP_C2 = 1.0 / math.factorial(2)
_EXP_C3 = 1.0 / math.factorial(3)
_EXP_C4 = 1.0 / math.factorial(4)
_EXP_C5 = 1.0 / math.factorial(5)
_EXP_C6 = 1.0 / math.factorial(6)
_EXP_C7 = 1.0 / math.factorial(7)
_EXP_C8 = 1.0 / math.factorial(8)
_EXP_C9 = 1.0 / math.factorial(9)
_EXP_C10 = 1.0 / math.factorial(10)
_EXP_C11 = 1.0 / math.factorial(11)
_EXP_C12 = 1.0 / math.factorial(12)


@intrinsic
def _int64_to_float64(typingctx, val):  # type: ignore[no-untyped-def]
    """Bitcast an int64 IEEE-754 exponent word to float64 (for SIMD exp)."""
    sig = numba.types.float64(numba.types.int64)

    def codegen(context, builder, signature, args):  # type: ignore[no-untyped-def]
        return builder.bitcast(args[0], ir.DoubleType())

    return sig, codegen


@intrinsic
def _fast_max_f64(typingctx, a, b):  # type: ignore[no-untyped-def]
    """Branchless float64 max with ``nnan nsz`` flags so LLVM emits SIMD ``vmaxpd``.

    Standard ``if a > b:`` and ``max(a, b)`` lower to branches / unflagged selects
    in Numba IR, which prevents LLVM's loop vectorizer from vectorizing max-plus-dot
    reduction loops.
    """
    sig = numba.types.float64(numba.types.float64, numba.types.float64)

    def codegen(context, builder, signature, args):  # type: ignore[no-untyped-def]
        cond = builder.fcmp_ordered(">", args[0], args[1], flags=["nnan", "nsz"])
        sel = builder.select(cond, args[0], args[1])
        sel.flags = ["nnan", "nsz"]
        return sel

    return sig, codegen


@numba.njit(inline="always", fastmath={"reassoc", "contract"})
def _exp_nonpos_f64(x: float) -> float:
    """Branchless SIMD-vectorizable ``exp(x)`` for non-positive float64 inputs.

    Uses Cody-Waite range reduction ``x = k * ln(2) + r`` with ``|r| <= ln(2)/2``
    and degree-12 Estrin polynomial evaluation (max relative error < 5e-16 on
    ``[-708, 0]``), scaling by ``2**k`` via IEEE-754 exponent bit-packing.
    """
    valid = x > _EXP_UNDERFLOW_LIMIT
    xc = x if valid else _EXP_UNDERFLOW_LIMIT
    kf = np.floor(xc * _INV_LN2 + 0.5)
    r = (xc - kf * _LN2_HI) - kf * _LN2_LO

    r2 = r * r
    r4 = r2 * r2
    r8 = r4 * r4
    p03 = (1.0 + r) + r2 * (_EXP_C2 + r * _EXP_C3)
    p47 = (_EXP_C4 + r * _EXP_C5) + r2 * (_EXP_C6 + r * _EXP_C7)
    p812 = (_EXP_C8 + r * _EXP_C9) + r2 * (_EXP_C10 + r * _EXP_C11) + r4 * _EXP_C12
    poly = (p03 + r4 * p47) + r8 * p812

    scale = _int64_to_float64((np.int64(kf) + _IEEE754_EXP_BIAS) << _IEEE754_MANTISSA_BITS)
    return poly * scale if valid else 0.0


@numba.njit(cache=True, fastmath={"reassoc", "contract"})
def _cg_dots_nb(
    g: np.ndarray,
    t: np.ndarray,
    c: np.ndarray,
) -> tuple[float, float, float]:
    """Fused Dai-Yuan / Hestenes-Stiefel dot products + ``c[:] = g`` (SIMD)."""
    g1 = 0.0
    g2 = 0.0
    gradsqr = 0.0
    for i in range(g.shape[0]):
        gi = g[i]
        diff = gi - c[i]
        g1 += gi * diff
        g2 += t[i] * diff
        gradsqr += gi * gi
        c[i] = gi
    return g1, g2, gradsqr


@numba.njit(cache=True, fastmath={"reassoc", "contract"})
def _update_dir_nb(t: np.ndarray, g: np.ndarray, g3: float) -> float:
    """Update search direction ``t = t * g3 - g`` and return ``t . g`` (SIMD)."""
    gradproj = 0.0
    for i in range(t.shape[0]):
        ti = t[i] * g3 - g[i]
        t[i] = ti
        gradproj += ti * g[i]
    return gradproj


@numba.njit(cache=True)
def _step_and_changed_nb(
    par_saved: np.ndarray,
    t: np.ndarray,
    steplength: float,
    reltest: float,
    trial: np.ndarray,
) -> bool:
    """Compute ``trial = par_saved + steplength * t`` and report whether it
    differs from ``par_saved`` after adding ``reltest``, in a single pass.

    Intentionally compiled without ``reassoc`` so ``(tr + reltest) != (ps + reltest)``
    preserves exact IEEE-754 floating-point equality semantics.
    """
    changed = False
    for i in range(par_saved.shape[0]):
        ps = par_saved[i]
        tr = ps + steplength * t[i]
        trial[i] = tr
        if (tr + reltest) != (ps + reltest):
            changed = True
    return changed
