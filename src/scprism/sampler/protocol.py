"""Shared sampler protocol and inference-option validation."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, NamedTuple, Protocol, runtime_checkable

import numpy as np

_ALLOCATION_SAMPLERS = frozenset({"exact", "poisson"})
InferenceOptions = Mapping[str, object]
NormalizedInferenceOptions = dict[str, object]


# One densified row-block for the non-chunking (NumPy/Numba) backends. 1 GiB
# is ~7,400 spots at 18,132 genes in float64; the Numba kernels' cost is
# per-nonzero, so the block size does not affect their speed, only how much
# host memory is live at once.
_CPU_DENSE_CHUNK_BYTES = 1024**3


def dense_chunk_bounds(
    X: "object",
    itemsize: int = 8,
    budget: int = _CPU_DENSE_CHUNK_BYTES,
) -> "list[tuple[int, int]]":
    """Row-block bounds sized so one densified block fits ``budget`` bytes.

    Returns a single whole-matrix block when ``X`` is already dense, so the
    dense path is bit-for-bit and allocation-for-allocation what it was before
    chunking existed.
    """
    n_rows, n_cols = X.shape
    if not hasattr(X, "toarray"):
        return [(0, n_rows)]
    per_row = max(1.0, float(n_cols) * itemsize)
    step = max(1, int(budget // per_row))
    return [(start, min(start + step, n_rows)) for start in range(0, n_rows, step)]


def run_over_dense_chunks(
    X: "object",
    call: "Callable[[np.ndarray], tuple[Any, ...]]",
    combine: "tuple[str, ...]",
) -> "tuple[Any, ...]":
    """Run ``call`` on densified row-blocks of ``X`` and merge the outputs.

    Lets a backend that cannot chunk internally still accept a sparse mixture
    whose dense form does not fit: a Visium HD 8 um slide is 96.7 GB dense
    float64 and 2 um is 1,545 GB, against ~1 GB as CSR. ``combine`` is one mode
    per output -- ``"concat"`` along the sample axis, ``"sum"`` for scalars.

    A single block short-circuits to a direct call, so dense input keeps its
    previous behaviour exactly rather than paying a concatenate.
    """
    bounds = dense_chunk_bounds(X, itemsize=8)
    if len(bounds) == 1:
        return call(dense_rows(X, *bounds[0]))
    pieces = [call(dense_rows(X, start, end)) for start, end in bounds]
    merged: "list[Any]" = []
    for idx, how in enumerate(combine):
        values = [piece[idx] for piece in pieces]
        if how == "concat":
            merged.append(np.concatenate(values, axis=0))
        elif how == "sum":
            merged.append(float(sum(values)))
        else:  # pragma: no cover - programmer error
            raise ValueError(f"unknown combine mode {how!r}")
    return tuple(merged)


def as_sorted_csr(X: "object") -> "object | None":
    """``X`` as a CSR matrix with ascending column indices, or ``None``.

    Returns ``None`` for dense input, which is the signal to take the dense
    kernel. Sorted indices are what makes the CSR kernels *bitwise* identical
    to the dense ones -- they make ``eta`` accumulate in the same order the
    dense column scan produces -- so this never hands back an unsorted matrix.
    Copies only when the input is genuinely unsorted, so the common case
    (anything built by ``scipy.sparse``'s own converters) is free.
    """
    if not hasattr(X, "tocsr"):
        return None
    csr = X.tocsr()
    if not csr.has_sorted_indices:
        csr = csr.copy()
        csr.sort_indices()
    return csr


def dense_rows(X: "object", start: int, end: int) -> "np.ndarray":
    """Dense rows ``[start, end)`` of a mixture that may be scipy-sparse.

    Exists so a chunked backend never needs the *whole* mixture dense. At
    Visium HD scale that distinction is the difference between running and
    not: a 2 um slide is 10.65M spots x 18,132 genes, i.e. **1,545 GB** as
    dense float64, against ~1 GB as CSR -- while one chunk of ~8-15k spots is
    well under a gigabyte. Ingestion, not arithmetic, is what blocks large-scale
    deconvolution.

    Duck-typed on ``toarray`` rather than importing scipy, which this module
    otherwise does not depend on.
    """
    block = X[start:end]
    return block.toarray() if hasattr(block, "toarray") else block


def ensure_dense(X: "object") -> "np.ndarray":
    """Whole-matrix densification, for backends that do not chunk.

    The NumPy/Numba deterministic backends consume the full mixture at once,
    so they cannot benefit from ``dense_rows``. Densifying here keeps them
    behaviourally identical to before sparse mixtures were allowed, rather
    than failing on a sparse input.
    """
    return X.toarray() if hasattr(X, "toarray") else X


def _copy_options(
    options: InferenceOptions | None,
    *,
    backend_name: str,
    defaults: Mapping[str, object],
) -> NormalizedInferenceOptions:
    supplied = {} if options is None else dict(options)
    unknown = sorted(set(supplied) - set(defaults))
    if unknown:
        supported = ", ".join(sorted(defaults))
        unknown_text = ", ".join(unknown)
        raise ValueError(
            f"{backend_name} received unknown inference option(s): {unknown_text}; "
            f"supported options are: {supported}"
        )
    normalized = dict(defaults)
    normalized.update(supplied)
    return normalized


def _positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer")
    result = int(value)
    if result <= 0:
        raise ValueError(f"{name} must be positive")
    return result


def _nonnegative_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer")
    result = int(value)
    if result < 0:
        raise ValueError(f"{name} must be non-negative")
    return result


def _positive_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise TypeError(f"{name} must be a number")
    result = float(value)
    if not np.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be positive and finite")
    return result


def _nonnegative_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise TypeError(f"{name} must be a number")
    result = float(value)
    if not np.isfinite(result) or result < 0.0:
        raise ValueError(f"{name} must be non-negative and finite")
    return result


def _positive_int_or_none(value: object, name: str) -> int | None:
    if value is None:
        return None
    return _positive_int(value, name)


def normalize_gibbs_options(
    options: InferenceOptions | None,
    *,
    backend_name: str,
    extra_defaults: Mapping[str, object] | None = None,
) -> NormalizedInferenceOptions:
    """Validate and copy options for Gibbs-family backends."""
    defaults: dict[str, object] = {
        "chain_length": 1000,
        "burn_in": 500,
        "thinning": 2,
        "alpha": 1e-8,
        "seed": 123,
        "allocation_sampler": "exact",
    }
    if extra_defaults:
        defaults.update(extra_defaults)
    normalized = _copy_options(options, backend_name=backend_name, defaults=defaults)
    chain_length = _positive_int(normalized["chain_length"], "chain_length")
    burn_in = _nonnegative_int(normalized["burn_in"], "burn_in")
    thinning = _positive_int(normalized["thinning"], "thinning")
    if burn_in >= chain_length:
        raise ValueError("burn_in must be smaller than chain_length")
    seed = normalized["seed"]
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, (int, np.integer))):
        raise TypeError("seed must be an integer or None")
    normalized.update(
        {
            "chain_length": chain_length,
            "burn_in": burn_in,
            "thinning": thinning,
            "alpha": _positive_float(normalized["alpha"], "alpha"),
            "seed": None if seed is None else int(seed),
            "allocation_sampler": validate_allocation_sampler(
                str(normalized["allocation_sampler"])
            ),
        }
    )
    return normalized


def normalize_deterministic_options(
    options: InferenceOptions | None,
    *,
    backend_name: str,
    default_tol: float = 1e-6,
    default_max_iter: int = 150,
    extra_defaults: Mapping[str, object] | None = None,
) -> NormalizedInferenceOptions:
    """Validate and copy options for deterministic InstaPrism backends.

    ``alpha`` is accepted for API consistency across backends and unused by
    InstaPrism's fixed point (see ``instaprism_backend._instaprism_theta_nb``).
    """
    defaults: dict[str, object] = {"max_iter": default_max_iter, "tol": default_tol, "alpha": 1e-8}
    if extra_defaults:
        defaults.update(extra_defaults)
    normalized = _copy_options(options, backend_name=backend_name, defaults=defaults)
    normalized.update(
        {
            "max_iter": _positive_int(normalized["max_iter"], "max_iter"),
            "tol": _nonnegative_float(normalized["tol"], "tol"),
            "alpha": _positive_float(normalized["alpha"], "alpha"),
        }
    )
    return normalized


def validate_allocation_sampler(allocation_sampler: str) -> str:
    if allocation_sampler not in _ALLOCATION_SAMPLERS:
        raise ValueError(
            f"allocation_sampler must be one of {_ALLOCATION_SAMPLERS}, got {allocation_sampler!r}"
        )
    return allocation_sampler


def prepare_theta_init(
    theta_init: np.ndarray | None,
    n_samples: int,
    n_components: int,
    *,
    theta_fixed: np.ndarray | None = None,
    fixed_mask: np.ndarray | None = None,
) -> np.ndarray | None:
    """Validate and normalize an optional initial ``theta`` matrix ``(N, K)`` for Gibbs.

    Returns ``None`` when ``theta_init is None`` so callers take the default
    uniform ``1 / K`` (or ``tau_n / K_free``) initialization. For conditional
    chains, fixed entries are pinned to ``theta_fixed`` and free entries are
    scaled to sum to ``tau_n = max(1 - sum_fixed, 0)``.
    """
    if theta_init is None:
        return None
    arr = np.asarray(theta_init, dtype=np.float64)
    if arr.ndim == 1 and n_samples == 1 and arr.shape[0] == n_components:
        arr = arr.reshape(1, n_components)
    if arr.shape != (n_samples, n_components):
        raise ValueError(
            f"theta_init must have shape ({n_samples}, {n_components}), got {arr.shape}"
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("theta_init must contain only finite values")
    if np.any(arr < 0.0):
        raise ValueError("theta_init must be non-negative")

    out = np.ascontiguousarray(arr.copy(), dtype=np.float64)
    if fixed_mask is not None:
        if theta_fixed is None:
            raise ValueError("theta_fixed is required when fixed_mask is provided")
        fm = np.asarray(fixed_mask, dtype=bool)
        tf = np.asarray(theta_fixed, dtype=np.float64)
        if tf.ndim == 1 and n_samples == 1:
            tf = tf.reshape(1, n_components)
        out[:, fm] = tf[:, fm]
        free = ~fm
        n_free = int(free.sum())
        if n_free > 0:
            tau = np.maximum(1.0 - out[:, fm].sum(axis=1), 0.0)
            free_sum = out[:, free].sum(axis=1)
            for n in range(n_samples):
                if tau[n] <= 0.0:
                    out[n, free] = 0.0
                elif free_sum[n] > 0.0:
                    out[n, free] *= tau[n] / free_sum[n]
                else:
                    out[n, free] = tau[n] / float(n_free)
        return out

    row_sums = out.sum(axis=1)
    for n in range(n_samples):
        if row_sums[n] > 0.0:
            out[n, :] /= row_sums[n]
        else:
            out[n, :] = 1.0 / float(n_components)
    return out


class SamplerResult(NamedTuple):
    """Single-sample backend result.

    ``Z`` may be sampled posterior means from Gibbs or expected allocations from
    deterministic backends.  ``theta_cv`` is empirical for Gibbs and approximate
    for deterministic backends.
    """

    Z: np.ndarray  # (G, K) posterior mean gene×celltype counts
    theta: np.ndarray  # (K,)   posterior mean fractions
    theta_cv: np.ndarray  # (K,)   coefficient of variation
    elbo_constant: float  # 0.0 if backend does not compute it


@runtime_checkable
class SamplerBackend(Protocol):
    """Protocol implemented by all deconvolution inference backends."""

    def normalize_options(self, options: InferenceOptions | None) -> NormalizedInferenceOptions: ...

    def sample_joint(
        self,
        X_n: np.ndarray,  # (G,) integer counts for one bulk sample
        phi: np.ndarray,  # (K, G) row-normalised reference
        options: InferenceOptions,
    ) -> SamplerResult: ...

    def sample_theta_only(
        self,
        X_n: np.ndarray,
        phi: np.ndarray,
        options: InferenceOptions,
    ) -> (
        SamplerResult
    ): ...  # Z field is zeros; used when only theta is needed after reference update.

    def sample_joint_conditional(
        self,
        X_n: np.ndarray,
        phi: np.ndarray,
        options: InferenceOptions,
        theta_fixed: np.ndarray,
        fixed_mask: np.ndarray,
    ) -> SamplerResult: ...

    def run_all_joint(
        self,
        X: np.ndarray,  # (N, G)
        phi: np.ndarray,  # (K, G)
        options: InferenceOptions,
        n_jobs: int = 1,
        progress: bool = False,
    ) -> tuple[
        np.ndarray, np.ndarray, np.ndarray, float
    ]: ...  # returns (Z_NGK, theta_NK, theta_cv_NK, elbo)

    def run_all_theta_only(
        self,
        X: np.ndarray,  # (N, G)
        phi: np.ndarray,  # (K, G)
        options: InferenceOptions,
        n_jobs: int = 1,
        progress: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]: ...  # returns (theta_NK, theta_cv_NK)

    # run_all_theta_only_tumor is an optional extension, not part of this
    # protocol: run_prism._run_final_inference duck-types for it
    # (getattr(backend, "run_all_theta_only_tumor", None)) to batch the
    # tumor-mode [psi_mal[n]; psi_env] theta pass across all N samples in
    # one call instead of a per-sample loop. TorchGibbsBackend implements
    # it; other backends fall back to the per-sample loop.
