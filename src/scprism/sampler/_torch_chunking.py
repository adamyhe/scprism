"""Chunk sizing for the Torch backends.

Split out of ``torch_backend.py``, which had grown past 3,900 lines. The
grouping is by concern rather than by caller: everything here answers "how many
samples should one device call process". ``torch_backend`` re-exports the names
it had, so import sites are unchanged.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Callable

import numpy as np

from ._torch_optional import _TORCH_AVAILABLE, torch


def _chunk_bounds(n_samples: int, chunk_size: int) -> "list[tuple[int, int]]":
    """Split ``[0, n_samples)`` into ``[start, end)`` ranges of ``chunk_size``."""
    return [
        (start, min(start + chunk_size, n_samples)) for start in range(0, n_samples, chunk_size)
    ]


def _validate_chunk_size(value: object) -> "int | None":
    """``None`` means auto-size from free device memory (see
    ``_auto_chunk_size``); otherwise the caller pins an exact per-call
    sample count, mainly as an escape hatch for the memory heuristic."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError("chunk_size must be an integer or None")
    result = int(value)
    if result <= 0:
        raise ValueError("chunk_size must be positive")
    return result


def _static_chunk_size(
    value: "int | None",
    device: "torch.device",
    n_samples: int,
    bytes_per_sample: float,
) -> int:
    """Resolve ``chunk_size`` to a concrete per-call sample count.

    An integer pins it; ``None`` falls back to the memory heuristic. A named
    helper rather than an inlined expression because nine entry points resolve
    it identically.
    """
    if isinstance(value, int):
        return value
    return _auto_chunk_size(device, n_samples, bytes_per_sample)


def _run_pipelined(
    stage: "Callable[[int, int], Any]",
    compute: "Callable[[Any], Any]",
    fetch: "Callable[[Any], Any]",
    bounds: "Sequence[tuple[int, int]]",
) -> "list[Any]":
    """Run chunks so each chunk's host-side staging overlaps the previous
    chunk's GPU work.

    ``stage(start, end)`` densifies and uploads; ``compute`` must only
    *enqueue* device work; ``fetch`` is what blocks. CUDA launches are
    asynchronous, so issuing ``stage`` for chunk *i+1* after enqueueing
    ``compute`` for chunk *i* -- but before ``fetch`` forces a sync -- lets the
    host run ``toarray()`` and the pinned copy while the device is still busy.

    Why it matters: with a sparse mixture, ``_run_chunk`` was strictly
    sequential (densify, upload, compute, copy back), so GPU utilization
    oscillated between ~0% and >90% and the run cost **+51%** over the same
    work from a resident dense array -- 3.58 s vs 2.37 s at Visium HD 8 um,
    of which host ``toarray()`` alone was 0.83 s.

    Only the *host* half is overlapped here. The H2D copy still lands on the
    current stream, so it queues behind the compute it was issued after rather
    than running concurrently with it; a dedicated copy stream would be needed
    for that, and at ~0.075 s per 8,000-row chunk it was not the dominant term.
    """
    if not bounds:
        return []
    staged = stage(*bounds[0])
    pieces: "list[Any]" = []
    for idx, _ in enumerate(bounds):
        pending = compute(staged)
        # Overlap: the device is busy with ``pending`` while the host stages
        # the next chunk. Must happen before ``fetch``, which synchronizes.
        staged = stage(*bounds[idx + 1]) if idx + 1 < len(bounds) else None
        pieces.append(fetch(pending))
    return pieces


def _combine_chunk_outputs(pieces: "Sequence[tuple[Any, ...]]", combine: "tuple[str, ...]") -> Any:
    """Merge per-chunk outputs positionally: ``"concat"`` along axis 0 for
    per-sample arrays, ``"sum"`` for a scalar that decomposes additively
    across independent samples (e.g. an ELBO). Returns a tuple shaped by
    ``combine``, typed ``Any`` since that shape varies per call site."""
    combined: list[Any] = []
    for i, how in enumerate(combine):
        values = [piece[i] for piece in pieces]
        if how == "concat":
            combined.append(np.concatenate(values, axis=0))
        elif how == "sum":
            combined.append(float(sum(values)))
        else:
            raise ValueError(f"unknown combine mode {how!r}")
    return tuple(combined)


# ---------------------------------------------------------------------------
# Core chain functions (defined only when torch is importable)
# ---------------------------------------------------------------------------


if _TORCH_AVAILABLE:
    _DEFAULT_CHUNK_BYTES = 256 * 1024**2

    def _auto_chunk_size(
        device: "torch.device",
        n_samples: int,
        bytes_per_sample: float,
        safety: float = 0.6,
    ) -> int:
        """Pick a deterministic per-call chunk size from a fixed byte budget.

        ``bytes_per_sample`` is a heuristic estimate calibrated against real
        peak-memory profiling
        -- it won't be exact for every ``(G, K)`` shape or every CUDA
        allocator/fragmentation state, which is why the ``chunk_size``
        inference option exists as an explicit escape hatch. It runs ~1.8-1.9x
        *above* measured peak VRAM, consistently across chunk sizes, so the
        budget below is conservative in bytes as well as in spots.

        The budget is a constant rather than a fraction of free memory -- see
        ``_DEFAULT_CHUNK_BYTES`` for the two measurements behind that. Free
        memory still acts as a **cap**, so a device that cannot honour the
        constant gets a smaller chunk instead of an OOM; that fallback is the
        only path where the result depends on other processes, and on any modern
        GPU it does not trigger.

        CPU/MPS keep their fixed 20,000-spot default: they have no portable
        free-memory query, and being a constant it was already deterministic.

        **This budget is a memory bound, not a tuned optimum**, and it is not
        claimed as one. Its job is to keep the default deterministic given the
        device: a fixed byte budget yields the same chunk on every run, whereas
        a timing-driven default would let probe noise change float reduction
        order and so change results between reruns of the same input.

        It also lands near the measured optimum on the dense mixtures it
        applies to -- 365-740 spots, against which oversized chunks cost
        0.51-0.82x on real standard Visium. That is a check on the constant,
        not the reason for it; see ``benchmarks/results_RTX3080.md``. Pin an
        integer if you need a specific size.
        """
        if device.type == "cuda":
            free_bytes, _total_bytes = torch.cuda.mem_get_info(device)
            budget = min(float(_DEFAULT_CHUNK_BYTES), free_bytes * safety)
            chunk = int(budget // max(bytes_per_sample, 1.0))
            return max(1, min(chunk, n_samples))
        return max(1, min(20_000, n_samples))
