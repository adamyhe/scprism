"""Small progress-bar wrapper used by long-running workflows."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import TypeVar

T = TypeVar("T")


def iter_progress(
    iterable: Iterable[T],
    *,
    enabled: bool,
    total: int | None = None,
    desc: str | None = None,
) -> Iterator[T]:
    """Wrap an iterable in tqdm when enabled; otherwise return it unchanged."""
    if not enabled:
        yield from iterable
        return

    try:
        from tqdm.auto import tqdm
    except ImportError:  # pragma: no cover - tqdm is a runtime dependency
        yield from iterable
        return

    yield from tqdm(iterable, total=total, desc=desc)
