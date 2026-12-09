"""Single source of truth for whether torch is importable.

``torch`` is an optional extra (``pip install scprism[torch]``), so importing
``scprism`` must succeed without it and the Torch modules must degrade rather
than explode at import time. That requirement produced a
``try: import torch / _TORCH_AVAILABLE = ...`` block copied into every module
that touches torch, which then has to be kept in sync. This module holds it
once.

Two rules for callers:

* Import-time code guards on ``_TORCH_AVAILABLE``, exactly as before -- names
  defined under that guard exist only when torch does.
* **Use**-time entry points call :func:`require_torch`, which raises one clear
  error instead of the ``NameError``/``AttributeError`` a missing ``torch``
  would otherwise surface from deep inside a backend.
"""

from __future__ import annotations

from typing import Any

torch: Any
try:
    import torch  # noqa: F811

    _TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised only without the extra
    torch = None
    _TORCH_AVAILABLE = False


def require_torch(feature: str) -> None:
    """Raise a single actionable error if ``feature`` needs torch and lacks it.

    Called from the Torch backends' constructors, so the failure names the
    backend the caller asked for and how to fix it, rather than surfacing as a
    ``NameError`` on ``torch`` from somewhere in the middle of an inference
    pass.
    """
    if not _TORCH_AVAILABLE:
        raise ImportError(
            f"{feature} requires PyTorch, which is an optional dependency of "
            "scprism. Install it with `pip install scprism[torch]` (or "
            "`uv sync --extra torch`), or choose a NumPy/Numba backend such as "
            '`backend="numpy"`.'
        )
