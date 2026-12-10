"""Pin Numba's threading layer before anything can pick a crashing one.

Numba's default OpenMP threading layer and PyTorch's OpenMP runtime cannot
both initialize in one process. On this project's dev machine that is two
distinct copies of LLVM's libomp -- ``miniforge3/lib/libomp.dylib`` for Numba's
``omppool``, ``torch/lib/libomp.dylib`` for Torch -- and whichever initializes
second trips over the first: ``OMP: System error #22: Invalid argument``, then
SIGSEGV on the first ``prange`` that runs with more than one thread. It is not
macOS-specific; ``.github/workflows/equivalence.yml`` has carried
``NUMBA_THREADING_LAYER: workqueue`` since PR #8 for the same crash on
``ubuntu-latest``.

``workqueue`` avoids OpenMP entirely and costs about 16% against ``omp``
(``run_all_theta_only`` at GBM scale, ``n_jobs=10``: 998 ms -> 1159 ms), so it
is worth taking only when Torch is actually in the process -- which is what
``pin_threading_layer`` decides.

"""

from __future__ import annotations

import importlib.util
import sys
import warnings

# Layers we are willing to override. An explicit workqueue/tbb/safe setting is
# the caller telling us they have already thought about this.
_OVERRIDABLE = ("default", "omp")


def pin_threading_layer() -> str:
    """Choose Numba's threading layer now, while the choice is still available.

    Returns the layer in effect, or ``"unavailable"`` if Numba is not installed.

    Must run before *any* Numba parallel machinery in the process, which is a
    stronger requirement than it first appears: the layer is selected once, at
    first initialization, and silently frozen afterwards, and both
    ``numba.set_num_threads`` and ``numba.get_num_threads`` initialize it. So
    ``import torch`` -> a one-thread call -> ``config.THREADING_LAYER =
    "workqueue"`` -> an eight-thread call still segfaults: the one-thread call
    already locked in ``omp`` and the assignment did nothing. That is why this
    is called once from ``scprism/__init__.py`` rather than at the eleven
    ``set_num_threads`` call sites, where the first one to run would decide for
    all the others.

    Idempotent and cheap (~1.7 ms first call, ~2 us after).
    ``numba.get_num_threads()`` is doing the work: it initializes the threading
    layer without compiling anything, where a ``prange`` warm-up costs 280-360 ms.
    """
    try:
        import numba
    except ImportError:
        return "unavailable"

    try:
        current: str = str(numba.threading_layer())
    except ValueError:
        pass  # not initialized yet -- the case we exist for
    else:
        # Something already initialized it. Nothing can change it now, so say so
        # rather than let it fail later as a bare SIGSEGV with no explanation.
        if current == "omp" and "torch" in sys.modules:
            warnings.warn(
                "Numba's threading layer is already initialized as 'omp' and torch is "
                "loaded in this process; Numba calls with n_jobs > 1 may segfault. "
                "Set NUMBA_THREADING_LAYER=workqueue, or import scprism before torch.",
                RuntimeWarning,
                stacklevel=2,
            )
        return current

    if (
        ("torch" in sys.modules or importlib.util.find_spec("torch") is not None)
        and numba.config.THREADING_LAYER in _OVERRIDABLE
    ):
        numba.config.THREADING_LAYER = "workqueue"

    try:
        numba.get_num_threads()  # initializes, and thereby freezes, the choice
        return str(numba.threading_layer())
    except Exception:  # pragma: no cover - e.g. NUMBA_THREADING_LAYER=tbb, no tbb
        # Importing scprism must not fail over this; whatever is wrong will
        # surface with Numba's own error on the first parallel call.
        return "uninitialized"

def set_numba_threads(n_jobs: int) -> int:
    """Set Numba's thread count, clamped to what this process actually has.

    ``numba.set_num_threads`` raises ``ValueError: The number of threads must
    be between 1 and N`` for anything above ``NUMBA_NUM_THREADS``, which is
    fixed at import from the CPU count or the env var. So a perfectly ordinary
    ``run_prism(n_jobs=16)`` on a 2-core CI runner, a cgroup-limited container
    or a small VM used to crash rather than simply using the threads available
    -- and ``n_jobs`` is documented as a worker count, not a promise that many
    exist.

    Every call site clamped against the *work* available (``min(n_jobs, N)``)
    but none against the *hardware*, so this exists to be the one place that
    does both halves. Returns the count actually set.
    """
    import numba

    ceiling = int(numba.config.NUMBA_NUM_THREADS)
    capped = max(1, min(int(n_jobs), ceiling))
    numba.set_num_threads(capped)
    return capped
