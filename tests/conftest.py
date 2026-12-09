"""Shared pytest configuration.

The ``_pin_threading_layer_early`` call below is load-bearing; see
``scprism/_threading.py``.
"""

import pytest  # noqa


def _pin_threading_layer_early() -> None:
    """Choose Numba's threading layer before any test file can import Torch.

    ``scprism/__init__.py`` does this too, so in practice the first test module
    to import scprism would handle it -- but that makes the suite depend on
    collection order, which is exactly the trap this used to fall into.
    ``test_equivalence.py`` defines its NumPy classes above its Torch ones, so
    its ``n_jobs=8`` GBM runs happened to go first and the process stayed safe;
    adding a file that sorts earlier and imports Torch flipped that and crashed
    the *NumPy* tests, several files later, pointing at nothing. Doing it here
    makes collection order irrelevant. See ``scprism/_threading.py``.
    """
    try:
        from scprism._threading import pin_threading_layer
    except ImportError:
        return
    pin_threading_layer()


_pin_threading_layer_early()


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: nightly CI equivalence tests (subsampled GBM data)")
    config.addinivalue_line("markers", "fullequiv: full 169-sample equivalence tests (manual only)")
    config.addinivalue_line("markers", "torch: requires torch extra")
    config.addinivalue_line("markers", "vi: variational inference backend tests")
