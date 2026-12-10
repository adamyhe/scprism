"""scprism — GPU-accelerated Bayesian cell type and gene expression deconvolution."""

from importlib.metadata import PackageNotFoundError, version

from ._threading import pin_threading_layer

# Must run before any Numba parallel machinery does, and this is the only
# placement that reliably can: the threading layer is chosen once and then
# frozen, so every later opportunity (each backend's set_num_threads call) is
# already too late for the sites that follow it.
# See _threading.py for details.
pin_threading_layer()

from . import pp  # noqa: E402
from .types import EmbeddingResult, NMFControl, Prism, SCPrism  # noqa: E402

try:
    __version__ = version("scprism")
except PackageNotFoundError:
    __version__ = "0.0.0+unknown"

__all__ = [
    "__version__",
    "EmbeddingResult",
    "NMFControl",
    "Prism",
    "SCPrism",
    "pp",
]
