"""scprism — Python cell type deconvolution toolkit inspired by BayesPrism."""

from importlib.metadata import PackageNotFoundError, version

from ._threading import pin_threading_layer
from .anndata_api import new_prism_from_adata, scprism_to_adata
from .embedding import learn_embedding, learn_embedding_nmf
from .extract import get_exp, get_exp_stat, get_fraction
from .new_prism import cleanup_genes, new_prism, select_gene_type, select_marker
from .run_prism import rebuild_cell_type_z, run_prism, update_theta

# Must run before any Numba parallel machinery does, and this is the only
# placement that reliably can: the threading layer is chosen once and then
# frozen, so every later opportunity (each backend's set_num_threads call) is
# already too late for the sites that follow it. Importing the modules above
# pulls Numba in without initializing it -- verified -- so here is early enough.
# See _threading.py for details.
pin_threading_layer()

try:
    __version__ = version("scprism")
except PackageNotFoundError:
    __version__ = "0.0.0+unknown"

__all__ = [
    "__version__",
    "cleanup_genes",
    "get_exp",
    "get_exp_stat",
    "get_fraction",
    "learn_embedding",
    "learn_embedding_nmf",
    "new_prism",
    "new_prism_from_adata",
    "rebuild_cell_type_z",
    "run_prism",
    "scprism_to_adata",
    "select_gene_type",
    "select_marker",
    "update_theta",
]
