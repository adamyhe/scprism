"""CSR-direct Numba kernels must match the per-sample dense kernels bitwise.

This *can* be asserted with ``array_equal``: CSR indices are sorted ascending,
so ``eta`` accumulates in exactly the order the per-sample dense column scan
produces, and skipped columns contributed exactly ``0.0``. Nothing here reorders
a reduction, so a tolerance would be hiding information rather than
accommodating the hardware.

The *backends'* dense path is no longer that per-sample kernel: it is the
batched GEMM form (``_batched_fixed_point``, Tier 12), which reorders the gene
sums. So the backend-level dense-vs-CSR check is a 1e-13 tolerance, and the
bitwise check is made against the per-sample reference kernel directly.

Contrast ``test_torch_backend.py``'s
``test_agreement_is_within_tolerance_not_bitwise_guaranteed``, where dropping
columns *does* shorten a BLAS reduction and bit-equality is a backend property.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from scprism.sampler import instaprism_backend as ip
from scprism.sampler.instaprism_backend import InstaPrismBackend
from scprism.sampler.protocol import as_sorted_csr

BACKENDS = [("instaprism", InstaPrismBackend)]

# (dense per-sample reference kernel, CSR kernel, phi -> (G, K) as the kernels take it)
KERNELS = [
    (
        "instaprism",
        ip._instaprism_batch_theta_nb,
        ip._instaprism_batch_theta_csr_nb,
        ip._phi_positive_gk,
    ),
]


def _inputs(n=60, g=400, k=6, density=0.05, seed=0):
    rng = np.random.default_rng(seed)
    X = sp.random(n, g, density=density, format="csr", random_state=seed)
    X = sp.csr_matrix(np.rint(np.abs(X.toarray()) * 40.0))
    phi = rng.uniform(0.2, 1.0, (k, g))
    phi /= phi.sum(axis=1, keepdims=True)
    return X.astype(np.float64), phi


@pytest.mark.parametrize("name,dense_kernel,csr_kernel,to_gk", KERNELS)
@pytest.mark.parametrize("density", [0.002, 0.05, 0.4])
def test_csr_kernel_matches_per_sample_dense_kernel_bitwise(
    name, dense_kernel, csr_kernel, to_gk, density
):
    X, phi = _inputs(density=density)
    phi_gk = to_gk(phi)
    args = (40, 0.0, 1e-8)  # max_iter, tol, alpha
    dense = dense_kernel(np.asarray(X.toarray(), dtype=np.float64), phi_gk, *args)
    sparse = csr_kernel(X.indptr, X.indices, X.data, phi_gk, *args)
    np.testing.assert_array_equal(sparse[0], dense[0])
    np.testing.assert_array_equal(sparse[1], dense[1])  # NaN-for-NaN on instaprism


@pytest.mark.parametrize("name,cls", BACKENDS)
@pytest.mark.parametrize("density", [0.002, 0.05, 0.4])
def test_backend_csr_path_matches_dense_path(name, cls, density):
    X, phi = _inputs(density=density)
    ctrl = dict(max_iter=40, tol=0.0, alpha=1e-8)
    backend = cls()
    dense = backend.run_all_theta_only(np.asarray(X.toarray(), dtype=np.float64), phi, dict(ctrl))
    sparse = backend.run_all_theta_only(X, phi, dict(ctrl))
    np.testing.assert_allclose(sparse[0], dense[0], rtol=0, atol=1e-13)
    np.testing.assert_allclose(sparse[1], dense[1], rtol=1e-12)  # NaN-for-NaN on instaprism


@pytest.mark.parametrize("name,cls", BACKENDS)
def test_unsorted_indices_are_sorted_before_use(name, cls):
    """Unsorted input must not change the answer -- ``as_sorted_csr`` copies."""
    X, phi = _inputs()
    shuffled = X.copy()
    for row in range(shuffled.shape[0]):
        lo, hi = shuffled.indptr[row], shuffled.indptr[row + 1]
        if hi - lo > 1:
            perm = np.random.default_rng(row).permutation(hi - lo)
            shuffled.indices[lo:hi] = shuffled.indices[lo:hi][perm]
            shuffled.data[lo:hi] = shuffled.data[lo:hi][perm]
    shuffled.has_sorted_indices = False

    ctrl = dict(max_iter=40, tol=0.0, alpha=1e-8)
    backend = cls()
    np.testing.assert_array_equal(
        backend.run_all_theta_only(shuffled, phi, dict(ctrl))[0],
        backend.run_all_theta_only(X, phi, dict(ctrl))[0],
    )
    # and the caller's matrix is not mutated in the process
    assert shuffled.has_sorted_indices is False


def test_as_sorted_csr_returns_none_for_dense():
    """Dense input must take the dense kernel, not a conversion."""
    assert as_sorted_csr(np.zeros((3, 4))) is None
    assert as_sorted_csr(sp.csr_matrix((3, 4))) is not None


def test_numpy_backend_run_prism_accepts_a_sparse_mixture():
    """Regression: the host ``Z_gt`` kernel does ``np.asarray(X, float64)``,
    which on a scipy sparse matrix yields a 0-d object array and raised
    "setting an array element with a sequence". Sparse mixtures became
    reachable when ``new_prism`` stopped densifying them.
    """
    from scprism.new_prism import new_prism
    from scprism.run_prism import run_prism

    X, phi = _inputs(n=40, g=200, k=6, density=0.08, seed=11)
    genes = [f"g{i}" for i in range(X.shape[1])]
    ref = np.abs(phi) * 100.0 + 1.0
    kwargs = dict(
        cell_type_labels=[f"t{i % 3}" for i in range(ref.shape[0])],
        cell_state_labels=[f"s{i}" for i in range(ref.shape[0])],
        ref_gene_names=genes,
        mixture_gene_names=genes,
        key=None,
    )
    ctrl = dict(max_iter=15, tol=0.0, alpha=1e-8)
    from_sparse = run_prism(
        new_prism(reference=ref, mixture=X, **kwargs),
        update_gibbs=True,
        method="instaprism",
        backend="numpy",
        inference_options=dict(ctrl),
    )
    from_dense = run_prism(
        new_prism(reference=ref, mixture=np.asarray(X.toarray(), dtype=np.float64), **kwargs),
        update_gibbs=True,
        method="instaprism",
        backend="numpy",
        inference_options=dict(ctrl),
    )
    # Not bitwise: the initial pass agrees to ~4e-16 (CSR kernel vs batched
    # GEMM), and the reference update's optimizer stops at a tolerance, so that
    # difference comes out of it at ~6e-9 relative. Measured 3.6e-9 here.
    np.testing.assert_allclose(
        from_sparse.posterior_theta_f.theta, from_dense.posterior_theta_f.theta, rtol=0, atol=1e-7
    )
