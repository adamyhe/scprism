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


@pytest.mark.parametrize("n_jobs", [1, 4])
@pytest.mark.parametrize("mal_idx", [-1, 0, 2])
def test_expected_z_stats_and_merged_csr_match_dense(n_jobs, mal_idx):
    from scprism.joint_post import merge_plan
    from scprism.sampler._allocation import expected_z_merged, expected_z_stats

    X_csr, phi = _inputs(n=30, g=180, k=6, density=0.1, seed=42)
    X_dense = np.asarray(X_csr.toarray(), dtype=np.float64)
    phi_gk = ip._phi_positive_gk(phi)
    rng = np.random.default_rng(42)
    theta = rng.dirichlet(np.ones(6), size=30)
    cell_names = tuple(f"s{i}" for i in range(6))
    map_ = {"t0": ("s0", "s3"), "t1": ("s1", "s4"), "t2": ("s2", "s5")}
    order, starts, _ = merge_plan(cell_names, map_)

    z_merged_dense = expected_z_merged(X_dense, phi_gk, theta, order, starts, n_jobs=n_jobs)
    z_merged_csr = expected_z_merged(X_csr, phi_gk, theta, order, starts, n_jobs=n_jobs)
    np.testing.assert_array_equal(z_merged_csr, z_merged_dense)

    gt_dense, mal_dense = expected_z_stats(
        X_dense, phi_gk, theta, order, starts, mal_idx=mal_idx, n_jobs=n_jobs
    )
    gt_csr, mal_csr = expected_z_stats(
        X_csr, phi_gk, theta, order, starts, mal_idx=mal_idx, n_jobs=n_jobs
    )
    np.testing.assert_array_equal(gt_csr, gt_dense)
    if mal_idx >= 0:
        np.testing.assert_array_equal(mal_csr, mal_dense)
    else:
        assert mal_csr is None


@pytest.mark.parametrize("n_jobs", [1, 4])
def test_instaprism_tumor_and_conditional_csr_match_dense(n_jobs):
    X_csr, phi = _inputs(n=25, g=150, k=5, density=0.12, seed=77)
    X_dense = np.asarray(X_csr.toarray(), dtype=np.float64)
    rng = np.random.default_rng(77)
    psi_mal = rng.dirichlet(np.ones(150), size=25)
    psi_env = phi[:4]
    psi_mal[:, :3] = 0.0
    psi_env = psi_env.copy()
    psi_env[:, :3] = 0.0
    psi_mal /= psi_mal.sum(axis=1, keepdims=True)
    psi_env /= psi_env.sum(axis=1, keepdims=True)

    backend = InstaPrismBackend()
    ctrl = dict(max_iter=35, tol=1e-9, alpha=1e-8)

    th_tum_dense, _ = backend.run_all_theta_only_tumor(
        X_dense, psi_mal, psi_env, ctrl, n_jobs=n_jobs
    )
    th_tum_csr, _ = backend.run_all_theta_only_tumor(X_csr, psi_mal, psi_env, ctrl, n_jobs=n_jobs)
    np.testing.assert_array_equal(th_tum_csr, th_tum_dense)

    # Joint CSR
    Z_j_dense, th_j_dense, _, _ = backend.run_all_joint(X_dense, phi, ctrl, n_jobs=n_jobs)
    Z_j_csr, th_j_csr, _, _ = backend.run_all_joint(X_csr, phi, ctrl, n_jobs=n_jobs)
    np.testing.assert_allclose(th_j_csr, th_j_dense, rtol=0, atol=1e-12)
    np.testing.assert_allclose(Z_j_csr, Z_j_dense, rtol=1e-12, atol=1e-12)

    # Conditional CSR (including a row with zero free mass)
    fixed_mask = np.array([False, False, True, True, True], dtype=bool)
    theta_fixed = np.zeros((25, 5), dtype=np.float64)
    theta_fixed[:, fixed_mask] = rng.uniform(0.05, 0.25, size=(25, 3))
    theta_fixed[0, fixed_mask] = [0.3, 0.3, 0.4]  # tau == 0 row

    Z_c_dense, th_c_dense, _, _ = backend.run_all_joint_conditional(
        X_dense, phi, ctrl, theta_fixed, fixed_mask, n_jobs=n_jobs
    )
    Z_c_csr, th_c_csr, _, _ = backend.run_all_joint_conditional(
        X_csr, phi, ctrl, theta_fixed, fixed_mask, n_jobs=n_jobs
    )
    np.testing.assert_allclose(th_c_csr, th_c_dense, rtol=0, atol=1e-12)
    np.testing.assert_allclose(Z_c_csr, Z_c_dense, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(th_c_csr[0, ~fixed_mask], 0.0)

    Z_gt_dense, th_cs_dense, _, _ = backend.run_all_joint_conditional_stats(
        X_dense, phi, ctrl, theta_fixed, fixed_mask, n_jobs=n_jobs
    )
    Z_gt_csr, th_cs_csr, _, _ = backend.run_all_joint_conditional_stats(
        X_csr, phi, ctrl, theta_fixed, fixed_mask, n_jobs=n_jobs
    )
    np.testing.assert_allclose(th_cs_csr, th_cs_dense, rtol=0, atol=1e-12)
    np.testing.assert_allclose(Z_gt_csr, Z_gt_dense, rtol=1e-11, atol=1e-11)


def test_sparse_tumor_workflow_and_embedding_stay_zero_densification(monkeypatch):
    """Full tumor-mode run_prism + rebuild_cell_type_z + learn_embedding on CSR."""
    from scprism.embedding import learn_embedding
    from scprism.new_prism import new_prism
    from scprism.run_prism import rebuild_cell_type_z, run_prism

    X_csr, phi = _inputs(n=24, g=160, k=6, density=0.1, seed=99)
    X_dense = np.asarray(X_csr.toarray(), dtype=np.float64)
    genes = [f"g{i}" for i in range(X_csr.shape[1])]
    ref = np.abs(phi) * 100.0 + 1.0
    kwargs = dict(
        cell_type_labels=[f"t{i % 3}" for i in range(ref.shape[0])],
        cell_state_labels=[f"s{i}" for i in range(ref.shape[0])],
        ref_gene_names=genes,
        mixture_gene_names=genes,
        key="t0",
    )
    ctrl = dict(max_iter=20, tol=0.0, alpha=1e-8)
    prism_sparse = new_prism(reference=ref, mixture=X_csr, **kwargs)
    prism_dense = new_prism(reference=ref, mixture=X_dense, **kwargs)

    res_d = run_prism(
        prism_dense, update_gibbs=True, method="instaprism", backend="numpy",
        inference_options=dict(ctrl), n_jobs=2,
    )
    z_reb_d = rebuild_cell_type_z(res_d, n_jobs=2)
    eta_prior = res_d.reference_update.psi_mal[:2].copy()
    emb_d = learn_embedding(
        res_d, eta_prior=eta_prior, cycle=2, method="fixed_point", backend="numpy",
        inference_options=dict(ctrl), optimization_options=dict(max_iter=20), n_jobs=2,
    )

    # Guard against full-matrix densification anywhere in the sparse workflow
    # (single-row validation slicing in dense_rows(..., 0, 1) is allowed).
    orig_toarray = sp.csr_matrix.toarray

    def _guarded_toarray(self, *args, **kw):
        if self.shape[0] > 1:
            raise AssertionError(f"Unexpected full CSR densification of shape {self.shape}")
        return orig_toarray(self, *args, **kw)

    monkeypatch.setattr(sp.csr_matrix, "toarray", _guarded_toarray)

    res_s = run_prism(
        prism_sparse, update_gibbs=True, method="instaprism", backend="numpy",
        inference_options=dict(ctrl), n_jobs=2,
    )
    np.testing.assert_allclose(
        res_s.posterior_theta_f.theta, res_d.posterior_theta_f.theta, rtol=0, atol=1e-6
    )
    # On-demand Z rebuild works directly on CSR mixture
    z_reb_s = rebuild_cell_type_z(res_s, n_jobs=2)
    np.testing.assert_allclose(z_reb_s, z_reb_d, rtol=1e-12, atol=1e-12)

    # Fixed-point embedding works directly on CSR mixture
    emb_s = learn_embedding(
        res_s, eta_prior=eta_prior, cycle=2, method="fixed_point", backend="numpy",
        inference_options=dict(ctrl), optimization_options=dict(max_iter=20), n_jobs=2,
    )
    np.testing.assert_allclose(emb_s.omega, emb_d.omega, rtol=0, atol=1e-5)
    np.testing.assert_allclose(emb_s.eta, emb_d.eta, rtol=0, atol=1e-5)
