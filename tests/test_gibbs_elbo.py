"""Tests for optional exact BayesPrism ELBO computation in fast Gibbs kernels."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.special import gammaln

from scprism.embedding import learn_embedding
from scprism.new_prism import new_prism
from scprism.run_prism import run_prism
from scprism.sampler.numpy_backend import NumpyGibbsBackend

try:
    import torch

    from scprism.sampler.torch_backend import TorchGibbsBackend
    from scprism.sampler.triton_kernels import triton_kernels_supported

    _TORCH_AVAILABLE = True
    _TRITON_CUDA = torch.cuda.is_available() and triton_kernels_supported(torch.device("cuda"))
except ImportError:
    _TORCH_AVAILABLE = False
    _TRITON_CUDA = False

torch_only = pytest.mark.skipif(not _TORCH_AVAILABLE, reason="torch not installed")
triton_cuda_only = pytest.mark.skipif(not _TRITON_CUDA, reason="Triton CUDA not available")


def _make_orthogonal_case():
    """Disjoint gene support per component => deterministic Z allocation."""
    N, G, K = 4, 24, 3
    phi = np.zeros((K, G), dtype=np.float64)
    for k in range(K):
        phi[k, k * 8 : (k + 1) * 8] = 1.0 / 8.0
    rng = np.random.default_rng(123)
    X = rng.integers(0, 15, size=(N, G)).astype(np.float64)
    return X, phi


def _exact_joint_elbo_for_orthogonal(X: np.ndarray, K: int) -> float:
    # Each component k deterministically receives X[:, k*8:(k+1)*8]
    Z_nk = np.stack([X[:, k * 8 : (k + 1) * 8].sum(axis=1) for k in range(K)], axis=1)
    return float(gammaln(Z_nk + 1.0).sum() - gammaln(X + 1.0).sum())


def test_default_compute_elbo_is_zero_on_numba():
    X, phi = _make_orthogonal_case()
    opts = dict(chain_length=40, burn_in=20, thinning=2, alpha=1e-8, seed=7)
    be = NumpyGibbsBackend(use_numba=True)
    _, _, _, e_j = be.run_all_joint(X, phi, opts)
    assert e_j == 0.0
    s2t = np.array([0, 0, 1], dtype=np.int32)
    _, _, _, e_m = be.run_all_joint_merged(X, phi, opts, s2t, 2)
    assert e_m == 0.0
    fm = np.array([False, True, True], dtype=bool)
    tf = np.zeros((X.shape[0], 3), dtype=np.float64)
    tf[:, fm] = 0.25
    _, _, _, e_c = be.run_all_joint_conditional(X, phi, opts, tf, fm)
    _, _, _, e_cs = be.run_all_joint_conditional_stats(X, phi, opts, tf, fm)
    assert e_c == 0.0 and e_cs == 0.0


@pytest.mark.parametrize("n_jobs", [1, 2])
def test_numba_exact_joint_and_conditional_elbo_analytical(n_jobs):
    X, phi = _make_orthogonal_case()
    opts = dict(chain_length=60, burn_in=20, thinning=2, alpha=1e-8, seed=11)
    be_nb = NumpyGibbsBackend(use_numba=True)
    be_py = NumpyGibbsBackend(use_numba=False)

    expected_joint = _exact_joint_elbo_for_orthogonal(X, phi.shape[0])
    _, _, _, elbo_py = be_py.run_all_joint(X, phi, opts)
    _, _, _, elbo_nb = be_nb.run_all_joint(X, phi, opts, n_jobs=n_jobs, compute_elbo=True)
    s2t = np.array([0, 0, 1], dtype=np.int32)
    _, _, _, elbo_m = be_nb.run_all_joint_merged(
        X, phi, opts, s2t, 2, n_jobs=n_jobs, compute_elbo=True
    )
    np.testing.assert_allclose(elbo_py, expected_joint, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(elbo_nb, expected_joint, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(elbo_m, expected_joint, rtol=1e-12, atol=1e-12)

    # Conditional with K_free=1 => theta is completely deterministic too!
    fm = np.array([False, True, True], dtype=bool)
    tf = np.zeros((X.shape[0], 3), dtype=np.float64)
    tf[:, 1] = 0.2
    tf[:, 2] = 0.3
    theta_det = np.column_stack([np.full(X.shape[0], 0.5), tf[:, 1], tf[:, 2]])
    Z_nk = np.stack([X[:, k * 8 : (k + 1) * 8].sum(axis=1) for k in range(3)], axis=1)
    alpha = opts["alpha"]
    expected_cond = float(
        -gammaln(X + 1.0).sum() + ((Z_nk + (alpha - 1.0)) * np.log(theta_det)).sum()
    )

    _, _, _, e_c_py = be_py.run_all_joint_conditional(X, phi, opts, tf, fm, compute_elbo=True)
    _, _, _, e_c_nb = be_nb.run_all_joint_conditional(
        X, phi, opts, tf, fm, n_jobs=n_jobs, compute_elbo=True
    )
    _, _, _, e_cs_nb = be_nb.run_all_joint_conditional_stats(
        X, phi, opts, tf, fm, n_jobs=n_jobs, compute_elbo=True
    )
    np.testing.assert_allclose(e_c_py, expected_cond, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(e_c_nb, expected_cond, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(e_cs_nb, expected_cond, rtol=1e-12, atol=1e-12)

    # Poisson mode keeps ELBO at 0.0 even when compute_elbo=True.
    opts_p = dict(opts, allocation_sampler="poisson")
    assert be_nb.run_all_joint(X, phi, opts_p, compute_elbo=True)[3] == 0.0
    assert (
        be_nb.run_all_joint_conditional_stats(X, phi, opts_p, tf, fm, compute_elbo=True)[3] == 0.0
    )


@torch_only
def test_torch_cpu_exact_joint_and_conditional_elbo():
    X, phi = _make_orthogonal_case()
    opts = dict(chain_length=40, burn_in=20, thinning=2, alpha=1e-8, seed=17)
    be = TorchGibbsBackend(device="cpu", dtype=torch.float64, compile=False, use_triton=False)

    expected_joint = _exact_joint_elbo_for_orthogonal(X, phi.shape[0])
    assert be.run_all_joint(X, phi, opts)[3] == 0.0
    assert be.sample_joint(X[0], phi, opts, compute_elbo=True).elbo_constant == pytest.approx(
        _exact_joint_elbo_for_orthogonal(X[:1], phi.shape[0]), rel=1e-12
    )
    _, _, _, e_j = be.run_all_joint(X, phi, opts, compute_elbo=True)
    s2t = np.array([0, 0, 1], dtype=np.int32)
    _, _, _, e_m = be.run_all_joint_merged(X, phi, opts, s2t, 2, compute_elbo=True)
    np.testing.assert_allclose(e_j, expected_joint, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(e_m, expected_joint, rtol=1e-12, atol=1e-12)

    fm = np.array([False, True, True], dtype=bool)
    tf = np.zeros((X.shape[0], 3), dtype=np.float64)
    tf[:, 1] = 0.2
    tf[:, 2] = 0.3
    theta_det = np.column_stack([np.full(X.shape[0], 0.5), tf[:, 1], tf[:, 2]])
    Z_nk = np.stack([X[:, k * 8 : (k + 1) * 8].sum(axis=1) for k in range(3)], axis=1)
    expected_cond = float(
        -gammaln(X + 1.0).sum() + ((Z_nk + (opts["alpha"] - 1.0)) * np.log(theta_det)).sum()
    )
    _, _, _, e_c = be.run_all_joint_conditional(X, phi, opts, tf, fm, compute_elbo=True)
    _, _, _, e_cs = be.run_all_joint_conditional_stats(X, phi, opts, tf, fm, compute_elbo=True)
    np.testing.assert_allclose(e_c, expected_cond, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(e_cs, expected_cond, rtol=1e-12, atol=1e-12)


@triton_cuda_only
def test_triton_cuda_exact_joint_and_conditional_elbo():
    X, phi = _make_orthogonal_case()
    opts = dict(chain_length=40, burn_in=20, thinning=2, alpha=1e-8, seed=19)
    be = TorchGibbsBackend(device="cuda", dtype=torch.float32, compile=False, use_triton=True)
    assert be.uses_triton is True

    expected_joint = _exact_joint_elbo_for_orthogonal(X, phi.shape[0])
    assert be.run_all_joint(X, phi, opts)[3] == 0.0
    _, _, _, e_j = be.run_all_joint(X, phi, opts, compute_elbo=True)
    s2t = np.array([0, 0, 1], dtype=np.int32)
    _, _, _, e_m = be.run_all_joint_merged(X, phi, opts, s2t, 2, compute_elbo=True)
    np.testing.assert_allclose(e_j, expected_joint, rtol=1e-6, atol=1e-5)
    np.testing.assert_allclose(e_m, expected_joint, rtol=1e-6, atol=1e-5)

    fm = np.array([False, True, True], dtype=bool)
    tf = np.zeros((X.shape[0], 3), dtype=np.float64)
    tf[:, 1] = 0.2
    tf[:, 2] = 0.3
    theta_det = np.column_stack([np.full(X.shape[0], 0.5), tf[:, 1], tf[:, 2]])
    Z_nk = np.stack([X[:, k * 8 : (k + 1) * 8].sum(axis=1) for k in range(3)], axis=1)
    expected_cond = float(
        -gammaln(X + 1.0).sum() + ((Z_nk + (opts["alpha"] - 1.0)) * np.log(theta_det)).sum()
    )
    _, _, _, e_c = be.run_all_joint_conditional(X, phi, opts, tf, fm, compute_elbo=True)
    _, _, _, e_cs = be.run_all_joint_conditional_stats(X, phi, opts, tf, fm, compute_elbo=True)
    np.testing.assert_allclose(e_c, expected_cond, rtol=1e-5, atol=1e-4)
    np.testing.assert_allclose(e_cs, expected_cond, rtol=1e-5, atol=1e-4)


def test_learn_embedding_gibbs_populates_nonzero_elbo_constant():
    rng = np.random.default_rng(55)
    G = 150
    genes = [f"g{i}" for i in range(G)]
    ref = rng.uniform(5.0, 50.0, size=(6, G))
    mix = rng.poisson(25.0, size=(8, G)).astype(np.float64)
    prism = new_prism(
        reference=ref,
        mixture=mix,
        cell_type_labels=["tum", "tum", "env1", "env1", "env2", "env2"],
        cell_state_labels=[f"s{i}" for i in range(6)],
        ref_gene_names=genes,
        mixture_gene_names=genes,
        key="tum",
        outlier_cut=1.0,
    )
    res = run_prism(
        prism,
        method="instaprism",
        backend="numpy",
        inference_options=dict(max_iter=15, tol=0.0),
    )
    eta_prior = res.reference_update.psi_mal[:2].copy()
    emb_nb = learn_embedding(
        res,
        eta_prior=eta_prior,
        cycle=2,
        method="gibbs",
        backend="numpy",
        compute_elbo=True,
        inference_options=dict(chain_length=40, burn_in=20, thinning=2, seed=42),
        optimization_options=dict(max_iter=15),
    )
    assert emb_nb.elbo is not None and emb_nb.elbo.shape == (2,)
    assert np.all(np.isfinite(emb_nb.elbo))
    if _TRITON_CUDA:
        emb_gpu = learn_embedding(
            res,
            eta_prior=eta_prior,
            cycle=2,
            method="gibbs",
            backend="torch_cuda",
            compute_elbo=True,
            inference_options=dict(chain_length=40, burn_in=20, thinning=2, seed=42),
            optimization_options=dict(max_iter=15),
        )
        assert emb_gpu.elbo is not None and emb_gpu.elbo.shape == (2,)
        assert np.all(np.isfinite(emb_gpu.elbo))
        # Numba and Triton GPU ELBO values should be in the same ballpark (MC noise only).
        np.testing.assert_allclose(emb_gpu.elbo, emb_nb.elbo, rtol=0.05)
