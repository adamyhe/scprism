"""Tests for MAP warm-starting (``theta_init``) across all Gibbs backends and hybrid APIs."""

from __future__ import annotations

import numpy as np
import pytest

from scprism import Prism
from scprism.sampler.numpy_backend import NumpyGibbsBackend
from scprism.sampler.protocol import prepare_theta_init

try:
    import torch

    from scprism.sampler import cuda_ext
    from scprism.sampler.torch_backend import TorchGibbsBackend
    from scprism.sampler.triton_kernels import triton_kernels_supported

    _TORCH_AVAILABLE = True
    _CUDA_AVAILABLE = torch.cuda.is_available()
    _TRITON_AVAILABLE = _CUDA_AVAILABLE and triton_kernels_supported(torch.device("cuda"))
    _CUDA_EXT_READY = _CUDA_AVAILABLE and cuda_ext.cuda_ext_supported(torch.device("cuda"))
except ImportError:
    _TORCH_AVAILABLE = False
    _CUDA_AVAILABLE = False
    _TRITON_AVAILABLE = False
    _CUDA_EXT_READY = False

    class _MissingTorch:
        def __getattr__(self, name: str) -> str:
            return f"torch.{name} (unavailable)"

    torch = _MissingTorch()  # type: ignore[assignment]

torch_only = pytest.mark.skipif(not _TORCH_AVAILABLE, reason="torch not installed")
cuda_only = pytest.mark.skipif(not _CUDA_AVAILABLE, reason="CUDA not available")
triton_only = pytest.mark.skipif(not _TRITON_AVAILABLE, reason="Triton CUDA not available")
cuda_ext_only = pytest.mark.skipif(
    not _CUDA_EXT_READY, reason="NVIDIA CUDA + nvcc not available"
)


def _make_polarized_problem(
    n_samples: int = 4, n_genes: int = 48, n_comp: int = 4, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Synthetic problem with overlapping profiles so iter-1 depends strongly on theta_init."""
    rng = np.random.default_rng(seed)
    # Moderately overlapping profiles (weakly identifiable in 1 step from 1/K,
    # tightly stationary when initialized at true theta).
    base = np.full((n_comp, n_genes), 0.35, dtype=np.float64)
    block = n_genes // n_comp
    for k in range(n_comp):
        base[k, k * block : (k + 1) * block] += 1.2
    phi = base / base.sum(axis=1, keepdims=True)
    theta_true = np.tile(np.array([0.85, 0.08, 0.05, 0.02], dtype=np.float64), (n_samples, 1))
    # Vary order across samples
    for n in range(1, n_samples):
        theta_true[n] = np.roll(theta_true[0], n)
    lam = (theta_true @ phi) * 20_000.0
    X = rng.poisson(lam).astype(np.float64)
    return X, phi, theta_true


class TestPrepareThetaInit:
    def test_none_returns_none(self):
        assert prepare_theta_init(None, 3, 4) is None

    def test_normalizes_and_handles_zero_rows(self):
        raw = np.array([[2.0, 6.0, 2.0], [0.0, 0.0, 0.0]], dtype=np.float64)
        out = prepare_theta_init(raw, 2, 3)
        assert out is not None
        np.testing.assert_allclose(out[0], [0.2, 0.6, 0.2])
        np.testing.assert_allclose(out[1], [1.0 / 3.0] * 3)

    def test_conditional_pins_fixed_and_scales_free(self):
        fixed_mask = np.array([False, False, True, True])
        theta_fixed = np.array([[0.0, 0.0, 0.3, 0.2], [0.0, 0.0, 0.6, 0.4]])
        raw = np.array([[3.0, 1.0, 99.0, 99.0], [1.0, 1.0, 0.0, 0.0]])
        out = prepare_theta_init(raw, 2, 4, theta_fixed=theta_fixed, fixed_mask=fixed_mask)
        assert out is not None
        # Sample 0: tau = 0.5, free ratio 3:1 -> [0.375, 0.125, 0.3, 0.2]
        np.testing.assert_allclose(out[0], [0.375, 0.125, 0.3, 0.2])
        # Sample 1: tau = 0.0 -> free entries zeroed
        np.testing.assert_allclose(out[1], [0.0, 0.0, 0.6, 0.4])

    def test_validation_errors(self):
        with pytest.raises(ValueError, match="shape"):
            prepare_theta_init(np.ones((2, 3)), 3, 3)
        with pytest.raises(ValueError, match="finite"):
            prepare_theta_init(np.array([[np.nan, 1.0]]), 1, 2)
        with pytest.raises(ValueError, match="non-negative"):
            prepare_theta_init(np.array([[-0.1, 1.1]]), 1, 2)


def _assert_warm_start_effective(backend, allocation_sampler: str = "exact") -> None:
    """Verify theta_init is honored on every Gibbs entrypoint of ``backend``."""
    X, phi, theta_true = _make_polarized_problem(n_samples=4, n_genes=48, n_comp=4, seed=42)
    N, G = X.shape
    K = phi.shape[0]
    opts = dict(
        chain_length=1,
        burn_in=0,
        thinning=1,
        alpha=1e-8,
        seed=17,
        allocation_sampler=allocation_sampler,
    )

    # 1. theta_only: 1-step chain from theta_true stays much closer to theta_true than from 1/K
    th_unif, _ = backend.run_all_theta_only(X, phi, opts)
    th_warm, _ = backend.run_all_theta_only(X, phi, opts, theta_init=theta_true)
    err_unif = float(np.max(np.abs(th_unif - theta_true)))
    err_warm = float(np.max(np.abs(th_warm - theta_true)))
    assert err_warm < 0.08, f"warm-started iter-1 drifted too far: {err_warm}"
    assert err_warm < err_unif * 0.4, (
        f"warm-start ({err_warm}) not closer than uniform ({err_unif})"
    )

    # 2. single-sample theta_only & joint
    r_th = backend.sample_theta_only(X[0], phi, opts, theta_init=theta_true[0])
    assert float(np.max(np.abs(r_th.theta - theta_true[0]))) < 0.08
    r_j = backend.sample_joint(X[0], phi, opts, theta_init=theta_true[0])
    assert float(np.max(np.abs(r_j.theta - theta_true[0]))) < 0.08

    # 3. run_all_joint & run_all_joint_merged
    Z_j, th_j, _, _ = backend.run_all_joint(X, phi, opts, theta_init=theta_true)
    assert Z_j.shape == (N, G, K)
    assert float(np.max(np.abs(th_j - theta_true))) < 0.08

    if getattr(backend, "supports_merged_joint", False):
        s2t = np.array([0, 0, 1, 1], dtype=np.int32)
        Z_m, th_m, _, _ = backend.run_all_joint_merged(
            X, phi, opts, s2t, 2, theta_init=theta_true
        )
        assert Z_m.shape == (N, G, 2)
        assert float(np.max(np.abs(th_m - theta_true))) < 0.08

    # 4. tumor-mode theta_only
    if hasattr(backend, "run_all_theta_only_tumor"):
        psi_mal = np.broadcast_to(phi[0:1], (N, G)).copy()
        psi_env = phi[1:].copy()
        th_tum_unif, _ = backend.run_all_theta_only_tumor(X, psi_mal, psi_env, opts)
        th_tum_warm, _ = backend.run_all_theta_only_tumor(
            X, psi_mal, psi_env, opts, theta_init=theta_true
        )
        assert float(np.max(np.abs(th_tum_warm - theta_true))) < 0.08
        assert float(np.max(np.abs(th_tum_warm - theta_true))) < float(
            np.max(np.abs(th_tum_unif - theta_true))
        ) * 0.4

    # 5. conditional joint + conditional stats (fix last 2 components, free first 2)
    fixed_mask = np.array([False, False, True, True], dtype=bool)
    theta_fixed = np.zeros_like(theta_true)
    theta_fixed[:, 2:] = theta_true[:, 2:]
    th_cond_unif_res = backend.run_all_joint_conditional(X, phi, opts, theta_fixed, fixed_mask)
    th_cond_warm_res = backend.run_all_joint_conditional(
        X, phi, opts, theta_fixed, fixed_mask, theta_init=theta_true
    )
    th_cu, th_cw = th_cond_unif_res[1], th_cond_warm_res[1]
    np.testing.assert_allclose(th_cw[:, 2:], theta_true[:, 2:], atol=1e-6)
    assert float(np.max(np.abs(th_cw[:, :2] - theta_true[:, :2]))) < 0.08
    assert float(np.max(np.abs(th_cw[:, :2] - theta_true[:, :2]))) < float(
        np.max(np.abs(th_cu[:, :2] - theta_true[:, :2]))
    ) * 0.5

    if hasattr(backend, "run_all_joint_conditional_stats"):
        Z_gt, th_cs, _, _ = backend.run_all_joint_conditional_stats(
            X, phi, opts, theta_fixed, fixed_mask, theta_init=theta_true
        )
        assert Z_gt.shape == (G, K)
        np.testing.assert_allclose(th_cs[:, 2:], theta_true[:, 2:], atol=1e-6)
        assert float(np.max(np.abs(th_cs[:, :2] - theta_true[:, :2]))) < 0.08


@pytest.mark.parametrize("use_numba", [True, False])
@pytest.mark.parametrize("allocation_sampler", ["exact", "poisson"])
def test_numpy_gibbs_theta_init(use_numba: bool, allocation_sampler: str):
    backend = NumpyGibbsBackend(use_numba=use_numba)
    _assert_warm_start_effective(backend, allocation_sampler=allocation_sampler)


@pytest.mark.torch
@torch_only
@pytest.mark.parametrize("allocation_sampler", ["exact", "poisson"])
def test_torch_cpu_gibbs_theta_init(allocation_sampler: str):
    backend = TorchGibbsBackend(device="cpu", use_triton=False, use_cuda_ext=False)
    _assert_warm_start_effective(backend, allocation_sampler=allocation_sampler)


@pytest.mark.torch
@triton_only
@pytest.mark.parametrize("allocation_sampler", ["exact", "poisson"])
def test_torch_cuda_triton_gibbs_theta_init(allocation_sampler: str):
    backend = TorchGibbsBackend(device="cuda", use_triton=True, use_cuda_ext=False)
    assert backend.uses_triton
    _assert_warm_start_effective(backend, allocation_sampler=allocation_sampler)


@pytest.mark.torch
@cuda_only
@pytest.mark.parametrize("allocation_sampler", ["exact", "poisson"])
def test_torch_cuda_eager_gibbs_theta_init(allocation_sampler: str):
    backend = TorchGibbsBackend(device="cuda", use_triton=False, use_cuda_ext=False)
    assert not backend.uses_triton and not backend.uses_cuda_ext
    _assert_warm_start_effective(backend, allocation_sampler=allocation_sampler)


@pytest.mark.torch
@cuda_ext_only
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("allocation_sampler", ["exact", "poisson"])
def test_torch_cuda_ext_gibbs_theta_init(dtype, allocation_sampler: str):
    backend = TorchGibbsBackend(device="cuda", dtype=dtype, use_cuda_ext=True)
    assert backend.uses_cuda_ext
    _assert_warm_start_effective(backend, allocation_sampler=allocation_sampler)


def test_hybrid_compute_cv_defaults_and_option_b_override():
    """Verify Option A default (50/550/1), Option B override (L=1000), and warm-start metadata."""
    rng = np.random.default_rng(7)
    G = 24
    ref = np.zeros((4, G), dtype=np.float64)
    for k in range(4):
        ref[k, k * 6 : (k + 1) * 6] = 200.0
        ref[k] += 10.0
    mix = np.array(
        [
            0.7 * ref[0] + 0.1 * ref[1] + 0.1 * ref[2] + 0.1 * ref[3],
            0.2 * ref[0] + 0.5 * ref[1] + 0.2 * ref[2] + 0.1 * ref[3],
            0.1 * ref[0] + 0.2 * ref[1] + 0.3 * ref[2] + 0.4 * ref[3],
        ]
    ) * 5.0
    mix = rng.poisson(mix).astype(np.float64)
    genes = [f"g{i}" for i in range(G)]
    prism = Prism.from_counts(
        reference=ref,
        cell_type_labels=["tumor", "tumor", "immune", "stroma"],
        cell_state_labels=["tum1", "tum2", "imm1", "str1"],
        mixture=mix,
        ref_gene_names=genes,
        mixture_gene_names=genes,
        sample_names=["s1", "s2", "s3"],
        key="tumor",
        outlier_cut=1.0,
    )

    # 1. Hybrid deconvolution Option A default: burn_in=50, chain_length=550, thinning=1
    res_a = prism.run(
        method="instaprism",
        backend="numpy",
        inference_options={"max_iter": 40},
        optimization_options={"max_iter": 20},
        compute_cv=True,
    )
    assert res_a.control_param["cv_warm_start"] is True
    assert res_a.control_param["cv_inference_options"]["chain_length"] == 550
    assert res_a.control_param["cv_inference_options"]["burn_in"] == 50
    assert res_a.control_param["cv_inference_options"]["thinning"] == 1
    assert res_a.posterior_theta_f is not None
    assert np.isfinite(res_a.posterior_theta_f.theta_cv).all()

    # 2. Hybrid deconvolution Option B override: chain_length=1000 keeps burn_in=50, thinning=1
    res_b = prism.run(
        method="instaprism",
        backend="numpy",
        inference_options={"max_iter": 40},
        optimization_options={"max_iter": 20},
        compute_cv=True,
        cv_inference_options={"chain_length": 1000},
    )
    assert res_b.control_param["cv_warm_start"] is True
    assert res_b.control_param["cv_inference_options"]["chain_length"] == 1000
    assert res_b.control_param["cv_inference_options"]["burn_in"] == 50
    assert res_b.control_param["cv_inference_options"]["thinning"] == 1

    # 3. Full BayesPrism with cv_inference_options stays non-warm-started
    res_bp = prism.run(
        method="bayesprism",
        backend="numpy",
        inference_options={"chain_length": 20, "burn_in": 10, "thinning": 2, "seed": 3},
        optimization_options={"max_iter": 10},
        cv_inference_options={"chain_length": 24, "burn_in": 10, "thinning": 2, "seed": 3},
    )
    assert res_bp.control_param["cv_warm_start"] is False

    # 4. Hybrid tumor embedding Option A default & Option B override, preserving eta & omega
    eta_prior = np.vstack([ref[0] / ref[0].sum(), ref[1] / ref[1].sum()])
    emb_fp = res_a.learn_embedding(
        eta_prior=eta_prior,
        cycle=3,
        method="fixed_point",
        backend="numpy",
        inference_options={"max_iter": 40},
        optimization_options={"max_iter": 15},
    )
    emb_a = res_a.learn_embedding(
        eta_prior=eta_prior,
        cycle=3,
        method="fixed_point",
        backend="numpy",
        inference_options={"max_iter": 40},
        optimization_options={"max_iter": 15},
        compute_cv=True,
    )
    assert emb_a.control_param["cv_warm_start"] is True
    assert emb_a.control_param["cv_inference_options"]["chain_length"] == 550
    assert emb_a.control_param["cv_inference_options"]["burn_in"] == 50
    assert emb_a.control_param["cv_inference_options"]["thinning"] == 1
    assert emb_a.omega_cv is not None
    assert not np.isinf(emb_a.omega_cv).any()
    assert np.isfinite(emb_a.omega_cv[1:]).all()
    np.testing.assert_allclose(emb_a.eta, emb_fp.eta)
    np.testing.assert_allclose(emb_a.omega, emb_fp.omega)

    emb_b = res_a.learn_embedding(
        eta_prior=eta_prior,
        cycle=3,
        method="fixed_point",
        backend="numpy",
        inference_options={"max_iter": 40},
        optimization_options={"max_iter": 15},
        compute_cv=True,
        cv_inference_options={"chain_length": 1000},
    )
    assert emb_b.control_param["cv_warm_start"] is True
    assert emb_b.control_param["cv_inference_options"]["chain_length"] == 1000
    assert emb_b.control_param["cv_inference_options"]["burn_in"] == 50
    assert emb_b.control_param["cv_inference_options"]["thinning"] == 1


def test_hybrid_compute_cv_non_tumor_and_sparse_csr():
    """Verify MAP warm-start works for non-tumor RefPhi and sparse CSR mixtures."""
    from scipy import sparse

    rng = np.random.default_rng(19)
    G = 24
    ref = np.zeros((4, G), dtype=np.float64)
    for k in range(4):
        ref[k, k * 6 : (k + 1) * 6] = 200.0
        ref[k] += 10.0
    mix_dense = rng.poisson(
        np.array(
            [
                0.7 * ref[0] + 0.1 * ref[1] + 0.1 * ref[2] + 0.1 * ref[3],
                0.2 * ref[0] + 0.5 * ref[1] + 0.2 * ref[2] + 0.1 * ref[3],
                0.1 * ref[0] + 0.2 * ref[1] + 0.3 * ref[2] + 0.4 * ref[3],
            ]
        )
        * 5.0
    ).astype(np.float64)
    genes = [f"g{i}" for i in range(G)]

    # 1. Non-tumor RefPhi mode
    prism_nt = Prism.from_counts(
        reference=ref,
        cell_type_labels=["A", "A", "B", "C"],
        cell_state_labels=["A1", "A2", "B1", "C1"],
        mixture=mix_dense,
        ref_gene_names=genes,
        mixture_gene_names=genes,
        sample_names=["s1", "s2", "s3"],
        key=None,
        outlier_cut=1.0,
    )
    res_nt = prism_nt.run(
        method="instaprism",
        backend="numpy",
        inference_options={"max_iter": 40},
        optimization_options={"max_iter": 20},
        compute_cv=True,
        cv_inference_options={"chain_length": 60, "burn_in": 10, "thinning": 1, "seed": 5},
    )
    assert res_nt.control_param["cv_warm_start"] is True
    assert res_nt.posterior_theta_f is not None
    assert np.isfinite(res_nt.posterior_theta_f.theta_cv).all()

    # 2. Sparse CSR mixture in tumor mode + embedding
    prism_sp = Prism.from_counts(
        reference=sparse.csr_matrix(ref),
        cell_type_labels=["tumor", "tumor", "immune", "stroma"],
        cell_state_labels=["tum1", "tum2", "imm1", "str1"],
        mixture=sparse.csr_matrix(mix_dense),
        ref_gene_names=genes,
        mixture_gene_names=genes,
        sample_names=["s1", "s2", "s3"],
        key="tumor",
        outlier_cut=1.0,
    )
    res_sp = prism_sp.run(
        method="instaprism",
        backend="numpy",
        inference_options={"max_iter": 40},
        optimization_options={"max_iter": 20},
        compute_cv=True,
        cv_inference_options={"chain_length": 60, "burn_in": 10, "thinning": 1, "seed": 5},
    )
    assert res_sp.control_param["cv_warm_start"] is True
    assert res_sp.posterior_theta_f is not None
    assert np.isfinite(res_sp.posterior_theta_f.theta_cv).all()
    eta_prior = np.vstack([ref[0] / ref[0].sum(), ref[1] / ref[1].sum()])
    emb_sp = res_sp.learn_embedding(
        eta_prior=eta_prior,
        cycle=2,
        method="fixed_point",
        backend="numpy",
        inference_options={"max_iter": 40},
        optimization_options={"max_iter": 15},
        compute_cv=True,
        cv_inference_options={"chain_length": 60, "burn_in": 10, "thinning": 1, "seed": 5},
    )
    assert emb_sp.control_param["cv_warm_start"] is True
    assert emb_sp.omega_cv is not None
    assert not np.isinf(emb_sp.omega_cv).any()
    assert np.isfinite(emb_sp.omega_cv[1:]).all()


def test_large_k_sorted_order_theta_init():
    """Verify K > 8 initial descending order sort with theta_init on Numba and Triton/CUDA-ext."""
    rng = np.random.default_rng(123)
    N, G, K = 3, 72, 12
    base = np.full((K, G), 0.3, dtype=np.float64)
    block = G // K
    for k in range(K):
        base[k, k * block : (k + 1) * block] += 1.5
    phi = base / base.sum(axis=1, keepdims=True)
    theta_true = np.full((N, K), 0.01, dtype=np.float64)
    theta_true[0, 10] = 0.89
    theta_true[1, 11] = 0.89
    theta_true[2, 9] = 0.89
    X = rng.poisson((theta_true @ phi) * 25_000.0).astype(np.float64)
    opts = dict(chain_length=1, burn_in=0, thinning=1, alpha=1e-8, seed=11)

    backends = [NumpyGibbsBackend(use_numba=True)]
    if _TRITON_AVAILABLE:
        backends.append(TorchGibbsBackend(device="cuda", use_triton=True, use_cuda_ext=False))
    if _CUDA_EXT_READY:
        backends.append(TorchGibbsBackend(device="cuda", use_cuda_ext=True))

    for be in backends:
        th_unif, _ = be.run_all_theta_only(X, phi, opts)
        th_warm, _ = be.run_all_theta_only(X, phi, opts, theta_init=theta_true)
        assert float(np.max(np.abs(th_warm - theta_true))) < 0.08
        assert float(np.max(np.abs(th_warm - theta_true))) < (
            float(np.max(np.abs(th_unif - theta_true))) * 0.4
        )


def _assert_conditional_small_alpha_exact(backend) -> None:
    """Verify underflow-free Dirichlet sampling when all free reads are zero at alpha=1e-8.

    Constructs three samples sharing profiles [[.6, .4], [.4, .6], [.5, .5]] with
    component 2 fixed:
      - Sample 0: tau = 0.001, X = (50, 50) -> true free CVs exceed 0.999998 (all-zero free
        reads occur ~90% of sweeps; naive Gamma(1e-8) underflows to 0 and gives CV ~0.30).
      - Sample 1: tau = 0.5, X = (50, 0) -> mixed nonzero/zero free counts, mass = 0.5.
      - Sample 2: tau = 0.0, X = (50, 50) -> zero residual mass, free weights strictly 0.
    """
    X = np.array([[50.0, 50.0], [50.0, 0.0], [50.0, 50.0]], dtype=np.float64)
    phi = np.array([[0.6, 0.4], [0.4, 0.6], [0.5, 0.5]], dtype=np.float64)
    fixed_mask = np.array([False, False, True], dtype=bool)
    theta_fixed = np.array(
        [[0.0, 0.0, 0.999], [0.0, 0.0, 0.5], [0.0, 0.0, 1.0]], dtype=np.float64
    )
    opts = dict(
        chain_length=2550,
        burn_in=50,
        thinning=1,
        alpha=1e-8,
        seed=123,
        allocation_sampler="exact",
    )
    _, theta, theta_cv, _ = backend.run_all_joint_conditional(
        X, phi, opts, theta_fixed, fixed_mask
    )
    assert np.all(np.isfinite(theta))
    # Mass conservation across all three regimes
    np.testing.assert_allclose(theta[0, :2].sum(), 0.001, atol=1e-5)
    np.testing.assert_allclose(theta[1, :2].sum(), 0.5, atol=1e-5)
    np.testing.assert_allclose(theta[2, :2], 0.0, atol=1e-7)
    np.testing.assert_allclose(theta[:, 2], theta_fixed[:, 2], atol=1e-6)
    # Sample 0: true CV > 0.999998; without log-space Gamma fix CV collapses to ~0.30
    assert np.all(np.isfinite(theta_cv[0, :2]))
    assert float(theta_cv[0, 0]) > 0.90 and float(theta_cv[0, 1]) > 0.90
    assert abs(float(theta[0, 0]) - 0.0005) < 0.00015
    # Sample 1: mixed nonzero/zero free counts conserve mass with finite theta
    assert np.all(np.isfinite(theta[1]))
    assert np.isfinite(theta_cv[1, 0]) or np.isfinite(theta_cv[1, 1])


@pytest.mark.parametrize("use_numba", [True, False])
def test_conditional_small_alpha_no_underflow_numpy(use_numba: bool):
    _assert_conditional_small_alpha_exact(NumpyGibbsBackend(use_numba=use_numba))


@pytest.mark.torch
@torch_only
def test_conditional_small_alpha_no_underflow_torch_cpu():
    _assert_conditional_small_alpha_exact(TorchGibbsBackend(device="cpu"))


@pytest.mark.torch
@pytest.mark.skipif(not _TRITON_AVAILABLE, reason="Triton CUDA unavailable")
def test_conditional_small_alpha_no_underflow_triton():
    _assert_conditional_small_alpha_exact(
        TorchGibbsBackend(device="cuda", use_triton=True, use_cuda_ext=False)
    )


@pytest.mark.torch
@pytest.mark.skipif(not _CUDA_EXT_READY, reason="CUDA C++ extension unavailable")
def test_conditional_small_alpha_no_underflow_cuda_ext():
    _assert_conditional_small_alpha_exact(TorchGibbsBackend(device="cuda", use_cuda_ext=True))


