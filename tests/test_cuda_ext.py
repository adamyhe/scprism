"""Tests for the optional single-launch warp-parallel CUDA C++ extension."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from scipy.special import gammaln

from scprism.sampler import cuda_ext
from scprism.sampler.instaprism_backend import InstaPrismBackend

try:
    import torch

    from scprism.sampler.torch_backend import TorchGibbsBackend, TorchInstaPrismBackend

    _TORCH_AVAILABLE = True
    _CUDA_EXT_READY = torch.cuda.is_available() and cuda_ext.cuda_ext_supported(
        torch.device("cuda")
    )
except ImportError:
    _TORCH_AVAILABLE = False
    _CUDA_EXT_READY = False

    class _MissingTorch:
        """Stand-in so collection-time parametrize decorators resolve without torch."""

        def __getattr__(self, name: str) -> str:
            return f"torch.{name} (unavailable)"

    torch = _MissingTorch()  # type: ignore[assignment]

torch_only = pytest.mark.skipif(not _TORCH_AVAILABLE, reason="torch not installed")
cuda_ext_only = pytest.mark.skipif(
    not _CUDA_EXT_READY, reason="NVIDIA CUDA + nvcc not available"
)
pytestmark = pytest.mark.torch

_TRITON_GATE = "scprism.sampler.torch_backend.triton_kernels_supported"
_EXT_GATE = "scprism.sampler.torch_backend.cuda_ext_supported"
_ROCM = "scprism.sampler.torch_backend._is_rocm"


def test_cuda_ext_shape_supported():
    assert cuda_ext.cuda_ext_shape_supported(1) is True
    assert cuda_ext.cuda_ext_shape_supported(73) is True
    assert cuda_ext.cuda_ext_shape_supported(cuda_ext._MAX_CUDA_EXT_K) is True
    assert cuda_ext.cuda_ext_shape_supported(0) is False
    assert cuda_ext.cuda_ext_shape_supported(-1) is False
    assert cuda_ext.cuda_ext_shape_supported(cuda_ext._MAX_CUDA_EXT_K + 1) is False


@torch_only
class TestCudaExtDispatch:
    def test_auto_enables_for_fp64_or_triton_unavailable(self, monkeypatch):
        monkeypatch.setattr(_ROCM, lambda: False)
        monkeypatch.setattr(_EXT_GATE, lambda device: True)

        # Float32 + Triton available => Triton wins, cuda_ext off.
        monkeypatch.setattr(_TRITON_GATE, lambda device: True)
        be_f32 = TorchGibbsBackend(device="cpu", dtype=torch.float32)
        assert be_f32.uses_triton is True
        assert be_f32.uses_cuda_ext is False

        # Float64 => Triton can't run, cuda_ext auto-enables.
        be_f64 = TorchGibbsBackend(device="cpu", dtype=torch.float64)
        assert be_f64.uses_triton is False
        assert be_f64.uses_cuda_ext is True

        # Triton unavailable (e.g. Pascal / older glibc) => cuda_ext auto-enables.
        monkeypatch.setattr(_TRITON_GATE, lambda device: False)
        be_notri = TorchGibbsBackend(device="cpu", dtype=torch.float32)
        assert be_notri.uses_triton is False
        assert be_notri.uses_cuda_ext is True

        # Explicit use_triton=False stays on pure PyTorch unless use_cuda_ext=True.
        be_pure = TorchGibbsBackend(device="cpu", dtype=torch.float32, use_triton=False)
        assert be_pure.uses_triton is False
        assert be_pure.uses_cuda_ext is False

        # Explicit use_cuda_ext=False stays off even for fp64.
        be_off = TorchGibbsBackend(device="cpu", dtype=torch.float64, use_cuda_ext=False)
        assert be_off.uses_cuda_ext is False

    def test_explicit_use_cuda_ext_overrides_and_warns_when_unavailable(self, monkeypatch):
        monkeypatch.setattr(_ROCM, lambda: False)
        monkeypatch.setattr(_TRITON_GATE, lambda device: True)
        monkeypatch.setattr(_EXT_GATE, lambda device: True)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            be = TorchGibbsBackend(device="cpu", dtype=torch.float32, use_cuda_ext=True)
        assert be.uses_cuda_ext is True
        assert be.uses_triton is False

        monkeypatch.setattr(_EXT_GATE, lambda device: False)
        with pytest.warns(RuntimeWarning, match="nvcc"):
            be_fb = TorchGibbsBackend(device="cpu", dtype=torch.float32, use_cuda_ext=True)
        assert be_fb.uses_cuda_ext is False

    def test_instaprism_cuda_ext_dispatch(self, monkeypatch):
        monkeypatch.setattr(_TRITON_GATE, lambda device: True)
        monkeypatch.setattr(_EXT_GATE, lambda device: True)

        ip_f32 = TorchInstaPrismBackend(device="cpu", dtype=torch.float32)
        assert ip_f32.uses_triton is True and ip_f32.uses_cuda_ext is False

        ip_f64 = TorchInstaPrismBackend(device="cpu", dtype=torch.float64)
        assert ip_f64.uses_cuda_ext is True

        ip_explicit = TorchInstaPrismBackend(device="cpu", dtype=torch.float32, use_cuda_ext=True)
        assert ip_explicit.uses_cuda_ext is True and ip_explicit.uses_triton is False


def _make_gibbs_problem(rng, N=6, K=5, G=120, depth=15_000):
    phi = rng.dirichlet(np.ones(G), size=K)
    theta_true = rng.dirichlet(np.ones(K), size=N)
    X = np.array([rng.poisson(theta_true[n] @ phi * depth) for n in range(N)], dtype=np.float64)
    return phi, X, theta_true


@cuda_ext_only
class TestCudaExtGibbsHardware:
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    @pytest.mark.parametrize("sampler", ["exact", "poisson"])
    def test_joint_merged_theta_and_conditional_match_reference(self, dtype, sampler):
        rng = np.random.default_rng(401 if dtype == torch.float32 else 402)
        phi, X, theta_true = _make_gibbs_problem(rng, N=6, K=6, G=120)
        opts = dict(
            chain_length=300,
            burn_in=150,
            thinning=2,
            alpha=1e-8,
            seed=77,
            allocation_sampler=sampler,
        )
        be = TorchGibbsBackend(device="cuda", dtype=dtype, use_cuda_ext=True)
        assert be.uses_cuda_ext is True
        assert be.uses_triton is False

        # Joint
        Z, th, cv, elbo0 = be.run_all_joint(X, phi, opts)
        assert elbo0 == 0.0
        assert Z.shape == (6, 120, 6)
        np.testing.assert_allclose(th.sum(axis=1), 1.0, atol=1e-6)
        np.testing.assert_allclose(th, theta_true, atol=0.05)
        if sampler == "exact":
            np.testing.assert_allclose(Z.sum(axis=2), X, rtol=1e-6, atol=1e-6)
        assert np.all(np.isfinite(cv)) and np.all(cv >= 0.0)

        # Seeded reproducibility
        Z2, th2, _, _ = be.run_all_joint(X, phi, opts)
        np.testing.assert_array_equal(Z, Z2)
        np.testing.assert_array_equal(th, th2)

        # Merged
        s2t = np.array([0, 0, 1, 1, 2, 2], dtype=np.int32)
        Zm, th_m, _, _ = be.run_all_joint_merged(X, phi, opts, s2t, n_types=3)
        assert Zm.shape == (6, 120, 3)
        if sampler == "exact":
            np.testing.assert_allclose(Zm.sum(axis=2), X, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(th_m, theta_true, atol=0.05)

        # Theta-only
        th_only, cv_only = be.run_all_theta_only(X, phi, opts)
        np.testing.assert_allclose(th_only, theta_true, atol=0.05)
        assert np.all(np.isfinite(cv_only))

        # Tumor theta-only (including excluded genes)
        psi_mal = rng.dirichlet(np.ones(120), size=6)
        psi_env = phi[:3].copy()
        psi_mal[:, :4] = 0.0
        psi_env[:, :4] = 0.0
        psi_mal /= psi_mal.sum(axis=1, keepdims=True)
        psi_env /= psi_env.sum(axis=1, keepdims=True)
        th_tum_true = rng.dirichlet(np.ones(4), size=6)
        X_tum = np.array(
            [
                rng.poisson(th_tum_true[n] @ np.vstack([psi_mal[n], psi_env]) * 15_000)
                for n in range(6)
            ],
            dtype=np.float64,
        )
        th_tum, cv_tum = be.run_all_theta_only_tumor(X_tum, psi_mal, psi_env, opts)
        np.testing.assert_allclose(th_tum, th_tum_true, atol=0.05)
        assert np.all(np.isfinite(cv_tum[th_tum > 0.0]))
        assert np.all(np.isnan(cv_tum[th_tum == 0.0]))

        # Conditional + conditional_stats (including zero-free-mass row)
        fm = np.array([False, False, False, True, True, True], dtype=bool)
        tf = np.zeros((6, 6), dtype=np.float64)
        tf[:, fm] = theta_true[:, fm]
        tf[0, fm] = [0.4, 0.3, 0.3]  # tau == 0
        Zc, thc, cvc, _ = be.run_all_joint_conditional(X, phi, opts, tf, fm)
        np.testing.assert_array_equal(thc[0, ~fm], 0.0)
        np.testing.assert_array_equal(cvc[:, fm], 0.0)
        np.testing.assert_allclose(thc[:, fm], tf[:, fm], atol=1e-6)
        if sampler == "exact":
            np.testing.assert_allclose(Zc.sum(axis=2), X, rtol=1e-6, atol=1e-6)

        Zgt, thcs, _, _ = be.run_all_joint_conditional_stats(X, phi, opts, tf, fm)
        assert Zgt.shape == (120, 6)
        np.testing.assert_allclose(thcs, thc, atol=0.03)
        if sampler == "exact":
            np.testing.assert_allclose(Zgt.sum(axis=1), X.sum(axis=0), rtol=1e-5)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_exact_elbo_analytical(self, dtype):
        N, G, K = 4, 24, 3
        phi = np.zeros((K, G), dtype=np.float64)
        for k in range(K):
            phi[k, k * 8 : (k + 1) * 8] = 1.0 / 8.0
        rng = np.random.default_rng(777)
        X = rng.integers(0, 15, size=(N, G)).astype(np.float64)
        opts = dict(chain_length=40, burn_in=20, thinning=2, alpha=1e-8, seed=23)

        Z_nk = np.stack([X[:, k * 8 : (k + 1) * 8].sum(axis=1) for k in range(K)], axis=1)
        expected_joint = float(gammaln(Z_nk + 1.0).sum() - gammaln(X + 1.0).sum())

        be = TorchGibbsBackend(device="cuda", dtype=dtype, use_cuda_ext=True)
        _, _, _, e_j = be.run_all_joint(X, phi, opts, compute_elbo=True)
        s2t = np.array([0, 0, 1], dtype=np.int32)
        _, _, _, e_m = be.run_all_joint_merged(X, phi, opts, s2t, 2, compute_elbo=True)
        np.testing.assert_allclose(e_j, expected_joint, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(e_m, expected_joint, rtol=1e-12, atol=1e-12)

        fm = np.array([False, True, True], dtype=bool)
        tf = np.zeros((N, 3), dtype=np.float64)
        tf[:, 1] = 0.2
        tf[:, 2] = 0.3
        theta_det = np.column_stack([np.full(N, 0.5), tf[:, 1], tf[:, 2]])
        expected_cond = float(
            -gammaln(X + 1.0).sum() + ((Z_nk + (opts["alpha"] - 1.0)) * np.log(theta_det)).sum()
        )
        _, _, _, e_c = be.run_all_joint_conditional(X, phi, opts, tf, fm, compute_elbo=True)
        _, _, _, e_cs = be.run_all_joint_conditional_stats(
            X, phi, opts, tf, fm, compute_elbo=True
        )
        tol = 1e-12 if dtype == torch.float64 else 1e-5
        np.testing.assert_allclose(e_c, expected_cond, rtol=tol, atol=tol)
        np.testing.assert_allclose(e_cs, expected_cond, rtol=tol, atol=tol)


@cuda_ext_only
class TestCudaExtInstaPrismHardware:
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    @pytest.mark.parametrize("tol", [0.0, 1e-6])
    def test_shared_tumor_and_conditional_match_numba(self, dtype, tol):
        rng = np.random.default_rng(501)
        N, G, K = 16, 250, 6
        phi = rng.dirichlet(np.ones(G), size=K)
        X = rng.poisson(30.0, size=(N, G)).astype(np.float64)
        X[0, :] = 0.0  # empty sample edge case
        opts = dict(max_iter=60, tol=tol, alpha=1e-8)

        be_ext = TorchInstaPrismBackend(device="cuda", dtype=dtype, use_cuda_ext=True)
        assert be_ext.uses_cuda_ext is True
        be_nb = InstaPrismBackend()

        atol = 1e-11 if dtype == torch.float64 else 5e-5

        # Shared
        th_ext, _ = be_ext.run_all_theta_only(X, phi, opts)
        th_nb, _ = be_nb.run_all_theta_only(X, phi, opts)
        np.testing.assert_allclose(th_ext, th_nb, atol=atol)

        # Tumor
        psi_mal = rng.dirichlet(np.ones(G), size=N)
        psi_env = phi[:4]
        th_t_ext, _ = be_ext.run_all_theta_only_tumor(X, psi_mal, psi_env, opts)
        th_t_nb, _ = be_nb.run_all_theta_only_tumor(X, psi_mal, psi_env, opts)
        np.testing.assert_allclose(th_t_ext, th_t_nb, atol=atol)

        # Conditional + stats
        fm = np.array([False, False, False, True, True, True], dtype=bool)
        tf = np.zeros((N, K), dtype=np.float64)
        tf[:, fm] = rng.uniform(0.05, 0.2, size=(N, 3))
        tf[1, fm] = [0.4, 0.3, 0.3]  # tau == 0 row
        Z_ext, th_c_ext, _, _ = be_ext.run_all_joint_conditional(X, phi, opts, tf, fm)
        Z_nb, th_c_nb, _, _ = be_nb.run_all_joint_conditional(X, phi, opts, tf, fm)
        np.testing.assert_array_equal(th_c_ext[1, ~fm], 0.0)
        np.testing.assert_allclose(th_c_ext, th_c_nb, atol=atol)
        z_rtol = 1e-4 if dtype == torch.float32 else 1e-10
        z_atol = 1e-3 if dtype == torch.float32 else 1e-10
        np.testing.assert_allclose(Z_ext, Z_nb, rtol=z_rtol, atol=z_atol)

        Zgt_ext, th_cs_ext, _, _ = be_ext.run_all_joint_conditional_stats(X, phi, opts, tf, fm)
        Zgt_nb, th_cs_nb, _, _ = be_nb.run_all_joint_conditional_stats(X, phi, opts, tf, fm)
        np.testing.assert_allclose(th_cs_ext, th_cs_nb, atol=atol)
        np.testing.assert_allclose(Zgt_ext, Zgt_nb, rtol=z_rtol, atol=z_atol)
