"""Tests for the fused Triton exact-multinomial Gibbs kernel.

Dispatch tests run anywhere torch is installed (they monkeypatch the
capability gate). Kernel tests need real CUDA compute capability >= 7.0 with
Triton and are gated behind ``triton_cuda_only``.

The kernel uses a different RNG stream than ``torch.binomial``, so nothing
here compares draws bitwise against the torch path: per-draw tests check the
binomial's moments and pmf directly, invariants are exact (the multinomial
constraint, the Z_nk reduction), and chain-level tests compare against the
torch path at Monte Carlo tolerance.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from scprism.sampler import triton_gibbs  # noqa: E402
from scprism.sampler.torch_backend import TorchGibbsBackend, cuda_is_available  # noqa: E402
from scprism.sampler.triton_kernels import triton_kernels_supported  # noqa: E402

torch_only = pytest.mark.skipif(False, reason="torch not installed")
triton_cuda_only = pytest.mark.skipif(
    not (cuda_is_available() and triton_kernels_supported(torch.device("cuda"))),
    reason="Triton-capable CUDA (compute capability >= 7.0) not available",
)
pytestmark = pytest.mark.torch

_OPTS = dict(chain_length=200, burn_in=100, thinning=2, alpha=1.0, seed=11)


def _make_batch(rng, N=6, K=3, G=90, depth=5000):
    phi_raw = np.ones((K, G))
    block = G // K
    for k in range(K):
        phi_raw[k, k * block : (k + 1) * block] = 200.0
    phi = phi_raw / phi_raw.sum(axis=1, keepdims=True)
    theta_true = rng.dirichlet(np.ones(K), size=N)
    X = np.array([rng.poisson(theta_true[n] @ phi * depth) for n in range(N)], dtype=np.float64)
    return phi, X, theta_true


# ---------------------------------------------------------------------------
# Dispatch (no GPU needed)
# ---------------------------------------------------------------------------


_GATE = "scprism.sampler.torch_backend.triton_kernels_supported"
_ROCM = "scprism.sampler.torch_backend._is_rocm"


def _quiet_backend(**kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        return TorchGibbsBackend(**kwargs)


@torch_only
class TestUseTritonDispatch:
    def test_default_on_when_supported(self, monkeypatch):
        monkeypatch.setattr(_GATE, lambda device: True)
        monkeypatch.setattr(_ROCM, lambda: False)
        backend = _quiet_backend(device="cpu", dtype=torch.float32)
        assert backend.uses_triton is True

    @pytest.mark.parametrize(
        "supported,rocm,kwargs",
        [
            (False, False, dict(dtype=torch.float32)),  # no Triton / old GPU
            (True, False, dict(dtype=torch.float64)),  # float64
            (True, False, dict(dtype=torch.float32, compile=True)),
            (True, True, dict(dtype=torch.float32)),  # ROCm excluded from auto
        ],
    )
    def test_default_falls_back_silently(self, monkeypatch, supported, rocm, kwargs):
        monkeypatch.setattr(_GATE, lambda device: supported)
        monkeypatch.setattr(_ROCM, lambda: rocm)
        assert _quiet_backend(device="cpu", **kwargs).uses_triton is False

    def test_explicit_false_never_uses_triton(self, monkeypatch):
        monkeypatch.setattr(_GATE, lambda device: True)
        monkeypatch.setattr(_ROCM, lambda: False)
        backend = _quiet_backend(device="cpu", dtype=torch.float32, use_triton=False)
        assert backend.uses_triton is False

    def test_explicit_true_allowed_on_rocm(self, monkeypatch):
        monkeypatch.setattr(_GATE, lambda device: True)
        monkeypatch.setattr(_ROCM, lambda: True)
        backend = _quiet_backend(device="cpu", dtype=torch.float32, use_triton=True)
        assert backend.uses_triton is True

    def _assert_falls_back(self, match, **kwargs):
        with pytest.warns(RuntimeWarning, match=match):
            backend = TorchGibbsBackend(use_triton=True, **kwargs)
        assert backend._use_triton is False
        return backend

    def test_unsupported_device_warns_and_falls_back(self, monkeypatch):
        monkeypatch.setattr(
            "scprism.sampler.torch_backend.triton_kernels_supported", lambda device: False
        )
        self._assert_falls_back("compute capability", device="cpu", dtype=torch.float32)

    def test_float64_warns_and_falls_back(self, monkeypatch):
        monkeypatch.setattr(
            "scprism.sampler.torch_backend.triton_kernels_supported", lambda device: True
        )
        self._assert_falls_back("float32", device="cpu", dtype=torch.float64)

    def test_compile_wins_over_triton(self, monkeypatch):
        monkeypatch.setattr(
            "scprism.sampler.torch_backend.triton_kernels_supported", lambda device: True
        )
        self._assert_falls_back("compile=True", device="cpu", dtype=torch.float32, compile=True)

    def test_resolves_true_when_supported(self, monkeypatch):
        monkeypatch.setattr(
            "scprism.sampler.torch_backend.triton_kernels_supported", lambda device: True
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            backend = TorchGibbsBackend(device="cpu", dtype=torch.float32, use_triton=True)
        assert backend._use_triton is True

    def test_wrap_int64(self):
        assert triton_gibbs._wrap_int64(5) == 5
        assert triton_gibbs._wrap_int64(2**63) == -(2**63)
        assert triton_gibbs._wrap_int64(2**64 + 3) == 3
        assert triton_gibbs._wrap_int64(-1) == -1


# ---------------------------------------------------------------------------
# Kernel (real hardware)
# ---------------------------------------------------------------------------


def _z_step(phi, theta, X, seed=1234, retain=True):
    N, G = X.shape
    K = phi.shape[-2]
    Z_nk = torch.zeros((N, K), device="cuda", dtype=torch.float64)
    Z_sum = torch.zeros((N, G, K), device="cuda", dtype=torch.float64) if retain else None
    triton_gibbs.triton_gibbs_z(phi, theta, X, Z_nk, Z_sum, seed)
    torch.cuda.synchronize()
    return Z_nk, Z_sum


def _binomial_draws(n, p, G, seed):
    """G independent Binomial(n, p) draws through a K=2 kernel step."""
    phi = torch.tensor([[p] * G, [1.0 - p] * G], device="cuda", dtype=torch.float32)
    theta = torch.ones((1, 2), device="cuda", dtype=torch.float32)
    X = torch.full((1, G), float(n), device="cuda", dtype=torch.float32)
    _, Z_sum = _z_step(phi, theta, X, seed=seed)
    assert torch.equal(Z_sum[0].sum(-1), X[0].double()), "multinomial constraint broken"
    return Z_sum[0, :, 0].cpu().numpy()


@triton_cuda_only
class TestKernelInvariants:
    @pytest.mark.parametrize("N,G,K", [(1, 5, 1), (3, 129, 4), (4, 1000, 17)])
    def test_counts_conserved_and_reduced(self, N, G, K):
        rng = np.random.default_rng(N * G + K)
        phi = torch.tensor(rng.dirichlet(np.ones(G), size=K), device="cuda", dtype=torch.float32)
        theta = torch.tensor(rng.dirichlet(np.ones(K), size=N), device="cuda", dtype=torch.float32)
        X_np = rng.poisson(50.0, size=(N, G)).astype(np.float32)
        X_np[:, ::7] = 0.0
        X = torch.tensor(X_np, device="cuda")
        Z_nk, Z_sum = _z_step(phi, theta, X)
        assert (Z_sum >= 0).all()
        assert torch.equal(Z_sum == Z_sum.round(), torch.ones_like(Z_sum, dtype=torch.bool))
        assert torch.equal(Z_sum.sum(-1), X.double())
        assert torch.equal(Z_nk, Z_sum.sum(1))
        assert (Z_sum[:, ::7, :] == 0).all()

    def test_retain_false_still_reduces(self):
        rng = np.random.default_rng(3)
        N, G, K = 2, 300, 5
        phi = torch.tensor(rng.dirichlet(np.ones(G), size=K), device="cuda", dtype=torch.float32)
        theta = torch.full((N, K), 1.0 / K, device="cuda")
        X = torch.tensor(rng.poisson(20.0, size=(N, G)), device="cuda", dtype=torch.float32)
        Z_nk, Z_sum = _z_step(phi, theta, X, retain=False)
        assert Z_sum is None
        torch.testing.assert_close(Z_nk.sum(1), X.double().sum(1), atol=0.0, rtol=0.0)

    def test_per_sample_phi_uses_each_samples_reference(self):
        """Sample n's reference puts all mass on category n, so every count
        must land there -- a wrong phi stride would scatter them."""
        N, G = 3, 200
        K = N
        phi = torch.full((N, K, G), 1e-12, device="cuda")
        for n in range(N):
            phi[n, n, :] = 1.0
        theta = torch.full((N, K), 1.0 / K, device="cuda")
        X = torch.full((N, G), 9.0, device="cuda")
        _, Z_sum = _z_step(phi, theta, X)
        for n in range(N):
            assert (Z_sum[n, :, n] == 9.0).all()

    def test_seeded_reproducible_and_seed_sensitive(self):
        rng = np.random.default_rng(4)
        N, G, K = 2, 500, 6
        phi = torch.tensor(rng.dirichlet(np.ones(G), size=K), device="cuda", dtype=torch.float32)
        theta = torch.full((N, K), 1.0 / K, device="cuda")
        X = torch.full((N, G), 30.0, device="cuda")
        a = _z_step(phi, theta, X, seed=99)[1]
        b = _z_step(phi, theta, X, seed=99)[1]
        c = _z_step(phi, theta, X, seed=100)[1]
        assert torch.equal(a, b)
        assert not torch.equal(a, c)


@triton_cuda_only
class TestKernelBinomial:
    """Per-draw distribution checks, one per sampler regime. Several are
    regression tests for precision bugs found on hardware (see the
    ``triton_gibbs`` module docstring)."""

    @pytest.mark.parametrize(
        "n,p",
        [
            (1, 0.3),  # inversion
            (7, 0.9),  # inversion on the flipped side
            (300, 0.03),  # inversion, n*p = 9
            (40, 0.5),  # BTRS
            (10_000, 0.97),  # BTRS on the flipped side
            (1e6, 0.001),  # BTRS, small p
            (3e6, 0.5),  # BTRS, huge n: approx log/div biased this by +3 SE
            (5, 1e-9),  # log(1 - p) == 0 in fp32: inversion used to hang
        ],
    )
    def test_moments(self, n, p):
        G = 1_000_000
        draws = _binomial_draws(n, p, G, seed=int(n * 1000 + p * 1e6))
        assert draws.min() >= 0 and draws.max() <= n
        mean, var = n * p, n * p * (1 - p)
        se_mean = math.sqrt(var / G)
        assert abs(draws.mean() - mean) < 5 * se_mean + 1e-12
        if var > 1e-6:
            # Var of the sample variance ~ 2 var^2 / G for near-normal draws;
            # use a generous 6 SE band plus the excess-kurtosis slack.
            se_var = var * math.sqrt(2.0 / G) * 2.0
            assert abs(draws.var() - var) < 6 * se_var

    @pytest.mark.parametrize("n,p", [(5, 0.3), (25, 0.4)])
    def test_pmf_chi_square(self, n, p):
        G = 400_000
        draws = _binomial_draws(n, p, G, seed=77).astype(np.int64)
        observed = np.bincount(draws, minlength=n + 1)
        expected = np.array([math.comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(n + 1)])
        expected *= G
        keep = expected >= 20
        chi2 = (((observed[keep] - expected[keep]) ** 2) / expected[keep]).sum()
        dof = int(keep.sum()) - 1
        # 1e-4 upper tail of chi2(dof) is below dof + 6 sqrt(2 dof) + 10 for these dofs.
        assert chi2 < dof + 6 * math.sqrt(2 * dof) + 10


@triton_cuda_only
class TestTritonChains:
    def _pair(self):
        return (
            TorchGibbsBackend(device="cuda", use_triton=False),
            TorchGibbsBackend(device="cuda", use_triton=True),
        )

    def test_run_all_joint_matches_torch_path(self):
        rng = np.random.default_rng(21)
        phi, X, theta_true = _make_batch(rng)
        ref, fused = self._pair()
        assert fused._use_triton is True
        Z_r, th_r, cv_r, _ = ref.run_all_joint(X, phi, _OPTS)
        Z_f, th_f, cv_f, _ = fused.run_all_joint(X, phi, _OPTS)
        assert Z_f.shape == Z_r.shape and th_f.shape == th_r.shape
        np.testing.assert_allclose(Z_f.sum(-1), X, rtol=1e-5)
        np.testing.assert_allclose(th_f.sum(1), 1.0, atol=1e-5)
        np.testing.assert_allclose(th_f, th_r, atol=0.02)
        np.testing.assert_allclose(th_f, theta_true, atol=0.05)
        np.testing.assert_allclose(Z_f, Z_r, atol=0.02 * X.max())
        assert np.all(np.isfinite(cv_f)) and np.all(cv_f >= 0)

    def test_run_all_joint_seeded_reproducible(self):
        rng = np.random.default_rng(22)
        phi, X, _ = _make_batch(rng)
        _, fused = self._pair()
        a = fused.run_all_joint(X, phi, _OPTS)
        b = fused.run_all_joint(X, phi, _OPTS)
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(a[1], b[1])

    def test_run_all_theta_only_matches_torch_path(self):
        rng = np.random.default_rng(23)
        phi, X, _ = _make_batch(rng)
        ref, fused = self._pair()
        th_r, _ = ref.run_all_theta_only(X, phi, _OPTS)
        th_f, _ = fused.run_all_theta_only(X, phi, _OPTS)
        np.testing.assert_allclose(th_f, th_r, atol=0.02)

    def test_run_all_theta_only_tumor_matches_torch_path(self):
        """Per-sample (N, K, G) phi, including genes excluded per sample."""
        rng = np.random.default_rng(24)
        N, K_env, G = 5, 3, 90
        psi_env = rng.dirichlet(np.ones(G), size=K_env)
        psi_mal = rng.dirichlet(np.ones(G), size=N)
        psi_mal[:, :5] = 0.0
        psi_env[:, :5] = 0.0  # genes 0-4 excluded for every sample
        psi_mal /= psi_mal.sum(1, keepdims=True)
        psi_env /= psi_env.sum(1, keepdims=True)
        theta_true = rng.dirichlet(np.ones(K_env + 1), size=N)
        mixture = np.array(
            [
                rng.poisson(theta_true[n] @ np.vstack([psi_mal[n], psi_env]) * 20_000)
                for n in range(N)
            ],
            dtype=np.float64,
        )
        mixture[:, :5] = 50.0  # must be ignored, not allocated
        ref, fused = self._pair()
        th_r, _ = ref.run_all_theta_only_tumor(mixture, psi_mal, psi_env, _OPTS)
        th_f, _ = fused.run_all_theta_only_tumor(mixture, psi_mal, psi_env, _OPTS)
        np.testing.assert_allclose(th_f, th_r, atol=0.02)

    def test_poisson_allocation_ignores_flag(self):
        rng = np.random.default_rng(25)
        phi, X, _ = _make_batch(rng)
        _, fused = self._pair()
        opts = dict(_OPTS, allocation_sampler="poisson")
        Z, theta, _, _ = fused.run_all_joint(X, phi, opts)
        assert np.all(np.isfinite(theta))
        # Poisson relaxes the per-gene constraint, so Z need not sum to X.
        assert Z.shape == (X.shape[0], X.shape[1], phi.shape[0])

    def _conditional_batch(self, rng, tau_zero_row: bool = False):
        """Mixture with two pinned columns and three free ones."""
        N, K, G = 6, 5, 120
        phi = rng.dirichlet(np.ones(G), size=K)
        theta_true = rng.dirichlet(np.ones(K), size=N)
        X = np.array(
            [rng.poisson(theta_true[n] @ phi * 30_000) for n in range(N)], dtype=np.float64
        )
        fixed_mask = np.array([True, False, True, False, False])
        theta_fixed = np.zeros((N, K))
        theta_fixed[:, fixed_mask] = theta_true[:, fixed_mask]
        if tau_zero_row:
            theta_fixed[0, fixed_mask] = [0.4, 0.6]  # no free mass left in row 0
        return phi, X, theta_true, theta_fixed, fixed_mask

    def test_run_all_joint_conditional_matches_torch_path(self):
        rng = np.random.default_rng(26)
        phi, X, theta_true, theta_fixed, fixed_mask = self._conditional_batch(rng)
        ref, fused = self._pair()
        Z_r, th_r, cv_r, _ = ref.run_all_joint_conditional(X, phi, _OPTS, theta_fixed, fixed_mask)
        Z_f, th_f, cv_f, _ = fused.run_all_joint_conditional(
            X, phi, _OPTS, theta_fixed, fixed_mask
        )
        # Exact invariants: pinned columns untouched, rows sum to one, Z conserves X.
        np.testing.assert_allclose(th_f[:, fixed_mask], theta_fixed[:, fixed_mask], rtol=1e-6)
        np.testing.assert_array_equal(cv_f[:, fixed_mask], 0.0)
        np.testing.assert_allclose(th_f.sum(1), 1.0, atol=1e-5)
        np.testing.assert_allclose(Z_f.sum(-1), X, rtol=1e-5)
        # Monte Carlo agreement with the torch path and the truth.
        np.testing.assert_allclose(th_f, th_r, atol=0.02)
        np.testing.assert_allclose(th_f, theta_true, atol=0.05)
        np.testing.assert_allclose(Z_f, Z_r, atol=0.02 * X.max())
        assert np.all(np.isfinite(cv_f)) and np.all(cv_f >= 0)

    def test_run_all_joint_conditional_seeded_reproducible(self):
        rng = np.random.default_rng(27)
        phi, X, _, theta_fixed, fixed_mask = self._conditional_batch(rng)
        _, fused = self._pair()
        a = fused.run_all_joint_conditional(X, phi, _OPTS, theta_fixed, fixed_mask)
        b = fused.run_all_joint_conditional(X, phi, _OPTS, theta_fixed, fixed_mask)
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(a[1], b[1])

    def test_run_all_joint_conditional_zero_free_mass_row(self):
        """A row whose pinned entries already sum to one keeps its free theta at 0."""
        rng = np.random.default_rng(28)
        phi, X, _, theta_fixed, fixed_mask = self._conditional_batch(rng, tau_zero_row=True)
        ref, fused = self._pair()
        Z_r, th_r, _, _ = ref.run_all_joint_conditional(X, phi, _OPTS, theta_fixed, fixed_mask)
        Z_f, th_f, _, _ = fused.run_all_joint_conditional(X, phi, _OPTS, theta_fixed, fixed_mask)
        np.testing.assert_array_equal(th_f[0, ~fixed_mask], 0.0)
        np.testing.assert_array_equal(Z_f[0][:, ~fixed_mask], 0.0)
        np.testing.assert_allclose(Z_f.sum(-1), X, rtol=1e-5)
        np.testing.assert_allclose(th_f, th_r, atol=0.02)

    def test_run_all_joint_merged_conserves_counts_and_matches_theta(self):
        rng = np.random.default_rng(29)
        phi, X, theta_true = _make_batch(rng, N=6, K=6, G=120)
        _, fused = self._pair()
        s2t = np.array([0, 0, 1, 1, 2, 2], dtype=np.int32)
        Zm, th, cv, _ = fused.run_all_joint_merged(X, phi, _OPTS, s2t, n_types=3)
        assert Zm.shape == (6, 120, 3)
        np.testing.assert_allclose(Zm.sum(axis=2), X, rtol=1e-5)
        np.testing.assert_allclose(th, theta_true, atol=0.05)
        assert np.all(np.isfinite(cv))

    def test_run_all_joint_conditional_stats_matches_sum(self):
        rng = np.random.default_rng(30)
        phi, X, _, theta_fixed, fixed_mask = self._conditional_batch(rng)
        _, fused = self._pair()
        Z_gt, th, _, _ = fused.run_all_joint_conditional_stats(
            X, phi, _OPTS, theta_fixed, fixed_mask
        )
        assert Z_gt.shape == (X.shape[1], phi.shape[0])
        np.testing.assert_allclose(Z_gt.sum(axis=1), X.sum(axis=0), rtol=1e-4)
        np.testing.assert_allclose(th[:, fixed_mask], theta_fixed[:, fixed_mask], atol=1e-5)

    def test_zero_mass_gene_produces_zero_counts(self):
        rng = np.random.default_rng(31)
        phi, X, _ = _make_batch(rng, N=3, K=4, G=64)
        phi[:, 0] = 0.0
        X[:, 0] = 25.0
        _, fused = self._pair()
        Z, th, _, _ = fused.run_all_joint(X, phi, _OPTS)
        np.testing.assert_array_equal(Z[:, 0, :], np.zeros((3, 4)))
        assert np.all(np.isfinite(th))

    def test_poisson_triton_matches_torch_path(self):
        rng = np.random.default_rng(32)
        phi, X, theta_true = _make_batch(rng)
        ref, fused = self._pair()
        opts = dict(_OPTS, allocation_sampler="poisson")
        Z_r, th_r, cv_r, _ = ref.run_all_joint(X, phi, opts)
        Z_f, th_f, cv_f, _ = fused.run_all_joint(X, phi, opts)
        assert Z_f.shape == Z_r.shape and th_f.shape == th_r.shape
        np.testing.assert_allclose(th_f.sum(1), 1.0, atol=1e-5)
        np.testing.assert_allclose(th_f, th_r, atol=0.02)
        np.testing.assert_allclose(th_f, theta_true, atol=0.05)
        # Poisson draws have variance ~X_ng*p (no multinomial constraint), so
        # per-entry MC noise is larger than exact multinomial at high counts.
        n_ret = (_OPTS["chain_length"] - _OPTS["burn_in"]) // _OPTS["thinning"]
        se_bound = 6.0 * np.sqrt(2.0 * np.maximum(Z_r, 1.0) / n_ret) + 1.0
        assert np.all(np.abs(Z_f - Z_r) <= se_bound)
        assert float(np.corrcoef(Z_f.ravel(), Z_r.ravel())[0, 1]) > 0.998
        assert np.all(np.isfinite(cv_f)) and np.all(cv_f >= 0)

    def test_poisson_triton_merged_tumor_and_conditional_stats(self):
        rng = np.random.default_rng(33)
        phi, X, theta_true = _make_batch(rng, N=6, K=6, G=120)
        ref, fused = self._pair()
        opts = dict(_OPTS, allocation_sampler="poisson")
        s2t = np.array([0, 0, 1, 1, 2, 2], dtype=np.int32)
        Zm, th, cv, _ = fused.run_all_joint_merged(X, phi, opts, s2t, n_types=3)
        assert Zm.shape == (6, 120, 3)
        np.testing.assert_allclose(th, theta_true, atol=0.05)
        assert np.all(np.isfinite(cv))

        # Theta-only & tumor pass
        th_r, _ = ref.run_all_theta_only(X, phi, opts)
        th_f, _ = fused.run_all_theta_only(X, phi, opts)
        np.testing.assert_allclose(th_f, th_r, atol=0.02)

        # Conditional stats
        phi_c, X_c, _, theta_fixed, fixed_mask = self._conditional_batch(rng)
        Z_gt_r, th_cr, _, _ = ref.run_all_joint_conditional_stats(
            X_c, phi_c, opts, theta_fixed, fixed_mask
        )
        Z_gt_f, th_cf, _, _ = fused.run_all_joint_conditional_stats(
            X_c, phi_c, opts, theta_fixed, fixed_mask
        )
        assert Z_gt_f.shape == Z_gt_r.shape
        np.testing.assert_allclose(th_cf, th_cr, atol=0.02)
        np.testing.assert_allclose(th_cf[:, fixed_mask], theta_fixed[:, fixed_mask], atol=1e-5)


@triton_cuda_only
class TestKernelPoisson:
    """Per-draw Poisson(lam) distribution checks across Knuth and PTRS regimes."""

    @staticmethod
    def _poisson_draws(lam: float, G: int, seed: int) -> np.ndarray:
        # K=1 with phi=1, theta=1, X=lam gives rate lam_0 = lam on every gene.
        phi = torch.ones((1, G), device="cuda", dtype=torch.float32)
        theta = torch.ones((1, 1), device="cuda", dtype=torch.float32)
        X = torch.full((1, G), float(lam), device="cuda", dtype=torch.float32)
        Z_nk = torch.zeros((1, 1), device="cuda", dtype=torch.float64)
        Z_sum = torch.zeros((1, G, 1), device="cuda", dtype=torch.float64)
        triton_gibbs.triton_gibbs_z(phi, theta, X, Z_nk, Z_sum, seed, poisson=True)
        torch.cuda.synchronize()
        assert torch.equal(Z_nk, Z_sum.sum(1))
        return Z_sum[0, :, 0].cpu().numpy()

    @pytest.mark.parametrize(
        "lam",
        [0.0, 0.05, 1.0, 5.0, 9.9, 10.0, 25.0, 500.0, 1e4, 1e6, 3e6],
    )
    def test_moments(self, lam):
        G = 1_000_000
        draws = self._poisson_draws(lam, G, seed=int(lam * 100 + 13))
        assert draws.min() >= 0
        assert np.array_equal(draws, np.round(draws))
        if lam == 0.0:
            assert draws.max() == 0.0
            return
        se_mean = math.sqrt(lam / G)
        assert abs(draws.mean() - lam) < 5 * se_mean + 1e-12
        se_var = math.sqrt((2.0 * lam * lam + lam) / G)
        assert abs(draws.var() - lam) < 6 * se_var

    @pytest.mark.parametrize("lam", [0.5, 4.5, 12.0, 25.0])
    def test_pmf_chi_square(self, lam):
        G = 400_000
        draws = self._poisson_draws(lam, G, seed=777).astype(np.int64)
        observed = np.bincount(draws, minlength=int(draws.max()) + 1)
        ks = np.arange(observed.shape[0])
        expected = G * np.exp(
            -lam + ks * math.log(lam) - np.array([math.lgamma(int(k) + 1) for k in ks])
        )
        keep = expected >= 20
        chi2 = (((observed[keep] - expected[keep]) ** 2) / expected[keep]).sum()
        dof = int(keep.sum()) - 1
        assert chi2 < dof + 6 * math.sqrt(2 * dof) + 10


@triton_cuda_only
class TestKernelDirichletStep:
    """Checks for the fused Triton Gamma/Dirichlet/retain/argsort step."""

    def test_dirichlet_moments_and_argsort(self):
        N = 200_000
        alpha_vec = np.array([0.2, 1.5, 10.0, 50.0], dtype=np.float64)
        K = alpha_vec.shape[0]
        Z_nk = torch.tensor(np.broadcast_to(alpha_vec, (N, K)).copy(), device="cuda")
        theta = torch.zeros((N, K), device="cuda", dtype=torch.float32)
        th_sum = torch.zeros((N, K), device="cuda", dtype=torch.float64)
        th2_sum = torch.zeros((N, K), device="cuda", dtype=torch.float64)
        order = torch.empty((N, K), device="cuda", dtype=torch.int32)

        triton_gibbs.triton_dirichlet_step(
            Z_nk, theta, th_sum, th2_sum, 0.0, seed=12345, retain=True, order=order
        )
        torch.cuda.synchronize()

        assert torch.equal(Z_nk, torch.zeros_like(Z_nk))
        # Welford online moments: after 1 retained draw (inv_ret_count=1.0),
        # th_sum holds the fp64 mean (matching fp32 theta within fp32 rounding)
        # and th2_sum (M2) is identically zero.
        torch.testing.assert_close(th_sum, theta.to(torch.float64), rtol=1e-6, atol=1e-7)
        assert torch.equal(th2_sum, torch.zeros_like(th2_sum))
        expected_ord = torch.argsort(theta, dim=1, descending=True, stable=True).to(torch.int32)
        assert torch.equal(order, expected_ord)

        th_np = theta.cpu().numpy().astype(np.float64)
        np.testing.assert_allclose(th_np.sum(axis=1), 1.0, atol=1e-5)
        a0 = alpha_vec.sum()
        exp_mean = alpha_vec / a0
        exp_var = exp_mean * (1.0 - exp_mean) / (a0 + 1.0)
        se_mean = np.sqrt(exp_var / N)
        assert np.all(np.abs(th_np.mean(axis=0) - exp_mean) < 5.0 * se_mean)
        assert np.all(np.abs(th_np.var(axis=0) - exp_var) < 0.02 * exp_var + 1e-5)

    def test_dirichlet_tiny_alpha_and_conditional(self):
        N, K = 64, 10
        Z_nk = torch.zeros((N, K), device="cuda", dtype=torch.float64)
        Z_nk[:, :3] = 500.0
        # Row 0 has zero counts everywhere -> tests gamma_sum==0 uniform fallback.
        Z_nk[0, :] = 0.0
        theta = torch.full((N, K), 1.0 / K, device="cuda", dtype=torch.float32)
        th_sum = torch.zeros((N, K), device="cuda", dtype=torch.float64)
        th2_sum = torch.zeros((N, K), device="cuda", dtype=torch.float64)
        order = torch.empty((N, K), device="cuda", dtype=torch.int32)

        triton_gibbs.triton_dirichlet_step(
            Z_nk, theta, th_sum, th2_sum, 1e-8, seed=99, retain=False, order=order
        )
        torch.cuda.synchronize()
        assert torch.all(torch.isfinite(theta))
        np.testing.assert_allclose(theta.sum(dim=1).cpu().numpy(), 1.0, atol=1e-5)
        assert torch.equal(
            order, torch.argsort(theta, dim=1, descending=True, stable=True).to(torch.int32)
        )

        # Conditional step: fixed columns untouched, free columns sum to tau (0 when tau==0).
        fixed_mask = torch.tensor(
            [False, False, False, False, True, True, True, True, True, True],
            device="cuda",
            dtype=torch.int8,
        )
        theta_fixed = torch.zeros((N, K), device="cuda", dtype=torch.float32)
        theta_fixed[:, 4:] = 0.1  # fixed mass = 0.6 -> tau = 0.4
        theta_fixed[0, 4:] = 1.0 / 6.0  # fixed mass = 1.0 -> tau = 0.0
        tau = torch.full((N,), 0.4, device="cuda", dtype=torch.float32)
        tau[0] = 0.0
        Z_nk2 = torch.full((N, K), 200.0, device="cuda", dtype=torch.float64)
        theta2 = theta_fixed.clone()
        triton_gibbs.triton_dirichlet_step(
            Z_nk2,
            theta2,
            th_sum,
            th2_sum,
            1e-8,
            seed=101,
            retain=True,
            fixed_mask=fixed_mask,
            tau=tau,
            k_free=4,
        )
        torch.cuda.synchronize()
        assert torch.equal(theta2[:, 4:], theta_fixed[:, 4:])
        assert torch.equal(theta2[0, :4], torch.zeros(4, device="cuda", dtype=torch.float32))
        np.testing.assert_allclose(theta2[1:, :4].sum(dim=1).cpu().numpy(), 0.4, atol=1e-5)
