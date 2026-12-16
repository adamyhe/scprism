"""Tests for the PyTorch Gibbs backend.

All tests are marked ``torch`` and skipped when torch is not installed.
The cross-backend equivalence test uses a long chain to confirm that
TorchGibbsBackend (CPU, float64) and NumpyGibbsBackend produce the same
posterior means within sampling error (atol=0.05).
"""

from __future__ import annotations

import numpy as np
import pytest

from scprism.sampler.protocol import SamplerBackend

try:
    import torch

    from scprism.sampler.torch_backend import (
        TorchGibbsBackend,
        TorchInstaPrismBackend,
        _auto_chunk_size,
        _chunk_bounds,
        _combine_chunk_outputs,
        _cuda_arch_supported,
        _default_check_every,
        _denom_floor,
        _deterministic_z_ngk,
        _gibbs_joint_iteration,
        _live_gene_index,
        _mask_zero_mass_genes,
        _static_chunk_size,
        _StopRule,
        _validate_chunk_size,
        _validate_cuda_device,
        cuda_is_available,
        mps_is_available,
    )
    from scprism.sampler.triton_kernels import triton_kernels_supported

    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False

    def cuda_is_available() -> bool:
        return False

    def mps_is_available() -> bool:
        return False

    def triton_kernels_supported(device) -> bool:
        return False

    class _MissingTorch:
        """Stand-in for the ``torch`` module itself.

        Decorators are evaluated at collection time, so
        ``@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])``
        needs ``torch`` to resolve even in a run that skips every test in this
        file. Returning the attribute name keeps parametrize IDs readable;
        nothing ever uses the value, because ``torch_only`` skips first.
        """

        def __getattr__(self, name: str) -> str:
            return f"torch.{name} (unavailable)"

    torch = _MissingTorch()

    # Placeholders so module-level uses that are evaluated at collection
    # time — e.g. @pytest.mark.parametrize("backend_cls", [TorchInstaPrismBackend])
    # — don't raise NameError before @torch_only gets a chance to skip the
    # tests. Never actually called when torch isn't installed.
    TorchGibbsBackend = None
    TorchInstaPrismBackend = None
    _cuda_arch_supported = None
    _validate_cuda_device = None
    _auto_chunk_size = None
    _chunk_bounds = None
    _combine_chunk_outputs = None
    _validate_chunk_size = None
    _gibbs_joint_iteration = None

torch_only = pytest.mark.skipif(not _TORCH_AVAILABLE, reason="torch not installed")
cuda_only = pytest.mark.skipif(
    not cuda_is_available(),
    reason="CUDA not available",
)
mps_only = pytest.mark.skipif(
    not mps_is_available(),
    reason="MPS not available",
)
triton_cuda_only = pytest.mark.skipif(
    not (
        _TORCH_AVAILABLE and cuda_is_available() and triton_kernels_supported(torch.device("cuda"))
    ),
    reason="Triton-capable CUDA (compute capability >= 7.0) not available",
)
pytestmark = pytest.mark.torch


@torch_only
class TestChunkingHelpers:
    """Unit tests for the shared chunking utilities used by every Torch
    backend's run_all_* methods."""

    def test_chunk_bounds_even_division(self):
        assert _chunk_bounds(10, 5) == [(0, 5), (5, 10)]

    def test_chunk_bounds_uneven_division(self):
        assert _chunk_bounds(10, 3) == [(0, 3), (3, 6), (6, 9), (9, 10)]

    def test_chunk_bounds_chunk_larger_than_n(self):
        assert _chunk_bounds(5, 100) == [(0, 5)]

    def test_combine_chunk_outputs_concat(self):
        pieces = [(np.array([1, 2]),), (np.array([3, 4, 5]),)]
        (combined,) = _combine_chunk_outputs(pieces, ("concat",))
        np.testing.assert_array_equal(combined, [1, 2, 3, 4, 5])

    def test_combine_chunk_outputs_sum(self):
        pieces = [(1.5,), (2.5,), (1.0,)]
        (combined,) = _combine_chunk_outputs(pieces, ("sum",))
        assert combined == pytest.approx(5.0)

    def test_combine_chunk_outputs_mixed(self):
        pieces = [(np.array([1.0]), 0.5), (np.array([2.0]), 1.5)]
        arr, total = _combine_chunk_outputs(pieces, ("concat", "sum"))
        np.testing.assert_array_equal(arr, [1.0, 2.0])
        assert total == pytest.approx(2.0)

    def test_validate_chunk_size_none_passthrough(self):
        assert _validate_chunk_size(None) is None

    def test_validate_chunk_size_accepts_positive_int(self):
        assert _validate_chunk_size(500) == 500

    def test_validate_chunk_size_rejects_non_positive(self):
        with pytest.raises(ValueError, match="chunk_size must be positive"):
            _validate_chunk_size(0)
        with pytest.raises(ValueError, match="chunk_size must be positive"):
            _validate_chunk_size(-5)

    def test_validate_chunk_size_rejects_non_int(self):
        with pytest.raises(TypeError, match="chunk_size must be an integer"):
            _validate_chunk_size(1.5)
        with pytest.raises(TypeError, match="chunk_size must be an integer"):
            _validate_chunk_size(True)

    def test_auto_chunk_size_cpu_fallback_capped_at_n(self):
        device = torch.device("cpu")
        assert _auto_chunk_size(device, n_samples=10, bytes_per_sample=1.0) == 10

    def test_auto_chunk_size_cpu_fallback_default_cap(self):
        device = torch.device("cpu")
        assert _auto_chunk_size(device, n_samples=1_000_000, bytes_per_sample=1.0) == 20_000

    @cuda_only
    def test_auto_chunk_size_cuda_uses_free_memory(self):
        device = torch.device("cuda")
        free_bytes, _ = torch.cuda.mem_get_info(device)
        # A per-sample cost so large that only one sample should fit even
        # with the full free-memory budget.
        huge_bytes_per_sample = free_bytes * 2.0
        assert _auto_chunk_size(device, n_samples=1000, bytes_per_sample=huge_bytes_per_sample) == 1
        # A tiny per-sample cost should be capped at n_samples, not overshoot it.
        assert _auto_chunk_size(device, n_samples=5, bytes_per_sample=1.0) == 5


# ---------------------------------------------------------------------------
# Helpers shared with backend fixture tests
# ---------------------------------------------------------------------------


def _make_phi_X(rng: np.random.Generator, K: int = 3, G: int = 40, depth: int = 2000):
    phi_raw = np.ones((K, G))
    block = G // K
    for k in range(K):
        phi_raw[k, k * block : (k + 1) * block] = 100.0
    phi = phi_raw / phi_raw.sum(axis=1, keepdims=True)
    theta = rng.dirichlet(np.ones(K))
    X = rng.poisson(theta @ phi * depth).astype(np.float64)
    return phi, X, theta


def _make_batch(rng: np.random.Generator, N: int = 5, K: int = 3, G: int = 60, depth: int = 5000):
    phi_raw = np.ones((K, G))
    block = G // K
    for k in range(K):
        phi_raw[k, k * block : (k + 1) * block] = 200.0
    phi = phi_raw / phi_raw.sum(axis=1, keepdims=True)
    theta_true = rng.dirichlet(np.ones(K), size=N)
    X = np.array([rng.poisson(theta_true[n] @ phi * depth) for n in range(N)], dtype=np.float64)
    return phi, X, theta_true


def _cpu_backend():
    return TorchGibbsBackend(device="cpu", dtype=torch.float64, compile=False)


def _make_conditional_batch(rng: np.random.Generator, N: int = 3, K: int = 4, G: int = 36):
    phi = rng.dirichlet(np.ones(G), size=K)
    fixed_mask = np.array([False, False, True, True])
    theta_fixed = np.zeros((N, K), dtype=np.float64)
    theta_fixed[:, 2:] = np.array(
        [
            [0.10, 0.20],
            [0.20, 0.15],
            [0.05, 0.25],
        ][:N]
    )
    tumor_mass = 1.0 - theta_fixed[:, fixed_mask].sum(axis=1)
    free_within = rng.dirichlet(np.ones((~fixed_mask).sum()), size=N)
    theta = theta_fixed.copy()
    theta[:, ~fixed_mask] = free_within * tumor_mass[:, np.newaxis]
    X = np.array([rng.poisson(theta[n] @ phi * 1200.0) for n in range(N)], dtype=np.float64)
    return phi, X, theta_fixed, fixed_mask


# ---------------------------------------------------------------------------
# Protocol conformance
# ---------------------------------------------------------------------------


@torch_only
def test_torch_backend_implements_protocol():
    assert isinstance(_cpu_backend(), SamplerBackend)


# ---------------------------------------------------------------------------
# sample_joint
# ---------------------------------------------------------------------------


@torch_only
class TestSampleJoint:
    def test_theta_sums_to_one(self):
        rng = np.random.default_rng(0)
        phi, X, _ = _make_phi_X(rng)
        ctrl = dict(chain_length=200, burn_in=100, thinning=1, seed=0)
        r = _cpu_backend().sample_joint(X, phi, ctrl)
        np.testing.assert_allclose(r.theta.sum(), 1.0, atol=1e-12)

    def test_z_shape(self):
        rng = np.random.default_rng(1)
        K, G = 3, 30
        phi, X, _ = _make_phi_X(rng, K=K, G=G)
        ctrl = dict(chain_length=100, burn_in=50, thinning=1, seed=1)
        r = _cpu_backend().sample_joint(X, phi, ctrl)
        assert r.Z.shape == (G, K)

    def test_z_nonnegative(self):
        rng = np.random.default_rng(2)
        phi, X, _ = _make_phi_X(rng)
        ctrl = dict(chain_length=100, burn_in=50, thinning=1, seed=2)
        r = _cpu_backend().sample_joint(X, phi, ctrl)
        assert np.all(r.Z >= 0)

    def test_elbo_is_zero(self):
        rng = np.random.default_rng(3)
        phi, X, _ = _make_phi_X(rng)
        ctrl = dict(chain_length=100, burn_in=50, thinning=1, seed=3)
        r = _cpu_backend().sample_joint(X, phi, ctrl)
        assert r.elbo_constant == 0.0


# ---------------------------------------------------------------------------
# sample_theta_only
# ---------------------------------------------------------------------------


@torch_only
class TestSampleThetaOnly:
    def test_theta_sums_to_one(self):
        rng = np.random.default_rng(4)
        phi, X, _ = _make_phi_X(rng)
        ctrl = dict(chain_length=200, burn_in=100, thinning=1, seed=4)
        r = _cpu_backend().sample_theta_only(X, phi, ctrl)
        np.testing.assert_allclose(r.theta.sum(), 1.0, atol=1e-12)

    def test_z_is_zeros(self):
        rng = np.random.default_rng(5)
        phi, X, _ = _make_phi_X(rng)
        ctrl = dict(chain_length=100, burn_in=50, thinning=1, seed=5)
        r = _cpu_backend().sample_theta_only(X, phi, ctrl)
        np.testing.assert_array_equal(r.Z, 0.0)


# ---------------------------------------------------------------------------
# run_all_joint
# ---------------------------------------------------------------------------


@torch_only
class TestRunAllJoint:
    def test_shapes(self):
        rng = np.random.default_rng(6)
        N, K, G = 4, 3, 30
        phi, X, _ = _make_batch(rng, N=N, K=K, G=G)
        ctrl = dict(chain_length=100, burn_in=50, thinning=1, seed=6)
        Z_NGK, theta_NK, theta_cv_NK, elbo = _cpu_backend().run_all_joint(X, phi, ctrl)
        assert Z_NGK.shape == (N, G, K)
        assert theta_NK.shape == (N, K)
        assert theta_cv_NK.shape == (N, K)
        assert elbo == 0.0

    def test_theta_rows_sum_to_one(self):
        rng = np.random.default_rng(7)
        phi, X, _ = _make_batch(rng, N=5)
        ctrl = dict(chain_length=200, burn_in=100, thinning=1, seed=7)
        _, theta_NK, _, _ = _cpu_backend().run_all_joint(X, phi, ctrl)
        np.testing.assert_allclose(theta_NK.sum(axis=1), np.ones(5), atol=1e-12)

    @pytest.mark.parametrize("allocation_sampler", ["exact", "poisson"])
    def test_run_all_joint_merged_cpu_matches_unmerged(self, allocation_sampler):
        """Non-Triton TorchGibbsBackend supports run_all_joint_merged directly."""
        rng = np.random.default_rng(701)
        N, K, G = 5, 6, 40
        phi, X, _ = _make_batch(rng, N=N, K=K, G=G)
        s2t = np.array([0, 2, 0, 1, 2, 1], dtype=np.int32)
        n_types = 3
        ctrl = dict(
            chain_length=80,
            burn_in=40,
            thinning=2,
            seed=701,
            allocation_sampler=allocation_sampler,
        )
        backend = _cpu_backend()
        assert backend.supports_merged_joint is True

        Z_full, th_full, cv_full, _ = backend.run_all_joint(X, phi, ctrl)
        Z_merged, th_merged, cv_merged, _ = backend.run_all_joint_merged(
            X, phi, ctrl, s2t, n_types=n_types
        )

        expected = np.zeros((N, G, n_types), dtype=np.float64)
        for k, t in enumerate(s2t):
            expected[:, :, t] += Z_full[:, :, k]

        assert Z_merged.shape == (N, G, n_types)
        np.testing.assert_allclose(Z_merged, expected, rtol=1e-12, atol=1e-12)
        np.testing.assert_array_equal(th_merged, th_full)
        np.testing.assert_array_equal(cv_merged, cv_full)

    def test_run_all_joint_merged_cpu_chunked_conserves_counts(self):
        rng = np.random.default_rng(702)
        N, K, G = 7, 5, 30
        phi, X, _ = _make_batch(rng, N=N, K=K, G=G)
        s2t = np.array([0, 0, 1, 1, 2], dtype=np.int32)
        ctrl = dict(chain_length=60, burn_in=30, thinning=2, seed=702, chunk_size=3)
        Z_m, th_m, cv_m, _ = _cpu_backend().run_all_joint_merged(X, phi, ctrl, s2t, n_types=3)
        assert Z_m.shape == (N, G, 3)
        np.testing.assert_allclose(Z_m.sum(axis=2), X, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(th_m.sum(axis=1), 1.0, atol=1e-12)
        assert np.all(np.isfinite(cv_m))

    @cuda_only
    @pytest.mark.parametrize("allocation_sampler", ["exact", "poisson"])
    def test_run_all_joint_merged_cuda_non_triton_matches_unmerged(self, allocation_sampler):
        rng = np.random.default_rng(703)
        N, K, G = 6, 6, 64
        phi, X, _ = _make_batch(rng, N=N, K=K, G=G)
        s2t = np.array([0, 1, 0, 2, 1, 2], dtype=np.int32)
        ctrl = dict(
            chain_length=80,
            burn_in=40,
            thinning=2,
            seed=703,
            allocation_sampler=allocation_sampler,
        )
        backend = TorchGibbsBackend(device="cuda", dtype=torch.float32, use_triton=False)
        assert backend.uses_triton is False
        assert backend.supports_merged_joint is True

        Z_full, th_full, cv_full, _ = backend.run_all_joint(X, phi, ctrl)
        Z_merged, th_merged, cv_merged, _ = backend.run_all_joint_merged(
            X, phi, ctrl, s2t, n_types=3
        )
        expected = np.zeros((N, G, 3), dtype=np.float64)
        for k, t in enumerate(s2t):
            expected[:, :, t] += Z_full[:, :, k]
        np.testing.assert_allclose(Z_merged, expected, rtol=1e-5, atol=1e-4)
        np.testing.assert_allclose(th_merged, th_full, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(cv_merged, cv_full, rtol=1e-6, atol=1e-6)

    def test_run_prism_torch_cpu_uses_merged_joint(self, monkeypatch):
        from scprism.run_prism import run_prism
        from scprism.types import Prism, RefPhi

        rng = np.random.default_rng(704)
        G = 24
        state_names = ("s0", "s1", "s2", "s3")
        map_ = {"t0": ("s0", "s1"), "t1": ("s2", "s3")}
        phi_cs = rng.dirichlet(np.ones(G), size=4)
        phi_ct = rng.dirichlet(np.ones(G), size=2)
        X = rng.poisson(100, size=(3, G)).astype(np.float64)
        genes = tuple(f"g{i}" for i in range(G))
        prism = Prism(
            phi_cell_state=RefPhi(phi_cs, state_names, genes, 1e-8),
            phi_cell_type=RefPhi(phi_ct, ("t0", "t1"), genes, 1e-8),
            map=map_,
            key=None,
            mixture=X,
            sample_names=("n0", "n1", "n2"),
        )
        calls: list[str] = []
        orig_merged = TorchGibbsBackend.run_all_joint_merged

        def _spy(self, *args, **kwargs):
            calls.append("merged")
            return orig_merged(self, *args, **kwargs)

        def _forbid(self, *args, **kwargs):
            raise AssertionError("run_all_joint should not be called when keep_cell_state_z=False")

        monkeypatch.setattr(TorchGibbsBackend, "run_all_joint_merged", _spy)
        monkeypatch.setattr(TorchGibbsBackend, "run_all_joint", _forbid)

        res = run_prism(
            prism,
            method="bayesprism",
            backend="torch_cpu",
            update_gibbs=False,
            inference_options=dict(chain_length=20, burn_in=10, thinning=2, seed=704),
        )
        assert calls == ["merged"]
        assert res.posterior_initial_cell_state.Z is None
        assert res.posterior_initial_cell_type.Z is not None
        assert res.posterior_initial_cell_type.Z.shape == (3, G, 2)


# ---------------------------------------------------------------------------
# conditional embedding E-step
# ---------------------------------------------------------------------------


@torch_only
class TestConditionalGibbs:
    def test_sample_joint_conditional_keeps_fixed_theta_and_free_mass(self):
        rng = np.random.default_rng(300)
        phi, X, theta_fixed, fixed_mask = _make_conditional_batch(rng, N=3)
        ctrl = dict(chain_length=80, burn_in=40, thinning=2, seed=300)

        result = _cpu_backend().sample_joint_conditional(
            X[0], phi, ctrl, theta_fixed[0], fixed_mask
        )

        np.testing.assert_allclose(result.theta[fixed_mask], theta_fixed[0, fixed_mask])
        np.testing.assert_allclose(
            result.theta[~fixed_mask].sum(),
            1.0 - theta_fixed[0, fixed_mask].sum(),
            atol=1e-12,
        )
        np.testing.assert_allclose(result.Z.sum(axis=1), X[0], atol=1e-10)

    def test_run_all_joint_conditional_shapes_and_constraints(self):
        rng = np.random.default_rng(301)
        phi, X, theta_fixed, fixed_mask = _make_conditional_batch(rng, N=3)
        ctrl = dict(chain_length=80, burn_in=40, thinning=2, seed=301)

        Z, theta, theta_cv, elbo = _cpu_backend().run_all_joint_conditional(
            X, phi, ctrl, theta_fixed, fixed_mask
        )

        assert Z.shape == (X.shape[0], X.shape[1], phi.shape[0])
        assert theta.shape == theta_fixed.shape
        assert theta_cv.shape == theta_fixed.shape
        assert elbo == 0.0
        np.testing.assert_allclose(theta[:, fixed_mask], theta_fixed[:, fixed_mask])
        np.testing.assert_allclose(
            theta[:, ~fixed_mask].sum(axis=1),
            1.0 - theta_fixed[:, fixed_mask].sum(axis=1),
            atol=1e-12,
        )
        np.testing.assert_allclose(Z.sum(axis=2), X, atol=1e-10)

    def test_conditional_poisson_keeps_theta_constraints(self):
        rng = np.random.default_rng(302)
        phi, X, theta_fixed, fixed_mask = _make_conditional_batch(rng, N=3)
        ctrl = dict(
            chain_length=80,
            burn_in=40,
            thinning=2,
            seed=302,
            allocation_sampler="poisson",
        )

        Z, theta, _, _ = _cpu_backend().run_all_joint_conditional(
            X, phi, ctrl, theta_fixed, fixed_mask
        )

        assert np.isfinite(Z).all()
        np.testing.assert_allclose(theta[:, fixed_mask], theta_fixed[:, fixed_mask])
        np.testing.assert_allclose(
            theta[:, ~fixed_mask].sum(axis=1),
            1.0 - theta_fixed[:, fixed_mask].sum(axis=1),
            atol=1e-12,
        )


# ---------------------------------------------------------------------------
# run_all_theta_only
# ---------------------------------------------------------------------------


@torch_only
class TestRunAllThetaOnly:
    def test_shapes_and_sums(self):
        rng = np.random.default_rng(8)
        N, K = 4, 3
        phi, X, _ = _make_batch(rng, N=N, K=K)
        ctrl = dict(chain_length=200, burn_in=100, thinning=1, seed=8)
        theta_NK, theta_cv_NK = _cpu_backend().run_all_theta_only(X, phi, ctrl)
        assert theta_NK.shape == (N, K)
        np.testing.assert_allclose(theta_NK.sum(axis=1), np.ones(N), atol=1e-12)


# ---------------------------------------------------------------------------
# run_all_theta_only_tumor (Tier 2: batched tumor-mode final theta pass)
# ---------------------------------------------------------------------------


def _make_tumor_reference(rng, N=4, K_env=2, G=30, depth=4000):
    """Shared fixture for tumor-mode batched-theta tests across backends.

    Genes are dropped per sample: zeroed in both that sample's psi_mal row
    and (since it's shared) psi_env, so only that sample excludes them.
    Noise is then injected at each sample's own dropped genes -- a correct
    batched implementation must ignore it regardless of its value.
    """
    drop_genes = {0: (2, 3), 1: (10,), 2: (18, 19), 3: ()}
    all_drop = sorted({g for genes in drop_genes.values() for g in genes})
    psi_env_raw = rng.uniform(1.0, 5.0, size=(K_env, G))
    psi_mal_raw = rng.uniform(1.0, 5.0, size=(N, G))
    psi_env_raw[:, all_drop] = 0.0
    for n, genes in drop_genes.items():
        if genes:
            psi_mal_raw[n, list(genes)] = 0.0
    psi_env = psi_env_raw / psi_env_raw.sum(axis=1, keepdims=True)
    psi_mal = psi_mal_raw / psi_mal_raw.sum(axis=1, keepdims=True)
    theta_true = rng.dirichlet(np.ones(1 + K_env), size=N)
    phi_true = np.stack([np.vstack([psi_mal[n], psi_env]) for n in range(N)])
    X = np.array(
        [rng.poisson(theta_true[n] @ phi_true[n] * depth) for n in range(N)],
        dtype=np.float64,
    )
    for n, genes in drop_genes.items():
        for g in genes:
            X[n, g] = 500.0
    return psi_mal, psi_env, X, theta_true, drop_genes


def _old_per_sample_loop_theta(backend, mixture, psi_mal, psi_env, options):
    """The per-sample joblib-loop behavior run_all_theta_only_tumor replaces.

    Deterministic backends (InstaPrism) have no RNG, so their
    batched result should match this exactly (given tol=0.0, so both run the
    same fixed iteration count regardless of batching) -- a stronger check
    than the noise-robustness/ground-truth tests Gibbs needs instead, since
    Gibbs draws differ between a batched call and N separate calls.
    """
    thetas = []
    for n in range(mixture.shape[0]):
        phi_n = np.vstack([psi_mal[n], psi_env])
        nonzero = phi_n.max(axis=0) > 0
        thetas.append(
            backend.sample_theta_only(mixture[n][nonzero], phi_n[:, nonzero], options).theta
        )
    return np.stack(thetas)


@torch_only
class TestRunAllThetaOnlyTumor:
    """Batches the per-sample [psi_mal[n]; psi_env] theta pass that
    run_prism._run_final_inference otherwise runs as a joblib loop, one
    sample at a time. Each sample keeps its own gene exclusion set (genes
    all-zero across its stacked reference) via zeroed bulk counts rather
    than a ragged per-sample gene slice.
    """

    def test_shapes_and_sums(self):
        rng = np.random.default_rng(400)
        psi_mal, psi_env, X, _, _ = _make_tumor_reference(rng, N=3, K_env=2, G=20)
        ctrl = dict(chain_length=50, burn_in=10, thinning=1, seed=1)
        theta_NK, theta_cv_NK = _cpu_backend().run_all_theta_only_tumor(X, psi_mal, psi_env, ctrl)
        assert theta_NK.shape == (3, 3)
        assert theta_cv_NK.shape == (3, 3)
        np.testing.assert_allclose(theta_NK.sum(axis=1), np.ones(3), atol=1e-12)

    def test_dropped_gene_noise_does_not_affect_theta(self):
        """Core zero-count-trick invariant: with the same seed, counts at a
        sample's excluded genes must not change its theta at all, since the
        method zeros them internally rather than slicing them away."""
        rng = np.random.default_rng(401)
        psi_mal, psi_env, X, _, drop_genes = _make_tumor_reference(rng, N=4, K_env=2, G=24)
        X_clean = X.copy()
        for n, genes in drop_genes.items():
            for g in genes:
                X_clean[n, g] = 0.0
        ctrl = dict(chain_length=40, burn_in=0, thinning=1, seed=5)
        backend = _cpu_backend()
        theta_noisy, _ = backend.run_all_theta_only_tumor(X, psi_mal, psi_env, ctrl)
        theta_clean, _ = backend.run_all_theta_only_tumor(X_clean, psi_mal, psi_env, ctrl)
        np.testing.assert_array_equal(theta_noisy, theta_clean)

    def test_recovers_ground_truth_despite_dropped_gene_noise(self):
        rng = np.random.default_rng(4)
        psi_mal, psi_env, X, theta_true, _ = _make_tumor_reference(
            rng, N=4, K_env=2, G=40, depth=6000
        )
        ctrl = dict(chain_length=2000, burn_in=1000, thinning=2, alpha=1e-8, seed=11)
        theta, _ = _cpu_backend().run_all_theta_only_tumor(X, psi_mal, psi_env, ctrl)
        np.testing.assert_allclose(
            theta,
            theta_true,
            atol=0.05,
            err_msg="Batched tumor theta too far from ground truth",
        )

    def test_run_final_inference_uses_batched_path(self):
        """run_prism._run_final_inference must call run_all_theta_only_tumor
        directly (one batched call) instead of its per-sample joblib
        fallback loop when the backend exposes it."""
        from unittest.mock import MagicMock

        from scprism.run_prism import _run_final_inference
        from scprism.types import RefTumor

        rng = np.random.default_rng(403)
        psi_mal, psi_env, X, _, _ = _make_tumor_reference(rng, N=3, K_env=2, G=20)
        reference = RefTumor(
            psi_mal=psi_mal,
            psi_env=psi_env,
            key="tumor",
            sample_names=tuple(f"s{n}" for n in range(3)),
            cell_names=("env-a", "env-b"),
            gene_names=tuple(f"g{g}" for g in range(20)),
            pseudo_min=1e-8,
        )
        ctrl = dict(chain_length=50, burn_in=10, thinning=1, seed=2)
        backend = _cpu_backend()
        spy = MagicMock(wraps=backend.run_all_theta_only_tumor)
        backend.run_all_theta_only_tumor = spy

        result = _run_final_inference(reference, X, reference.sample_names, ctrl, backend, n_jobs=1)

        spy.assert_called_once()
        assert result.cell_names == ("tumor", "env-a", "env-b")
        assert result.theta.shape == (3, 3)
        np.testing.assert_allclose(result.theta.sum(axis=1), np.ones(3), atol=1e-12)


class TestGibbsChunking:
    """N-dimension chunking.

    Gibbs sampling is per-sample independent, but chunking changes the
    exact draw sequence vs. one unchunked call (same RNG, different-sized
    batches consume randomness differently) -- so equivalence here is
    statistical (both close to ground truth), not bit-exact, unlike the
    deterministic backends.
    """

    def test_theta_only_statistically_matches_unchunked(self):
        rng = np.random.default_rng(410)
        phi, X, theta_true = _make_batch(rng, N=12, K=3, G=30, depth=6000)
        base_ctrl = dict(chain_length=1500, burn_in=500, thinning=2, alpha=1e-8, seed=42)
        backend = _cpu_backend()
        theta_unchunked, _ = backend.run_all_theta_only(X, phi, {**base_ctrl, "chunk_size": 100})
        theta_chunked, _ = backend.run_all_theta_only(X, phi, {**base_ctrl, "chunk_size": 4})
        np.testing.assert_allclose(theta_unchunked, theta_true, atol=0.08)
        np.testing.assert_allclose(theta_chunked, theta_true, atol=0.08)

    def test_joint_statistically_matches_unchunked(self):
        rng = np.random.default_rng(411)
        phi, X, theta_true = _make_batch(rng, N=12, K=3, G=30, depth=6000)
        base_ctrl = dict(chain_length=1500, burn_in=500, thinning=2, alpha=1e-8, seed=43)
        backend = _cpu_backend()
        _, theta_unchunked, _, _ = backend.run_all_joint(X, phi, {**base_ctrl, "chunk_size": 100})
        _, theta_chunked, _, _ = backend.run_all_joint(X, phi, {**base_ctrl, "chunk_size": 4})
        np.testing.assert_allclose(theta_unchunked, theta_true, atol=0.08)
        np.testing.assert_allclose(theta_chunked, theta_true, atol=0.08)

    def test_theta_only_tumor_statistically_matches_unchunked(self):
        rng = np.random.default_rng(412)
        psi_mal, psi_env, X, theta_true, _ = _make_tumor_reference(rng, N=8, K_env=2, G=30)
        base_ctrl = dict(chain_length=1500, burn_in=500, thinning=2, alpha=1e-8, seed=44)
        backend = _cpu_backend()
        theta_unchunked, _ = backend.run_all_theta_only_tumor(
            X, psi_mal, psi_env, {**base_ctrl, "chunk_size": 100}
        )
        theta_chunked, _ = backend.run_all_theta_only_tumor(
            X, psi_mal, psi_env, {**base_ctrl, "chunk_size": 3}
        )
        np.testing.assert_allclose(theta_unchunked, theta_true, atol=0.08)
        np.testing.assert_allclose(theta_chunked, theta_true, atol=0.08)

    def test_chunk_size_validation(self):
        backend = _cpu_backend()
        with pytest.raises(ValueError, match="chunk_size must be positive"):
            backend.normalize_options({"chunk_size": 0})
        with pytest.raises(TypeError, match="chunk_size must be an integer"):
            backend.normalize_options({"chunk_size": 1.5})
        assert backend.normalize_options({})["chunk_size"] is None


# ---------------------------------------------------------------------------
# Gibbs iteration-helper refactor
# ---------------------------------------------------------------------------


@torch_only
class TestGibbsJointIteration:
    """_gibbs_joint_batch's per-iteration exact-multinomial compute was
    factored out into _gibbs_joint_iteration (in-place buffer mutation
    instead of rebinding) as part of a CUDA graph capture investigation --
    the graph capture itself was tried and abandoned on real hardware
    (correct, but ~30% slower with no benefit from graph reuse, see Tier 3
    in-place buffers without CUDA graph capture, and this refactor is kept as a
    correctness-neutral cleanup, verified here against the old logic.
    """

    def test_iteration_helper_matches_pre_refactor_logic(self):
        """_gibbs_joint_iteration must reproduce the old inlined (rebinding)
        logic exactly -- same ops, just organized for graph-capturability."""
        rng = np.random.default_rng(500)
        phi, X_np, _ = _make_batch(rng, N=4, K=3, G=20, depth=4000)
        X = torch.as_tensor(X_np, dtype=torch.float64)
        phi_T = torch.as_tensor(phi, dtype=torch.float64).T
        N, G, K = X.shape[0], X.shape[1], phi.shape[0]
        alpha = 1e-8

        torch.manual_seed(123)
        theta_a = torch.full((N, K), 1.0 / K, dtype=torch.float64)
        Z_n_a = torch.empty(N, G, K, dtype=torch.float64)
        remaining_a = torch.empty_like(X)
        p_rem_a = torch.empty_like(X)
        _gibbs_joint_iteration(phi_T, X, alpha, theta_a, Z_n_a, remaining_a, p_rem_a)

        torch.manual_seed(123)
        theta_b = torch.full((N, K), 1.0 / K, dtype=torch.float64)
        Z_n_b = torch.empty(N, G, K, dtype=torch.float64)
        remaining_b = torch.empty_like(X)
        p_rem_b = torch.empty_like(X)
        probs = phi_T.unsqueeze(0) * theta_b.unsqueeze(1)
        probs = probs / probs.sum(dim=2, keepdim=True).clamp(min=1e-40)
        Z_n_b.zero_()
        remaining_b.copy_(X)
        p_rem_b.fill_(1.0)
        for k in range(K - 1):
            pk = (probs[:, :, k] / p_rem_b.clamp(min=1e-40)).clamp(0.0, 1.0)
            draws = torch.binomial(remaining_b, pk)
            Z_n_b[:, :, k] = draws
            remaining_b = remaining_b - draws
            p_rem_b = p_rem_b - probs[:, :, k]
        Z_n_b[:, :, K - 1] = remaining_b
        Z_nk_b = Z_n_b.sum(dim=1)
        gammas_b = torch._standard_gamma(Z_nk_b + alpha)
        theta_b = gammas_b / gammas_b.sum(dim=1, keepdim=True)

        np.testing.assert_allclose(Z_n_a.numpy(), Z_n_b.numpy(), atol=1e-10)
        np.testing.assert_allclose(theta_a.numpy(), theta_b.numpy(), atol=1e-10)


# ---------------------------------------------------------------------------
# Torch vs NumPy equivalence
# ---------------------------------------------------------------------------


@torch_only
class TestTorchVsNumpy:
    """Both backends run a long chain; posterior means must agree at atol=0.05.

    Torch uses float64 CPU so numerical precision matches NumPy.  The RNG
    differs (PyTorch Mersenne Twister vs NumPy PCG64) so draws won't be
    identical, but the posterior means converge.
    """

    def test_theta_means_agree(self):
        from scprism.sampler.numpy_backend import NumpyGibbsBackend

        rng = np.random.default_rng(99)
        phi, X, _ = _make_batch(rng, N=5, K=3, G=60, depth=5000)
        ctrl = dict(chain_length=2000, burn_in=1000, thinning=2, alpha=1e-8, seed=42)

        _, theta_np, _, _ = NumpyGibbsBackend().run_all_joint(X, phi, ctrl, n_jobs=1)
        _, theta_torch, _, _ = _cpu_backend().run_all_joint(X, phi, ctrl)

        np.testing.assert_allclose(
            theta_torch,
            theta_np,
            atol=0.05,
            err_msg="Torch and NumPy theta means diverge beyond atol=0.05",
        )

    def test_recovers_ground_truth(self):
        rng = np.random.default_rng(100)
        phi, X, theta_true = _make_batch(rng, N=5, K=3, G=60, depth=5000)
        ctrl = dict(chain_length=2000, burn_in=1000, thinning=2, alpha=1e-8, seed=7)

        _, theta_torch, _, _ = _cpu_backend().run_all_joint(X, phi, ctrl)
        np.testing.assert_allclose(
            theta_torch,
            theta_true,
            atol=0.05,
            err_msg="Torch theta means too far from ground truth",
        )

    def test_poisson_theta_means_agree_with_numpy_poisson(self):
        from scprism.sampler.numpy_backend import NumpyGibbsBackend

        rng = np.random.default_rng(101)
        phi, X, _ = _make_batch(rng, N=5, K=3, G=60, depth=5000)
        ctrl = dict(
            chain_length=1200,
            burn_in=600,
            thinning=2,
            alpha=1e-8,
            seed=42,
            allocation_sampler="poisson",
        )

        _, theta_np, _, _ = NumpyGibbsBackend().run_all_joint(X, phi, ctrl, n_jobs=1)
        _, theta_torch, _, _ = _cpu_backend().run_all_joint(X, phi, ctrl)

        np.testing.assert_allclose(theta_torch, theta_np, atol=0.08)


# ---------------------------------------------------------------------------
# Seeding reproducibility
# ---------------------------------------------------------------------------


@torch_only
class TestSeeding:
    def test_same_seed_same_result(self):
        rng = np.random.default_rng(50)
        phi, X, _ = _make_phi_X(rng)
        ctrl = dict(chain_length=300, burn_in=150, thinning=1, seed=17)
        b = _cpu_backend()
        r1 = b.sample_joint(X, phi, ctrl)
        r2 = b.sample_joint(X, phi, ctrl)
        np.testing.assert_array_equal(r1.theta, r2.theta)

    def test_different_seeds_different_results(self):
        rng = np.random.default_rng(51)
        phi, X, _ = _make_phi_X(rng)
        ctrl_a = dict(chain_length=300, burn_in=150, thinning=1, seed=1)
        ctrl_b = dict(chain_length=300, burn_in=150, thinning=1, seed=2)
        b = _cpu_backend()
        r_a = b.sample_joint(X, phi, ctrl_a)
        r_b = b.sample_joint(X, phi, ctrl_b)
        assert not np.allclose(r_a.theta, r_b.theta)

    def test_poisson_same_seed_same_result(self):
        rng = np.random.default_rng(52)
        phi, X, _ = _make_phi_X(rng)
        ctrl = dict(
            chain_length=300, burn_in=150, thinning=1, seed=17, allocation_sampler="poisson"
        )
        b = _cpu_backend()
        r1 = b.sample_joint(X, phi, ctrl)
        r2 = b.sample_joint(X, phi, ctrl)
        np.testing.assert_array_equal(r1.theta, r2.theta)


# ---------------------------------------------------------------------------
# GPU smoke test
# ---------------------------------------------------------------------------


@cuda_only
class TestGPU:
    def test_gpu_theta_matches_cpu(self):
        rng = np.random.default_rng(77)
        phi, X, _ = _make_batch(rng, N=5, K=3, G=60, depth=5000)
        ctrl = dict(chain_length=500, burn_in=250, thinning=1, seed=77)

        gpu = TorchGibbsBackend(device="cuda", dtype=torch.float32, compile=False)
        cpu = _cpu_backend()

        _, theta_gpu, _, _ = gpu.run_all_joint(X, phi, ctrl)
        _, theta_cpu, _, _ = cpu.run_all_joint(X, phi, ctrl)

        # float32 GPU vs float64 CPU: looser tolerance
        np.testing.assert_allclose(theta_gpu, theta_cpu, atol=0.05)


# ---------------------------------------------------------------------------
# MPS device selection
# ---------------------------------------------------------------------------


@torch_only
def test_gibbs_backend_rejects_mps():
    with pytest.raises(ValueError, match="does not support device='mps'"):
        TorchGibbsBackend(device="mps")


@torch_only
@pytest.mark.parametrize("backend_cls", [TorchInstaPrismBackend])
def test_deterministic_backends_default_to_float32_on_mps(backend_cls):
    # Constructing with an explicit device="mps" only builds a device
    # descriptor; it does not require MPS hardware to be present.
    backend = backend_cls(device="mps")
    assert backend.device.type == "mps"
    assert backend.dtype == torch.float32


@mps_only
class TestMPS:
    @pytest.mark.parametrize("backend_cls", [TorchInstaPrismBackend])
    def test_mps_theta_matches_cpu(self, backend_cls):
        rng = np.random.default_rng(78)
        phi, X, _ = _make_batch(rng, N=5, K=3, G=60, depth=5000)
        ctrl = dict(max_iter=150, tol=1e-6, alpha=1e-8)

        mps_backend = backend_cls(device="mps", compile=False)
        cpu_backend = backend_cls(device="cpu", dtype=torch.float64, compile=False)

        _, theta_mps, _, _ = mps_backend.run_all_joint(X, phi, ctrl)
        _, theta_cpu, _, _ = cpu_backend.run_all_joint(X, phi, ctrl)

        # float32 MPS vs float64 CPU: looser tolerance
        np.testing.assert_allclose(theta_mps, theta_cpu, atol=0.05)


# ---------------------------------------------------------------------------
# CUDA compute-capability validation
#
# Simulates the documented failure mode of older NVIDIA GPUs (e.g. the
# Pascal-era Tesla P100, compute capability sm_60) being dropped from newer
# PyTorch wheels entirely: torch.cuda.is_available() still returns True, but
# the first tensor op crashes with "no kernel image is available for
# execution on the device". These tests monkeypatch torch.cuda's introspection
# functions directly, so they don't require real (in)compatible hardware.
# ---------------------------------------------------------------------------


@torch_only
class TestCudaArchSupported:
    def test_true_for_compatible_capability(self, monkeypatch):
        monkeypatch.setattr(torch.cuda, "get_arch_list", lambda: ["sm_70", "sm_75", "sm_80"])
        assert _cuda_arch_supported(8, 0) is True

    def test_false_below_minimum_compiled_capability(self, monkeypatch):
        monkeypatch.setattr(
            torch.cuda,
            "get_arch_list",
            lambda: ["sm_70", "sm_75", "sm_80", "sm_86", "sm_90", "sm_100", "sm_120"],
        )
        assert _cuda_arch_supported(6, 0) is False  # Pascal / Tesla P100

    def test_true_when_arch_list_unparseable(self, monkeypatch):
        # ROCm builds report gfxNNN-style archs, not sm_XY — fail open.
        monkeypatch.setattr(torch.cuda, "get_arch_list", lambda: ["gfx900", "gfx906"])
        assert _cuda_arch_supported(6, 0) is True

    def test_true_when_arch_list_raises(self, monkeypatch):
        def _raise():
            raise RuntimeError("no CUDA driver")

        monkeypatch.setattr(torch.cuda, "get_arch_list", _raise)
        assert _cuda_arch_supported(6, 0) is True


@torch_only
class TestValidateCudaDevice:
    def test_noop_for_non_cuda_device(self):
        _validate_cuda_device(torch.device("cpu"))  # must not raise

    def test_noop_for_compatible_gpu(self, monkeypatch):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index: (8, 0))
        monkeypatch.setattr(torch.cuda, "get_arch_list", lambda: ["sm_70", "sm_80"])
        _validate_cuda_device(torch.device("cuda", 0))  # must not raise

    def test_raises_clear_error_for_incompatible_gpu(self, monkeypatch):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index: (6, 0))
        monkeypatch.setattr(
            torch.cuda, "get_arch_list", lambda: ["sm_70", "sm_75", "sm_80", "sm_86"]
        )
        monkeypatch.setattr(torch.cuda, "get_device_name", lambda index: "Tesla P100-PCIE-16GB")
        with pytest.raises(ValueError, match="Tesla P100.*sm_60"):
            _validate_cuda_device(torch.device("cuda", 0))

    def test_backend_construction_raises_for_incompatible_gpu(self, monkeypatch):
        # torch.device("cuda") (no explicit index) resolves its index via
        # current_device(), which needs mocking too — real hardware isn't
        # involved anywhere here, only introspection calls are patched out.
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (6, 0))
        monkeypatch.setattr(
            torch.cuda, "get_arch_list", lambda: ["sm_70", "sm_75", "sm_80", "sm_86"]
        )
        monkeypatch.setattr(torch.cuda, "get_device_name", lambda index: "Tesla P100-PCIE-16GB")
        with pytest.raises(ValueError, match="device='cuda' was requested"):
            TorchGibbsBackend(device="cuda")
        with pytest.raises(ValueError, match="device='cuda' was requested"):
            TorchInstaPrismBackend(device="cuda")


@torch_only
@pytest.mark.parametrize("backend_cls", [TorchInstaPrismBackend])
class TestUseTritonDispatch:
    """``use_triton`` defaults to True but must resolve to False (never crash)
    everywhere Triton can't safely run — CPU/MPS, unsupported CUDA, or an
    explicit ``compile=True``. These all construct successfully without any
    real GPU: only ``__init__``'s flag arithmetic runs, mirroring
    ``TestValidateCudaDevice.test_backend_construction_raises_for_incompatible_gpu``'s
    monkeypatch-only approach.
    """

    def test_default_true_on_cpu_resolves_false(self, backend_cls):
        assert backend_cls(device="cpu")._use_triton is False

    def test_explicit_true_on_cpu_still_resolves_false(self, backend_cls):
        assert backend_cls(device="cpu", use_triton=True)._use_triton is False

    def test_explicit_false_resolves_false(self, backend_cls, monkeypatch):
        monkeypatch.setattr(
            "scprism.sampler.torch_backend.triton_kernels_supported", lambda device: True
        )
        assert backend_cls(device="cpu", use_triton=False)._use_triton is False

    def test_true_on_unsupported_cuda_resolves_false(self, backend_cls, monkeypatch):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (6, 1))
        monkeypatch.setattr(
            torch.cuda, "get_arch_list", lambda: ["sm_60", "sm_61", "sm_70", "sm_80"]
        )
        # triton_kernels_supported is imported by name into torch_backend's
        # namespace, so it must be patched there, not on the source module.
        monkeypatch.setattr(
            "scprism.sampler.torch_backend.triton_kernels_supported", lambda device: False
        )
        assert backend_cls(device="cuda", use_triton=True)._use_triton is False

    def test_true_on_supported_cuda_resolves_true(self, backend_cls, monkeypatch):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (8, 0))
        monkeypatch.setattr(torch.cuda, "get_arch_list", lambda: ["sm_70", "sm_80", "sm_90"])
        monkeypatch.setattr(
            "scprism.sampler.torch_backend.triton_kernels_supported", lambda device: True
        )
        assert backend_cls(device="cuda", use_triton=True)._use_triton is True

    def test_compile_true_silently_disables_triton(self, backend_cls, monkeypatch):
        """compile+Triton is an untested interaction; compile=True (an
        explicit opt-in) silently wins over use_triton's default of True
        rather than raising on a flag most callers never set directly."""
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (8, 0))
        monkeypatch.setattr(torch.cuda, "get_arch_list", lambda: ["sm_70", "sm_80", "sm_90"])
        monkeypatch.setattr(
            "scprism.sampler.torch_backend.triton_kernels_supported", lambda device: True
        )
        b = backend_cls(device="cuda", compile=True, use_triton=True)
        assert b._use_triton is False


def _instaprism_cpu():
    return TorchInstaPrismBackend(device="cpu", dtype=torch.float64, compile=False)


# ---------------------------------------------------------------------------
# TorchInstaPrismBackend
# ---------------------------------------------------------------------------


@torch_only
def test_torch_instaprism_implements_protocol():
    assert isinstance(_instaprism_cpu(), SamplerBackend)


@torch_only
class TestInstaPrismSampleJoint:
    def test_theta_sums_to_one_and_theta_cv_is_nan(self):
        rng = np.random.default_rng(300)
        phi, X, _ = _make_phi_X(rng)
        r = _instaprism_cpu().sample_joint(X, phi, dict(max_iter=100, alpha=1e-8))
        np.testing.assert_allclose(r.theta.sum(), 1.0, atol=1e-12)
        assert np.isnan(r.theta_cv).all()

    def test_z_rows_sum_to_x(self):
        rng = np.random.default_rng(301)
        phi, X, _ = _make_phi_X(rng)
        r = _instaprism_cpu().sample_joint(X, phi, dict(max_iter=50, alpha=1e-8))
        np.testing.assert_allclose(r.Z.sum(axis=1), X, atol=1e-10)
        assert r.elbo_constant == 0.0


@torch_only
class TestInstaPrismRunAll:
    def test_shapes_and_sums(self):
        rng = np.random.default_rng(310)
        N, K, G = 4, 3, 30
        phi, X, _ = _make_batch(rng, N=N, K=K, G=G)
        Z, theta, theta_cv, elbo = _instaprism_cpu().run_all_joint(
            X, phi, dict(max_iter=50, alpha=1e-8)
        )
        assert Z.shape == (N, G, K)
        assert theta.shape == (N, K)
        assert theta_cv.shape == (N, K)
        assert elbo == 0.0
        np.testing.assert_allclose(theta.sum(axis=1), np.ones(N), atol=1e-12)
        np.testing.assert_allclose(Z.sum(axis=2), X, atol=1e-10)
        assert np.isnan(theta_cv).all()

    def test_theta_only_shapes(self):
        rng = np.random.default_rng(311)
        N = 4
        phi, X, _ = _make_batch(rng, N=N)
        theta, theta_cv = _instaprism_cpu().run_all_theta_only(
            X, phi, dict(max_iter=50, alpha=1e-8)
        )
        assert theta.shape == (N, phi.shape[0])
        assert theta_cv.shape == theta.shape
        np.testing.assert_allclose(theta.sum(axis=1), np.ones(N), atol=1e-12)
        assert np.isnan(theta_cv).all()


@torch_only
class TestInstaPrismRunAllThetaOnlyTumor:
    """Tests tumor-mode per-sample positive-offset handling for batched (N, K, G) references."""

    def test_shapes_and_sums(self):
        rng = np.random.default_rng(313)
        psi_mal, psi_env, X, _, _ = _make_tumor_reference(rng, N=3, K_env=2, G=20)
        ctrl = dict(max_iter=50, alpha=1e-8)
        theta_NK, theta_cv_NK = _instaprism_cpu().run_all_theta_only_tumor(
            X, psi_mal, psi_env, ctrl
        )
        assert theta_NK.shape == (3, 3)
        assert theta_cv_NK.shape == (3, 3)
        np.testing.assert_allclose(theta_NK.sum(axis=1), np.ones(3), atol=1e-12)
        assert np.isnan(theta_cv_NK).all()

    def test_dropped_gene_noise_does_not_affect_theta(self):
        rng = np.random.default_rng(314)
        psi_mal, psi_env, X, _, drop_genes = _make_tumor_reference(rng, N=4, K_env=2, G=24)
        X_clean = X.copy()
        for n, genes in drop_genes.items():
            for g in genes:
                X_clean[n, g] = 0.0
        ctrl = dict(max_iter=50, alpha=1e-8)
        backend = _instaprism_cpu()
        theta_noisy, _ = backend.run_all_theta_only_tumor(X, psi_mal, psi_env, ctrl)
        theta_clean, _ = backend.run_all_theta_only_tumor(X_clean, psi_mal, psi_env, ctrl)
        np.testing.assert_array_equal(theta_noisy, theta_clean)

    def test_matches_old_per_sample_loop(self):
        rng = np.random.default_rng(316)
        psi_mal, psi_env, X, _, _ = _make_tumor_reference(rng, N=4, K_env=2, G=30)
        ctrl = dict(max_iter=100, tol=0.0, alpha=1e-8)
        backend = _instaprism_cpu()
        theta_batched, _ = backend.run_all_theta_only_tumor(X, psi_mal, psi_env, ctrl)
        theta_old = _old_per_sample_loop_theta(backend, X, psi_mal, psi_env, ctrl)
        np.testing.assert_allclose(theta_batched, theta_old, atol=1e-8)


class TestInstaPrismChunking:
    """Confirms chunking works across theta-only, joint, and tumor passes."""

    def test_theta_only_matches_unchunked(self):
        rng = np.random.default_rng(320)
        phi, X, _ = _make_batch(rng, N=13, K=4, G=35, depth=8_000)
        ctrl = dict(max_iter=80, tol=1e-8, alpha=1e-8)
        backend = _instaprism_cpu()
        theta_unchunked, cv_u = backend.run_all_theta_only(X, phi, {**ctrl, "chunk_size": 100})
        theta_chunked, cv_c = backend.run_all_theta_only(X, phi, {**ctrl, "chunk_size": 4})
        np.testing.assert_allclose(theta_chunked, theta_unchunked, atol=1e-6)
        assert np.isnan(cv_u).all() and np.isnan(cv_c).all()

    def test_theta_only_tumor_matches_unchunked(self):
        rng = np.random.default_rng(321)
        psi_mal, psi_env, X, _, _ = _make_tumor_reference(rng, N=8, K_env=2, G=30)
        ctrl = dict(max_iter=80, tol=1e-8, alpha=1e-8)
        backend = _instaprism_cpu()
        theta_unchunked, _ = backend.run_all_theta_only_tumor(
            X, psi_mal, psi_env, {**ctrl, "chunk_size": 100}
        )
        theta_chunked, _ = backend.run_all_theta_only_tumor(
            X, psi_mal, psi_env, {**ctrl, "chunk_size": 3}
        )
        np.testing.assert_allclose(theta_chunked, theta_unchunked, atol=1e-6)


@torch_only
class TestInstaPrismConditional:
    def test_preserves_fixed_theta_and_expected_z_sums(self):
        rng = np.random.default_rng(320)
        phi, X, theta_fixed, fixed_mask = _make_conditional_batch(rng, N=3)
        r = _instaprism_cpu().sample_joint_conditional(
            X[1],
            phi,
            dict(max_iter=50, alpha=1.0),
            theta_fixed[1],
            fixed_mask,
        )
        np.testing.assert_allclose(r.theta[fixed_mask], theta_fixed[1, fixed_mask])
        np.testing.assert_allclose(
            r.theta[~fixed_mask].sum(),
            1.0 - theta_fixed[1, fixed_mask].sum(),
            atol=1e-12,
        )
        np.testing.assert_allclose(r.Z.sum(axis=1), X[1], atol=1e-8)
        assert np.isnan(r.theta_cv).all()

    def test_run_all_joint_conditional_shapes_and_constraints(self):
        rng = np.random.default_rng(321)
        phi, X, theta_fixed, fixed_mask = _make_conditional_batch(rng, N=3)
        Z, theta, theta_cv, elbo = _instaprism_cpu().run_all_joint_conditional(
            X, phi, dict(max_iter=50, alpha=1.0), theta_fixed, fixed_mask
        )
        assert Z.shape == (X.shape[0], X.shape[1], phi.shape[0])
        assert theta.shape == theta_fixed.shape
        assert theta_cv.shape == theta_fixed.shape
        assert elbo == 0.0
        np.testing.assert_allclose(theta[:, fixed_mask], theta_fixed[:, fixed_mask])
        np.testing.assert_allclose(Z.sum(axis=2), X, atol=1e-8)
        assert np.isnan(theta_cv).all()


@torch_only
class TestTorchInstaPrismAgreement:
    def test_agrees_with_numpy_instaprism(self):
        from scprism.sampler.instaprism_backend import InstaPrismBackend

        rng = np.random.default_rng(330)
        phi, X, _ = _make_batch(rng, N=5, K=3, G=60, depth=10_000)
        ctrl = dict(max_iter=100, alpha=1e-8)
        _, theta_np, _, _ = InstaPrismBackend().run_all_joint(X, phi, ctrl)
        _, theta_torch, _, _ = _instaprism_cpu().run_all_joint(X, phi, ctrl)
        np.testing.assert_allclose(theta_torch, theta_np, atol=1e-10)

    def test_matmul_reformulation_matches_elementwise_reference(self):
        """Regression guard for the (N, G, K)-avoiding matmul reformulation
        in ``_instaprism_theta_values_torch``, independent of the
        NumPy/Numba backend."""
        from scprism.sampler.torch_backend import (
            _broadcast_phi_T,
            _instaprism_theta_values_torch,
        )

        def reference_elementwise(X, phi, max_iter, tol, alpha):
            N = X.shape[0]
            K = phi.shape[-2]
            theta = torch.full((N, K), 1.0 / K, dtype=X.dtype, device=X.device)
            phi_T = _broadcast_phi_T(phi)
            for _ in range(max_iter):
                theta_prev = theta
                probs = phi_T * theta.unsqueeze(1)
                probs = probs / probs.sum(dim=2, keepdim=True).clamp(min=1e-40)
                eta = alpha + (X.unsqueeze(2) * probs).sum(dim=1)
                theta = eta / eta.sum(dim=1, keepdim=True).clamp(min=1e-40)
                if tol > 0.0 and (theta - theta_prev).abs().max() < tol:
                    break
            return theta

        rng = np.random.default_rng(332)
        phi, X, _ = _make_batch(rng, N=5, K=3, G=60, depth=10_000)
        X_t = torch.as_tensor(X, dtype=torch.float64)
        phi_t = torch.as_tensor(phi, dtype=torch.float64)
        kwargs = dict(max_iter=100, tol=1e-8, alpha=1e-8)

        theta_actual = _instaprism_theta_values_torch(X_t, phi_t, **kwargs)
        theta_reference = reference_elementwise(X_t, phi_t, **kwargs)

        torch.testing.assert_close(theta_actual, theta_reference, atol=1e-10, rtol=1e-10)

    def test_deterministic(self):
        rng = np.random.default_rng(331)
        phi, X, _ = _make_phi_X(rng)
        ctrl = dict(max_iter=50, alpha=1e-8)
        b = _instaprism_cpu()
        r1 = b.sample_joint(X, phi, ctrl)
        r2 = b.sample_joint(X, phi, ctrl)
        np.testing.assert_array_equal(r1.theta, r2.theta)

    def test_compile_true_matches_compile_false_shared_phi(self):
        """compile=True is an opt-in path with no prior test coverage; guard
        that it doesn't change results for the shared-phi GEMM branch."""
        rng = np.random.default_rng(333)
        phi, X, _ = _make_batch(rng, N=6, K=4, G=70, depth=8_000)
        ctrl = dict(max_iter=80, tol=1e-8, alpha=1e-8)
        eager = TorchInstaPrismBackend(device="cpu", dtype=torch.float64, compile=False)
        compiled = TorchInstaPrismBackend(device="cpu", dtype=torch.float64, compile=True)
        theta_eager, _ = eager.run_all_theta_only(X, phi, ctrl)
        theta_compiled, _ = compiled.run_all_theta_only(X, phi, ctrl)
        np.testing.assert_allclose(theta_compiled, theta_eager, atol=1e-10)

    def test_compile_true_matches_compile_false_per_sample_phi(self):
        """Same as above, for the per-sample (N, K, G) phi branch used by
        tumor-mode's run_all_theta_only_tumor."""
        rng = np.random.default_rng(334)
        N, K_env, G = 5, 3, 50
        psi_env = rng.dirichlet(np.ones(G), size=K_env)
        psi_mal = rng.dirichlet(np.ones(G), size=N)
        theta_true = rng.dirichlet(np.ones(K_env + 1), size=N)
        phi_stack = np.concatenate(
            [psi_mal[:, None, :], np.broadcast_to(psi_env, (N, K_env, G))], axis=1
        )
        mixture = np.array(
            [rng.poisson(theta_true[n] @ phi_stack[n] * 5_000) for n in range(N)],
            dtype=np.float64,
        )
        ctrl = dict(max_iter=80, tol=1e-8, alpha=1e-8)
        eager = TorchInstaPrismBackend(device="cpu", dtype=torch.float64, compile=False)
        compiled = TorchInstaPrismBackend(device="cpu", dtype=torch.float64, compile=True)
        theta_eager, _ = eager.run_all_theta_only_tumor(mixture, psi_mal, psi_env, ctrl)
        theta_compiled, _ = compiled.run_all_theta_only_tumor(mixture, psi_mal, psi_env, ctrl)
        np.testing.assert_allclose(theta_compiled, theta_eager, atol=1e-10)


@cuda_only
class TestInstaPrismGPU:
    def test_gpu_theta_matches_cpu(self):
        rng = np.random.default_rng(340)
        phi, X, _ = _make_batch(rng, N=5, K=3, G=60, depth=5000)
        ctrl = dict(max_iter=100, alpha=1e-8)

        gpu = TorchInstaPrismBackend(device="cuda", dtype=torch.float32, compile=False)
        _, theta_gpu, _, _ = gpu.run_all_joint(X, phi, ctrl)
        _, theta_cpu, _, _ = _instaprism_cpu().run_all_joint(X, phi, ctrl)
        np.testing.assert_allclose(theta_gpu, theta_cpu, atol=0.02)

    def test_gpu_tumor_theta_matches_cpu(self):
        """Previously untested on CUDA at all -- use_triton=False pins the
        existing torch.matmul path independent of Triton availability here."""
        rng = np.random.default_rng(3401)
        psi_mal, psi_env, mixture, _, _ = _make_tumor_reference(rng, N=5, K_env=3, G=60)
        ctrl = dict(max_iter=100, tol=1e-8, alpha=1e-8)

        gpu = TorchInstaPrismBackend(device="cuda", dtype=torch.float32, use_triton=False)
        theta_gpu, _ = gpu.run_all_theta_only_tumor(mixture, psi_mal, psi_env, ctrl)
        theta_cpu, _ = _instaprism_cpu().run_all_theta_only_tumor(mixture, psi_mal, psi_env, ctrl)
        np.testing.assert_allclose(theta_gpu, theta_cpu, atol=0.02)


@triton_cuda_only
class TestInstaPrismGPUTriton:
    def test_tumor_theta_triton_matches_matmul_and_cpu(self):
        rng = np.random.default_rng(3402)
        psi_mal, psi_env, mixture, _, _ = _make_tumor_reference(rng, N=6, K_env=4, G=200)
        ctrl = dict(max_iter=100, tol=1e-8, alpha=1e-8)

        triton_backend = TorchInstaPrismBackend(device="cuda", dtype=torch.float32, use_triton=True)
        matmul_backend = TorchInstaPrismBackend(
            device="cuda", dtype=torch.float32, use_triton=False
        )
        assert triton_backend._use_triton is True
        assert matmul_backend._use_triton is False

        theta_triton, _ = triton_backend.run_all_theta_only_tumor(mixture, psi_mal, psi_env, ctrl)
        theta_matmul, _ = matmul_backend.run_all_theta_only_tumor(mixture, psi_mal, psi_env, ctrl)
        theta_cpu, _ = _instaprism_cpu().run_all_theta_only_tumor(mixture, psi_mal, psi_env, ctrl)
        np.testing.assert_allclose(theta_triton, theta_matmul, atol=1e-4)
        np.testing.assert_allclose(theta_triton, theta_cpu, atol=0.02)


@pytest.mark.torch
class TestDeterministicZBuild:
    """``_deterministic_z_ngk`` replaces the K-reduction over the materialized
    (N, G, K) product with the ``theta @ phi`` GEMM that computes the same
    denominator. Pin it
    against the literal reduction form it replaced, not against a backend that
    could change for unrelated reasons.
    """

    @staticmethod
    def _reduction_form(phi_T, theta, X):
        Z = phi_T * theta.unsqueeze(1)
        Z = Z / Z.sum(dim=2, keepdim=True).clamp(min=1e-40)
        return Z * X.unsqueeze(2)

    def test_matches_reduction_form_shared_phi(self):
        rng = np.random.default_rng(781)
        N, K, G = 4, 5, 30
        phi = torch.as_tensor(rng.random((K, G)), dtype=torch.float64)
        theta = torch.as_tensor(rng.dirichlet(np.ones(K), size=N), dtype=torch.float64)
        X = torch.as_tensor(rng.poisson(20.0, size=(N, G)).astype(float))
        phi_T = phi.transpose(-2, -1)
        np.testing.assert_allclose(
            _deterministic_z_ngk(phi_T, theta, X).numpy(),
            self._reduction_form(phi_T, theta, X).numpy(),
            atol=1e-12,
        )

    def test_matches_reduction_form_per_sample_phi(self):
        rng = np.random.default_rng(782)
        N, K, G = 3, 4, 25
        phi = torch.as_tensor(rng.random((N, K, G)), dtype=torch.float64)
        theta = torch.as_tensor(rng.dirichlet(np.ones(K), size=N), dtype=torch.float64)
        X = torch.as_tensor(rng.poisson(20.0, size=(N, G)).astype(float))
        phi_T = phi.transpose(-2, -1)
        np.testing.assert_allclose(
            _deterministic_z_ngk(phi_T, theta, X).numpy(),
            self._reduction_form(phi_T, theta, X).numpy(),
            atol=1e-12,
        )

    @pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
    def test_all_zero_reference_gene_stays_zero(self, dtype):
        """A gene with no reference mass has a zero denominator in both forms,
        and must come out zero rather than inf/nan. float32 is the case that
        actually bites: X / 1e-40 overflows there, so a bare clamp is not
        enough (see ``_zero_mass_genes``/``_denom_floor``)."""
        phi_T = torch.zeros(6, 3, dtype=dtype)
        phi_T[1:] = torch.as_tensor(np.random.default_rng(783).random((5, 3)), dtype=dtype)
        theta = torch.full((2, 3), 1.0 / 3, dtype=dtype)
        X = torch.full((2, 6), 100.0, dtype=dtype)
        Z = _deterministic_z_ngk(phi_T, theta, X)
        assert torch.isfinite(Z).all()
        assert float(Z[:, 0, :].abs().max()) == 0.0


_DETERMINISTIC_BACKENDS = [TorchInstaPrismBackend]


@pytest.mark.torch
class TestCheckEvery:
    """The convergence check forces a device->host sync. ``_StopRule`` reads it
    only every ``check_every`` iterations but freezes the state at the first
    converging iteration, so the result must not depend on ``check_every``."""

    def test_default_is_coarser_on_gpus(self):
        assert _default_check_every(torch.device("mps")) == 10
        assert _default_check_every(torch.device("cuda")) == 10
        assert _default_check_every(torch.device("cpu")) == 1

    @pytest.mark.parametrize("backend_cls", _DETERMINISTIC_BACKENDS)
    def test_rejects_non_positive(self, backend_cls):
        with pytest.raises(ValueError, match="check_every"):
            backend_cls(device="cpu", check_every=0)

    def test_stop_rule_reads_only_on_sync_iterations_and_freezes(self):
        theta = torch.zeros(2, 3, dtype=torch.float64)
        stop = _StopRule(1e-6, 4)
        # Converged at iteration 0; not reported until iteration 3.
        state, done = stop(0, theta, theta, (theta,), (theta,))
        assert not done
        later = theta + 1.0
        for i in (1, 2):
            state, done = stop(i, later, theta, (later,), (theta,))
            assert not done
            assert torch.equal(state[0], theta)  # update discarded
        state, done = stop(3, later, theta, (later,), (theta,))
        assert done and torch.equal(state[0], theta)

    def test_stop_rule_never_stops_at_non_positive_tol(self):
        theta = torch.zeros(2, 3, dtype=torch.float64)
        stop = _StopRule(0.0, 1)
        assert not stop(0, theta, theta, (theta,), (theta,))[1]

    @staticmethod
    def _pair(backend_cls, device):
        """Eager every-iteration check vs a coarse one. On CUDA the coarse
        backend replays CUDA graphs (``_iterate_fixed_point``), so this also
        pins graph replay to the eager result, bitwise."""
        if device == "cuda" and not torch.cuda.is_available():
            pytest.skip("CUDA not available")
        dtype = torch.float64 if device == "cpu" else torch.float32
        kw = dict(device=device, dtype=dtype)
        return backend_cls(check_every=1, **kw), backend_cls(check_every=13, **kw)

    # tol=1e-6 converges well inside max_iter=300 on this batch, so the coarse
    # run passes the stopping iteration and has to discard updates.
    _CTRL = dict(max_iter=300, tol=1e-6, alpha=1e-8)

    @pytest.mark.parametrize("backend_cls", _DETERMINISTIC_BACKENDS)
    @pytest.mark.parametrize("device", ["cpu", "cuda"])
    def test_theta_only_is_independent_of_check_every(self, backend_cls, device):
        phi, X, _ = _make_batch(np.random.default_rng(784), N=4, K=3, G=50, depth=10_000)
        fine, coarse = self._pair(backend_cls, device)
        a = fine.run_all_theta_only(X, phi, dict(self._CTRL))
        b = coarse.run_all_theta_only(X, phi, dict(self._CTRL))
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x, y)

    @pytest.mark.parametrize("backend_cls", _DETERMINISTIC_BACKENDS)
    @pytest.mark.parametrize("device", ["cpu", "cuda"])
    def test_conditional_is_independent_of_check_every(self, backend_cls, device):
        phi, X, theta_true = _make_batch(np.random.default_rng(785), N=4, K=4, G=60, depth=10_000)
        mask = np.array([True, False, False, False])
        theta_fixed = np.zeros_like(theta_true)
        theta_fixed[:, 0] = theta_true[:, 0]
        fine, coarse = self._pair(backend_cls, device)
        a = fine.run_all_joint_conditional(X, phi, dict(self._CTRL), theta_fixed, mask)
        b = coarse.run_all_joint_conditional(X, phi, dict(self._CTRL), theta_fixed, mask)
        for x, y in zip(a[:3], b[:3]):
            np.testing.assert_array_equal(x, y)

    @pytest.mark.parametrize("backend_cls", [TorchInstaPrismBackend])
    @pytest.mark.parametrize("device", ["cpu", "cuda"])
    def test_tumor_is_independent_of_check_every(self, backend_cls, device):
        rng = np.random.default_rng(786)
        phi, X, _ = _make_batch(rng, N=4, K=3, G=50, depth=10_000)
        psi_mal = rng.dirichlet(np.ones(50), size=4)
        fine, coarse = self._pair(backend_cls, device)
        a = fine.run_all_theta_only_tumor(X, psi_mal, phi[1:], dict(self._CTRL))
        b = coarse.run_all_theta_only_tumor(X, psi_mal, phi[1:], dict(self._CTRL))
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x, y)


@pytest.mark.torch
class TestZeroMassGenes:
    """A gene with no reference mass makes the reformulated fixed points'
    denominator exactly zero. In float32 that used to turn every sample's theta
    NaN on CUDA and MPS, while float64 CPU was unaffected -- see
    ``_zero_mass_genes`` and ``_denom_floor``."""

    def test_denom_floor_is_normal_for_each_dtype(self):
        # 1e-40 is subnormal in float32, and MPS flushes subnormal divisors.
        assert _denom_floor(torch.float32) == torch.finfo(torch.float32).tiny
        assert _denom_floor(torch.float64) == 1e-40

    def test_mask_zeroes_counts_only_at_zero_mass_genes(self):
        phi = torch.as_tensor(np.random.default_rng(791).random((3, 5)))
        phi[:, 2] = 0.0
        X = torch.full((2, 5), 7.0, dtype=phi.dtype)
        masked = _mask_zero_mass_genes(X, phi)
        assert float(masked[:, 2].abs().max()) == 0.0
        np.testing.assert_allclose(masked[:, [0, 1, 3, 4]].numpy(), X[:, [0, 1, 3, 4]].numpy())

    def test_mask_is_a_no_op_when_every_gene_has_mass(self):
        phi = torch.as_tensor(np.random.default_rng(792).random((3, 5))) + 0.1
        X = torch.full((2, 5), 7.0, dtype=phi.dtype)
        assert _mask_zero_mass_genes(X, phi) is X

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_float32_theta_survives_a_zero_mass_gene(self, dtype):
        from scprism.sampler.instaprism_backend import InstaPrismBackend

        rng = np.random.default_rng(793)
        phi = rng.random((3, 8))
        phi[:, 3] = 0.0
        X = rng.poisson(50.0, size=(2, 8)).astype(float)
        ctrl = dict(max_iter=50, tol=1e-10, alpha=1e-8)
        _, theta_ref, _, _ = InstaPrismBackend().run_all_joint(X, phi, dict(ctrl))
        Z, theta, _, _ = TorchInstaPrismBackend(device="cpu", dtype=dtype).run_all_joint(
            X, phi, dict(ctrl)
        )
        assert np.isfinite(theta).all()
        assert np.isfinite(Z).all()
        atol = 1e-10 if dtype == torch.float64 else 1e-6
        np.testing.assert_allclose(theta, theta_ref, atol=atol)


@pytest.mark.torch
class TestConditionalMatmulReformulation:
    """The conditional E-step loops never received Tier 1.5's matmul factoring,
    so they still materialized (N, G, K) every iteration. Pin the factored form
    against a direct port of the elementwise loop it replaced (10x faster on
    MPS, 6.4x on Torch CPU float64), independent of any other backend."""

    @staticmethod
    def _reference(X, phi, theta_fixed, fixed_mask, max_iter, tol, alpha, multiplicative):
        from scprism.sampler.torch_backend import (
            _conditional_free_setup,
            _instaprism_phi_torch,
        )

        fixed_mask, free_idx, tau = _conditional_free_setup(X, phi, theta_fixed, fixed_mask)
        if multiplicative:
            # InstaPrism's fixed point runs on the positive-offset reference.
            phi = _instaprism_phi_torch(phi)
        N = X.shape[0]
        K = phi.shape[0]
        K_free = free_idx.numel()
        theta = torch.zeros(N, K, device=X.device, dtype=X.dtype)
        theta[:, fixed_mask] = theta_fixed[:, fixed_mask]
        theta[:, free_idx] = tau.unsqueeze(1) / K_free
        phi_T = phi.T
        for _ in range(max_iter):
            theta_prev = theta[:, free_idx]
            probs = phi_T.unsqueeze(0) * theta.unsqueeze(1)
            probs = probs / probs.sum(dim=2, keepdim=True).clamp(min=1e-40)
            eta = (X.unsqueeze(2) * probs[:, :, free_idx]).sum(dim=1)
            if not multiplicative:
                eta = alpha + eta
            eta_sum = eta.sum(dim=1, keepdim=True)
            theta[:, free_idx] = torch.where(
                tau.unsqueeze(1) > 0,
                tau.unsqueeze(1) * eta / eta_sum.clamp(min=1e-40),
                torch.zeros_like(eta),
            )
            if tol > 0.0 and (theta[:, free_idx] - theta_prev).abs().max() < tol:
                break
        return theta

    @pytest.mark.parametrize("backend_cls", [TorchInstaPrismBackend])
    def test_matches_elementwise_reference(self, backend_cls):
        rng = np.random.default_rng(794)
        phi, X, theta_fixed, fixed_mask = _make_conditional_batch(rng)
        ctrl = dict(max_iter=200, tol=1e-10, alpha=1.0)
        backend = backend_cls(device="cpu", dtype=torch.float64, check_every=1)
        _, theta, _, _ = backend.run_all_joint_conditional(
            X, phi, dict(ctrl), theta_fixed, fixed_mask
        )
        multiplicative = backend_cls is TorchInstaPrismBackend
        reference = self._reference(
            torch.as_tensor(X, dtype=torch.float64),
            torch.as_tensor(phi, dtype=torch.float64),
            torch.as_tensor(theta_fixed, dtype=torch.float64),
            torch.as_tensor(fixed_mask, dtype=torch.bool),
            ctrl["max_iter"],
            ctrl["tol"],
            ctrl["alpha"],
            multiplicative,
        )
        np.testing.assert_allclose(theta, reference.numpy(), atol=1e-12)

    @pytest.mark.parametrize("backend_cls", [TorchInstaPrismBackend])
    def test_matches_elementwise_reference_with_zero_free_mass(self, backend_cls):
        """A sample whose fixed entries already sum to 1 has tau == 0, so its
        free block must stay exactly zero -- the branch the ``torch.where`` on
        ``tau`` guards."""
        rng = np.random.default_rng(795)
        phi, X, theta_fixed, fixed_mask = _make_conditional_batch(rng)
        theta_fixed = np.array(theta_fixed)
        fixed_cols = np.flatnonzero(fixed_mask)
        theta_fixed[0, fixed_cols] = 0.0
        theta_fixed[0, fixed_cols[0]] = 1.0
        ctrl = dict(max_iter=100, tol=1e-10, alpha=1.0)
        backend = backend_cls(device="cpu", dtype=torch.float64, check_every=1)
        _, theta, _, _ = backend.run_all_joint_conditional(
            X, phi, dict(ctrl), theta_fixed, fixed_mask
        )
        free_cols = np.flatnonzero(~fixed_mask)
        assert float(np.abs(theta[0, free_cols]).max()) == 0.0
        reference = self._reference(
            torch.as_tensor(X, dtype=torch.float64),
            torch.as_tensor(phi, dtype=torch.float64),
            torch.as_tensor(theta_fixed, dtype=torch.float64),
            torch.as_tensor(fixed_mask, dtype=torch.bool),
            ctrl["max_iter"],
            ctrl["tol"],
            ctrl["alpha"],
            backend_cls is TorchInstaPrismBackend,
        )
        np.testing.assert_allclose(theta, reference.numpy(), atol=1e-12)


@torch_only
class TestTumorStructuredFixedPoint:
    """The deterministic tumor path exploits that only row 0 varies per sample.

    ``run_all_theta_only_tumor`` used to ``torch.cat`` the shared ``psi_env``
    into a dense ``(N, K, G)`` reference; ``_tumor_step`` splits the two
    reductions along that structure instead, so nothing of that shape is
    built. These tests pin the equivalence, since the reformulation is only
    safe if it is arithmetically the same fixed point.
    """

    @staticmethod
    def _opts():
        # tol=0.0 pins a fixed iteration count so runs are comparable.
        return dict(max_iter=200, tol=0.0, alpha=1e-8)

    @staticmethod
    def _backends():
        from scprism.sampler.instaprism_backend import InstaPrismBackend
        from scprism.sampler.torch_backend import TorchInstaPrismBackend

        return (("instaprism", TorchInstaPrismBackend, InstaPrismBackend),)

    def test_matches_the_numba_backend_in_float64(self):
        """float64 CPU has no float32 slack to hide a reformulation error."""
        psi_mal, psi_env, X, _, _ = _make_tumor_reference(
            np.random.default_rng(600), N=6, K_env=3, G=64
        )
        opts = self._opts()

        for name, torch_cls, numba_cls in self._backends():
            expected, _ = numba_cls().run_all_theta_only_tumor(X, psi_mal, psi_env, opts)
            got, _ = torch_cls(device="cpu", dtype=torch.float64).run_all_theta_only_tumor(
                X, psi_mal, psi_env, opts
            )
            np.testing.assert_allclose(got, expected, atol=1e-12, err_msg=name)

    def test_compiled_step_agrees_with_eager(self):
        psi_mal, psi_env, X, _, _ = _make_tumor_reference(
            np.random.default_rng(601), N=4, K_env=2, G=40
        )
        opts = self._opts()

        for name, torch_cls, _ in self._backends():
            eager, _ = torch_cls(
                device="cpu", dtype=torch.float64, compile=False
            ).run_all_theta_only_tumor(X, psi_mal, psi_env, opts)
            compiled, _ = torch_cls(
                device="cpu", dtype=torch.float64, compile=True
            ).run_all_theta_only_tumor(X, psi_mal, psi_env, opts)
            np.testing.assert_allclose(compiled, eager, atol=1e-10, err_msg=name)

    def test_offset_folding_matches_an_explicit_dense_reference(self):
        """InstaPrism's per-sample offset is folded into the GEMM epilogues.

        Checks that against the literal thing it stands in for: build the
        dense ``(N, K, G)`` reference, add each sample's offset to every
        entry, and run the generic shared-code fixed point on it.
        """
        from scprism.sampler.torch_backend import (
            _instaprism_phi_torch,
            _instaprism_theta_torch,
            _instaprism_tumor_offset,
        )

        psi_mal, psi_env, X, _, _ = _make_tumor_reference(
            np.random.default_rng(602), N=5, K_env=3, G=48
        )
        mal_t = torch.as_tensor(psi_mal, dtype=torch.float64)
        env_t = torch.as_tensor(psi_env, dtype=torch.float64)
        X_t = torch.as_tensor(X, dtype=torch.float64)
        nonzero = (mal_t > 0) | (env_t.amax(dim=0) > 0)
        X_masked = torch.where(nonzero, X_t, torch.zeros_like(X_t))

        dense = torch.cat(
            [mal_t.unsqueeze(1), env_t.unsqueeze(0).expand(psi_mal.shape[0], -1, -1)], dim=1
        )
        expected, _ = _instaprism_theta_torch(X_masked, dense, 200, 0.0, 0.0)

        from scprism.sampler.torch_backend import TorchInstaPrismBackend

        got, _ = TorchInstaPrismBackend(device="cpu", dtype=torch.float64).run_all_theta_only_tumor(
            X, psi_mal, psi_env, self._opts()
        )

        np.testing.assert_allclose(got, expected.numpy(), atol=1e-12)
        # And the folded offset is the same per-sample scalar the dense
        # helper would have derived from the stacked reference.
        np.testing.assert_allclose(
            _instaprism_tumor_offset(mal_t, env_t).squeeze(1).numpy(),
            (_instaprism_phi_torch(dense) - dense)[:, 0, 0].numpy(),
            atol=1e-15,
        )

    def test_never_materializes_a_dense_per_sample_reference(self):
        """The point of the reformulation: no (N, K, G) tensor is allocated.

        Guards against a future edit quietly reintroducing the ``torch.cat``,
        which is the ST-scale memory offender this removed.
        """
        from scprism.sampler.torch_backend import TorchInstaPrismBackend

        psi_mal, psi_env, X, _, _ = _make_tumor_reference(
            np.random.default_rng(603), N=5, K_env=3, G=48
        )
        N, G = X.shape
        K = psi_env.shape[0] + 1
        seen: list[tuple[int, ...]] = []
        real_cat = torch.cat

        def spy_cat(tensors, *a, **kw):
            out = real_cat(tensors, *a, **kw)
            seen.append(tuple(out.shape))
            return out

        torch.cat = spy_cat
        try:
            TorchInstaPrismBackend(device="cpu", dtype=torch.float64).run_all_theta_only_tumor(
                X, psi_mal, psi_env, self._opts()
            )
        finally:
            torch.cat = real_cat

        assert seen, "expected at least one cat (the Z assembly)"
        assert (N, K, G) not in seen, f"dense per-sample reference was built: {seen}"
        assert all(len(shape) <= 2 for shape in seen), seen

    def test_triton_tumor_stays_on_factored_path(self):
        """Even above ``_MIN_TRITON_N``, tumor mode stays factored (never builds ``(n, K, G)``).

        ``triton_fused_z_tumor`` reads ``psi_mal`` + shared ``psi_env`` directly
        through ``_theta_tumor_fn(..., use_triton=True)``, avoiding the dense
        ``(n, K, G)`` reference tensor entirely.
        """
        from scprism.sampler.torch_backend import TorchInstaPrismBackend

        N = 520  # over _MIN_TRITON_N
        psi_mal, psi_env, X, _, _ = _make_tumor_reference(
            np.random.default_rng(604), N=4, K_env=2, G=32
        )
        psi_mal = np.repeat(psi_mal, N // 4 + 1, axis=0)[:N]
        X = np.repeat(X, N // 4 + 1, axis=0)[:N]
        K = psi_env.shape[0] + 1

        backend = TorchInstaPrismBackend(device="cpu", dtype=torch.float32)
        seen_dense: list[tuple[int, ...]] = []

        def stub_theta_fn(X_t, phi_t, *a, **kw):
            seen_dense.append(tuple(phi_t.shape))
            n = X_t.shape[0]
            return (
                torch.full((n, K), 1.0 / K, dtype=X_t.dtype),
                torch.full((n, K), float("nan"), dtype=X_t.dtype),
            )

        backend._theta_fn = stub_theta_fn
        tumor_flags: list[bool] = []
        real_tumor_fn = backend._theta_tumor_fn
        backend._theta_tumor_fn = lambda *a, **kw: (
            tumor_flags.append(bool(kw.get("use_triton", False))),
            real_tumor_fn(*a, **kw),
        )[1]

        assert backend._use_triton is False
        backend.run_all_theta_only_tumor(X, psi_mal, psi_env, self._opts())
        assert seen_dense == []
        assert tumor_flags == [False]

        backend._use_triton = True
        tumor_flags.clear()
        backend.run_all_theta_only_tumor(X, psi_mal, psi_env, dict(max_iter=2, tol=0.0))
        assert seen_dense == [], "tumor mode must never materialize dense (n, K, G)"
        assert tumor_flags == [True]


@triton_cuda_only
class TestTumorTritonGateActuallyFires:
    """Exercise the Triton tumor kernel at an N where its gate is open.

    ``TestInstaPrismGPUTriton``'s tumor test uses N=6, which is below ``_MIN_TRITON_N`` (500), so
    ``triton_batch_size_supported`` rejects it and both backends fall through
    to the same non-Triton path -- they have never compared anything to
    Triton. ``chunk_size`` is pinned too, since the gate is applied per chunk
    and ``_auto_chunk_size`` could otherwise split N below the threshold.

    This matters because Tier 9's structured reformulation initially dropped
    the Triton dispatch entirely and nothing caught it: MPS has no Triton, so
    the dev machine could not see the regression.
    """

    @staticmethod
    def _case():
        from scprism.sampler.triton_kernels import _MIN_TRITON_N

        N = _MIN_TRITON_N + 20
        rng = np.random.default_rng(2953)
        psi_mal, psi_env, mixture, _, _ = _make_tumor_reference(rng, N=4, K_env=3, G=256)
        reps = N // 4 + 1
        psi_mal = np.repeat(psi_mal, reps, axis=0)[:N]
        mixture = np.repeat(mixture, reps, axis=0)[:N]
        shared = dict(max_iter=60, tol=0.0, alpha=1e-8)
        # chunk_size is a Torch-only option -- the Numba backends reject
        # unknown keys -- so the reference call gets the dict without it.
        return psi_mal, psi_env, mixture, dict(shared, chunk_size=N), shared

    def test_instaprism_triton_matches_the_structured_path(self):
        from scprism.sampler.instaprism_backend import InstaPrismBackend

        psi_mal, psi_env, mixture, ctrl, ctrl_numba = self._case()
        triton_backend = TorchInstaPrismBackend(device="cuda", dtype=torch.float32, use_triton=True)
        assert triton_backend._use_triton is True
        structured = TorchInstaPrismBackend(device="cuda", dtype=torch.float32, use_triton=False)

        theta_triton, _ = triton_backend.run_all_theta_only_tumor(mixture, psi_mal, psi_env, ctrl)
        theta_struct, _ = structured.run_all_theta_only_tumor(mixture, psi_mal, psi_env, ctrl)
        theta_numba, _ = InstaPrismBackend().run_all_theta_only_tumor(
            mixture, psi_mal, psi_env, ctrl_numba
        )

        np.testing.assert_allclose(theta_triton, theta_struct, atol=1e-4)
        np.testing.assert_allclose(theta_triton, theta_numba, atol=1e-4)


@pytest.mark.torch
class TestFusedDenominatorFloor:
    """The denominator floor rides in as ``addmm``'s bias rather than as a
    separate ``(N, G)`` clamp kernel, and the tumor step's malignant term
    becomes ``addcmul_``. Two elementwise passes folded into GEMM epilogues,
    measured 1.22-1.41x end-to-end -- but only sound because ``floor + d`` is
    *bitwise* ``max(d, floor)`` on normal values."""

    # Above this the addition rounds away entirely; below it, it is visible.
    # It is ``floor / eps``, which differs by seven orders between the dtypes
    # because ``_denom_floor`` is the dtype's ``tiny`` on float32 but a fixed
    # 1e-40 on float64 -- far above float64's own smallest normal.
    VISIBILITY = {torch.float32: 9.86e-32, torch.float64: 4.50e-25}

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_add_floor_is_bitwise_max_floor_where_it_matters(self, dtype):
        """The identity the substitution rests on, with its real domain.

        Bitwise for any ``d`` above ``floor / eps``, and at ``d == 0`` -- the
        case the guard exists for -- both yield ``floor``, so ``0 / floor`` is
        still 0. My first version of this test asserted "any normal ``d``" and
        failed on float64 at 1e-30, because ``_denom_floor`` is 1e-40 there
        rather than float64's 2.2e-308 tiny, leaving a wide visible band.
        """
        floor = _denom_floor(dtype)
        thresh = self.VISIBILITY[dtype]
        d = torch.tensor([0.0, thresh * 10, 1e-10, 1e-5, 1.0, 1e5, 3e7], dtype=dtype)
        torch.testing.assert_close(d.clamp(min=floor), d + floor, rtol=0, atol=0)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_the_visible_band_is_bounded_and_harmless(self, dtype):
        """Where the substitution is *not* exact, recorded rather than hidden.

        Inside the band the perturbation is at most a factor of two, at
        ``d == floor``, and shrinks as ``floor / d`` above that. A denominator
        that small means ``X / d`` has already overflowed or ``X`` is zero, in
        which case both give 0 -- so this is numerically irrelevant, but it is
        not nothing, and the claim is scoped accordingly.
        """
        floor = _denom_floor(dtype)
        d = torch.tensor([floor / 2, floor], dtype=dtype)
        assert not torch.equal(d.clamp(min=floor), d + floor)
        assert ((d + floor) / d.clamp(min=floor)).max().item() <= 2.0 + 1e-6
        # And the perturbation decays: an order of magnitude up, an order down.
        # Tolerance is *additive* in the dtype's eps, not relative: computing
        # ``(d + floor) - d`` cancels catastrophically, so the measured ratio
        # carries an absolute error of order eps regardless of how small the
        # ratio itself is. A relative slack failed on float64 at mult=1000 for
        # exactly that reason.
        slack = 10 * torch.finfo(dtype).eps
        for mult in (10.0, 100.0, 1000.0):
            dd = torch.tensor([floor * mult], dtype=dtype)
            rel = ((dd + floor - dd) / dd).max().item()
            assert rel <= 1.0 / mult + slack, (mult, rel)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    @pytest.mark.parametrize("method", ["instaprism"])
    def test_a_zero_mass_gene_still_cannot_poison_theta(self, dtype, method):
        """The regression this could reintroduce.

        A gene with no reference mass drives ``denom`` to exactly zero, which on
        float32 used to turn every sample's theta NaN. The clamp that prevented
        it is gone; the bias has to do the same job.
        """
        rng = np.random.default_rng(4401)
        X = rng.poisson(80.0, size=(6, 60)).astype(float)
        phi = rng.random((4, 60)) + 0.1
        phi /= phi.sum(axis=1, keepdims=True)
        phi[:, 11] = 0.0
        theta, _ = TorchInstaPrismBackend(device="cpu", dtype=dtype).run_all_theta_only(
            X, phi, dict(max_iter=200, tol=0.0, alpha=1e-8)
        )
        assert np.isfinite(theta).all()
        np.testing.assert_allclose(theta.sum(axis=1), 1.0, atol=1e-5)

    @pytest.mark.parametrize("cls_name", ["instaprism"])
    def test_conditional_loop_agrees_with_the_numba_reference(self, cls_name):
        """The conditional loop folds the floor into its *loop-invariant*
        fixed-component term, so ``denom`` comes out of one ``addmm``.
        """
        from scprism.sampler.instaprism_backend import InstaPrismBackend

        rng = np.random.default_rng(4403)
        N, G, K = 8, 120, 6
        X = rng.poisson(80.0, (N, G)).astype(float)
        phi = rng.random((K, G)) + 0.1
        phi /= phi.sum(axis=1, keepdims=True)
        theta_fixed = np.zeros((N, K))
        fixed_mask = np.zeros(K, dtype=bool)
        fixed_mask[K - 2 :] = True
        theta_fixed[:, fixed_mask] = 0.15
        ctrl = dict(max_iter=300, tol=0.0, alpha=1e-8)
        _, ref, _, _ = InstaPrismBackend().run_all_joint_conditional(
            X, phi, dict(ctrl), theta_fixed, fixed_mask
        )
        _, got, _, _ = TorchInstaPrismBackend(
            device="cpu", dtype=torch.float64
        ).run_all_joint_conditional(X, phi, dict(ctrl), theta_fixed, fixed_mask)
        np.testing.assert_allclose(got, ref, atol=1e-9)
        # The fixed block must survive untouched: it is what conditioning means.
        np.testing.assert_allclose(got[:, fixed_mask], theta_fixed[:, fixed_mask], atol=1e-12)

    @pytest.mark.parametrize("cls_name", ["instaprism"])
    def test_tumor_step_agrees_with_the_numba_reference(self, cls_name):
        """``addcmul_`` reorders the malignant term into the denominator in
        place; the fixed point it converges to must not move."""
        from scprism.sampler.instaprism_backend import InstaPrismBackend

        rng = np.random.default_rng(4402)
        N, G, K_env = 6, 80, 3
        X = rng.poisson(80.0, (N, G)).astype(float)
        psi_mal = rng.random((N, G)) + 0.1
        psi_env = rng.random((K_env, G)) + 0.1
        psi_env /= psi_env.sum(axis=1, keepdims=True)
        ctrl = dict(max_iter=300, tol=0.0, alpha=1e-8)
        ref, _ = InstaPrismBackend().run_all_theta_only_tumor(X, psi_mal, psi_env, dict(ctrl))
        got, _ = TorchInstaPrismBackend(
            device="cpu", dtype=torch.float64
        ).run_all_theta_only_tumor(X, psi_mal, psi_env, dict(ctrl))
        np.testing.assert_allclose(got, ref, atol=1e-9)


@pytest.mark.torch
class TestInPlaceDenomAliasing:
    """``_shared_phi_step`` and ``_tumor_step`` divide in place and let ``Y``
    alias ``denom``, which removes two of seven ``(N, G)`` passes per iteration.
    The aliasing is only safe because ``denom`` is a fresh matmul output and
    ``Y`` is read but never written -- these tests fail if either stops being
    true."""

    @pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
    @pytest.mark.parametrize("method", ["instaprism"])
    def test_shared_step_matches_the_numba_reference(self, dtype, method):
        """The aliasing must not perturb the fixed point at all.

        Checked against the Numba backend rather than a Torch baseline, so this
        is an independent implementation and not a tautology.
        """
        from scprism.sampler.instaprism_backend import InstaPrismBackend

        rng = np.random.default_rng(4201)
        X = rng.poisson(80.0, size=(7, 60)).astype(float)
        phi = rng.random((5, 60)) + 0.1
        phi /= phi.sum(axis=1, keepdims=True)
        ctrl = dict(max_iter=200, tol=0.0, alpha=1e-8)
        ref, _ = InstaPrismBackend().run_all_theta_only(X, phi, dict(ctrl))
        got, _ = TorchInstaPrismBackend(device="cpu", dtype=dtype).run_all_theta_only(
            X, phi, dict(ctrl)
        )
        np.testing.assert_allclose(got, ref, atol=1e-4 if dtype == torch.float32 else 1e-9)

    def test_X_is_not_mutated(self):
        """The regression the aliasing could have introduced.

        ``torch.div(X, denom, out=denom)`` writes into ``denom``. If the operand
        order were ever swapped, or ``denom`` turned out to be a view of the
        caller's data, this would silently corrupt the input -- and every
        theta-agreement test would still pass, because the *first* iteration is
        computed before the damage.
        """
        rng = np.random.default_rng(4202)
        X = rng.poisson(80.0, size=(6, 50)).astype(float)
        phi = rng.random((4, 50)) + 0.1
        phi /= phi.sum(axis=1, keepdims=True)
        X_before, phi_before = X.copy(), phi.copy()
        TorchInstaPrismBackend(device="cpu", dtype=torch.float64).run_all_theta_only(
            X, phi, dict(max_iter=50, tol=0.0, alpha=1e-8)
        )
        np.testing.assert_array_equal(X, X_before)
        np.testing.assert_array_equal(phi, phi_before)

    def test_tumor_step_does_not_mutate_its_inputs(self):
        rng = np.random.default_rng(4203)
        N, G, K_env = 5, 50, 3
        X = rng.poisson(80.0, size=(N, G)).astype(float)
        psi_mal = rng.random((N, G)) + 0.1
        psi_env = rng.random((K_env, G)) + 0.1
        before = (X.copy(), psi_mal.copy(), psi_env.copy())
        TorchInstaPrismBackend(device="cpu", dtype=torch.float64).run_all_theta_only_tumor(
            X, psi_mal, psi_env, dict(max_iter=50, tol=0.0, alpha=1e-8)
        )
        for got, want in zip((X, psi_mal, psi_env), before):
            np.testing.assert_array_equal(got, want)

    def test_repeated_calls_are_identical(self):
        """In-place work that leaked across calls would show up as drift."""
        rng = np.random.default_rng(4204)
        X = rng.poisson(80.0, size=(6, 50)).astype(float)
        phi = rng.random((4, 50)) + 0.1
        phi /= phi.sum(axis=1, keepdims=True)
        b = TorchInstaPrismBackend(device="cpu", dtype=torch.float64)
        ctrl = dict(max_iter=60, tol=0.0, alpha=1e-8)
        first, _ = b.run_all_theta_only(X, phi, dict(ctrl))
        for _ in range(3):
            again, _ = b.run_all_theta_only(X, phi, dict(ctrl))
            np.testing.assert_array_equal(first, again)


@pytest.mark.torch
class TestDropNeverDetectedGenes:
    """A gene with no counts in any sample cannot move the fixed point, so it is
    sliced out of the dense iteration entirely (works on all devices, MPS
    included). See ``_live_gene_index``."""

    @staticmethod
    def _X_with_empty_genes(rng, N=6, G=40, empty=(3, 11, 12, 29)):
        X = rng.poisson(20.0, size=(N, G)).astype(float)
        X[:, list(empty)] = 0.0
        return X

    @staticmethod
    def _phi_with_min_at(rng, K, G, gene):
        """A reference whose smallest positive entry sits at ``gene``.

        InstaPrism's offset is the smallest positive entry of the *whole*
        reference, so a pre-filtered control run only has the same offset --
        and so only the same answer -- when that entry survives the filter.
        """
        phi = rng.random((K, G)) + 0.1
        phi /= phi.sum(axis=1, keepdims=True)
        phi[:, gene] = phi.min() / 10.0
        return phi

    def test_index_selects_exactly_the_detected_genes(self):
        rng = np.random.default_rng(4101)
        X = torch.as_tensor(self._X_with_empty_genes(rng))
        live = _live_gene_index(X, max_iter=100)
        assert live is not None
        assert live.tolist() == [g for g in range(40) if g not in (3, 11, 12, 29)]

    def test_dense_counts_are_left_alone(self):
        # The bulk case: nothing to drop, so nothing is copied.
        X = torch.as_tensor(np.random.default_rng(4102).poisson(20.0, size=(6, 40)) + 1.0)
        assert _live_gene_index(X, max_iter=100) is None

    def test_gate_declines_when_the_copy_would_cost_more_than_it_saves(self):
        # Slicing is a copy; dropping a fraction f saves ~5f passes per
        # iteration, so f * max_iter has to clear ~1. One gene in 40 is f=2.5%,
        # which pays at max_iter=100 but not at max_iter=10.
        X = torch.as_tensor(self._X_with_empty_genes(np.random.default_rng(4103), empty=(7,)))
        assert _live_gene_index(X, max_iter=100) is not None
        assert _live_gene_index(X, max_iter=10) is None

    def test_an_all_empty_matrix_is_left_on_the_old_path(self):
        # Degenerate, and not worth handing zero-size matmuls to a device.
        assert _live_gene_index(torch.zeros((4, 12), dtype=torch.float64), max_iter=100) is None

    def test_zero_mass_genes_fold_into_the_drop_on_a_shared_reference(self):
        # A gene with counts but no reference mass is also dead; passing it as
        # ``dead`` drops it instead of merely zeroing its counts.
        rng = np.random.default_rng(4104)
        X = torch.as_tensor(rng.poisson(20.0, size=(6, 40)) + 1.0)
        phi = torch.as_tensor(rng.random((4, 40))) + 0.1
        phi[:, [5, 6, 7, 8]] = 0.0
        live = _live_gene_index(X, max_iter=100, dead=(phi.amax(dim=0) <= 0))
        assert live is not None
        assert live.tolist() == [g for g in range(40) if g not in (5, 6, 7, 8)]

    @pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
    @pytest.mark.parametrize("method", ["instaprism"])
    def test_theta_agrees_with_a_pre_filtered_run(self, dtype, method):
        """The point of the whole thing: the drop changes no arithmetic.

        A dropped column contributed exactly ``0.0`` to every sum, so running
        on the full matrix has to agree with running on a hand-filtered one.
        """
        rng = np.random.default_rng(4105)
        empty = (3, 11, 12, 29)
        X = self._X_with_empty_genes(rng, empty=empty)
        phi = self._phi_with_min_at(rng, 4, 40, gene=7)
        keep = [g for g in range(40) if g not in empty]
        backend = TorchInstaPrismBackend(device="cpu", dtype=dtype)
        ctrl = dict(max_iter=100, tol=0.0, alpha=1e-8)
        full, _ = backend.run_all_theta_only(X, phi, dict(ctrl))
        pre, _ = backend.run_all_theta_only(X[:, keep], phi[:, keep], dict(ctrl))
        rtol = 1e-13 if dtype == torch.float64 else 1e-5
        np.testing.assert_allclose(full, pre, rtol=rtol)

    def test_agreement_is_within_tolerance_not_bitwise_guaranteed(self):
        """Dropping a column removes terms that were exactly zero, so the sum
        is unchanged up to BLAS reduction blocking order."""
        rng = np.random.default_rng(4110)
        empty = (2, 9, 17, 33)
        N, G, K_env = 5, 40, 3
        X = self._X_with_empty_genes(rng, N=N, G=G, empty=empty)
        psi_mal = rng.random((N, G)) + 0.5
        psi_env = rng.random((K_env, G)) + 0.5
        psi_env[:, 7] = 0.01
        phi = self._phi_with_min_at(rng, 4, G, gene=7)
        keep = [g for g in range(G) if g not in empty]
        ctrl = dict(max_iter=100, tol=0.0, alpha=1e-8)

        for dtype, rtol in ((torch.float64, 1e-13), (torch.float32, 1e-5)):
            backend = TorchInstaPrismBackend(device="cpu", dtype=dtype)
            full, _ = backend.run_all_theta_only_tumor(X, psi_mal, psi_env, dict(ctrl))
            pre, _ = backend.run_all_theta_only_tumor(
                X[:, keep], psi_mal[:, keep], psi_env[:, keep], dict(ctrl)
            )
            np.testing.assert_allclose(full, pre, rtol=rtol)

            shared_full, _ = backend.run_all_theta_only(X, phi, dict(ctrl))
            shared_pre, _ = backend.run_all_theta_only(X[:, keep], phi[:, keep], dict(ctrl))
            np.testing.assert_allclose(shared_full, shared_pre, rtol=rtol)

    @pytest.mark.parametrize("cls_name", ["instaprism"])
    def test_tumor_theta_agrees_with_a_pre_filtered_run(self, cls_name):
        rng = np.random.default_rng(4106)
        empty = (2, 9, 17, 33)
        N, G, K_env = 5, 40, 3
        X = self._X_with_empty_genes(rng, N=N, G=G, empty=empty)
        psi_mal = rng.random((N, G)) + 0.5
        psi_env = rng.random((K_env, G)) + 0.5
        psi_env[:, 7] = 0.01
        keep = [g for g in range(G) if g not in empty]
        ctrl = dict(max_iter=100, tol=0.0, alpha=1e-8)
        backend = TorchInstaPrismBackend(device="cpu", dtype=torch.float64)
        full, _ = backend.run_all_theta_only_tumor(X, psi_mal, psi_env, dict(ctrl))
        pre, _ = backend.run_all_theta_only_tumor(
            X[:, keep], psi_mal[:, keep], psi_env[:, keep], dict(ctrl)
        )
        np.testing.assert_allclose(full, pre, rtol=1e-13)

    def test_instaprism_offset_survives_a_drop_that_removes_the_minimum(self):
        """InstaPrism's offset is computed before slicing dropped genes, so
        agreement with the Numba reference holds even if the minimum sits at a
        never-detected gene."""
        from scprism.sampler.instaprism_backend import InstaPrismBackend

        rng = np.random.default_rng(4107)
        X = self._X_with_empty_genes(rng, empty=(3, 11, 12, 29))
        phi = self._phi_with_min_at(rng, 4, 40, gene=3)
        ctrl = dict(max_iter=100, tol=0.0, alpha=1e-8)
        theta, _ = TorchInstaPrismBackend(device="cpu", dtype=torch.float64).run_all_theta_only(
            X, phi, dict(ctrl)
        )
        ref, _ = InstaPrismBackend().run_all_theta_only(X, phi, dict(ctrl))
        np.testing.assert_allclose(theta, ref, atol=1e-10)


@pytest.mark.torch


class TestChunkSizeValidation:
    """``chunk_size`` takes ``None`` (the deterministic byte budget) or a
    positive integer. Nothing else."""

    @staticmethod
    def _problem(N=400, G=2000, K=6, seed=4301):
        rng = np.random.default_rng(seed)
        X = rng.poisson(120.0, (N, G)).astype(float)
        phi = rng.random((K, G)) + 0.1
        phi /= phi.sum(axis=1, keepdims=True)
        return X, phi

    def test_none_and_positive_integers_accepted(self):
        assert _validate_chunk_size(None) is None
        assert _validate_chunk_size(64) == 64

    @pytest.mark.parametrize("bad", ["auto", "fastest", 1.5, True])
    def test_non_integers_rejected(self, bad):
        """``True`` is in here on purpose: ``bool`` is an ``int`` subclass, so
        without the explicit check it would silently pin a 1-sample chunk."""
        with pytest.raises(TypeError, match="integer or None"):
            _validate_chunk_size(bad)

    @pytest.mark.parametrize("bad", [0, -1])
    def test_non_positive_rejected(self, bad):
        with pytest.raises(ValueError, match="must be positive"):
            _validate_chunk_size(bad)

    def test_static_resolution_falls_back_to_the_byte_budget(self):
        device = torch.device("cpu")
        assert _static_chunk_size(None, device, 1000, 1e4) == _auto_chunk_size(device, 1000, 1e4)
        assert _static_chunk_size(37, device, 1000, 1e4) == 37

    @pytest.mark.parametrize("method", ["instaprism"])
    def test_pinned_chunking_still_matches_the_default(self, method):
        """The budget is a memory bound, so pinning a smaller size must not
        change the answer beyond float reduction order."""
        X, phi = self._problem()
        backend = TorchInstaPrismBackend(device="cpu")
        options = dict(max_iter=25, tol=0.0, alpha=1e-8)
        default_theta, _ = backend.run_all_theta_only(X, phi, dict(options))
        pinned_theta, _ = backend.run_all_theta_only(X, phi, dict(options, chunk_size=64))
        np.testing.assert_allclose(default_theta, pinned_theta, atol=1e-6)


@cuda_only
def test_instaprism_use_triton_none_auto_enables():
    """Passing use_triton=None (auto) must match use_triton=True on supported CUDA."""
    from scprism.sampler.triton_kernels import triton_kernels_supported

    be_default = TorchInstaPrismBackend(device="cuda")
    be_none = TorchInstaPrismBackend(device="cuda", use_triton=None)
    be_true = TorchInstaPrismBackend(device="cuda", use_triton=True)
    be_false = TorchInstaPrismBackend(device="cuda", use_triton=False)

    expected = triton_kernels_supported(torch.device("cuda"))
    assert be_default._use_triton is expected
    assert be_none._use_triton is expected
    assert be_true._use_triton is expected
    assert be_false._use_triton is False
