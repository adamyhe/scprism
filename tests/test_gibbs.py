"""Tests for the NumPy Gibbs sampler and merge_k."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from scprism.joint_post import merge_k
from scprism.preprocessing import norm_to_one
from scprism.sampler.numpy_backend import NumpyGibbsBackend, _get_gibbs_idx
from scprism.sampler.protocol import SamplerBackend
from scprism.types import JointPost

DATA = Path(__file__).parent / "data"

_requires_fixtures = pytest.mark.skipif(
    not (DATA / "phi_ct_norm.csv").exists(),
    reason="R fixtures not generated — run tests/fixtures/generate_fixtures.R",
)


# ---------------------------------------------------------------------------
# Protocol conformance
# ---------------------------------------------------------------------------


def test_numpy_backend_implements_protocol():
    assert isinstance(NumpyGibbsBackend(), SamplerBackend)


# ---------------------------------------------------------------------------
# _get_gibbs_idx
# ---------------------------------------------------------------------------


class TestGetGibbsIdx:
    def test_default_control(self):
        ctrl = dict(chain_length=1000, burn_in=500, thinning=2)
        idx = _get_gibbs_idx(ctrl)
        assert len(idx) == 250
        assert min(idx) == 500
        assert max(idx) == 998

    def test_no_thinning(self):
        ctrl = dict(chain_length=10, burn_in=3, thinning=1)
        idx = _get_gibbs_idx(ctrl)
        assert idx == frozenset(range(3, 10))

    def test_count_matches_r(self):
        # R: length(get.gibbs.idx(list(chain.length=1000,burn.in=500,thinning=2))) == 250
        ctrl = dict(chain_length=1000, burn_in=500, thinning=2)
        assert len(_get_gibbs_idx(ctrl)) == 250


# ---------------------------------------------------------------------------
# merge_k
# ---------------------------------------------------------------------------


class TestMergeK:
    def _make_joint_post(self) -> tuple[JointPost, dict]:
        # 2 samples, 4 genes, 4 states (A1, A2, B1, B2)
        N, G, K_state = 2, 4, 4
        rng = np.random.default_rng(0)
        Z = rng.random((N, G, K_state))
        theta = Z.sum(axis=1)
        theta /= theta.sum(axis=1, keepdims=True)
        jp = JointPost(
            Z=Z,
            theta=theta,
            theta_cv=np.zeros((N, K_state)),
            constant=0.0,
            sample_names=("s1", "s2"),
            gene_names=("G1", "G2", "G3", "G4"),
            cell_names=("A1", "A2", "B1", "B2"),
        )
        map_ = {"A": ("A1", "A2"), "B": ("B1", "B2")}
        return jp, map_

    def test_output_shape(self):
        jp, map_ = self._make_joint_post()
        merged = merge_k(jp, map_)
        assert merged.Z.shape == (2, 4, 2)
        assert merged.theta.shape == (2, 2)

    def test_z_sums_correctly(self):
        jp, map_ = self._make_joint_post()
        merged = merge_k(jp, map_)
        # merged Z[:, :, 0] should equal Z[:, :, 0] + Z[:, :, 1]  (A1 + A2)
        np.testing.assert_allclose(merged.Z[:, :, 0], jp.Z[:, :, 0] + jp.Z[:, :, 1], rtol=1e-12)
        np.testing.assert_allclose(merged.Z[:, :, 1], jp.Z[:, :, 2] + jp.Z[:, :, 3], rtol=1e-12)

    def test_theta_sums_correctly(self):
        jp, map_ = self._make_joint_post()
        merged = merge_k(jp, map_)
        np.testing.assert_allclose(merged.theta[:, 0], jp.theta[:, 0] + jp.theta[:, 1], rtol=1e-12)

    def test_cell_names_match_map_keys(self):
        jp, map_ = self._make_joint_post()
        merged = merge_k(jp, map_)
        assert merged.cell_names == ("A", "B")

    def test_single_state_type(self):
        """Cell type with one state: value should be assigned directly."""
        N, G = 2, 3
        rng = np.random.default_rng(1)
        Z = rng.random((N, G, 1))
        theta = np.ones((N, 1))
        jp = JointPost(
            Z=Z,
            theta=theta,
            theta_cv=np.zeros((N, 1)),
            constant=0.0,
            sample_names=("s1", "s2"),
            gene_names=("G1", "G2", "G3"),
            cell_names=("A1",),
        )
        merged = merge_k(jp, {"A": ("A1",)})
        np.testing.assert_allclose(merged.Z[:, :, 0], Z[:, :, 0], rtol=1e-12)


# ---------------------------------------------------------------------------
# Ground truth recovery
# ---------------------------------------------------------------------------


class TestGroundTruth:
    """Construct a mixture from known theta; verify posterior mean recovers it."""

    def _make_synthetic(self, seed: int = 7):
        rng = np.random.default_rng(seed)
        K, G, N = 3, 80, 5

        # reference: K cell types, G genes
        ref_raw = rng.integers(10, 200, size=(K, G)).astype(np.float64)
        phi = norm_to_one(ref_raw, pseudo_min=1e-8)

        # ground-truth theta: rows sum to 1, not too extreme
        alpha_dir = np.ones(K)
        theta_true = rng.dirichlet(alpha_dir, size=N)  # (N, K)

        # mixture: Poisson counts
        depth = 5000
        mixture = np.zeros((N, G))
        for n in range(N):
            mean_expr = theta_true[n] @ phi * depth
            mixture[n] = rng.poisson(mean_expr)

        return phi, mixture, theta_true

    def test_theta_recovered_within_tolerance(self):
        phi, mixture, theta_true = self._make_synthetic()
        ctrl = dict(chain_length=1000, burn_in=500, thinning=2, alpha=1e-8, seed=42)
        backend = NumpyGibbsBackend()
        _, theta_post, _, _ = backend.run_all_joint(mixture, phi, ctrl, n_jobs=1)

        # posterior mean should be within atol=0.05 of true theta for each sample/type
        np.testing.assert_allclose(
            theta_post, theta_true, atol=0.05, err_msg="Posterior theta too far from ground truth"
        )

    def test_theta_rows_sum_to_one(self):
        phi, mixture, _ = self._make_synthetic()
        ctrl = dict(chain_length=200, burn_in=100, thinning=1, seed=0)
        backend = NumpyGibbsBackend()
        _, theta_post, _, _ = backend.run_all_joint(mixture, phi, ctrl, n_jobs=1)
        np.testing.assert_allclose(theta_post.sum(axis=1), np.ones(theta_post.shape[0]), atol=1e-10)


class TestPoissonAllocation:
    def _make_synthetic(self, seed: int = 11):
        rng = np.random.default_rng(seed)
        K, G, N = 4, 80, 5
        ref_raw = np.ones((K, G))
        block = G // K
        for k in range(K):
            ref_raw[k, k * block : (k + 1) * block] = 100.0
        phi = norm_to_one(ref_raw, pseudo_min=1e-8)
        theta_true = rng.dirichlet(np.ones(K), size=N)
        depth = 7000
        mixture = np.array(
            [rng.poisson(theta_true[n] @ phi * depth) for n in range(N)], dtype=np.float64
        )
        return phi, mixture, theta_true

    def test_poisson_mode_recovers_ground_truth(self):
        phi, mixture, theta_true = self._make_synthetic()
        ctrl = dict(
            chain_length=1200,
            burn_in=600,
            thinning=2,
            alpha=1e-8,
            seed=13,
            allocation_sampler="poisson",
        )
        _, theta_post, _, _ = NumpyGibbsBackend().run_all_joint(mixture, phi, ctrl, n_jobs=1)
        np.testing.assert_allclose(theta_post, theta_true, atol=0.08)

    def test_poisson_mode_stays_close_to_exact(self):
        phi, mixture, _ = self._make_synthetic()
        ctrl_exact = dict(chain_length=1200, burn_in=600, thinning=2, alpha=1e-8, seed=17)
        ctrl_poisson = {**ctrl_exact, "allocation_sampler": "poisson"}
        _, theta_exact, _, _ = NumpyGibbsBackend().run_all_joint(mixture, phi, ctrl_exact, n_jobs=1)
        _, theta_poisson, _, _ = NumpyGibbsBackend().run_all_joint(
            mixture, phi, ctrl_poisson, n_jobs=1
        )
        np.testing.assert_allclose(
            theta_poisson.sum(axis=1), np.ones(theta_poisson.shape[0]), atol=1e-10
        )
        np.testing.assert_allclose(theta_poisson, theta_exact, atol=0.08)


# ---------------------------------------------------------------------------
# R equivalence (fixture-based)
# ---------------------------------------------------------------------------


@_requires_fixtures
class TestREquivalenceGibbs:
    """Compare Python Gibbs theta means to R output at atol=0.03.

    Uses a purpose-built fixture with high sequencing depth (5e4 counts/sample)
    so both chains converge to the same posterior mean despite R/Python RNG differences.
    chain_length=2000, burn_in=1000, thinning=2, alpha=1e-8; seed=42+n per sample.
    """

    def _load(self, name: str) -> tuple[np.ndarray, tuple, tuple]:
        import pandas as pd

        df = pd.read_csv(DATA / name, index_col=0)
        return df.to_numpy(dtype=np.float64), tuple(df.index), tuple(df.columns)

    def test_theta_means_match_r(self):
        mixture, _, _ = self._load("gibbs_mixture.csv")
        phi, _, _ = self._load("gibbs_phi.csv")
        theta_r, _, _ = self._load("gibbs_theta_ini.csv")

        ctrl = dict(chain_length=2000, burn_in=1000, thinning=2, alpha=1e-8, seed=42)
        backend = NumpyGibbsBackend()
        _, theta_py, _, _ = backend.run_all_joint(mixture, phi, ctrl, n_jobs=1)

        np.testing.assert_allclose(
            theta_py,
            theta_r,
            atol=0.03,
            err_msg="Gibbs theta means diverge from R reference beyond atol=0.03",
        )
