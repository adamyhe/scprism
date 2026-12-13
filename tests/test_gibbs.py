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

        # posterior mean should be within atol=0.06 of true theta for each sample/type
        # (posterior mean for small-depth 80-gene synthetic data can sit ~0.047 from theta_true)
        np.testing.assert_allclose(
            theta_post, theta_true, atol=0.06, err_msg="Posterior theta too far from ground truth"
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


# ---------------------------------------------------------------------------
# Numba CPU Gibbs parity, determinism, sparse, and edge cases
# ---------------------------------------------------------------------------


class TestNumbaGibbs:
    """Verify fused Numba CPU Gibbs against the pure-NumPy reference path."""

    def _make_problem(
        self, seed: int = 23, N: int = 6, K: int = 5, G: int = 160, depth: int = 8000
    ):
        rng = np.random.default_rng(seed)
        ref_raw = np.ones((K, G), dtype=np.float64)
        block = G // K
        for k in range(K):
            ref_raw[k, k * block : (k + 1) * block] = 80.0
        ref_raw += rng.uniform(0.0, 5.0, size=(K, G))
        phi = norm_to_one(ref_raw, pseudo_min=1e-8)
        theta_true = rng.dirichlet(np.ones(K), size=N)
        X = np.array([rng.poisson(theta_true[n] @ phi * depth) for n in range(N)], dtype=np.float64)
        return X, phi, theta_true

    @pytest.mark.parametrize("allocation_sampler", ["exact", "poisson"])
    def test_numba_matches_reference_joint_and_merged(self, allocation_sampler: str):
        X, phi, _ = self._make_problem(seed=31)
        ctrl = dict(
            chain_length=600,
            burn_in=300,
            thinning=2,
            alpha=1e-8,
            seed=42,
            allocation_sampler=allocation_sampler,
        )
        nb_be = NumpyGibbsBackend(use_numba=True)
        ref_be = NumpyGibbsBackend(use_numba=False)

        Z_nb, th_nb, cv_nb, _ = nb_be.run_all_joint(X, phi, ctrl, n_jobs=2)
        Z_ref, th_ref, cv_ref, _ = ref_be.run_all_joint(X, phi, ctrl, n_jobs=1)

        np.testing.assert_allclose(th_nb, th_ref, atol=0.025)
        np.testing.assert_allclose(th_nb.sum(axis=1), 1.0, atol=1e-12)
        assert np.all(np.isfinite(cv_nb)) and np.all(cv_nb >= 0.0)
        # Posterior uncertainty (CV and SD) parity against pure-NumPy reference
        stable = (th_ref >= 0.05) & np.isfinite(cv_ref) & (cv_ref > 0.0)
        assert np.any(stable)
        cv_ratio = np.median(cv_nb[stable] / cv_ref[stable])
        assert 0.80 <= cv_ratio <= 1.25
        sd_nb = th_nb * cv_nb
        sd_ref = th_ref * cv_ref
        assert np.corrcoef(sd_nb[stable], sd_ref[stable])[0, 1] > 0.85
        if allocation_sampler == "exact":
            np.testing.assert_allclose(Z_nb.sum(axis=2), X, rtol=1e-12, atol=1e-10)

        # Merged cell-type accumulation must match run_all_joint summed by type bitwise!
        state_to_type = np.array([0, 0, 1, 1, 2], dtype=np.int32)
        Z_m, th_m, cv_m, _ = nb_be.run_all_joint_merged(
            X, phi, ctrl, state_to_type, n_types=3, n_jobs=2
        )
        np.testing.assert_allclose(th_m, th_nb, rtol=1e-14, atol=1e-14)
        np.testing.assert_allclose(cv_m, cv_nb, rtol=1e-14, atol=1e-14)
        Z_nb_merged = np.stack(
            [Z_nb[:, :, state_to_type == c].sum(axis=2) for c in range(3)], axis=2
        )
        np.testing.assert_allclose(Z_m, Z_nb_merged, rtol=1e-12, atol=1e-11)

    @pytest.mark.parametrize("allocation_sampler", ["exact", "poisson"])
    def test_numba_matches_reference_theta_only_and_tumor(self, allocation_sampler: str):
        X, phi, _ = self._make_problem(seed=37, K=4, G=140)
        ctrl = dict(
            chain_length=500,
            burn_in=250,
            thinning=2,
            alpha=1.0,
            seed=7,
            allocation_sampler=allocation_sampler,
        )
        nb_be = NumpyGibbsBackend(use_numba=True)
        ref_be = NumpyGibbsBackend(use_numba=False)

        th_nb, cv_nb = nb_be.run_all_theta_only(X, phi, ctrl, n_jobs=2)
        th_ref, _ = ref_be.run_all_theta_only(X, phi, ctrl, n_jobs=1)
        np.testing.assert_allclose(th_nb, th_ref, atol=0.025)
        assert np.all(np.isfinite(cv_nb))

        # Tumor mode: per-sample psi_mal + shared psi_env, including an all-zero gene
        psi_env = phi[1:].copy()
        psi_mal = np.tile(phi[0:1], (X.shape[0], 1))
        psi_env[:, 0] = 0.0
        psi_mal[0, 0] = 0.0  # gene 0 inactive for sample 0 only
        th_t_nb, cv_t_nb = nb_be.run_all_theta_only_tumor(X, psi_mal, psi_env, ctrl, n_jobs=2)
        th_t_ref, _ = ref_be.run_all_theta_only_tumor(X, psi_mal, psi_env, ctrl, n_jobs=1)
        np.testing.assert_allclose(th_t_nb, th_t_ref, atol=0.025)
        np.testing.assert_allclose(th_t_nb.sum(axis=1), 1.0, atol=1e-12)
        assert np.all(np.isfinite(cv_t_nb))

    @pytest.mark.parametrize("allocation_sampler", ["exact", "poisson"])
    def test_numba_matches_reference_conditional_and_stats(self, allocation_sampler: str):
        X, phi, theta_true = self._make_problem(seed=41, K=5, G=140)
        fixed_mask = np.array([False, False, True, True, True], dtype=bool)
        theta_fixed = np.zeros_like(theta_true)
        theta_fixed[:, fixed_mask] = theta_true[:, fixed_mask]
        # Force sample 0 to have zero remaining tumor mass (tau == 0)
        theta_fixed[0, fixed_mask] = np.array([0.4, 0.3, 0.3])

        ctrl = dict(
            chain_length=500,
            burn_in=250,
            thinning=2,
            alpha=1.0,
            seed=19,
            allocation_sampler=allocation_sampler,
        )
        nb_be = NumpyGibbsBackend(use_numba=True)
        ref_be = NumpyGibbsBackend(use_numba=False)

        Z_nb, th_nb, cv_nb, _ = nb_be.run_all_joint_conditional(
            X, phi, ctrl, theta_fixed, fixed_mask, n_jobs=2
        )
        Z_ref, th_ref, _, _ = ref_be.run_all_joint_conditional(
            X, phi, ctrl, theta_fixed, fixed_mask, n_jobs=1
        )
        np.testing.assert_allclose(th_nb[:, fixed_mask], theta_fixed[:, fixed_mask], atol=1e-12)
        np.testing.assert_allclose(cv_nb[:, fixed_mask], 0.0, atol=1e-12)
        np.testing.assert_allclose(th_nb[0, ~fixed_mask], 0.0, atol=1e-12)
        np.testing.assert_allclose(th_nb, th_ref, atol=0.03)

        # Stats path must match Z_nb.sum(axis=0) and theta bitwise (up to FP reduction order)
        Z_gt, th_s, cv_s, _ = nb_be.run_all_joint_conditional_stats(
            X, phi, ctrl, theta_fixed, fixed_mask, n_jobs=2
        )
        np.testing.assert_allclose(th_s, th_nb, rtol=1e-14, atol=1e-14)
        np.testing.assert_allclose(cv_s, cv_nb, rtol=1e-14, atol=1e-14)
        np.testing.assert_allclose(Z_gt, Z_nb.sum(axis=0), rtol=1e-12, atol=1e-11)

    @pytest.mark.parametrize("allocation_sampler", ["exact", "poisson"])
    def test_determinism_across_n_jobs_and_sparse(self, allocation_sampler: str):
        import scipy.sparse as sp

        X, phi, _ = self._make_problem(seed=53, N=6, K=4, G=130)
        X[1, :50] = 0.0
        X_csr = sp.csr_matrix(X)
        ctrl = dict(
            chain_length=80,
            burn_in=40,
            thinning=2,
            alpha=1.0,
            seed=99,
            allocation_sampler=allocation_sampler,
        )
        be = NumpyGibbsBackend(use_numba=True)
        Z1, th1, cv1, _ = be.run_all_joint(X, phi, ctrl, n_jobs=1)
        Z4, th4, cv4, _ = be.run_all_joint(X, phi, ctrl, n_jobs=4)
        Zs, ths, cvs, _ = be.run_all_joint(X_csr, phi, ctrl, n_jobs=2)

        np.testing.assert_array_equal(th1, th4)
        np.testing.assert_array_equal(cv1, cv4)
        np.testing.assert_array_equal(Z1, Z4)
        np.testing.assert_array_equal(th1, ths)
        np.testing.assert_array_equal(Z1, Zs)

    def test_edge_cases_and_large_counts_unbiased(self):
        """Exercise all-zero samples, K=1, seed=None, and large counts (BTRS/PTRS n=1e6)."""
        be = NumpyGibbsBackend(use_numba=True)

        # All-zero sample + K=1 + seed=None
        phi1 = np.ones((1, 70), dtype=np.float64) / 70.0
        X0 = np.zeros((2, 70), dtype=np.float64)
        X0[1, 5] = 1.0
        ctrl = dict(chain_length=20, burn_in=10, thinning=1, alpha=1e-8, seed=None)
        for sampler in ("exact", "poisson"):
            Z, th, cv, _ = be.run_all_joint(X0, phi1, {**ctrl, "allocation_sampler": sampler})
            np.testing.assert_allclose(th, 1.0, atol=1e-12)
            assert np.all(np.isfinite(Z)) and np.all(np.isfinite(cv))

        # High-count regime (n = 1e6 per gene -> exercises BTRS/PTRS heavily): check zero bias
        phi2 = np.array([[0.8, 0.2], [0.2, 0.8]], dtype=np.float64)
        theta_true = np.array([0.7, 0.3], dtype=np.float64)
        X_big = np.round((theta_true @ phi2) * 2_000_000.0)[np.newaxis, :]
        for sampler in ("exact", "poisson"):
            res = be.sample_joint(
                X_big[0],
                phi2,
                dict(
                    chain_length=400,
                    burn_in=200,
                    thinning=2,
                    alpha=1.0,
                    seed=123,
                    allocation_sampler=sampler,
                ),
            )
            np.testing.assert_allclose(res.theta, theta_true, atol=0.005)
            if sampler == "exact":
                np.testing.assert_allclose(res.Z.sum(axis=1), X_big[0], rtol=1e-12)

    def test_math_primitives_accuracy(self):
        import numba
        from scipy.special import gammaln

        from scprism.sampler.numba_gibbs import (
            _fast_log1p_neg_vec,
            _fast_log_f64,
            _stirling_tail_vec,
        )

        @numba.njit
        def eval_all(xs, ps, ks):
            out_log = np.empty_like(xs)
            out_l1p = np.empty_like(ps)
            out_st = np.empty_like(ks)
            for i in range(len(xs)):
                out_log[i] = _fast_log_f64(xs[i])
            for i in range(len(ps)):
                out_l1p[i] = _fast_log1p_neg_vec(ps[i])
            for i in range(len(ks)):
                out_st[i] = _stirling_tail_vec(ks[i])
            return out_log, out_l1p, out_st

        xs = np.logspace(-12, 12, 10_000)
        ps = np.concatenate([np.logspace(-12, -1.5, 5_000), np.linspace(0.03, 0.5, 5_000)])
        ks_small = np.concatenate([np.arange(0.0, 20.0), np.logspace(1.3, 3.0, 500)])
        ks_large = np.logspace(3.0, 6.0, 500)
        ol, ol1p, ost_small = eval_all(xs, ps, ks_small)
        _, _, ost_large = eval_all(xs[:1], ps[:1], ks_large)

        assert np.max(np.abs(ol - np.log(xs))) < 1e-12
        assert np.max(np.abs(ol1p - np.log1p(-ps))) < 1e-10
        exact_st = gammaln(ks_small + 1.0) - (
            (ks_small + 0.5) * np.log(ks_small + 1.0) - (ks_small + 1.0) + 0.5 * np.log(2.0 * np.pi)
        )
        # 3-term Stirling series truncation error at k=10 (n=11) is 1/(1680*11^7) ~ 3.05e-11.
        assert np.max(np.abs(ost_small - exact_st)) < 1e-10
        # At large k, gammaln subtraction loses precision; compare to leading Stirling 1/(12*(k+1)).
        np.testing.assert_allclose(ost_large, 1.0 / (12.0 * (ks_large + 1.0)), rtol=1e-6)
