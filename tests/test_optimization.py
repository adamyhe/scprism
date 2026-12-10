"""Tests for Stage 3: optimization and reference update."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from scprism.optimization import (
    log_mle_gamma,
    log_mle_gamma_grad,
    log_posterior_gamma,
    log_posterior_gamma_grad,
    optimize_psi,
    optimize_psi_one_gamma,
    rcgminu,
    transform_phi,
    transform_phi_t,
)
from scprism.optimization import map_optim as map_optim_mod
from scprism.optimization.map_optim import _FLOAT64_EPS, _FLOAT64_MAX, _rcgminu_map_nb
from scprism.types import RefPhi
from scprism.update_reference import get_mle_psi_mal, update_reference

DATA = Path(__file__).parent / "data"

_requires_fixtures = pytest.mark.skipif(
    not (DATA / "phi_ct_norm.csv").exists(),
    reason="R fixtures not generated — run tests/fixtures/generate_fixtures.R",
)


# ---------------------------------------------------------------------------
# transform_phi_t
# ---------------------------------------------------------------------------


class TestTransformPhiT:
    def test_output_sums_to_one(self):
        rng = np.random.default_rng(0)
        phi_t = rng.dirichlet(np.ones(20))
        gamma_t = rng.normal(size=20)
        psi = transform_phi_t(phi_t, gamma_t)
        np.testing.assert_allclose(psi.sum(), 1.0, atol=1e-12)

    def test_zero_gamma_returns_phi(self):
        rng = np.random.default_rng(1)
        phi_t = rng.dirichlet(np.ones(10))
        psi = transform_phi_t(phi_t, np.zeros(10))
        np.testing.assert_allclose(psi, phi_t, rtol=1e-12)

    def test_large_gamma_no_overflow(self):
        phi_t = np.ones(10) / 10.0
        gamma_t = np.zeros(10)
        gamma_t[0] = 1000.0
        psi = transform_phi_t(phi_t, gamma_t)
        assert np.all(np.isfinite(psi))
        np.testing.assert_allclose(psi.sum(), 1.0, atol=1e-12)

    def test_transform_phi_rowwise(self):
        rng = np.random.default_rng(2)
        T, G = 4, 15
        phi = np.vstack([rng.dirichlet(np.ones(G)) for _ in range(T)])
        gamma = rng.normal(size=(T, G))
        psi = transform_phi(phi, gamma)
        np.testing.assert_allclose(psi.sum(axis=1), np.ones(T), atol=1e-12)


# ---------------------------------------------------------------------------
# rcgminu — simple quadratic minimization
# ---------------------------------------------------------------------------


class TestRcgminu:
    def _f(self, x, **kw):
        return float(np.dot(x - 3.0, x - 3.0))

    def _g(self, x, **kw):
        return 2.0 * (x - 3.0)

    def test_minimizes_quadratic(self):
        x0 = np.zeros(5)
        result = rcgminu(x0, self._f, self._g)
        np.testing.assert_allclose(result["par"], np.full(5, 3.0), atol=1e-4)
        assert result["convergence"] == 0

    def test_returns_required_keys(self):
        result = rcgminu(np.zeros(3), self._f, self._g)
        assert {"par", "value", "counts", "convergence", "message"} <= result.keys()

    def test_already_at_minimum(self):
        x_opt = np.full(5, 3.0)
        result = rcgminu(x_opt, self._f, self._g)
        assert result["convergence"] == 0
        np.testing.assert_allclose(result["value"], 0.0, atol=1e-8)


# ---------------------------------------------------------------------------
# log_posterior_gamma / grad
# ---------------------------------------------------------------------------


class TestLogPosteriorGamma:
    def _make_data(self, rng: np.random.Generator, G: int = 20, T: int = 3):
        phi = rng.dirichlet(np.ones(G))
        Z_gt_t = rng.poisson(50, size=G).astype(float)
        Z_t_t = float(Z_gt_t.sum())
        prior_num = -0.5  # sigma=1
        return phi, Z_gt_t, Z_t_t, prior_num

    def test_returns_finite_scalar(self):
        rng = np.random.default_rng(0)
        phi, Z, Zt, pn = self._make_data(rng)
        gamma = np.zeros(len(phi))
        val = log_posterior_gamma(gamma, phi, np.log(phi), Z, Zt, pn)
        assert np.isfinite(val)

    def test_gradient_finite(self):
        rng = np.random.default_rng(1)
        phi, Z, Zt, pn = self._make_data(rng)
        gamma = rng.normal(size=len(phi)) * 0.1
        grad = log_posterior_gamma_grad(gamma, phi, np.log(phi), Z, Zt, pn)
        assert np.all(np.isfinite(grad))
        assert grad.shape == gamma.shape

    def test_numerical_gradient(self):
        """Finite-difference check for log_posterior_gamma gradient."""
        rng = np.random.default_rng(2)
        phi, Z, Zt, pn = self._make_data(rng)
        gamma = rng.normal(size=len(phi)) * 0.5
        eps = 1e-5
        G = len(gamma)
        fd_grad = np.zeros(G)
        for i in range(G):
            gp = gamma.copy()
            gp[i] += eps
            gm = gamma.copy()
            gm[i] -= eps
            fd_grad[i] = (
                log_posterior_gamma(gp, phi, np.log(phi), Z, Zt, pn)
                - log_posterior_gamma(gm, phi, np.log(phi), Z, Zt, pn)
            ) / (2 * eps)
        analytical = log_posterior_gamma_grad(gamma, phi, np.log(phi), Z, Zt, pn)
        np.testing.assert_allclose(analytical, fd_grad, rtol=1e-4)


# ---------------------------------------------------------------------------
# log_mle_gamma / grad
# ---------------------------------------------------------------------------


class TestLogMleGamma:
    def _make_data(self, rng, G=15, T=3):
        phi = np.vstack([rng.dirichlet(np.ones(G)) for _ in range(T)])
        Z_gt = rng.poisson(30, size=(G, T)).astype(float)
        return phi, Z_gt

    def test_returns_finite_scalar(self):
        rng = np.random.default_rng(3)
        phi, Z_gt = self._make_data(rng)
        gamma = np.zeros(phi.shape[1])
        val = log_mle_gamma(gamma, phi.T, np.log(phi).T, Z_gt.T, Z_gt.sum(axis=0))
        assert np.isfinite(val)

    def test_numerical_gradient(self):
        rng = np.random.default_rng(4)
        phi, Z_gt = self._make_data(rng)
        gamma = rng.normal(size=phi.shape[1]) * 0.3
        phi_T = phi.T
        phi_log_T = np.log(phi).T
        Z_tg = Z_gt.T
        Z_t = Z_gt.sum(axis=0)
        eps = 1e-5
        G = len(gamma)
        fd_grad = np.zeros(G)
        for i in range(G):
            gp = gamma.copy()
            gp[i] += eps
            gm = gamma.copy()
            gm[i] -= eps
            fd_grad[i] = (
                log_mle_gamma(gp, phi_T, phi_log_T, Z_tg, Z_t)
                - log_mle_gamma(gm, phi_T, phi_log_T, Z_tg, Z_t)
            ) / (2 * eps)
        analytical = log_mle_gamma_grad(gamma, phi_T, phi_log_T, Z_tg, Z_t)
        np.testing.assert_allclose(analytical, fd_grad, rtol=1e-4)


# ---------------------------------------------------------------------------
# optimize_psi (MAP)
# ---------------------------------------------------------------------------


class TestOptimizePsi:
    def _make_problem(self, rng, T=3, G=20, depth=2000):
        phi = np.vstack([rng.dirichlet(np.ones(G)) for _ in range(T)])
        theta = rng.dirichlet(np.ones(T))
        mean_expr = theta @ phi  # (G,)
        X = rng.poisson(mean_expr * depth)
        Z_gt = np.outer(X, theta).astype(float)  # (G, T) approx
        return phi, Z_gt

    def test_psi_rows_sum_to_one(self):
        rng = np.random.default_rng(5)
        phi, Z_gt = self._make_problem(rng)
        ctrl = dict(sigma=2.0, optimizer="MAP", n_jobs=1)
        psi, val = optimize_psi(phi, Z_gt, prior_num=-0.125, optimization_options=ctrl)
        np.testing.assert_allclose(psi.sum(axis=1), np.ones(phi.shape[0]), atol=1e-10)

    def test_psi_shape_matches_phi(self):
        rng = np.random.default_rng(6)
        phi, Z_gt = self._make_problem(rng)
        ctrl = dict(sigma=2.0, n_jobs=1)
        psi, _ = optimize_psi(phi, Z_gt, prior_num=-0.125, optimization_options=ctrl)
        assert psi.shape == phi.shape

    def test_objective_finite(self):
        rng = np.random.default_rng(7)
        phi, Z_gt = self._make_problem(rng)
        ctrl = dict(sigma=2.0, n_jobs=1)
        _, val = optimize_psi(phi, Z_gt, prior_num=-0.125, optimization_options=ctrl)
        assert np.isfinite(val)

    def test_numba_path_matches_trace_forced_generic_path(self):
        """optimize_psi's two dispatch paths -- the batched numba kernel
        (trace=0, the default) and the generic rcgminu + joblib path (any
        nonzero trace, used for verbose debugging) -- must agree exactly,
        since they solve the identical MAP objective."""
        rng = np.random.default_rng(10)
        phi, Z_gt = self._make_problem(rng, T=4, G=30)
        ctrl_numba = dict(sigma=2.0, optimizer="MAP", n_jobs=1)
        ctrl_generic = dict(sigma=2.0, optimizer="MAP", n_jobs=1, trace=1)

        psi_numba, val_numba = optimize_psi(
            phi, Z_gt, prior_num=-0.125, optimization_options=ctrl_numba
        )
        psi_generic, val_generic = optimize_psi(
            phi, Z_gt, prior_num=-0.125, optimization_options=ctrl_generic
        )

        np.testing.assert_allclose(psi_numba, psi_generic, atol=1e-8, rtol=1e-6)
        np.testing.assert_allclose(val_numba, val_generic, atol=1e-6, rtol=1e-6)

    def test_numba_path_used_by_default(self, monkeypatch):
        rng = np.random.default_rng(13)
        phi, Z_gt = self._make_problem(rng)
        ctrl = dict(sigma=2.0, n_jobs=1)

        called = {"numba": False}
        original = map_optim_mod._optimize_psi_batch_nb

        def _spy(*args, **kwargs):
            called["numba"] = True
            return original(*args, **kwargs)

        monkeypatch.setattr(map_optim_mod, "_optimize_psi_batch_nb", _spy)
        optimize_psi(phi, Z_gt, prior_num=-0.125, optimization_options=ctrl)
        assert called["numba"]

    def test_trace_forces_python_fallback(self, monkeypatch):
        rng = np.random.default_rng(14)
        phi, Z_gt = self._make_problem(rng)
        ctrl = dict(sigma=2.0, trace=1, n_jobs=1)

        called = {"numba": False}
        monkeypatch.setattr(
            map_optim_mod,
            "_optimize_psi_batch_nb",
            lambda *a, **k: called.__setitem__("numba", True),
        )
        optimize_psi(phi, Z_gt, prior_num=-0.125, optimization_options=ctrl)
        assert not called["numba"]


# ---------------------------------------------------------------------------
# _rcgminu_map_nb — numba CG core vs. the generic rcgminu + MAP objective
# ---------------------------------------------------------------------------


class TestRcgminuMapNumba:
    def _make_data(self, rng: np.random.Generator, G: int = 25):
        phi_t = rng.dirichlet(np.ones(G))
        Z_gt_t = rng.poisson(50, size=G).astype(float)
        Z_t_t = float(Z_gt_t.sum())
        prior_num = -0.5
        return phi_t, Z_gt_t, Z_t_t, prior_num

    def _run_both(self, phi_t, Z_gt_t, Z_t_t, prior_num, G):
        phi_t_log = np.log(phi_t)
        ctrl = {"maxit": 500, "trace": 0, "tol": 0.0, "maxNA": 500}
        ref = rcgminu(
            par=np.zeros(G),
            fn=log_posterior_gamma,
            gr=log_posterior_gamma_grad,
            control=ctrl,
            phi_t=phi_t,
            phi_t_log=phi_t_log,
            Z_gt_t=Z_gt_t,
            Z_t_t=Z_t_t,
            prior_num=prior_num,
        )
        par, value, ifn, ig, convergence = _rcgminu_map_nb(
            phi_t,
            phi_t_log,
            Z_gt_t,
            Z_t_t,
            prior_num,
            500,
            0.0,
            500,
            _FLOAT64_EPS,
            _FLOAT64_MAX,
        )
        return ref, (par, value, ifn, ig, convergence)

    def test_matches_generic_rcgminu_at_random_start(self):
        rng = np.random.default_rng(11)
        phi_t, Z_gt_t, Z_t_t, prior_num = self._make_data(rng)
        G = len(phi_t)
        ref, (par, value, ifn, ig, convergence) = self._run_both(phi_t, Z_gt_t, Z_t_t, prior_num, G)
        # atol reflects benign floating-point reduction-order drift (numba's
        # np.sum/np.dot vs. NumPy's pairwise summation) compounding over ~500
        # sequential, branch-sensitive CG iterations — not a control-flow
        # divergence. Iteration counts and convergence code (exact algorithmic
        # path) and the objective value (much less sensitive than the raw
        # parameter vector) are checked tightly; only `par` gets a loose atol.
        assert ifn == ref["counts"][0]
        assert ig == ref["counts"][1]
        assert convergence == ref["convergence"]
        np.testing.assert_allclose(value, ref["value"], atol=1e-8, rtol=1e-10)
        np.testing.assert_allclose(par, ref["par"], atol=1e-6)

    def test_matches_generic_rcgminu_low_depth(self):
        """Sparser Z_gt_t exercises the NaN-free but low-count regime."""
        rng = np.random.default_rng(12)
        G = 18
        phi_t = rng.dirichlet(np.ones(G))
        Z_gt_t = rng.poisson(1, size=G).astype(float)
        Z_t_t = float(Z_gt_t.sum())
        prior_num = -0.125
        ref, (par, value, ifn, ig, convergence) = self._run_both(phi_t, Z_gt_t, Z_t_t, prior_num, G)
        assert ifn == ref["counts"][0]
        assert ig == ref["counts"][1]
        np.testing.assert_allclose(value, ref["value"], atol=1e-8, rtol=1e-10)
        np.testing.assert_allclose(par, ref["par"], atol=1e-6)


# ---------------------------------------------------------------------------
# optimize_psi_one_gamma (MLE)
# ---------------------------------------------------------------------------


class TestOptimizePsiOneGamma:
    def _make_problem(self, rng, T=3, G=20, depth=2000):
        phi = np.vstack([rng.dirichlet(np.ones(G)) for _ in range(T)])
        theta = rng.dirichlet(np.ones(T))
        X = rng.poisson(theta @ phi * depth)
        Z_gt = np.outer(X, theta).astype(float)
        return phi, Z_gt

    def test_psi_rows_sum_to_one(self):
        rng = np.random.default_rng(8)
        phi, Z_gt = self._make_problem(rng)
        ctrl = dict(optimizer="MLE", n_jobs=1)
        psi, val, gamma = optimize_psi_one_gamma(phi, Z_gt, ctrl)
        np.testing.assert_allclose(psi.sum(axis=1), np.ones(phi.shape[0]), atol=1e-10)

    def test_gamma_shape(self):
        rng = np.random.default_rng(9)
        phi, Z_gt = self._make_problem(rng)
        ctrl = dict(n_jobs=1)
        psi, val, gamma = optimize_psi_one_gamma(phi, Z_gt, ctrl)
        assert gamma.shape == (phi.shape[1],)

    def test_numba_path_matches_trace_forced_generic_path(self):
        rng = np.random.default_rng(15)
        phi, Z_gt = self._make_problem(rng, T=4, G=30)
        psi_nb, val_nb, gamma_nb = optimize_psi_one_gamma(
            phi, Z_gt, dict(optimizer="MLE", n_jobs=1, trace=0)
        )
        psi_py, val_py, gamma_py = optimize_psi_one_gamma(
            phi, Z_gt, dict(optimizer="MLE", n_jobs=1, trace=1)
        )
        np.testing.assert_allclose(psi_nb, psi_py, atol=1e-8, rtol=1e-6)
        np.testing.assert_allclose(val_nb, val_py, atol=1e-6, rtol=1e-6)
        np.testing.assert_allclose(gamma_nb, gamma_py, atol=1e-6, rtol=1e-5)


class TestSimdExpHelper:
    def test_exp_nonpos_accuracy_and_underflow(self):
        import numba

        from scprism.optimization._kernels import _exp_nonpos_f64

        @numba.njit
        def _eval(xs: np.ndarray) -> np.ndarray:
            out = np.empty_like(xs)
            for i in range(xs.shape[0]):
                out[i] = _exp_nonpos_f64(xs[i])
            return out

        xs = np.linspace(-707.5, 0.0, 10_000)
        got = _eval(xs)
        ref = np.exp(xs)
        np.testing.assert_allclose(got, ref, rtol=1e-14, atol=0.0)
        assert _eval(np.array([-708.0, -1000.0, -1e6])).tolist() == [0.0, 0.0, 0.0]


# ---------------------------------------------------------------------------
# get_mle_psi_mal
# ---------------------------------------------------------------------------


class TestGetMlePsiMal:
    def test_rows_sum_to_one(self):
        rng = np.random.default_rng(10)
        Z_ng_mal = rng.poisson(50, size=(5, 30)).astype(float)
        psi = get_mle_psi_mal(Z_ng_mal, pseudo_min=1e-8)
        np.testing.assert_allclose(psi.sum(axis=1), np.ones(5), atol=1e-10)

    def test_no_zeros_with_pseudomin(self):
        Z_ng_mal = np.zeros((3, 10))
        Z_ng_mal[:, 0] = 1.0
        psi = get_mle_psi_mal(Z_ng_mal, pseudo_min=1e-8)
        assert np.all(psi > 0)


# ---------------------------------------------------------------------------
# update_reference integration
# ---------------------------------------------------------------------------


class TestUpdateReference:
    def _make_prism(self, rng, N=4, T=3, G=20, depth=1000):
        phi_arr = np.vstack([rng.dirichlet(np.ones(G)) for _ in range(T)])
        theta = rng.dirichlet(np.ones(T), size=N)
        X = rng.poisson(theta @ phi_arr * depth)
        Z = np.einsum("ng,nt->ngt", X, theta)
        cell_names = ("T1", "T2", "T3")
        gene_names = tuple(f"g{i}" for i in range(G))
        map_ = {"T1": ("T1",), "T2": ("T2",), "T3": ("T3",)}
        phi_ref = RefPhi(phi=phi_arr, cell_names=cell_names, gene_names=gene_names, pseudo_min=1e-8)
        return phi_ref, Z, cell_names, map_

    def test_no_key_returns_refphi(self):
        rng = np.random.default_rng(11)
        phi_ref, Z, names, map_ = self._make_prism(rng)
        ctrl = dict(sigma=2.0, optimizer="MAP", n_jobs=1)
        result = update_reference(Z, phi_ref, map_, key=None, optimization_options=ctrl)
        assert isinstance(result, RefPhi)
        np.testing.assert_allclose(
            result.phi.sum(axis=1), np.ones(phi_ref.phi.shape[0]), atol=1e-10
        )

    def test_with_key_returns_reftumor(self):
        from scprism.types import RefTumor

        rng = np.random.default_rng(12)
        phi_ref, Z, names, map_ = self._make_prism(rng)
        ctrl = dict(sigma=2.0, optimizer="MAP", n_jobs=1)
        result = update_reference(
            Z,
            phi_ref,
            map_,
            key="T1",
            optimization_options=ctrl,
            sample_names=tuple(f"s{n}" for n in range(Z.shape[0])),
        )
        assert isinstance(result, RefTumor)
        assert result.psi_env.shape == (2, phi_ref.phi.shape[1])
        assert result.psi_mal.shape == (Z.shape[0], phi_ref.phi.shape[1])

    def test_mle_optimizer(self):
        rng = np.random.default_rng(13)
        phi_ref, Z, names, map_ = self._make_prism(rng)
        ctrl = dict(sigma=2.0, optimizer="MLE", n_jobs=1)
        result = update_reference(Z, phi_ref, map_, key=None, optimization_options=ctrl)
        assert isinstance(result, RefPhi)
        np.testing.assert_allclose(
            result.phi.sum(axis=1), np.ones(phi_ref.phi.shape[0]), atol=1e-10
        )
