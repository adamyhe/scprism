from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import scprism.embedding as embedding_mod
from scprism.embedding import learn_embedding, learn_embedding_nmf
from scprism.sampler.numpy_backend import NumpyGibbsBackend
from scprism.types import JointPost, NMFControl, Prism, RefPhi, RefTumor, SCPrism, ThetaPost

# pyproject registers an ``embedding`` marker, but until this line nothing carried
# it -- so ``pytest -m embedding`` collected zero tests and reported success. Same
# silent class as the Triton gate no fixture ever reached.
pytestmark = pytest.mark.embedding

try:
    import torch  # noqa: F401

    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False

torch_only = pytest.mark.skipif(not _TORCH_AVAILABLE, reason="torch not installed")


def _dirichlet_rows(seed: int, rows: int, cols: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.dirichlet(np.ones(cols), size=rows)


def _make_tumor_result() -> tuple[SCPrism, np.ndarray, np.ndarray]:
    gene_names = tuple(f"g{i}" for i in range(12))
    sample_names = tuple(f"s{i}" for i in range(5))
    eta_true = _dirichlet_rows(1, 2, len(gene_names))
    psi_env = _dirichlet_rows(2, 2, len(gene_names))
    theta_env = np.array(
        [
            [0.20, 0.25],
            [0.15, 0.30],
            [0.25, 0.20],
            [0.10, 0.25],
            [0.30, 0.15],
        ]
    )
    omega_within = np.array(
        [
            [0.80, 0.20],
            [0.35, 0.65],
            [0.55, 0.45],
            [0.20, 0.80],
            [0.65, 0.35],
        ]
    )
    tumor_mass = 1.0 - theta_env.sum(axis=1)
    omega = omega_within * tumor_mass[:, np.newaxis]
    theta = np.hstack([omega.sum(axis=1, keepdims=True), theta_env])
    phi_hat = np.vstack([eta_true, psi_env])
    theta_program = np.hstack([omega, theta_env])
    mixture = np.round(theta_program @ phi_hat * 1000.0).astype(float)

    phi_ct = RefPhi(
        phi=np.vstack([eta_true.mean(axis=0), psi_env]),
        cell_names=("tumor", "env-a", "env-b"),
        gene_names=gene_names,
        pseudo_min=1e-8,
    )
    prism = Prism(
        phi_cell_state=phi_ct,
        phi_cell_type=phi_ct,
        map={"tumor": ("tumor",), "env-a": ("env-a",), "env-b": ("env-b",)},
        key="tumor",
        mixture=mixture,
        sample_names=sample_names,
    )
    jp = JointPost(
        Z=np.zeros((len(sample_names), len(gene_names), 3)),
        theta=theta,
        theta_cv=np.zeros_like(theta),
        constant=0.0,
        sample_names=sample_names,
        gene_names=gene_names,
        cell_names=("tumor", "env-a", "env-b"),
    )
    theta_f = ThetaPost(
        theta=theta,
        theta_cv=np.zeros_like(theta),
        sample_names=sample_names,
        cell_names=("tumor", "env-a", "env-b"),
    )
    reference = RefTumor(
        psi_mal=omega_within @ eta_true,
        psi_env=psi_env,
        key="tumor",
        sample_names=sample_names,
        cell_names=("env-a", "env-b"),
        gene_names=gene_names,
        pseudo_min=1e-8,
    )
    scp = SCPrism(
        prism=prism,
        posterior_initial_cell_state=jp,
        posterior_initial_cell_type=jp,
        reference_update=reference,
        posterior_theta_f=theta_f,
        control_param={
            "inference_options": dict(chain_length=30, burn_in=10, thinning=2, alpha=1.0, seed=7),
            "optimization_options": dict(max_iter=20, sigma=2.0),
            "method_requested": "bayesprism",
            "backend_requested": "numpy",
        },
    )
    return scp, eta_true, theta_env


def test_rejects_non_tumor_result():
    scp, _, _ = _make_tumor_result()
    scp.reference_update = scp.prism.phi_cell_type
    with pytest.raises(ValueError, match="RefTumor"):
        learn_embedding(scp, eta_prior=np.ones((2, len(scp.prism.gene_names))))


def test_rejects_missing_final_theta():
    scp, _, _ = _make_tumor_result()
    scp.posterior_theta_f = None
    with pytest.raises(ValueError, match="final theta"):
        learn_embedding(scp, eta_prior=np.ones((2, len(scp.prism.gene_names))))


def test_nmf_control_validates_solver_and_batch_size():
    with pytest.raises(ValueError, match="solver"):
        NMFControl(solver="unknown")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="batch_size"):
        NMFControl(batch_size=0)


def test_nmf_initialization_supports_minibatch_and_skips_redundant_runs(monkeypatch):
    scp, _, _ = _make_tumor_result()
    calls: list[tuple[str, dict[str, object]]] = []

    class FakeNMF:
        kind = "full"

        def __init__(self, **kwargs):
            calls.append((self.kind, kwargs))
            self.n_components = int(kwargs["n_components"])
            self.reconstruction_err_ = float(kwargs["random_state"] or 0)

        def fit_transform(self, X):
            return np.ones((X.shape[0], self.n_components))

    class FakeMiniBatchNMF(FakeNMF):
        kind = "minibatch"

    monkeypatch.setattr(embedding_mod, "NMF", FakeNMF)
    monkeypatch.setattr(embedding_mod, "MiniBatchNMF", FakeMiniBatchNMF)
    monkeypatch.setattr(
        embedding_mod,
        "learn_embedding",
        lambda **kwargs: kwargs["eta_prior"],
    )

    learn_embedding_nmf(
        scp,
        n_programs=2,
        nmf_control=NMFControl(nrun=4, init="nndsvda"),
    )
    assert len(calls) == 1
    assert calls[0][0] == "full"

    calls.clear()
    learn_embedding_nmf(
        scp,
        n_programs=2,
        nmf_control=NMFControl(nrun=2, init="random", solver="minibatch", batch_size=3),
    )
    assert len(calls) == 2
    assert all(kind == "minibatch" for kind, _ in calls)
    assert all(kwargs["batch_size"] == 3 for _, kwargs in calls)


def test_dataframe_eta_prior_preserves_program_names_and_normalizes():
    scp, eta_true, _ = _make_tumor_result()
    eta_df = pd.DataFrame(
        eta_true[:, ::-1],
        index=["p-a", "p-b"],
        columns=list(reversed(scp.prism.gene_names)),
    )
    res = learn_embedding(
        scp,
        eta_prior=eta_df,
        cycle=1,
        inference_options=dict(chain_length=16, burn_in=8, thinning=2, alpha=1.0, seed=3),
        optimization_options=dict(max_iter=5),
        method="bayesprism",
        backend="numpy",
    )
    assert res.program_names == ("p-a", "p-b")
    np.testing.assert_allclose(res.eta_prior.sum(axis=1), 1.0)
    assert np.all(res.eta_prior > 0)


def test_conditional_gibbs_keeps_fixed_theta_and_free_mass():
    scp, eta_true, theta_env = _make_tumor_result()
    reference = scp.reference_update
    assert isinstance(reference, RefTumor)
    phi = np.vstack([eta_true, reference.psi_env])
    fixed = np.zeros(phi.shape[0])
    fixed[2:] = theta_env[0]
    mask = np.array([False, False, True, True])
    result = NumpyGibbsBackend().sample_joint_conditional(
        scp.prism.mixture[0],
        phi,
        dict(chain_length=40, burn_in=20, thinning=2, alpha=1.0, seed=11),
        fixed,
        mask,
    )
    np.testing.assert_allclose(result.theta[2:], theta_env[0])
    np.testing.assert_allclose(result.theta[:2].sum(), 1.0 - theta_env[0].sum())
    np.testing.assert_allclose(result.Z.sum(axis=1), scp.prism.mixture[0])


def test_conditional_poisson_keeps_theta_constraints_without_exact_z_constraint():
    scp, eta_true, theta_env = _make_tumor_result()
    reference = scp.reference_update
    assert isinstance(reference, RefTumor)
    phi = np.vstack([eta_true, reference.psi_env])
    fixed = np.zeros(phi.shape[0])
    fixed[2:] = theta_env[0]
    mask = np.array([False, False, True, True])
    result = NumpyGibbsBackend().sample_joint_conditional(
        scp.prism.mixture[0],
        phi,
        dict(
            chain_length=40,
            burn_in=20,
            thinning=2,
            alpha=1.0,
            seed=11,
            allocation_sampler="poisson",
        ),
        fixed,
        mask,
    )
    np.testing.assert_allclose(result.theta[2:], theta_env[0])
    np.testing.assert_allclose(result.theta[:2].sum(), 1.0 - theta_env[0].sum())
    assert np.isfinite(result.Z).all()


def test_one_em_cycle_returns_finite_outputs_and_elbo():
    scp, eta_true, _ = _make_tumor_result()
    res = learn_embedding(
        scp,
        eta_prior=eta_true,
        cycle=1,
        method="gibbs",
        inference_options=dict(chain_length=16, burn_in=8, thinning=2, alpha=1.0, seed=5),
        optimization_options=dict(max_iter=5),
        compute_elbo=True,
    )
    assert res.eta.shape == eta_true.shape
    assert res.omega.shape == (len(scp.prism.sample_names), eta_true.shape[0])
    assert np.isfinite(res.eta).all()
    assert np.isfinite(res.omega).all()
    assert res.elbo is not None and res.elbo.shape == (1,)
    tumor_mass = 1.0 - scp.posterior_theta_f.theta[:, 1:].sum(axis=1)  # type: ignore[union-attr]
    np.testing.assert_allclose(res.omega.sum(axis=1), tumor_mass, atol=0.1)
    assert res.control_param["method_requested"] == "gibbs"
    assert res.control_param["method_used"] == "gibbs"
    assert res.control_param["inference_options"]["chain_length"] == 16
    assert res.control_param["optimization_options"]["max_iter"] == 5


def test_embedding_defaults_to_fixed_point_even_on_gibbs_result():
    scp, eta_true, _ = _make_tumor_result()
    res = learn_embedding(scp, eta_prior=eta_true, cycle=1)

    assert res.control_param["method_requested"] == "fixed_point"
    assert res.control_param["method_used"] == "fixed_point"
    assert "max_iter" in res.control_param["inference_options"]
    assert "chain_length" not in res.control_param["inference_options"]
    assert res.control_param["optimization_options"]["max_iter"] == 20


def test_embedding_gibbs_reuses_stored_gibbs_options_and_accepts_bayesprism_alias():
    scp, eta_true, _ = _make_tumor_result()
    for alias in ("gibbs", "bayesprism"):
        res = learn_embedding(scp, eta_prior=eta_true, cycle=1, method=alias)
        assert res.control_param["method_requested"] == "gibbs"
        assert res.control_param["method_used"] == "gibbs"
        assert res.control_param["inference_options"]["chain_length"] == 30
        assert res.control_param["optimization_options"]["max_iter"] == 20


def test_embedding_rejects_instaprism_method_alias():
    scp, eta_true, _ = _make_tumor_result()
    with pytest.raises(ValueError, match="fixed_point"):
        learn_embedding(scp, eta_prior=eta_true, cycle=1, method="instaprism")


def test_embedding_reuses_stored_deterministic_backend_and_options():
    scp, eta_true, _ = _make_tumor_result()
    scp.control_param["method_requested"] = "instaprism"
    scp.control_param["method_used"] = "instaprism"
    scp.control_param["backend_requested"] = "numpy"
    scp.control_param["inference_options"] = {
        "max_iter": 12,
        "tol": 1e-6,
        "alpha": 1.0,
    }

    res = learn_embedding(scp, eta_prior=eta_true, cycle=1)

    assert res.control_param["method_requested"] == "fixed_point"
    assert res.control_param["method_used"] == "fixed_point"
    assert res.control_param["backend_requested"] == "numpy"
    assert res.control_param["inference_options"]["max_iter"] == 12


@pytest.mark.torch
@torch_only
def test_torch_embedding_backends_run_one_cycle():
    scp, eta_true, _ = _make_tumor_result()
    ctrl = dict(chain_length=16, burn_in=8, thinning=2, alpha=1.0, seed=31)
    opt = dict(max_iter=5)

    for method in (
        "gibbs",
        "fixed_point",
    ):
        inference_options = dict(max_iter=16, alpha=1.0) if method == "fixed_point" else ctrl
        res = learn_embedding(
            scp,
            eta_prior=eta_true,
            cycle=1,
            inference_options=inference_options,
            optimization_options=opt,
            method=method,
            backend="torch_cpu",
        )
        assert np.isfinite(res.eta).all()
        assert np.isfinite(res.omega).all()
        tumor_mass = 1.0 - scp.posterior_theta_f.theta[:, 1:].sum(axis=1)  # type: ignore[union-attr]
        np.testing.assert_allclose(res.omega.sum(axis=1), tumor_mass, atol=0.1)


def test_embedding_e_step_keeps_only_the_gene_by_type_sum():
    """The EM loop never reads the ``(N, G, K)`` block, so it must not keep it.

    ``learn_embedding`` consumes exactly ``z_gt()``, ``theta`` and ``constant``;
    the block was allocated once per cycle purely to be summed away, and
    ``last_joint`` held one across cycles. At Visium scale that block is 5.8 GB.
    """
    import numpy as np

    from scprism.embedding import _run_embedding_e_step
    from scprism.sampler.instaprism_backend import InstaPrismBackend

    rng = np.random.default_rng(910)
    N, G, K_prog, K_env = 5, 30, 2, 3
    X = rng.poisson(80.0, (N, G)).astype(float)
    eta = rng.gamma(2.0, 1.0, (K_prog, G))
    psi_env = rng.gamma(2.0, 1.0, (K_env, G))
    psi_env /= psi_env.sum(axis=1, keepdims=True)
    K = K_prog + K_env
    theta_fixed = np.zeros((N, K))
    theta_fixed[:, K_prog:] = 0.1
    fixed_mask = np.zeros(K, dtype=bool)
    fixed_mask[K_prog:] = True

    post = _run_embedding_e_step(
        X=X,
        eta=eta,
        psi_env=psi_env,
        theta_fixed=theta_fixed,
        fixed_mask=fixed_mask,
        sample_names=tuple(f"s{i}" for i in range(N)),
        gene_names=tuple(f"g{i}" for i in range(G)),
        program_names=tuple(f"p{i}" for i in range(K_prog)),
        env_cell_names=tuple(f"e{i}" for i in range(K_env)),
        inference_options=dict(max_iter=20, tol=0.0, alpha=1e-8),
        backend=InstaPrismBackend(),
        n_jobs=1,
        progress=False,
    )
    assert post.Z is None, "the (N, G, K) block must not be retained"
    assert post.Z_gt is not None
    assert post.Z_gt.shape == (G, K)
    # And the accessor the loop actually uses still works.
    np.testing.assert_array_equal(post.z_gt(), post.Z_gt)


def test_embedding_omega_cv_fixed_point_vs_gibbs():
    rng = np.random.default_rng(42)
    N, G = 12, 200
    eta_true = rng.dirichlet(np.full(G, 0.3), size=2)
    psi_env = rng.dirichlet(np.full(G, 0.3), size=2)
    theta_env = rng.uniform(0.1, 0.25, size=(N, 2))
    tau = 1.0 - theta_env.sum(axis=1, keepdims=True)
    omega_within = rng.dirichlet([1.5, 1.5], size=N)
    omega_true = omega_within * tau
    mixture = rng.poisson(
        np.hstack([omega_true, theta_env]) @ np.vstack([eta_true, psi_env]) * 50000.0
    ).astype(float)
    gene_names = tuple(f"g{i}" for i in range(G))
    sample_names = tuple(f"s{i}" for i in range(N))
    phi_ct = RefPhi(
        phi=np.vstack([eta_true.mean(axis=0), psi_env]),
        cell_names=("tumor", "env-a", "env-b"),
        gene_names=gene_names,
        pseudo_min=1e-8,
    )
    prism = Prism(
        phi_cell_state=phi_ct,
        phi_cell_type=phi_ct,
        map={"tumor": ("tumor",), "env-a": ("env-a",), "env-b": ("env-b",)},
        key="tumor",
        mixture=mixture,
        sample_names=sample_names,
    )
    theta = np.hstack([tau, theta_env])
    jp = JointPost(
        Z=np.zeros((N, G, 3)),
        theta=theta,
        theta_cv=np.zeros_like(theta),
        constant=0.0,
        sample_names=sample_names,
        gene_names=gene_names,
        cell_names=("tumor", "env-a", "env-b"),
    )
    tf = ThetaPost(
        theta=theta,
        theta_cv=np.zeros_like(theta),
        sample_names=sample_names,
        cell_names=("tumor", "env-a", "env-b"),
    )
    ref = RefTumor(
        psi_mal=omega_within @ eta_true,
        psi_env=psi_env,
        key="tumor",
        sample_names=sample_names,
        cell_names=("env-a", "env-b"),
        gene_names=gene_names,
        pseudo_min=1e-8,
    )
    scp = SCPrism(
        prism=prism,
        posterior_initial_cell_state=jp,
        posterior_initial_cell_type=jp,
        reference_update=ref,
        posterior_theta_f=tf,
        control_param={},
    )
    opt = dict(max_iter=50)
    gibbs_opts = dict(chain_length=600, burn_in=200, thinning=2, alpha=1e-8, seed=11)

    res_fp = learn_embedding(
        scp,
        eta_prior=eta_true,
        cycle=5,
        method="fixed_point",
        backend="numpy",
        inference_options=dict(max_iter=100),
        optimization_options=opt,
    )
    assert res_fp.omega_cv is None
    assert res_fp.control_param["compute_cv"] is False

    res_fp_cv = learn_embedding(
        scp,
        eta_prior=eta_true,
        cycle=5,
        method="fixed_point",
        backend="numpy",
        inference_options=dict(max_iter=100),
        optimization_options=opt,
        compute_cv=True,
        cv_inference_options=gibbs_opts,
    )
    assert res_fp_cv.omega_cv is not None
    assert res_fp_cv.omega_cv.shape == res_fp_cv.omega.shape
    assert np.isfinite(res_fp_cv.omega_cv).all()
    assert (res_fp_cv.omega_cv >= 0.0).all()
    assert res_fp_cv.control_param["compute_cv"] is True
    assert res_fp_cv.control_param["cv_backend_used"] == "NumpyGibbsBackend"
    # Adding compute_cv=True leaves the fixed-point eta/omega untouched.
    np.testing.assert_allclose(res_fp_cv.eta, res_fp.eta)
    np.testing.assert_allclose(res_fp_cv.omega, res_fp.omega)

    res_gibbs = learn_embedding(
        scp,
        eta_prior=eta_true,
        cycle=5,
        method="gibbs",
        backend="numpy",
        inference_options=gibbs_opts,
        optimization_options=opt,
    )
    assert res_gibbs.omega_cv is not None
    assert res_gibbs.omega_cv.shape == res_gibbs.omega.shape
    assert np.isfinite(res_gibbs.omega_cv).all()
    assert res_gibbs.control_param["compute_cv"] is True
    # Posterior CVs from fixed-point + single post-convergence Gibbs pass match full Gibbs EM.
    np.testing.assert_allclose(res_fp_cv.omega_cv, res_gibbs.omega_cv, rtol=0.25, atol=0.01)


def test_embedding_nmf_forwards_compute_cv():
    scp, _, _ = _make_tumor_result()
    res = learn_embedding_nmf(
        scp,
        n_programs=2,
        cycle=2,
        method="fixed_point",
        backend="numpy",
        nmf_control=NMFControl(nrun=1, seed=0, max_iter=50),
        inference_options=dict(max_iter=20),
        optimization_options=dict(max_iter=15),
        compute_cv=True,
        cv_inference_options=dict(chain_length=30, burn_in=10, thinning=2, seed=5),
    )
    assert res.omega_cv is not None
    assert res.omega_cv.shape == res.omega.shape
    assert not np.isinf(res.omega_cv).any()
    assert np.isfinite(res.omega_cv[1:]).all()
    assert res.control_param["compute_cv"] is True


@pytest.mark.torch
@torch_only
def test_torch_embedding_compute_cv_uses_torch_gibbs():
    scp, eta_true, _ = _make_tumor_result()
    res = learn_embedding(
        scp,
        eta_prior=eta_true,
        cycle=2,
        method="fixed_point",
        backend="torch_cpu",
        inference_options=dict(max_iter=20),
        optimization_options=dict(max_iter=10),
        compute_cv=True,
        cv_inference_options=dict(chain_length=20, burn_in=8, thinning=2, seed=9),
    )
    assert res.omega_cv is not None
    assert res.omega_cv.shape == res.omega.shape
    assert np.isfinite(res.omega_cv).all()
    assert res.control_param["cv_backend_used"] == "TorchGibbsBackend"


def test_embedding_does_not_leak_torch_chunk_size_into_numpy_backend():
    scp, eta_true, _ = _make_tumor_result()
    scp.control_param = {
        "method_requested": "instaprism",
        "method_used": "instaprism",
        "backend_requested": "torch_cuda",
        "backend_used": "TorchInstaPrismBackend",
        "inference_options": dict(max_iter=20, tol=0.0, alpha=1e-8, chunk_size=None),
        "optimization_options": dict(max_iter=10, sigma=2.0),
    }
    res = learn_embedding(
        scp,
        eta_prior=eta_true,
        cycle=1,
        method="fixed_point",
        backend="numpy",
    )
    assert res.control_param["backend_used"] == "InstaPrismBackend"
    assert "chunk_size" not in res.control_param["inference_options"]
