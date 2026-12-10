"""BayesPrism tumor embedding equivalence fixtures and Python-vs-R checks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scprism.embedding import learn_embedding
from scprism.types import JointPost, Prism, RefPhi, RefTumor, SCPrism, ThetaPost

DATA_DIR = Path(__file__).parent / "generated" / "gbm_embedding"
GBM_DIR = Path(__file__).parent / "generated" / "gbm"

pytestmark = pytest.mark.fullequiv


def _require_embedding_generated() -> None:
    if not DATA_DIR.exists():
        pytest.skip(
            "generated embedding fixtures not found; run: "
            "Rscript tests/fixtures/generate_gbm_fixtures.R"
        )


def _require_gbm_and_embedding_generated() -> None:
    _require_embedding_generated()
    required = (
        GBM_DIR / "gbm_mixture.csv.gz",
        GBM_DIR / "gbm_phi_cs.csv.gz",
        GBM_DIR / "gbm_phi_ct.csv.gz",
        GBM_DIR / "gbm_map.csv.gz",
        GBM_DIR / "gbm_key.txt",
        GBM_DIR / "gbm_pseudo_min.txt",
        GBM_DIR / "gbm_psi_mal.csv.gz",
        GBM_DIR / "gbm_psi_env.csv.gz",
        GBM_DIR / "gbm_theta_final.csv.gz",
        GBM_DIR / "gbm_ctrl.csv.gz",
    )
    if not all(p.exists() for p in required):
        pytest.skip(
            "generated GBM deconvolution fixtures not found; run: "
            "Rscript tests/fixtures/generate_gbm_fixtures.R"
        )


def _load_r_scp_and_embedding_fixtures():
    """Reconstruct an SCPrism seeded with R's RefTumor and final theta."""
    mixture_df = pd.read_csv(GBM_DIR / "gbm_mixture.csv.gz", index_col=0)
    phi_cs_df = pd.read_csv(GBM_DIR / "gbm_phi_cs.csv.gz", index_col=0)
    phi_ct_df = pd.read_csv(GBM_DIR / "gbm_phi_ct.csv.gz", index_col=0)
    map_df = pd.read_csv(GBM_DIR / "gbm_map.csv.gz")
    psi_mal_df = pd.read_csv(GBM_DIR / "gbm_psi_mal.csv.gz", index_col=0)
    psi_env_df = pd.read_csv(GBM_DIR / "gbm_psi_env.csv.gz", index_col=0)
    theta_f_df = pd.read_csv(GBM_DIR / "gbm_theta_final.csv.gz", index_col=0)
    ctrl_df = pd.read_csv(GBM_DIR / "gbm_ctrl.csv.gz").iloc[0]
    key = (GBM_DIR / "gbm_key.txt").read_text().strip()
    pseudo_min = float((GBM_DIR / "gbm_pseudo_min.txt").read_text().strip())

    sample_names = tuple(mixture_df.index.astype(str))
    gene_names = tuple(mixture_df.columns.astype(str))
    cs_names = tuple(phi_cs_df.index.astype(str))
    ct_names = tuple(phi_ct_df.index.astype(str))
    env_names = tuple(psi_env_df.index.astype(str))

    map_dict: dict[str, tuple[str, ...]] = {}
    for ct in ct_names:
        states = map_df.loc[map_df["cell_type"] == ct, "cell_state"].astype(str).tolist()
        map_dict[ct] = tuple(states)

    prism = Prism(
        phi_cell_state=RefPhi(
            phi=phi_cs_df.loc[:, list(gene_names)].to_numpy(dtype=np.float64),
            cell_names=cs_names,
            gene_names=gene_names,
            pseudo_min=pseudo_min,
        ),
        phi_cell_type=RefPhi(
            phi=phi_ct_df.loc[:, list(gene_names)].to_numpy(dtype=np.float64),
            cell_names=ct_names,
            gene_names=gene_names,
            pseudo_min=pseudo_min,
        ),
        map=map_dict,
        key=key,
        mixture=mixture_df.to_numpy(dtype=np.float64),
        sample_names=sample_names,
    )
    ref_tumor = RefTumor(
        psi_mal=psi_mal_df.loc[list(sample_names), list(gene_names)].to_numpy(dtype=np.float64),
        psi_env=psi_env_df.loc[:, list(gene_names)].to_numpy(dtype=np.float64),
        key=key,
        sample_names=sample_names,
        cell_names=env_names,
        gene_names=gene_names,
        pseudo_min=pseudo_min,
    )
    theta_f = ThetaPost(
        theta=theta_f_df.loc[list(sample_names)].to_numpy(dtype=np.float64),
        theta_cv=np.zeros_like(theta_f_df.loc[list(sample_names)].to_numpy(dtype=np.float64)),
        sample_names=sample_names,
        cell_names=tuple(theta_f_df.columns.astype(str)),
    )
    dummy_cs = JointPost(
        Z=None,
        theta=np.empty((len(sample_names), len(cs_names)), dtype=np.float64),
        theta_cv=np.empty((len(sample_names), len(cs_names)), dtype=np.float64),
        constant=0.0,
        sample_names=sample_names,
        gene_names=gene_names,
        cell_names=cs_names,
    )
    dummy_ct = JointPost(
        Z=None,
        theta=np.empty((len(sample_names), len(ct_names)), dtype=np.float64),
        theta_cv=np.empty((len(sample_names), len(ct_names)), dtype=np.float64),
        constant=0.0,
        sample_names=sample_names,
        gene_names=gene_names,
        cell_names=ct_names,
    )
    gibbs_opts = {
        "chain_length": int(ctrl_df["chain_length"]),
        "burn_in": int(ctrl_df["burn_in"]),
        "thinning": int(ctrl_df["thinning"]),
        "seed": int(ctrl_df["seed"]),
        "alpha": float(ctrl_df["alpha"]),
    }
    opt_opts = {
        "sigma": float(ctrl_df["sigma"]),
        "optimizer": str(ctrl_df["optimizer"]),
    }
    scp = SCPrism(
        prism=prism,
        posterior_initial_cell_state=dummy_cs,
        posterior_initial_cell_type=dummy_ct,
        reference_update=ref_tumor,
        posterior_theta_f=theta_f,
        control_param={
            "inference_options": gibbs_opts,
            "optimization_options": opt_opts,
            "method_requested": "bayesprism",
            "backend_requested": "numpy",
        },
    )

    eta_prior = pd.read_csv(DATA_DIR / "embedding_eta_prior.csv.gz", index_col=0)
    eta_post = pd.read_csv(DATA_DIR / "embedding_eta_post.csv.gz", index_col=0)
    omega = pd.read_csv(DATA_DIR / "embedding_omega.csv.gz", index_col=0)
    elbo = pd.read_csv(DATA_DIR / "embedding_elbo.csv.gz")
    emb_ctrl = pd.read_csv(DATA_DIR / "embedding_ctrl.csv.gz").iloc[0]
    return scp, eta_prior, eta_post, omega, elbo, emb_ctrl, gibbs_opts, opt_opts


def test_embedding_fixture_manifest_is_well_formed():
    _require_embedding_generated()
    manifest = pd.read_csv(DATA_DIR / "manifest.csv")
    assert {
        "embedding_eta_prior.csv.gz",
        "embedding_eta_post.csv.gz",
        "embedding_omega.csv.gz",
        "embedding_elbo.csv.gz",
        "embedding_ctrl.csv.gz",
    } <= set(manifest["artifact"])


def test_embedding_fixture_files_are_well_formed():
    _require_embedding_generated()

    eta_prior = pd.read_csv(DATA_DIR / "embedding_eta_prior.csv.gz", index_col=0)
    eta_post = pd.read_csv(DATA_DIR / "embedding_eta_post.csv.gz", index_col=0)
    omega = pd.read_csv(DATA_DIR / "embedding_omega.csv.gz", index_col=0)
    elbo = pd.read_csv(DATA_DIR / "embedding_elbo.csv.gz")
    ctrl = pd.read_csv(DATA_DIR / "embedding_ctrl.csv.gz").iloc[0]

    assert eta_prior.shape == eta_post.shape
    assert eta_prior.shape[0] == 5
    assert omega.shape[1] == eta_post.shape[0]
    assert list(eta_prior.index) == list(eta_post.index)
    assert list(omega.columns) == list(eta_post.index)
    assert "elbo" in elbo
    assert eta_prior.ge(0.0).all().all()
    assert eta_post.ge(0.0).all().all()
    assert omega.ge(0.0).all().all()
    assert int(ctrl["n_programs"]) == 5
    assert int(ctrl["cycle"]) == 20
    assert int(ctrl["nmf_nrun"]) == 200
    assert int(ctrl["nmf_seed"]) == 123456
    assert int(ctrl["n_cores"]) >= 1


def test_embedding_omega_rows_sum_to_generated_tumor_mass():
    _require_embedding_generated()
    if not (GBM_DIR / "gbm_theta_final.csv.gz").exists():
        pytest.skip("generated GBM fixtures not found")
    omega = pd.read_csv(DATA_DIR / "embedding_omega.csv.gz", index_col=0)
    theta = pd.read_csv(GBM_DIR / "gbm_theta_final.csv.gz", index_col=0)
    key = (GBM_DIR / "gbm_key.txt").read_text().strip()
    assert key in theta.columns
    common = omega.index.intersection(theta.index)
    assert len(common) == len(omega.index)

    np.testing.assert_allclose(
        omega.loc[common].sum(axis=1).to_numpy(),
        theta.loc[common, key].to_numpy(),
        atol=0.05,
    )


def _assert_embedding_matches_r(
    result,
    eta_post_r: pd.DataFrame,
    omega_r: pd.DataFrame,
    tumor_mass: np.ndarray,
    *,
    omega_atol: float,
    eta_corr_min: float = 0.98,
    omega_corr_min: float = 0.98,
) -> None:
    eta_ref = eta_post_r.loc[list(result.program_names), list(result.gene_names)].to_numpy(
        dtype=np.float64
    )
    omega_ref = omega_r.loc[list(result.sample_names), list(result.program_names)].to_numpy(
        dtype=np.float64
    )
    np.testing.assert_allclose(result.eta.sum(axis=1), 1.0, atol=1e-6)
    np.testing.assert_allclose(result.omega.sum(axis=1), tumor_mass, atol=1e-4)
    np.testing.assert_allclose(result.omega, omega_ref, atol=omega_atol)
    omega_corr = float(np.corrcoef(result.omega.ravel(), omega_ref.ravel())[0, 1])
    assert omega_corr >= omega_corr_min, f"omega Pearson r={omega_corr:.4f} < {omega_corr_min}"
    for p in range(eta_ref.shape[0]):
        r_p = float(np.corrcoef(np.log1p(result.eta[p] * 1e6), np.log1p(eta_ref[p] * 1e6))[0, 1])
        assert r_p >= eta_corr_min, f"program {p} log-eta Pearson r={r_p:.4f} < {eta_corr_min}"


def test_python_learn_embedding_instaprism_matches_r_bayesprism():
    """Python learn_embedding (InstaPrism) matches R BayesPrism embedding fixtures."""
    _require_gbm_and_embedding_generated()
    scp, eta_prior, eta_post, omega, _elbo, emb_ctrl, _gibbs_opts, opt_opts = (
        _load_r_scp_and_embedding_fixtures()
    )
    result = learn_embedding(
        scp,
        eta_prior=eta_prior,
        cycle=int(emb_ctrl["cycle"]),
        method="instaprism",
        backend="numpy",
        optimization_options=opt_opts,
        n_jobs=4,
    )
    tumor_idx = scp.posterior_theta_f.cell_names.index(scp.reference_update.key)
    tumor_mass = scp.posterior_theta_f.theta[:, tumor_idx]
    _assert_embedding_matches_r(result, eta_post, omega, tumor_mass, omega_atol=0.07)


def test_python_learn_embedding_gibbs_cuda_matches_r_bayesprism():
    """Python learn_embedding (exact Triton Gibbs CUDA) matches R BayesPrism fixtures."""
    _require_gbm_and_embedding_generated()
    torch = pytest.importorskip("torch")
    from scprism.sampler.torch_backend import cuda_is_available

    if not cuda_is_available():
        pytest.skip("CUDA not available")
    scp, eta_prior, eta_post, omega, _elbo, emb_ctrl, gibbs_opts, opt_opts = (
        _load_r_scp_and_embedding_fixtures()
    )
    result = learn_embedding(
        scp,
        eta_prior=eta_prior,
        cycle=int(emb_ctrl["cycle"]),
        method="bayesprism",
        backend="torch_cuda",
        inference_options=gibbs_opts,
        optimization_options=opt_opts,
        compute_elbo=True,
        n_jobs=4,
    )
    assert result.elbo is not None and np.all(np.isfinite(result.elbo))
    tumor_idx = scp.posterior_theta_f.cell_names.index(scp.reference_update.key)
    tumor_mass = scp.posterior_theta_f.theta[:, tumor_idx]
    _assert_embedding_matches_r(result, eta_post, omega, tumor_mass, omega_atol=0.07)
    assert torch.cuda.is_available()
