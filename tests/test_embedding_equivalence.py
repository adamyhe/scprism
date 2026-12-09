"""BayesPrism tumor embedding equivalence fixtures."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

DATA_DIR = Path(__file__).parent / "generated" / "gbm_embedding"
GBM_DIR = Path(__file__).parent / "generated" / "gbm"

pytestmark = pytest.mark.fullequiv


def _require_embedding_generated() -> None:
    if not DATA_DIR.exists():
        pytest.skip(
            "generated embedding fixtures not found; run: "
            "Rscript tests/fixtures/generate_gbm_fixtures.R"
        )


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
    import numpy as np

    np.testing.assert_allclose(
        omega.loc[common].sum(axis=1).to_numpy(),
        theta.loc[common, key].to_numpy(),
        atol=0.05,
    )
