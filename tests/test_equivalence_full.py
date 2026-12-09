"""Full 169-sample BayesPrism equivalence tests — manual run only.

Mirrors the published BayesPrism tutorial workflow exactly (chain_length=1000,
169 bulk GBM samples) and compares Python output against R fixtures.
These tests take 15-30 minutes and are NOT run in nightly CI.

Run manually::

    uv run pytest tests/test_equivalence_full.py -m fullequiv -v

For the fast (~5 min) subsampled version that runs in nightly CI, see
``test_equivalence.py``.

Requires generated server-only GBM fixtures::

    /opt/homebrew/bin/Rscript tests/fixtures/generate_gbm_fixtures.R

The default fixture command generates both deconvolution and embedding outputs.

Tolerance rationale
-------------------
R uses MT19937 (same seed per sample); Python uses different RNG algorithms
per backend.  Both chains converge to the same posterior mean on high-depth
GBM data within atol=0.05.  GPU float32 adds ~0.01-0.02 rounding, so
theta comparison uses atol=0.07 for the CUDA backend.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests.test_equivalence import (
    _TEST_N_JOBS,
    _TORCH_AVAILABLE,
    GENERATED_DATA,
    _cuda_only,
    _torch_cpu_only,
)
from tests.test_equivalence import (
    _build_generated_prism_and_ctrl as _build_prism_and_ctrl,
)
from tests.test_equivalence import (
    _load_generated_csv as _load_csv,
)
from tests.test_equivalence import (
    _load_generated_map as _load_map,
)
from tests.test_equivalence import (
    _requires_generated_gbm as _requires_gbm,
)

if _TORCH_AVAILABLE:

    pass

pytestmark = [pytest.mark.fullequiv, _requires_gbm]

_THETA_CV_ATOL = 0.20
_THETA_CV_MIN_THETA = 0.05
_REFERENCE_ATOL = 0.05


def _assert_final_theta_cv_sane(theta_cv: np.ndarray) -> None:
    assert np.all(np.isfinite(theta_cv))
    assert np.all(theta_cv >= 0.0)


def _assert_final_theta_cv_matches_r(d: dict, backend_name: str, atol: float) -> None:
    theta = d["bp"].posterior_theta_f.theta
    theta_cv = d["bp"].posterior_theta_f.theta_cv
    stable = (theta >= _THETA_CV_MIN_THETA) & (d["theta_r_final"] >= _THETA_CV_MIN_THETA)

    _assert_final_theta_cv_sane(theta_cv)
    assert np.any(stable)

    np.testing.assert_allclose(
        theta_cv[stable],
        d["theta_cv_r_final"][stable],
        atol=atol,
        err_msg=f"{backend_name} final theta CV diverges from R beyond atol={atol}",
    )


def _load_manifest() -> set[str]:
    """Artifact names from the fixture manifest, under either shipped name.

    ``generate_gbm_fixtures.R`` writes ``manifest.csv``, but the packaged
    fixture bundle ships the same table as ``gbm_manifest.csv``. Accepting
    either is not cosmetic: this test previously read only ``manifest.csv`` and
    so passed on one developer machine purely because a hand-made copy of
    ``gbm_manifest.csv`` was sitting next to it, while a clean checkout plus a
    bundle extract failed with ``FileNotFoundError``.
    """
    for name in ("manifest.csv", "gbm_manifest.csv"):
        path = GENERATED_DATA / name
        if path.exists():
            return set(str(v) for v in pd.read_csv(path)["artifact"])
    raise AssertionError(
        f"no fixture manifest in {GENERATED_DATA} -- expected manifest.csv or "
        "gbm_manifest.csv. Regenerate with "
        "`Rscript tests/fixtures/generate_gbm_fixtures.R`, or extract the "
        "bundle from https://zenodo.org/records/20652140 into tests/generated/."
    )


class TestGBMGeneratedFixtures:
    """Validate the generated server fixture surface before backend comparisons."""

    pytestmark = [pytest.mark.fullequiv, _requires_gbm]

    def test_manifest_contains_stable_artifacts(self):
        artifacts = _load_manifest()
        required = {
            "gbm_raw_reference_counts.csv.gz",
            "gbm_raw_bulk_counts.csv.gz",
            "gbm_cell_metadata.csv.gz",
            "gbm_reference_counts_filtered_pc.csv.gz",
            "gbm_phi_cs.csv.gz",
            "gbm_phi_ct.csv.gz",
            "gbm_mixture.csv.gz",
            "gbm_map.csv.gz",
            "gbm_theta_ini_cs.csv.gz",
            "gbm_theta_ini_ct.csv.gz",
            "gbm_theta_cv_final.csv.gz",
            "gbm_theta_final.csv.gz",
            "gbm_psi_mal.csv.gz",
            "gbm_psi_env.csv.gz",
            "gbm_key.txt",
            "gbm_pseudo_min.txt",
            "gbm_ctrl.csv.gz",
        }
        missing = sorted(required - artifacts)
        absent = sorted(a for a in required & artifacts if not (GENERATED_DATA / a).exists())
        # Spelled out rather than left to `assert required <= artifacts`, whose
        # failure output prints two 17-element sets and makes the reader diff
        # them by eye. The skip gate upstream only checks for
        # gbm_theta_final.csv.gz, so an incomplete fixture set reaches here
        # rather than skipping -- this assertion is the real completeness check
        # and should say what is wrong.
        assert not missing, f"fixture manifest is missing {len(missing)} artifact(s): {missing}"
        assert not absent, f"manifest lists {len(absent)} artifact(s) not on disk: {absent}"

    def test_python_native_tutorial_inputs_are_self_consistent(self):
        raw_ref = pd.read_csv(GENERATED_DATA / "gbm_raw_reference_counts.csv.gz", index_col=0)
        raw_bulk = pd.read_csv(GENERATED_DATA / "gbm_raw_bulk_counts.csv.gz", index_col=0)
        cell_metadata = pd.read_csv(GENERATED_DATA / "gbm_cell_metadata.csv.gz")
        filtered_ref = pd.read_csv(
            GENERATED_DATA / "gbm_reference_counts_filtered_pc.csv.gz", index_col=0
        )

        assert raw_ref.shape[0] == cell_metadata.shape[0]
        assert list(cell_metadata.columns) == ["cell_id", "cell_type", "cell_state"]
        assert tuple(raw_ref.index.astype(str)) == tuple(cell_metadata["cell_id"].astype(str))
        assert tuple(filtered_ref.index.astype(str)) == tuple(raw_ref.index.astype(str))
        assert set(filtered_ref.columns) <= set(raw_ref.columns)
        assert set(raw_bulk.columns) & set(filtered_ref.columns)

    def test_generated_prism_metadata_is_self_consistent(self):
        prism, gibbs_ctrl, opt_ctrl = _build_prism_and_ctrl()
        phi_cs, cs_names, gene_names = _load_csv("gbm_phi_cs.csv.gz")
        phi_ct, ct_names, _ = _load_csv("gbm_phi_ct.csv.gz")
        mixture, sample_names, _ = _load_csv("gbm_mixture.csv.gz")
        map_ = _load_map()
        fixture_ctrl = pd.read_csv(GENERATED_DATA / "gbm_ctrl.csv.gz").iloc[0]

        assert prism.phi_cell_state.cell_names == cs_names
        assert prism.phi_cell_type.cell_names == ct_names
        assert prism.gene_names == gene_names
        assert prism.sample_names == sample_names
        assert prism.map == map_
        assert prism.mixture.shape == mixture.shape
        assert prism.phi_cell_state.phi.shape == phi_cs.shape
        assert prism.phi_cell_type.phi.shape == phi_ct.shape
        assert gibbs_ctrl.get("allocation_sampler", "exact") == "exact"
        assert opt_ctrl["optimizer"] == "MAP"
        assert int(fixture_ctrl["n_cores"]) >= 1


# ---------------------------------------------------------------------------
# Full tests — NumPy backend
# ---------------------------------------------------------------------------


class TestGBMEquivalenceNumpy:
    """Compare Python run_prism (NumPy) against R BayesPrism on all 169 GBM samples."""

    pytestmark = [pytest.mark.fullequiv, _requires_gbm]
    _cache: dict = {}

    @classmethod
    def _get_results(cls):
        if "bp" not in cls._cache:
            from scprism.run_prism import run_prism
            prism, gibbs_ctrl, opt_ctrl = _build_prism_and_ctrl()
            bp = run_prism(
                prism,
                update_gibbs=True,
                inference_options=gibbs_ctrl,
                optimization_options=opt_ctrl,
                method="bayesprism",
                backend="numpy",
                n_jobs=_TEST_N_JOBS,
            )
            cls._cache["bp"] = bp
            cls._cache["theta_r_final"], _, cls._cache["ct_names"] = _load_csv(
                "gbm_theta_final.csv.gz"
            )
            cls._cache["theta_cv_r_final"], _, _ = _load_csv("gbm_theta_cv_final.csv.gz")
            cls._cache["theta_r_ini"], _, _ = _load_csv("gbm_theta_ini_ct.csv.gz")
            cls._cache["theta_r_ini_cs"], _, _ = _load_csv("gbm_theta_ini_cs.csv.gz")
            cls._cache["psi_mal_r"], _, _ = _load_csv("gbm_psi_mal.csv.gz")
            cls._cache["psi_env_r"], _, _ = _load_csv("gbm_psi_env.csv.gz")
            cls._cache["prism"] = prism
        return cls._cache

    def test_final_theta_rows_sum_to_one(self):
        d = self._get_results()
        theta = d["bp"].posterior_theta_f.theta
        np.testing.assert_allclose(theta.sum(axis=1), np.ones(theta.shape[0]), atol=1e-10)

    def test_final_theta_matches_r(self):
        d = self._get_results()
        np.testing.assert_allclose(
            d["bp"].posterior_theta_f.theta,
            d["theta_r_final"],
            atol=0.05,
            err_msg="NumPy final theta diverges from R beyond atol=0.05",
        )

    def test_initial_theta_matches_r(self):
        d = self._get_results()
        np.testing.assert_allclose(
            d["bp"].posterior_initial_cell_type.theta,
            d["theta_r_ini"],
            atol=0.05,
            err_msg="NumPy initial cell-type theta diverges from R beyond atol=0.05",
        )

    def test_initial_cell_state_theta_matches_r(self):
        d = self._get_results()
        np.testing.assert_allclose(
            d["bp"].posterior_initial_cell_state.theta,
            d["theta_r_ini_cs"],
            atol=0.05,
            err_msg="NumPy initial cell-state theta diverges from R beyond atol=0.05",
        )

    def test_final_theta_cv_matches_r(self):
        d = self._get_results()
        _assert_final_theta_cv_matches_r(d, "NumPy", _THETA_CV_ATOL)

    def test_updated_reference_matches_r_stable_profiles(self):
        from scprism.types import RefTumor

        d = self._get_results()
        ref = d["bp"].reference_update
        assert isinstance(ref, RefTumor)
        np.testing.assert_allclose(ref.psi_mal.sum(axis=1), 1.0, atol=1e-10)
        np.testing.assert_allclose(ref.psi_env.sum(axis=1), 1.0, atol=1e-10)
        np.testing.assert_allclose(ref.psi_mal, d["psi_mal_r"], atol=_REFERENCE_ATOL)
        np.testing.assert_allclose(ref.psi_env, d["psi_env_r"], atol=_REFERENCE_ATOL)

    def test_metadata_names_match_generated_fixtures(self):
        d = self._get_results()
        prism = d["prism"]
        bp = d["bp"]
        assert bp.posterior_initial_cell_state.sample_names == prism.sample_names
        assert bp.posterior_initial_cell_state.gene_names == prism.gene_names
        assert bp.posterior_initial_cell_state.cell_names == prism.phi_cell_state.cell_names
        assert bp.posterior_initial_cell_type.cell_names == prism.phi_cell_type.cell_names
        assert bp.posterior_theta_f.cell_names == d["ct_names"]

    def test_public_fraction_accessors_match_slots(self):
        from scprism.extract import get_fraction

        d = self._get_results()
        bp = d["bp"]
        np.testing.assert_allclose(
            get_fraction(bp, which_theta="first", state_or_type="state").to_numpy(),
            bp.posterior_initial_cell_state.theta,
        )
        np.testing.assert_allclose(
            get_fraction(bp, which_theta="first", state_or_type="type").to_numpy(),
            bp.posterior_initial_cell_type.theta,
        )
        np.testing.assert_allclose(
            get_fraction(bp, which_theta="final", state_or_type="type").to_numpy(),
            bp.posterior_theta_f.theta,
        )

    def test_cell_names_match_r(self):
        d = self._get_results()
        assert set(d["bp"].posterior_theta_f.cell_names) == set(d["ct_names"])

    def test_reference_update_rows_sum_to_one(self):
        from scprism.types import RefTumor

        d = self._get_results()
        ref = d["bp"].reference_update
        assert isinstance(ref, RefTumor)
        np.testing.assert_allclose(
            ref.psi_env.sum(axis=1), np.ones(ref.psi_env.shape[0]), atol=1e-10
        )
        np.testing.assert_allclose(
            ref.psi_mal.sum(axis=1), np.ones(ref.psi_mal.shape[0]), atol=1e-10
        )

    def test_theta_nonnegative(self):
        d = self._get_results()
        assert np.all(d["bp"].posterior_theta_f.theta >= 0)


# ---------------------------------------------------------------------------
# Full tests — method="bayesprism", backend="torch_cpu"
# ---------------------------------------------------------------------------


class TestGBMEquivalenceTorchCPU:
    """Full equivalence using BayesPrism Torch backend on CPU.

    float64 on CPU gives identical precision to NumPy so the same atol=0.05 applies.
    """

    pytestmark = [pytest.mark.fullequiv, _requires_gbm, _torch_cpu_only]
    _cache: dict = {}

    @classmethod
    def _get_results(cls):
        if "bp" not in cls._cache:
            from scprism.run_prism import run_prism

            prism, gibbs_ctrl, opt_ctrl = _build_prism_and_ctrl()
            bp = run_prism(
                prism,
                update_gibbs=True,
                inference_options=gibbs_ctrl,
                optimization_options=opt_ctrl,
                method="bayesprism",
                backend="torch_cpu",
                n_jobs=_TEST_N_JOBS,
            )
            cls._cache["bp"] = bp
            cls._cache["theta_r_final"], _, cls._cache["ct_names"] = _load_csv(
                "gbm_theta_final.csv.gz"
            )
            cls._cache["theta_cv_r_final"], _, _ = _load_csv("gbm_theta_cv_final.csv.gz")
            cls._cache["theta_r_ini"], _, _ = _load_csv("gbm_theta_ini_ct.csv.gz")
        return cls._cache

    def test_final_theta_rows_sum_to_one(self):
        d = self._get_results()
        theta = d["bp"].posterior_theta_f.theta
        np.testing.assert_allclose(theta.sum(axis=1), np.ones(theta.shape[0]), atol=1e-10)

    def test_final_theta_matches_r(self):
        d = self._get_results()
        np.testing.assert_allclose(
            d["bp"].posterior_theta_f.theta,
            d["theta_r_final"],
            atol=0.05,
            err_msg="Torch CPU final theta diverges from R beyond atol=0.05",
        )

    def test_initial_theta_matches_r(self):
        d = self._get_results()
        np.testing.assert_allclose(
            d["bp"].posterior_initial_cell_type.theta,
            d["theta_r_ini"],
            atol=0.05,
            err_msg="Torch CPU initial cell-type theta diverges from R beyond atol=0.05",
        )

    def test_final_theta_cv_matches_r(self):
        d = self._get_results()
        _assert_final_theta_cv_matches_r(d, "Torch CPU", _THETA_CV_ATOL)

    def test_cell_names_match_r(self):
        d = self._get_results()
        assert set(d["bp"].posterior_theta_f.cell_names) == set(d["ct_names"])

    def test_reference_update_rows_sum_to_one(self):
        from scprism.types import RefTumor

        d = self._get_results()
        ref = d["bp"].reference_update
        assert isinstance(ref, RefTumor)
        np.testing.assert_allclose(
            ref.psi_env.sum(axis=1), np.ones(ref.psi_env.shape[0]), atol=1e-10
        )
        np.testing.assert_allclose(
            ref.psi_mal.sum(axis=1), np.ones(ref.psi_mal.shape[0]), atol=1e-10
        )

    def test_theta_nonnegative(self):
        d = self._get_results()
        assert np.all(d["bp"].posterior_theta_f.theta >= 0)


# ---------------------------------------------------------------------------
# Full tests — method="bayesprism", backend="torch_cuda"
# ---------------------------------------------------------------------------


class TestGBMEquivalenceTorchGPU:
    """Full equivalence using BayesPrism Torch backend on CUDA.

    float32 rounding adds ~0.01-0.02 on top of MCMC variance, so theta
    comparison tests use atol=0.07 instead of 0.05.
    """

    pytestmark = [pytest.mark.fullequiv, _requires_gbm, _cuda_only]
    _cache: dict = {}

    @classmethod
    def _get_results(cls):
        if "bp" not in cls._cache:
            from scprism.run_prism import run_prism

            prism, gibbs_ctrl, opt_ctrl = _build_prism_and_ctrl()
            bp = run_prism(
                prism,
                update_gibbs=True,
                inference_options=gibbs_ctrl,
                optimization_options=opt_ctrl,
                method="bayesprism",
                backend="torch_cuda",
                n_jobs=_TEST_N_JOBS,
            )
            cls._cache["bp"] = bp
            cls._cache["theta_r_final"], _, cls._cache["ct_names"] = _load_csv(
                "gbm_theta_final.csv.gz"
            )
            cls._cache["theta_cv_r_final"], _, _ = _load_csv("gbm_theta_cv_final.csv.gz")
            cls._cache["theta_r_ini"], _, _ = _load_csv("gbm_theta_ini_ct.csv.gz")
        return cls._cache

    def test_final_theta_rows_sum_to_one(self):
        d = self._get_results()
        theta = d["bp"].posterior_theta_f.theta
        np.testing.assert_allclose(theta.sum(axis=1), np.ones(theta.shape[0]), atol=1e-6)

    def test_final_theta_matches_r(self):
        d = self._get_results()
        np.testing.assert_allclose(
            d["bp"].posterior_theta_f.theta,
            d["theta_r_final"],
            atol=0.07,
            err_msg="Torch GPU final theta diverges from R beyond atol=0.07",
        )

    def test_initial_theta_matches_r(self):
        d = self._get_results()
        np.testing.assert_allclose(
            d["bp"].posterior_initial_cell_type.theta,
            d["theta_r_ini"],
            atol=0.07,
            err_msg="Torch GPU initial cell-type theta diverges from R beyond atol=0.07",
        )

    def test_final_theta_cv_matches_r(self):
        d = self._get_results()
        _assert_final_theta_cv_matches_r(d, "Torch GPU", _THETA_CV_ATOL)

    def test_cell_names_match_r(self):
        d = self._get_results()
        assert set(d["bp"].posterior_theta_f.cell_names) == set(d["ct_names"])

    def test_reference_update_rows_sum_to_one(self):
        from scprism.types import RefTumor

        d = self._get_results()
        ref = d["bp"].reference_update
        assert isinstance(ref, RefTumor)
        np.testing.assert_allclose(
            ref.psi_env.sum(axis=1), np.ones(ref.psi_env.shape[0]), atol=1e-6
        )
        np.testing.assert_allclose(
            ref.psi_mal.sum(axis=1), np.ones(ref.psi_mal.shape[0]), atol=1e-6
        )

    def test_theta_nonnegative(self):
        d = self._get_results()
        assert np.all(d["bp"].posterior_theta_f.theta >= 0)
