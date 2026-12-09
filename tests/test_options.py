"""Validation tests for public inference and optimization option mappings."""

from __future__ import annotations

import pytest

from scprism.optimization.map_optim import normalize_optimization_options
from scprism.sampler.instaprism_backend import InstaPrismBackend
from scprism.sampler.numpy_backend import NumpyGibbsBackend


def test_gibbs_defaults_are_normalized_without_mutating_caller():
    supplied = {"seed": 7}
    normalized = NumpyGibbsBackend().normalize_options(supplied)

    assert supplied == {"seed": 7}
    assert normalized == {
        "chain_length": 1000,
        "burn_in": 500,
        "thinning": 2,
        "alpha": 1e-8,
        "seed": 7,
        "allocation_sampler": "exact",
    }


def test_instaprism_backend_default_is_small_fixed_point_budget():
    assert InstaPrismBackend().normalize_options(None) == {
        "max_iter": 100,
        "tol": 0.0,
        "alpha": 1e-8,
    }


def test_backend_error_names_unknown_key_and_supported_keys():
    with pytest.raises(
        ValueError,
        match=r"InstaPrismBackend.*seed.*supported options.*alpha.*max_iter.*tol",
    ):
        InstaPrismBackend().normalize_options({"seed": 1})


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"chain_length": 0}, "chain_length must be positive"),
        ({"burn_in": 1000}, "burn_in must be smaller than chain_length"),
        ({"thinning": 0}, "thinning must be positive"),
        ({"alpha": 0.0}, "alpha must be positive"),
    ],
)
def test_gibbs_value_validation(options, message):
    with pytest.raises(ValueError, match=message):
        NumpyGibbsBackend().normalize_options(options)


def test_optimization_defaults_and_caller_immutability():
    supplied = {"optimizer": "mle", "n_jobs": 3}
    normalized = normalize_optimization_options(supplied)

    assert supplied == {"optimizer": "mle", "n_jobs": 3}
    assert normalized["optimizer"] == "MLE"
    assert normalized["n_jobs"] == 3
    assert normalized["max_iter"] == 500


def test_optimization_rejects_unknown_keys():
    with pytest.raises(ValueError, match=r"unknown optimization option.*progress"):
        normalize_optimization_options({"progress": True})
