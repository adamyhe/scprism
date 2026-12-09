from __future__ import annotations

import numpy as np
import pytest
from benchmarks.benchmark_tumor_embedding import (
    EmbeddingTiming,
    _eta_prior_from_psi_mal,
    _filter_embedding_backends,
    embedding_skips,
    format_markdown_table,
    rows_to_jsonable,
    save_outputs_npz,
    summarize_embedding_results,
)

from scprism.types import RefTumor


def test_summarize_embedding_results_uses_numpy_exact_baseline():
    exact_eta = np.array([[0.2, 0.8], [0.6, 0.4]])
    exact_omega = np.array([[0.1, 0.4], [0.3, 0.2]])
    poisson_eta = np.array([[0.25, 0.75], [0.55, 0.45]])
    poisson_omega = np.array([[0.12, 0.38], [0.35, 0.15]])
    instaprism_eta = np.array([[0.18, 0.82], [0.58, 0.42]])
    instaprism_omega = np.array([[0.11, 0.39], [0.28, 0.22]])

    rows = summarize_embedding_results(
        [
            EmbeddingTiming("numpy", "n/a", "exact", 2.0, exact_eta, exact_omega, 0.0, True),
            EmbeddingTiming("numpy", "n/a", "poisson", 1.0, poisson_eta, poisson_omega, 0.01, None),
            EmbeddingTiming(
                "instaprism",
                "n/a",
                "instaprism",
                0.5,
                instaprism_eta,
                instaprism_omega,
                0.02,
                True,
                method="instaprism",
            ),
        ]
    )

    assert rows[0].speedup_vs_exact == 1.0
    assert rows[0].max_omega_delta_vs_exact == 0.0
    assert rows[1].speedup_vs_exact == 2.0
    assert rows[1].max_omega_delta_vs_exact == pytest.approx(0.05)
    assert rows[1].max_eta_delta_vs_exact == pytest.approx(0.05)
    assert rows[2].speedup_vs_exact == 4.0
    assert rows[2].max_omega_delta_vs_exact == pytest.approx(0.02)
    assert rows[2].max_eta_delta_vs_exact == pytest.approx(0.02)


def test_tumor_embedding_table_and_json_schema():
    rows = summarize_embedding_results(
        [
            EmbeddingTiming(
                "numpy",
                "n/a",
                "exact",
                1.0,
                np.array([[1.0]]),
                np.array([[0.5]]),
                0.0,
                None,
            )
        ]
    )

    table = format_markdown_table(rows)
    assert "max omega delta vs exact" in table
    assert "tumor mass error" in table
    assert "| embedding | bayesprism | numpy | n/a | cpu | exact |" in table

    payload = rows_to_jsonable(rows)
    assert set(payload[0]) == {
        "workload",
        "method",
        "backend",
        "device",
        "acceleration",
        "variant",
        "seconds",
        "speedup_vs_exact",
        "max_omega_delta_vs_exact",
        "max_eta_delta_vs_exact",
        "tumor_mass_error",
        "elbo_finite",
    }


def test_save_outputs_npz_includes_eta_omega_arrays_and_manifest(tmp_path):
    eta = np.array([[0.2, 0.8], [0.6, 0.4]])
    omega = np.array([[0.1, 0.4], [0.3, 0.2]])
    timings = [EmbeddingTiming("numpy", "n/a", "exact", 2.0, eta, omega, 0.0, True)]
    rows = summarize_embedding_results(timings)
    out = tmp_path / "embedding_outputs.npz"

    save_outputs_npz(
        out,
        timings,
        rows,
        {"fixture_dir": "fixture", "cycle": 3, "n_programs": 2, "skips": []},
    )

    with np.load(out) as data:
        import json

        manifest = json.loads(str(data["manifest_json"]))
        assert manifest["benchmark"] == "embedding"
        assert len(manifest["outputs"]) == 1
        output = manifest["outputs"][0]
        assert output["method"] == "bayesprism"
        np.testing.assert_array_equal(data[output["eta_array_key"]], eta)
        np.testing.assert_array_equal(data[output["omega_array_key"]], omega)


def test_eta_prior_from_psi_mal_is_deterministic_and_normalized():
    reference = RefTumor(
        psi_mal=np.array(
            [
                [1.0, 1.0, 2.0],
                [2.0, 1.0, 1.0],
                [1.0, 2.0, 1.0],
            ]
        ),
        psi_env=np.array([[1.0, 1.0, 1.0]]),
        key="tumor",
        sample_names=("s1", "s2", "s3"),
        cell_names=("env",),
        gene_names=("g1", "g2", "g3"),
        pseudo_min=1e-8,
    )

    eta = _eta_prior_from_psi_mal(reference, n_programs=2)

    assert eta.shape == (2, 3)
    np.testing.assert_allclose(eta.sum(axis=1), 1.0)
    np.testing.assert_allclose(eta[0], np.array([0.25, 0.25, 0.5]))


def test_filter_embedding_backends_filters_variants():
    filtered = _filter_embedding_backends(
        backend_names=["numpy", "instaprism"], variants=["instaprism"]
    )

    assert [spec.backend for spec in filtered] == ["instaprism"]
    assert filtered[0].variants == ("instaprism",)


def test_embedding_torch_cpu_backends_are_available_only_without_cuda():
    """torch-on-CPU remains a valid runtime fallback (see torch_backend.py's
    device auto-detection/compile-flag handling) but is a poor benchmark
    comparison point once CUDA is present -- available_embedding_backends()
    deliberately excludes it from `specs` in that case (not something we
    benchmark or test the behavior of here, just confirm it's excluded)."""
    pytest.importorskip("torch")
    from scprism.sampler.torch_backend import cuda_is_available

    filtered = _filter_embedding_backends(
        backend_names=["torch", "torch_instaprism"], devices=["cpu"]
    )
    found = [(spec.backend, spec.device) for spec in filtered]

    if cuda_is_available():
        assert found == []
    else:
        assert found == [("torch", "cpu"), ("torch_instaprism", "cpu")]


def test_embedding_torch_cpu_skip_reason_matches_cuda_availability():
    pytest.importorskip("torch")
    from scprism.sampler.torch_backend import cuda_is_available

    skips = embedding_skips(backend_names=["torch", "torch_instaprism"], devices=["cpu"])

    if cuda_is_available():
        assert {skip.reason for skip in skips} == {"CUDA is available; skipping torch cpu"}
    else:
        assert skips == []


def test_tumor_fixture_does_not_run_gibbs(monkeypatch):
    """The fixture that builds the RefTumor must not be an exact-Gibbs pass.

    It ignores ``--variants`` -- it is setup, not a measured row -- so a run
    asking only for ``instaprism`` used to silently spend a full
    Gibbs workflow first: ~70 minutes at ``--full`` on a Titan Xp, to produce
    inputs InstaPrism produces in seconds. It also must not forward the Gibbs
    control, since deterministic methods reject Gibbs-only options.
    """
    import benchmarks.benchmark_tumor_embedding as bte

    captured: dict[str, object] = {}

    def _fake_build(quick, full, data_dir=None, generated=False):
        prism = object()
        return prism, {"alpha": 1.0, "chain_length": 40, "allocation_sampler": "exact"}, {}

    def _fake_run_prism(prism, **kwargs):
        captured.update(kwargs)
        raise _Stop

    class _Stop(Exception):
        pass

    monkeypatch.setattr(bte, "_build_prism_and_options", _fake_build)
    monkeypatch.setattr(bte, "run_prism", _fake_run_prism)
    with pytest.raises(_Stop):
        bte.build_tumor_result(quick=True)

    assert captured["method"] != "bayesprism"
    assert captured["method"] == "instaprism"
    options = captured["inference_options"]
    assert isinstance(options, dict)
    assert "allocation_sampler" not in options
    assert "chain_length" not in options
    # Still needs the reference update and the final theta pass.
    assert captured["update_gibbs"] is True
