from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from benchmarks.backend_runtime import BackendSpec, filter_backend_specs, resolve_thread_config
from benchmarks.benchmark_backends import (
    BenchmarkMetadata,
    RunTiming,
    _apply_accelerated_defaults,
    format_markdown_table,
    plot_uncertainty_comparison,
    rows_to_jsonable,
    run_benchmarks,
    save_outputs_npz,
    summarize_results,
)


def test_summarize_results_computes_speedup_and_deltas():
    exact_theta = np.array([[0.2, 0.8], [0.5, 0.5]])
    poisson_theta = np.array([[0.25, 0.75], [0.55, 0.45]])
    instaprism_theta = np.array([[0.18, 0.82], [0.45, 0.55]])
    r_theta = np.array([[0.1, 0.9], [0.5, 0.5]])

    rows = summarize_results(
        [
            RunTiming("numpy", "n/a", "sampler", "exact", 2.0, exact_theta),
            RunTiming("numpy", "n/a", "sampler", "poisson", 1.0, poisson_theta),
            RunTiming("instaprism", "n/a", "sampler", "instaprism", 0.5, instaprism_theta),
        ],
        {"sampler": r_theta},
    )

    assert rows[0].speedup_vs_exact == 1.0
    assert rows[0].max_theta_delta_vs_exact == 0.0
    assert rows[0].max_theta_delta_vs_r == pytest.approx(0.1)
    assert rows[1].speedup_vs_exact == 2.0
    assert rows[1].max_theta_delta_vs_exact == pytest.approx(0.05)
    assert rows[1].max_theta_delta_vs_r == pytest.approx(0.15)
    assert rows[2].speedup_vs_exact == 4.0
    assert rows[2].max_theta_delta_vs_exact == pytest.approx(0.05)
    assert rows[2].max_theta_delta_vs_r == pytest.approx(0.08)


def test_markdown_table_and_json_schema_include_required_fields():
    rows = summarize_results(
        [RunTiming("torch", "cpu", "workflow", "exact", 3.0, np.array([[1.0]]))],
        {"workflow": None},
    )

    table = format_markdown_table(rows)
    assert "speedup vs exact" in table
    assert "max theta delta vs R" in table
    assert "workload" in table
    assert "method" in table
    assert "device" in table
    assert "acceleration" in table
    assert "variant" in table
    assert "| workflow | bayesprism | torch | cpu | cpu | exact |" in table
    assert "n/a" in table

    payload = rows_to_jsonable(rows)
    assert set(payload[0]) == {
        "backend",
        "method",
        "device",
        "acceleration",
        "workload",
        "variant",
        "seconds",
        "speedup_vs_exact",
        "max_theta_delta_vs_exact",
        "max_theta_delta_vs_r",
    }


def test_save_outputs_npz_includes_theta_arrays_and_manifest(tmp_path):
    exact_theta = np.array([[0.2, 0.8], [0.5, 0.5]])
    alt_theta = np.array([[0.25, 0.75], [0.55, 0.45]])
    timings = [
        RunTiming("numpy", "n/a", "sampler", "exact", 2.0, exact_theta),
        RunTiming("instaprism", "n/a", "sampler", "instaprism", 0.5, alt_theta),
    ]
    rows = summarize_results(timings, {"sampler": exact_theta})
    metadata = BenchmarkMetadata(
        fixture_dir="fixture",
        sample_count=2,
        gene_count=10,
        cell_state_count=2,
        chain_length=10,
        burn_in=5,
        thinning=1,
        parallelism="serial",
        sample_n_jobs=1,
        blas_threads=1,
        torch_threads=1,
        torch_interop_threads=1,
        cpu_count=4,
        threadpoolctl_available=True,
        skips=[],
    )
    out = tmp_path / "bench_outputs.npz"

    save_outputs_npz(out, timings, rows, metadata, {"sampler": exact_theta})

    with np.load(out) as data:
        import json

        manifest = json.loads(str(data["manifest_json"]))
        assert manifest["benchmark"] == "deconvolution"
        assert len(manifest["outputs"]) == 2
        assert manifest["outputs"][0]["method"] == "bayesprism"
        assert len(manifest["references"]) == 1
        first_key = manifest["outputs"][0]["array_key"]
        ref_key = manifest["references"][0]["array_key"]
        np.testing.assert_array_equal(data[first_key], exact_theta)
        np.testing.assert_array_equal(data[ref_key], exact_theta)


def test_filter_backends_filters_backend_names_and_variants():
    specs = [
        BackendSpec("numpy", "n/a", lambda: object(), ("exact", "poisson")),
        BackendSpec("torch", "cpu", lambda: object(), ("exact", "poisson")),
        BackendSpec("torch", "cuda", lambda: object(), ("exact", "poisson")),
        BackendSpec("instaprism", "n/a", lambda: object(), ("instaprism",)),
        BackendSpec("torch_instaprism", "cpu", lambda: object(), ("instaprism",)),
    ]

    filtered = filter_backend_specs(
        specs,
        backend_names=["torch"],
        devices=["cpu", "cuda"],
        variants=["poisson"],
    )

    assert [(spec.backend, spec.device) for spec in filtered] == [
        ("torch", "cpu"),
        ("torch", "cuda"),
    ]
    assert all(spec.variants == ("poisson",) for spec in filtered)


def test_filter_backends_accepts_instaprism_variants():
    specs = [
        BackendSpec("instaprism", "n/a", lambda: object(), ("instaprism",)),
        BackendSpec("torch_instaprism", "cpu", lambda: object(), ("instaprism",)),
    ]

    filtered = filter_backend_specs(
        specs,
        backend_names=["instaprism", "torch_instaprism"],
        variants=["instaprism"],
    )

    assert [(spec.backend, spec.device, spec.variants) for spec in filtered] == [
        ("instaprism", "n/a", ("instaprism",)),
        ("torch_instaprism", "cpu", ("instaprism",)),
    ]


def test_accelerated_defaults_select_exact_and_instaprism():
    backends, devices, variants = _apply_accelerated_defaults(None, None, None)

    assert backends == [
        "numpy",
        "torch",
        "instaprism",
        "torch_instaprism",
    ]
    assert devices == ["n/a", "cuda"]
    assert variants == ["exact", "instaprism"]


def test_filter_backends_rejects_unknown_backend():
    specs = [BackendSpec("numpy", "n/a", lambda: object(), ("exact", "poisson"))]

    with pytest.raises(ValueError, match="unknown backend"):
        filter_backend_specs(specs, backend_names=["missing"])


def test_deterministic_benchmark_defaults_do_not_inherit_chain_length(monkeypatch):
    seen: list[dict[str, object]] = []

    class FakeBackend:
        def _theta(self, X, phi):
            theta = np.ones((X.shape[0], phi.shape[0])) / phi.shape[0]
            return theta, np.zeros_like(theta)

        def run_all_joint(self, X, phi, options, n_jobs=1, progress=False):
            seen.append(dict(options))
            theta, theta_cv = self._theta(X, phi)
            return np.ones((X.shape[0], X.shape[1], phi.shape[0])), theta, theta_cv, 0.0

        # Sampler mode routes deterministic methods through the theta-only pass,
        # mirroring run_prism, so the double has to offer it too.
        def run_all_theta_only(self, X, phi, options, n_jobs=1, progress=False):
            seen.append(dict(options))
            return self._theta(X, phi)

    state_names = tuple(f"s{i}" for i in range(73))
    prism = SimpleNamespace(
        mixture=np.ones((2, 3)),
        phi_cell_state=SimpleNamespace(phi=np.ones((73, 3)), cell_names=state_names),
        sample_names=("n0", "n1"),
        gene_names=("g0", "g1", "g2"),
        map={"type": state_names},
        # _initial_posteriors reads this to decide whether the malignant
        # (N, G) slice is one of the statistics it has to accumulate.
        key=None,
    )
    monkeypatch.setattr(
        "benchmarks.benchmark_backends._build_prism_and_options",
        lambda **kwargs: (prism, {"chain_length": 1000, "alpha": 1.0}, {}),
    )
    monkeypatch.setattr(
        "benchmarks.benchmark_backends.available_deconvolution_backends",
        lambda: (
            [
                BackendSpec(
                    "instaprism",
                    "n/a",
                    FakeBackend,
                    ("instaprism",),
                    method="instaprism",
                )
            ],
            [],
        ),
    )

    run_benchmarks(
        modes=["sampler"],
        backend_names=["instaprism"],
        variants=["instaprism"],
    )

    assert seen == [{"alpha": 1.0, "max_iter": 146}]


def test_plot_uncertainty_comparison_writes_png_per_cell_type(tmp_path):
    pytest.importorskip("matplotlib")
    cell_names = ("a", "b")
    gibbs = RunTiming(
        backend="numpy",
        device="n/a",
        workload="workflow",
        variant="exact",
        seconds=1.0,
        theta=np.array([[0.5, 0.5], [0.4, 0.6]]),
        theta_cv=np.array([[0.1, 0.2], [0.15, 0.25]]),
        cell_names=cell_names,
    )
    poisson_gibbs = RunTiming(
        backend="numpy",
        device="n/a",
        workload="workflow",
        variant="poisson",
        seconds=0.5,
        theta=np.array([[0.5, 0.5], [0.4, 0.6]]),
        theta_cv=np.array([[0.09, 0.19], [0.14, 0.24]]),
        method="bayesprism",
        cell_names=cell_names,
    )
    out = tmp_path / "uncertainty.png"

    plot_uncertainty_comparison([gibbs, poisson_gibbs], out)

    assert out.exists()
    assert out.stat().st_size > 0


def test_plot_uncertainty_comparison_skips_when_no_usable_theta_cv(tmp_path, capsys):
    instaprism = RunTiming(
        backend="instaprism",
        device="n/a",
        workload="workflow",
        variant="instaprism",
        seconds=1.0,
        theta=np.array([[0.5, 0.5]]),
        theta_cv=np.array([[np.nan, np.nan]]),
        cell_names=("a", "b"),
    )
    sampler_only = RunTiming(
        backend="numpy",
        device="n/a",
        workload="sampler",
        variant="exact",
        seconds=1.0,
        theta=np.array([[0.5, 0.5]]),
    )
    out = tmp_path / "uncertainty.png"

    plot_uncertainty_comparison([instaprism, sampler_only], out)

    assert not out.exists()
    assert "skipping uncertainty plot" in capsys.readouterr().out


def test_parallelism_presets_resolve_thread_settings():
    serial = resolve_thread_config("serial")
    assert serial.sample_n_jobs == 1
    assert serial.blas_threads == 1
    assert serial.torch_threads == 1

    samples = resolve_thread_config("samples", n_jobs=4)
    assert samples.sample_n_jobs == 4
    assert samples.blas_threads == 1
    assert samples.torch_threads == 1

    torch_cfg = resolve_thread_config("torch", torch_threads=3)
    assert torch_cfg.sample_n_jobs == 1
    assert torch_cfg.blas_threads == 1
    assert torch_cfg.torch_threads == 3

    native = resolve_thread_config("native")
    assert native.sample_n_jobs == 1
    assert native.blas_threads is None
    assert native.torch_threads is None


def test_warm_up_devices_skips_host_only_specs(monkeypatch):
    """``n/a`` and ``cpu`` need no device init, so nothing should be touched."""
    from benchmarks.backend_runtime import BackendSpec, warm_up_devices

    calls: list[str] = []
    monkeypatch.setitem(
        __import__("sys").modules,
        "torch",
        type("_T", (), {"ones": staticmethod(lambda *a, **k: calls.append("ones"))}),
    )
    specs = [
        BackendSpec("numpy", "n/a", lambda: None, ("exact",)),
        BackendSpec("torch_instaprism", "cpu", lambda: None, ("instaprism",)),
    ]
    warm_up_devices(specs)
    assert calls == []


def test_warm_up_devices_touches_each_accelerator_once():
    """One probe per distinct device, and never raises -- a warm-up failure must
    not fail a benchmark, so an unavailable device is simply skipped."""
    from benchmarks.backend_runtime import BackendSpec, warm_up_devices

    specs = [
        BackendSpec("torch_instaprism", "cuda", lambda: None, ("instaprism",)),
        BackendSpec("torch", "cuda", lambda: None, ("exact",)),
        BackendSpec("torch_instaprism", "mps", lambda: None, ("instaprism",)),
    ]
    warm_up_devices(specs)  # no assertion beyond "does not raise"


def _sampler_prism():
    from scprism.types import Prism, RefPhi

    rng = np.random.default_rng(4)
    states = ("t1", "t2", "i1", "i2")
    g = 60
    phi = rng.dirichlet(np.ones(g), size=len(states))
    genes = tuple(f"g{j}" for j in range(g))
    cmap = {"tumor": ("t1", "t2"), "immune": ("i1", "i2")}
    return Prism(
        phi_cell_state=RefPhi(phi, states, genes, 1e-8),
        phi_cell_type=RefPhi(np.stack([phi[:2].sum(0), phi[2:].sum(0)]), tuple(cmap), genes, 1e-8),
        map=cmap,
        key="tumor",
        mixture=rng.poisson(200.0, size=(3, g)).astype(float),
        sample_names=("a", "b", "c"),
    )


@pytest.mark.parametrize("method", ["instaprism"])
def test_sampler_mode_does_not_build_the_cell_state_z(method, monkeypatch):
    """``sampler`` must time the inference ``run_prism`` actually performs.

    Calling ``run_all_joint`` directly made this mode build and ship the
    ``(N, G, K_state)`` Z that ``run_prism`` no longer builds, so ``workflow``
    measured *faster* than ``sampler`` on a discrete GPU despite doing strictly
    more work.
    """
    from benchmarks.benchmark_backends import _run_sampler

    from scprism.sampler.instaprism_backend import InstaPrismBackend

    backend = InstaPrismBackend()

    def _boom(*args, **kwargs):
        raise AssertionError("sampler mode built a cell-state Z via run_all_joint")

    monkeypatch.setattr(backend, "run_all_joint", _boom)
    out = _run_sampler(backend, _sampler_prism(), {"alpha": 1.0}, method, n_jobs=1)
    assert out.theta.shape == (3, 2)


def test_sampler_mode_still_uses_joint_gibbs_not_theta_shortcut():
    """Gibbs has no theta-only shortcut -- its Z is a Monte Carlo average, not a
    function of theta -- so it goes through run_all_joint_merged (when Numba is
    active) or run_all_joint (pure-NumPy fallback), never run_all_theta_only."""
    from benchmarks.benchmark_backends import _run_sampler

    from scprism.sampler.numpy_backend import NumpyGibbsBackend

    control = {"chain_length": 8, "burn_in": 4, "alpha": 1.0, "allocation_sampler": "exact"}

    # Numba path uses merged joint accumulation
    merged_calls: list[str] = []
    backend_nb = NumpyGibbsBackend(use_numba=True)
    orig_merged = backend_nb.run_all_joint_merged

    def _record_merged(*args, **kwargs):
        merged_calls.append("run_all_joint_merged")
        return orig_merged(*args, **kwargs)

    backend_nb.run_all_joint_merged = _record_merged  # type: ignore[method-assign]
    out_nb = _run_sampler(backend_nb, _sampler_prism(), control, "bayesprism", n_jobs=1)
    assert merged_calls == ["run_all_joint_merged"]
    assert out_nb.theta.shape == (3, 2)

    # Pure-NumPy fallback uses run_all_joint
    joint_calls: list[str] = []
    backend_ref = NumpyGibbsBackend(use_numba=False)
    orig_joint = backend_ref.run_all_joint

    def _record_joint(*args, **kwargs):
        joint_calls.append("run_all_joint")
        return orig_joint(*args, **kwargs)

    backend_ref.run_all_joint = _record_joint  # type: ignore[method-assign]
    out_ref = _run_sampler(backend_ref, _sampler_prism(), control, "bayesprism", n_jobs=1)
    assert joint_calls == ["run_all_joint"]
    assert out_ref.theta.shape == (3, 2)


def test_main_saves_finished_rows_before_a_later_crash(monkeypatch, tmp_path):
    """A crash partway through a run must not lose the rows already timed."""
    import json

    from benchmarks import benchmark_backends as bb

    def fake_run_benchmarks(**kwargs):
        timings = [
            RunTiming(
                backend="instaprism",
                device="n/a",
                workload="sampler",
                variant="instaprism",
                seconds=1.5,
                theta=np.full((2, 3), 1 / 3),
                method="instaprism",
            )
        ]
        kwargs["on_timing"](timings)
        raise RuntimeError("simulated crash in the second row")

    monkeypatch.setattr(bb, "run_benchmarks", fake_run_benchmarks)
    monkeypatch.setattr(bb, "_load_r_theta_by_mode", lambda **kwargs: {})
    out = tmp_path / "result.json"
    with pytest.raises(RuntimeError, match="simulated crash"):
        bb.main(["--quick", "--mode", "sampler", "--json-out", str(out)])

    payload = json.loads(out.read_text())
    assert payload["complete"] is False
    assert [(r["backend"], r["seconds"]) for r in payload["rows"]] == [("instaprism", 1.5)]
    assert not out.with_name(out.name + ".tmp").exists()
