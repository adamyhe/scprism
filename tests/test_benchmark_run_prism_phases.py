from __future__ import annotations

import pytest
from benchmarks.backend_runtime import BackendSpec
from benchmarks.benchmark_run_prism_phases import (
    PHASES,
    PhaseTiming,
    _one_cycle,
    _render,
    _sync,
    main,
)


def _timing(**seconds: float) -> PhaseTiming:
    return PhaseTiming(
        method="instaprism",
        backend="torch_instaprism",
        device="cuda",
        acceleration="cuda",
        seconds=dict(seconds),
    )


def test_phases_match_run_prism_phase_names():
    """The rows must be run_prism's own phases, or the table means nothing."""
    from scprism.run_prism import run_prism  # noqa: F401

    assert PHASES == ("initial inference", "reference update", "final theta")


def test_total_sums_phases():
    t = _timing(**{"initial inference": 0.2, "reference update": 0.3, "final theta": 0.5})
    assert t.total == pytest.approx(1.0)


def test_render_reports_percentages_that_sum_to_one_hundred():
    t = _timing(**{"initial inference": 0.25, "reference update": 0.25, "final theta": 0.5})
    table = _render([t])

    assert "25.0%" in table
    assert "50.0%" in table
    assert "1.000" in table
    # header + separator + one row
    assert len(table.splitlines()) == 3


def test_render_includes_every_phase_column():
    table = _render([_timing(**dict.fromkeys(PHASES, 1.0))])
    header = table.splitlines()[0]
    for phase in PHASES:
        assert phase.split()[0] in header


def test_sync_tolerates_missing_hook():
    _sync(None)  # CPU specs have no synchronize callable


def test_sync_calls_hook():
    calls: list[int] = []
    _sync(lambda: calls.append(1))
    assert calls == [1]


def test_one_cycle_synchronizes_around_device_phases():
    """Without syncs at the phase boundaries an async queue misattributes work.

    Guards the property the script exists for: the E-step's kernels must not be
    charged to whichever later phase happens to block on them.
    """
    from benchmarks.benchmark_backends import _build_prism_and_options

    prism, _, optimization_options = _build_prism_and_options(quick=True, full=False)
    from scprism.sampler.instaprism_backend import InstaPrismBackend

    calls: list[str] = []
    spec = BackendSpec(
        backend="instaprism",
        device="n/a",
        factory=InstaPrismBackend,
        variants=("instaprism",),
        synchronize=lambda: calls.append("sync"),
        method="instaprism",
        acceleration="numba",
    )
    options = dict(InstaPrismBackend().normalize_options({}))
    seconds = _one_cycle(spec, prism, options, optimization_options, n_jobs=1)

    assert set(seconds) == set(PHASES)
    assert all(v > 0 for v in seconds.values())
    # Two syncs bracket initial inference, two bracket final theta. The M-step is
    # host-only, so it is deliberately not bracketed.
    assert len(calls) == 4


def test_main_rejects_filters_that_match_nothing(capsys):
    rc = main(["--quick", "--backends", "instaprism", "--variants", "exact"])
    assert rc == 1
    assert "No backends matched" in capsys.readouterr().err


def test_main_runs_end_to_end_on_cpu(capsys):
    rc = main(
        [
            "--quick",
            "--backends",
            "instaprism",
            "--variants",
            "instaprism",
            "--n-jobs",
            "1",
            "--repeats",
            "1",
            "--no-warmup",
        ]
    )
    out = capsys.readouterr().out
    assert rc == 0
    for phase in PHASES:
        assert phase.split()[0] in out
    assert "instaprism" in out
