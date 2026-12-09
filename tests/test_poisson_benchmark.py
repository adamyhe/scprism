from __future__ import annotations

import numpy as np
import pytest
from benchmarks.poisson_allocations import (
    RunTiming,
    format_markdown_table,
    rows_to_jsonable,
    summarize_results,
)


def test_summarize_results_computes_speedup_and_deltas():
    exact_theta = np.array([[0.2, 0.8], [0.5, 0.5]])
    poisson_theta = np.array([[0.25, 0.75], [0.55, 0.45]])
    r_theta = np.array([[0.1, 0.9], [0.5, 0.5]])

    rows = summarize_results(
        [
            RunTiming("numpy", "sampler", "exact", 2.0, exact_theta),
            RunTiming("numpy", "sampler", "poisson", 1.0, poisson_theta),
        ],
        {"sampler": r_theta},
    )

    assert rows[0].speedup_vs_exact == 1.0
    assert rows[0].max_theta_delta_vs_exact == 0.0
    assert rows[0].max_theta_delta_vs_r == pytest.approx(0.1)
    assert rows[1].speedup_vs_exact == 2.0
    assert rows[1].max_theta_delta_vs_exact == pytest.approx(0.05)
    assert rows[1].max_theta_delta_vs_r == pytest.approx(0.15)


def test_markdown_table_and_json_schema_include_required_fields():
    rows = summarize_results(
        [RunTiming("torch_cpu", "workflow", "exact", 3.0, np.array([[1.0]]))],
        {"workflow": None},
    )

    table = format_markdown_table(rows)
    assert "speedup vs exact" in table
    assert "max theta delta vs R" in table
    assert "| torch_cpu | workflow | exact |" in table
    assert "n/a" in table

    payload = rows_to_jsonable(rows)
    assert set(payload[0]) == {
        "backend",
        "mode",
        "allocation_sampler",
        "seconds",
        "speedup_vs_exact",
        "max_theta_delta_vs_exact",
        "max_theta_delta_vs_r",
    }
