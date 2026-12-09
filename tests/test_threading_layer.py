"""Numba's threading layer must be chosen before Torch can poison the choice.

Numba's OpenMP layer and PyTorch's OpenMP runtime cannot both initialize in one
process: the second one in trips over the first and the next ``prange`` with
more than one thread segfaults. ``scprism._threading.pin_threading_layer``
resolves that at import, and these pin the decisions it makes -- including the
one that is easy to get wrong, that the layer is frozen after first use.

The end-to-end proof runs in subprocesses: the failure mode kills the
interpreter, so it cannot be observed in-process.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest

from scprism._threading import pin_threading_layer


def _run(body: str, timeout: int = 600) -> subprocess.CompletedProcess:
    """Run ``body`` in a clean process, with the threading layer *unset*.

    The environment has to be scrubbed rather than inherited:
    ``benchmarks/benchmark_deterministic_gpu_vs_cpu.py`` calls
    ``os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")`` at module
    scope, and pytest imports it during collection, so a full-suite run leaves
    that variable set in the parent for every subprocess started afterwards.
    Inheriting it makes these tests pass or fail depending on which other files
    were collected -- which is the same class of order-dependence they exist to
    rule out.
    """
    env = {k: v for k, v in os.environ.items() if k != "NUMBA_THREADING_LAYER"}
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(body)],
        capture_output=True,
        text=True,
        env=env,
        timeout=timeout,
    )


def test_pin_is_idempotent_and_reports_a_real_layer():
    first = pin_threading_layer()
    assert first == pin_threading_layer() == pin_threading_layer()
    assert first in {"omp", "workqueue", "tbb", "unavailable"}


def test_importing_scprism_pins_the_layer():
    """Not merely importable -- the import must leave a layer decided, since a
    later ``import torch`` cannot be intercepted."""
    done = _run(
        """
        import scprism, numba
        print(numba.threading_layer())
        """
    )
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip().splitlines()[-1] in {"omp", "workqueue", "tbb"}


@pytest.mark.slow
@pytest.mark.parametrize("torch_first", [True, False])
def test_numpy_backend_survives_threads_alongside_torch(torch_first):
    """The actual crash, through the public API, in both import orders.

    Without the pin, ``torch_first`` exits 139 here for every method.
    """
    pytest.importorskip("torch")
    body = textwrap.dedent(
        """
        import numpy as np
        import scprism, numba
        from scprism.types import Prism, RefPhi

        rng = np.random.default_rng(0)
        K, G, N = 6, 600, 10
        states = tuple(f"s{i}" for i in range(K))
        phi = rng.dirichlet(np.ones(G), size=K)
        genes = tuple(f"g{j}" for j in range(G))
        prism = Prism(
            phi_cell_state=RefPhi(phi, states, genes, 1e-8),
            phi_cell_type=RefPhi(
                np.stack([phi[:3].sum(0), phi[3:].sum(0)]), ("a", "b"), genes, 1e-8
            ),
            map={"a": states[:3], "b": states[3:]},
            key="a",
            mixture=rng.poisson(200.0, size=(N, G)).astype(float),
            sample_names=tuple(f"n{i}" for i in range(N)),
        )
        for method in ("instaprism",):
            scprism.run_prism(
                prism, method=method, backend="numpy", n_jobs=8, update_gibbs=False
            )
        print("layer", numba.threading_layer())
        """
    )
    prologue = "import torch\n" if torch_first else ""
    done = _run(prologue + body)
    assert done.returncode == 0, (
        f"returncode={done.returncode} (139 = SIGSEGV)\n{done.stdout}\n{done.stderr[-2000:]}"
    )
    layer = done.stdout.strip().splitlines()[-1].split()[-1]
    # Torch already loaded leaves no safe OpenMP option; otherwise omp is kept,
    # since it is ~16% faster and a later torch import can no longer break it.
    assert layer == "workqueue" if torch_first else layer in {"omp", "workqueue", "tbb"}


@pytest.mark.slow
def test_a_layer_frozen_before_the_pin_is_reported_not_silently_accepted():
    """The one case the pin cannot fix: something else initialized ``omp``
    first. It must warn rather than let a bare SIGSEGV happen later."""
    pytest.importorskip("torch")
    done = _run(
        """
        import warnings
        import torch
        import numba
        numba.get_num_threads()          # freezes the layer as 'omp'
        from scprism._threading import pin_threading_layer
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            layer = pin_threading_layer()
        # Count only ours -- unrelated deprecation warnings from torch/numba
        # can land in the same window and are not what this is asserting.
        mine = [
            w for w in caught
            if issubclass(w.category, RuntimeWarning)
            and "threading layer" in str(w.message)
        ]
        print(layer, len(mine), "NUMBA_THREADING_LAYER" in str(mine[0].message) if mine else "-")
        """
    )
    assert done.returncode == 0, done.stderr[-2000:]
    layer, count, names_the_fix = done.stdout.strip().splitlines()[-1].split()
    assert layer == "omp"
    assert int(count) == 1, "expected exactly one threading-layer warning"
    assert names_the_fix == "True", "the warning must name the env var that fixes it"


# ---------------------------------------------------------------------------
# set_numba_threads: n_jobs above the hardware ceiling
# ---------------------------------------------------------------------------


def test_set_numba_threads_clamps_to_the_process_ceiling():
    """``numba.set_num_threads`` raises above ``NUMBA_NUM_THREADS``.

    So ``run_prism(n_jobs=16)`` on a 2-core CI runner, a cgroup-limited
    container or a small VM used to fail with "The number of threads must be
    between 1 and N" rather than just using what it has. Every call site
    clamped against the work available but none against the hardware.
    """
    import numba

    from scprism._threading import set_numba_threads

    ceiling = int(numba.config.NUMBA_NUM_THREADS)
    assert set_numba_threads(ceiling * 4) == ceiling
    assert numba.get_num_threads() == ceiling
    assert set_numba_threads(1) == 1
    # Zero and negatives would also raise; they floor to one thread.
    assert set_numba_threads(0) == 1
    assert set_numba_threads(-3) == 1


def test_batch_kernels_accept_more_jobs_than_threads_exist():
    """The regression this guards: a kernel called with n_jobs > ceiling."""
    import numba

    from scprism.joint_post import merge_plan
    from scprism.sampler._allocation import expected_z_merged, expected_z_stats

    rng = np.random.default_rng(0)
    cell_names = ("s0", "s1", "s2")
    map_ = {"a": ("s0", "s1"), "b": ("s2",)}
    phi_gk = np.ascontiguousarray(rng.uniform(0.2, 1.0, (3, 12)).T)
    theta = rng.dirichlet(np.ones(3), size=4)
    X = rng.poisson(200, (4, 12)).astype(np.float64)
    order, starts, _ = merge_plan(cell_names, map_)
    too_many = int(numba.config.NUMBA_NUM_THREADS) * 4

    merged = expected_z_merged(X, phi_gk, theta, order, starts, n_jobs=too_many)
    Z_gt, mal = expected_z_stats(X, phi_gk, theta, order, starts, mal_idx=0, n_jobs=too_many)

    assert merged.shape == (4, 12, 2)
    np.testing.assert_allclose(Z_gt, merged.sum(axis=0), rtol=1e-13)
    np.testing.assert_array_equal(mal, merged[:, :, 0])
