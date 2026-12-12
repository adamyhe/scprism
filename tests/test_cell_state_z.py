"""The optional cell-state posterior Z.

``run_prism`` drops it by default: it is the largest object the pipeline builds
(1.6 GB for the 169-sample GBM reference at K=73), nothing inside the library
reads it -- the reference update and the final theta pass both consume the
cell-*type* Z -- and its only consumer is ``get_exp(..., "state")``. These pin
that the two paths agree, that the flag brings it back, and that the accessor
says how.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest

from scprism.extract import get_exp, get_fraction
from scprism.joint_post import merge_k, merge_plan
from scprism.run_prism import run_prism
from scprism.types import JointPost, Prism, RefPhi

CELL_MAP = {"tumor": ("t1", "t2", "t3"), "immune": ("i1", "i2"), "stroma": ("s1",)}
STATE_NAMES = ("t1", "t2", "t3", "i1", "i2", "s1")


def _prism(seed: int = 11, n: int = 3, g: int = 40) -> Prism:
    rng = np.random.default_rng(seed)
    phi = rng.dirichlet(np.ones(g), size=len(STATE_NAMES))
    X = rng.poisson(200.0, size=(n, g)).astype(np.float64)
    genes = tuple(f"g{j}" for j in range(g))
    type_phi = np.stack(
        [phi[[STATE_NAMES.index(s) for s in states]].sum(axis=0) for states in CELL_MAP.values()]
    )
    return Prism(
        phi_cell_state=RefPhi(phi, STATE_NAMES, genes, 1e-8),
        phi_cell_type=RefPhi(type_phi, tuple(CELL_MAP), genes, 1e-8),
        map={k: tuple(v) for k, v in CELL_MAP.items()},
        key="tumor",
        mixture=X,
        sample_names=tuple(f"s{i}" for i in range(n)),
    )


def test_merge_plan_groups_states_in_map_order():
    state_order, type_start, cell_types = merge_plan(STATE_NAMES, CELL_MAP)
    assert cell_types == ("tumor", "immune", "stroma")
    np.testing.assert_array_equal(type_start, [0, 3, 5, 6])
    np.testing.assert_array_equal(state_order, [0, 1, 2, 3, 4, 5])


def test_merge_k_without_z_says_which_flag_brings_it_back():
    n, k = 3, len(STATE_NAMES)
    post = JointPost(
        Z=None,
        theta=np.full((n, k), 1 / k),
        theta_cv=np.zeros((n, k)),
        constant=0.0,
        sample_names=tuple(f"s{i}" for i in range(n)),
        gene_names=tuple(f"g{j}" for j in range(40)),
        cell_names=STATE_NAMES,
    )
    with pytest.raises(ValueError, match="keep_cell_state_z=True"):
        merge_k(post, CELL_MAP)


@pytest.mark.parametrize("method", ["instaprism", "bayesprism"])
def test_dropping_the_state_z_changes_nothing_else(method):
    prism = _prism()
    options = (
        dict(chain_length=60, burn_in=30, thinning=1, seed=4)
        if method == "bayesprism"
        else dict(max_iter=100, tol=1e-10)
    )
    dropped = run_prism(prism, method=method, update_gibbs=False, inference_options=options)
    kept = run_prism(
        prism,
        method=method,
        update_gibbs=False,
        inference_options=options,
        keep_cell_state_z=True,
    )
    assert dropped.posterior_initial_cell_state.Z is None
    assert kept.posterior_initial_cell_state.Z.shape == (3, 40, len(STATE_NAMES))
    # The cell-type statistics are what everything downstream uses, and they
    # come out the same either way. The two runs store different
    # representations -- the dropped one keeps only the statistics, the kept
    # one still has the block from run_all_joint -- so the malignant slice is
    # compared through the accessor that reads either (Tier 8 item 1).
    a, b = dropped.posterior_initial_cell_type, kept.posterior_initial_cell_type
    np.testing.assert_allclose(a.z_gt(), b.z_gt(), atol=1e-12)
    if a.Z_ng_mal_idx >= 0:
        np.testing.assert_allclose(a.z_ng(a.Z_ng_mal_idx), b.z_ng(a.Z_ng_mal_idx), atol=1e-12)
    np.testing.assert_allclose(
        dropped.posterior_initial_cell_state.theta,
        kept.posterior_initial_cell_state.theta,
        atol=1e-12,
    )


@pytest.mark.parametrize("method", ["instaprism"])
def test_deterministic_methods_never_ask_for_a_cell_state_z(method, monkeypatch):
    """The point of the shortcut is that ``run_all_joint`` is not called at all:
    theta determines the allocations, so the cell-state block is never built.
    Without this, a regression could silently fall back and only show up as wall
    clock."""
    from scprism.sampler.instaprism_backend import InstaPrismBackend

    cls = InstaPrismBackend

    def _boom(*args, **kwargs):
        raise AssertionError("run_all_joint should not be reached")

    monkeypatch.setattr(cls, "run_all_joint", _boom)
    scp = run_prism(
        _prism(), method=method, update_gibbs=False, inference_options=dict(max_iter=50)
    )
    assert scp.posterior_initial_cell_state.Z is None
    # Nor is the (N, G, T) block built: only the statistics update_reference
    # reads (Tier 8 item 1).
    assert scp.posterior_initial_cell_type.Z is None
    assert scp.posterior_initial_cell_type.z_gt().shape == (40, len(CELL_MAP))

    # ...and it *is* used when the caller asks for the cell-state block back.
    with pytest.raises(AssertionError, match="should not be reached"):
        run_prism(
            _prism(),
            method=method,
            update_gibbs=False,
            inference_options=dict(max_iter=50),
            keep_cell_state_z=True,
        )


def test_gibbs_uses_merged_joint_and_never_takes_theta_shortcut():
    """Gibbs Z is a Monte Carlo average over sampled allocations, not a function
    of theta, so it never takes the deterministic theta-only shortcut. With
    Numba enabled it accumulates cell-type Z directly via run_all_joint_merged
    when keep_cell_state_z=False, and falls back to run_all_joint when
    keep_cell_state_z=True."""
    from scprism.sampler.numpy_backend import NumpyGibbsBackend

    merged_calls = []
    joint_calls = []
    orig_merged = NumpyGibbsBackend.run_all_joint_merged
    orig_joint = NumpyGibbsBackend.run_all_joint

    def _spy_merged(self, *args, **kwargs):
        merged_calls.append(1)
        return orig_merged(self, *args, **kwargs)

    def _spy_joint(self, *args, **kwargs):
        joint_calls.append(1)
        return orig_joint(self, *args, **kwargs)

    NumpyGibbsBackend.run_all_joint_merged = _spy_merged
    NumpyGibbsBackend.run_all_joint = _spy_joint
    try:
        scp = run_prism(
            _prism(),
            method="bayesprism",
            update_gibbs=False,
            inference_options=dict(chain_length=40, burn_in=20, thinning=1, seed=1),
        )
        scp_keep = run_prism(
            _prism(),
            method="bayesprism",
            update_gibbs=False,
            keep_cell_state_z=True,
            inference_options=dict(chain_length=40, burn_in=20, thinning=1, seed=1),
        )
    finally:
        NumpyGibbsBackend.run_all_joint_merged = orig_merged
        NumpyGibbsBackend.run_all_joint = orig_joint
    assert merged_calls == [1]
    assert joint_calls == [1]
    assert scp.posterior_initial_cell_state.Z is None
    assert scp.posterior_initial_cell_type.Z.shape == (3, 40, len(CELL_MAP))
    assert scp_keep.posterior_initial_cell_state.Z is not None
    assert scp_keep.posterior_initial_cell_state.Z.shape == (3, 40, 6)


def test_parallel_is_safe_tracks_the_openmp_conflict(monkeypatch):
    """It must read the layer Numba is actually running, not the environment.

    ``pin_threading_layer`` selects ``workqueue`` programmatically, so
    ``NUMBA_THREADING_LAYER`` can be unset in a process that is nonetheless
    running ``workqueue`` and perfectly safe to thread.
    """
    numba = pytest.importorskip("numba")
    from scprism.sampler import _allocation

    monkeypatch.delitem(sys.modules, "torch", raising=False)
    assert _allocation._parallel_is_safe() is True

    monkeypatch.setitem(sys.modules, "torch", object())
    monkeypatch.setattr(numba, "threading_layer", lambda: "omp")
    assert _allocation._parallel_is_safe() is False

    monkeypatch.setattr(numba, "threading_layer", lambda: "workqueue")
    assert _allocation._parallel_is_safe() is True
    monkeypatch.setattr(numba, "threading_layer", lambda: "tbb")
    assert _allocation._parallel_is_safe() is True


def test_parallel_is_safe_falls_back_to_the_env_var_before_a_layer_exists(monkeypatch):
    """Asking Numba for the layer would *freeze* it, so an uninitialized layer
    must not be resolved by asking -- it falls back to the environment."""
    numba = pytest.importorskip("numba")
    from scprism.sampler import _allocation

    def _uninitialized():
        raise ValueError("Threading layer is not initialized.")

    monkeypatch.setitem(sys.modules, "torch", object())
    monkeypatch.setattr(numba, "threading_layer", _uninitialized)
    monkeypatch.delenv("NUMBA_THREADING_LAYER", raising=False)
    assert _allocation._parallel_is_safe() is False
    monkeypatch.setenv("NUMBA_THREADING_LAYER", "workqueue")
    assert _allocation._parallel_is_safe() is True


@pytest.mark.slow
def test_torch_backend_with_threads_does_not_segfault():
    """Regression for a real SIGSEGV: Numba's OpenMP threading layer crashes
    when a parallel region runs in a process that has also loaded Torch (the
    same reason ``joint_post._merge_z_nb`` is serial), and building the merged
    Z put such a region on the path a Torch backend takes. Two things now keep
    this green -- the device build in ``_expected_z_merged``, which never
    reaches Numba at all, and ``_parallel_is_safe`` behind it -- so this pins
    the outcome a user sees rather than either mechanism. Needs its own process
    (the failure mode kills the interpreter) and ``n_jobs > 1`` (one thread
    makes the region degenerate).
    """
    pytest.importorskip("torch")
    script = textwrap.dedent(
        """
        import numpy as np
        from scprism.run_prism import run_prism
        from scprism.types import Prism, RefPhi

        rng = np.random.default_rng(0)
        K, G, N = 6, 400, 8
        states = tuple(f"s{i}" for i in range(K))
        cmap = {"a": states[:3], "b": states[3:]}
        phi = rng.dirichlet(np.ones(G), size=K)
        genes = tuple(f"g{j}" for j in range(G))
        type_phi = np.stack([phi[:3].sum(0), phi[3:].sum(0)])
        prism = Prism(
            phi_cell_state=RefPhi(phi, states, genes, 1e-8),
            phi_cell_type=RefPhi(type_phi, ("a", "b"), genes, 1e-8),
            map=cmap,
            key="a",
            mixture=rng.poisson(200.0, size=(N, G)).astype(float),
            sample_names=tuple(f"n{i}" for i in range(N)),
        )
        scp = run_prism(
            prism, method="instaprism", backend="torch_cpu", n_jobs=4, update_gibbs=False
        )
        # Statistics, not the block: see Tier 8 item 1. All this needs is
        # proof the run completed without the segfault this test is about.
        assert scp.posterior_initial_cell_type.Z is None
        assert scp.posterior_initial_cell_type.z_gt().shape == (G, 2)
        print("ok")
        """
    )
    env = {k: v for k, v in os.environ.items() if k != "NUMBA_THREADING_LAYER"}
    done = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, env=env, timeout=600
    )
    assert done.returncode == 0, (
        f"returncode={done.returncode} (139 = SIGSEGV)\n{done.stdout}\n{done.stderr[-2000:]}"
    )


def test_state_fractions_do_not_need_the_state_z():
    """get_fraction reads theta, which is always kept."""
    prism = _prism()
    scp = run_prism(
        prism, method="instaprism", update_gibbs=False, inference_options=dict(max_iter=50)
    )
    frame = get_fraction(scp, which_theta="initial", state_or_type="state")
    assert frame.shape == (3, len(STATE_NAMES))
    np.testing.assert_allclose(frame.to_numpy().sum(axis=1), np.ones(3), atol=1e-10)


def test_get_exp_state_level_reports_how_to_get_the_block_back():
    prism = _prism()
    options = dict(max_iter=50, tol=1e-10)
    dropped = run_prism(prism, method="instaprism", update_gibbs=False, inference_options=options)
    with pytest.raises(ValueError, match="keep_cell_state_z=True"):
        get_exp(dropped, cell_name="t1", state_or_type="state")
    # Cell-type expression still works: that block is always built.
    assert get_exp(dropped, cell_name="tumor", state_or_type="type").shape == (3, 40)

    kept = run_prism(
        prism,
        method="instaprism",
        update_gibbs=False,
        inference_options=options,
        keep_cell_state_z=True,
    )
    assert get_exp(kept, cell_name="t1", state_or_type="state").shape == (3, 40)


def test_torch_backends_build_the_merged_z_on_device(monkeypatch):
    """A Torch backend must not fall back to the host kernel.

    Not a performance nicety: ``_parallel_is_safe`` refuses Numba threads in a
    process that has imported Torch, so the host kernel there is *serial* --
    213 ms against 44 ms on device at the GBM scale.
    """
    pytest.importorskip("torch")
    from scprism.sampler import _allocation

    def _boom(*args, **kwargs):
        raise AssertionError("Torch backend fell back to the host statistics kernel")

    monkeypatch.setattr(_allocation, "expected_z_stats", _boom)
    scp = run_prism(_prism(), method="instaprism", backend="torch_cpu", update_gibbs=False)
    assert scp.posterior_initial_cell_state.Z is None
    assert scp.posterior_initial_cell_type.z_gt().shape == (40, len(CELL_MAP))


@pytest.mark.parametrize("chunk_size", [None, 1, 2])
def test_device_merged_z_matches_the_host_kernel(chunk_size):
    """Including the case the two implementations guard differently: a gene
    with no reference mass, where ``denom`` is exactly zero."""
    torch = pytest.importorskip("torch")
    from scprism.sampler._allocation import expected_z_merged
    from scprism.sampler.torch_backend import _expected_z_merged_torch

    rng = np.random.default_rng(5)
    N, G, K = 5, 60, len(STATE_NAMES)
    X = rng.poisson(200.0, size=(N, G)).astype(np.float64)
    phi_gk = rng.random((G, K))
    phi_gk[:4] = 0.0  # zero-mass genes
    theta = rng.dirichlet(np.ones(K), size=N)
    state_order, type_start, _ = merge_plan(STATE_NAMES, CELL_MAP)

    host = expected_z_merged(X, phi_gk, theta, state_order, type_start)
    device = _expected_z_merged_torch(
        X, phi_gk, theta, state_order, type_start, torch.device("cpu"), torch.float64, chunk_size
    )
    assert device.shape == host.shape
    assert not np.isnan(device).any()
    assert (device[:, :4, :] == 0.0).all()
    np.testing.assert_allclose(device, host, rtol=1e-12, atol=0.0)


# ---------------------------------------------------------------------------
# The device statistics path (Tier 8 item 1) on real CUDA
# ---------------------------------------------------------------------------


def _torch_gpu_backends() -> list[str]:
    """Whichever GPU backends this machine actually has.

    Parametrized rather than pinned to CUDA so the device path gets real
    coverage wherever the suite runs: it is one function
    (``_expected_z_stats_torch``) for both devices, so MPS exercises the same
    code, and CUDA additionally exercises its own float32 semantics.
    """
    try:
        # torch first: importing the helpers succeeds without it, but calling
        # them raises NameError on the module-global ``torch`` they close over,
        # which an ImportError guard does not catch.
        import torch  # noqa: F401

        from scprism.sampler.torch_backend import cuda_is_available, mps_is_available
    except ImportError:
        return []
    return [
        name
        for name, available in (
            ("torch_cuda", cuda_is_available()),
            ("torch_mps", mps_is_available()),
        )
        if available
    ]


_GPU_BACKENDS = _torch_gpu_backends()
gpu_only = pytest.mark.skipif(not _GPU_BACKENDS, reason="no Torch GPU device available")


@gpu_only
@pytest.mark.parametrize("backend", _GPU_BACKENDS)
@pytest.mark.parametrize("method", ["instaprism"])
def test_device_statistics_path_matches_the_host_kernel(method, backend):
    """``_expected_z_stats_torch`` against the Numba kernel, on real CUDA.

    This exists because nothing else covered it. The device statistics path is
    new, and the only CUDA ``run_prism`` equivalence test uses ``bayesprism``,
    which routes through ``run_all_joint`` and never reaches it -- so a suite
    pass said nothing about this code. Tier 9 already shipped a device path
    that was silently wrong on hardware the dev machine does not have (the
    dropped Triton dispatch); this is the test that class of mistake calls for.

    float32 on device against float64 on the host, so the tolerances are the
    device's rounding rather than an equivalence claim. Measured ~1e-7 on MPS,
    against the 2e-5 asserted here -- loose enough not to flake, tight enough
    that a real defect (orders of magnitude, not ulps) still fails.
    """
    prism = _prism()
    gpu = run_prism(
        prism,
        method=method,
        backend=backend,
        update_gibbs=True,
        inference_options=dict(max_iter=50),
    )
    host = run_prism(
        prism,
        method=method,
        backend="numpy",
        update_gibbs=True,
        inference_options=dict(max_iter=50),
    )

    g_ct, h_ct = gpu.posterior_initial_cell_type, host.posterior_initial_cell_type
    assert g_ct.Z is None and h_ct.Z is None
    assert g_ct.Z_ng_mal_idx == h_ct.Z_ng_mal_idx >= 0

    # The statistics the reference update consumes.
    np.testing.assert_allclose(g_ct.z_gt(), h_ct.z_gt(), rtol=2e-5)
    np.testing.assert_allclose(g_ct.Z_ng_mal, h_ct.Z_ng_mal, rtol=2e-5)
    # And that they carried through to the same reference and final theta.
    np.testing.assert_allclose(
        gpu.reference_update.psi_mal, host.reference_update.psi_mal, rtol=1e-4
    )
    np.testing.assert_allclose(gpu.posterior_theta_f.theta, host.posterior_theta_f.theta, atol=1e-4)


@gpu_only
@pytest.mark.parametrize("backend", _GPU_BACKENDS)
def test_device_rebuild_matches_the_statistics_it_replaced(backend):
    """get_exp must still work off a GPU-fitted result."""
    scp = run_prism(
        _prism(),
        method="instaprism",
        backend=backend,
        update_gibbs=False,
        inference_options=dict(max_iter=50),
    )
    jp = scp.posterior_initial_cell_type
    assert jp.Z is None

    from scprism.run_prism import rebuild_cell_type_z

    rebuilt = rebuild_cell_type_z(scp)
    # Rebuilt on the host in float64 from a float32 fit, so this is the
    # device's rounding rather than an exactness claim.
    np.testing.assert_allclose(rebuilt.sum(axis=0), jp.z_gt(), rtol=2e-5)
    np.testing.assert_allclose(rebuilt[:, :, jp.Z_ng_mal_idx], jp.Z_ng_mal, rtol=2e-5)

    df = get_exp(scp, "tumor", state_or_type="type")
    assert df.shape == (3, 40)
