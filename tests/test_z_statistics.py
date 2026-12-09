"""``expected_z_stats`` against the ``(N, G, T)`` block it replaces.

Tier 8 item 1: ``update_reference`` only ever reads ``Z.sum(axis=0)`` and, in
tumor mode, one ``Z[:, :, mal_idx]`` slice. These tests pin that the
statistics computed directly agree with the ones taken from the full block,
which is what makes not building it safe.
"""

from __future__ import annotations

import numpy as np
import pytest

from scprism.joint_post import merge_plan
from scprism.sampler._allocation import expected_z_merged, expected_z_stats


def _case(N: int = 5, G: int = 40, seed: int = 0):
    """A cell-state reference with an uneven state-per-type map."""
    rng = np.random.default_rng(seed)
    cell_names = ("s0", "s1", "s2", "s3", "s4")
    map_ = {"tumor": ("s0", "s2"), "env-a": ("s1",), "env-b": ("s3", "s4")}
    K = len(cell_names)
    phi = rng.uniform(0.1, 1.0, (K, G))
    phi /= phi.sum(axis=1, keepdims=True)
    phi_gk = np.ascontiguousarray(phi.T)
    theta = rng.dirichlet(np.ones(K), size=N)
    X = rng.poisson(300, (N, G)).astype(np.float64)
    order, starts, cell_types = merge_plan(cell_names, map_)
    return X, phi_gk, theta, order, starts, cell_types


@pytest.mark.parametrize("n_jobs", [1, 4])
def test_gt_matches_summing_the_full_block(n_jobs):
    X, phi_gk, theta, order, starts, _ = _case()
    Z = expected_z_merged(X, phi_gk, theta, order, starts, n_jobs=1)

    Z_gt, mal = expected_z_stats(X, phi_gk, theta, order, starts, n_jobs=n_jobs)

    assert mal is None
    assert Z_gt.shape == (X.shape[1], starts.shape[0] - 1)
    # Same per-sample kernel, so this differs only by reduction order against
    # NumPy's pairwise sum -- see expected_z_stats' docstring.
    np.testing.assert_allclose(Z_gt, Z.sum(axis=0), rtol=1e-13, atol=0)


def test_serial_gt_is_bitwise_equal_to_a_sequential_sum():
    """At n_jobs=1 there is no thread reduction, so nothing should drift."""
    X, phi_gk, theta, order, starts, _ = _case(seed=1)
    Z = expected_z_merged(X, phi_gk, theta, order, starts, n_jobs=1)

    Z_gt, _ = expected_z_stats(X, phi_gk, theta, order, starts, n_jobs=1)

    expected = np.zeros_like(Z_gt)
    for n in range(X.shape[0]):
        expected += Z[n]
    np.testing.assert_array_equal(Z_gt, expected)


@pytest.mark.parametrize("mal_idx", [0, 1, 2])
@pytest.mark.parametrize("n_jobs", [1, 4])
def test_malignant_slice_is_bitwise_equal(mal_idx, n_jobs):
    """The (N, G) slice is copied out of the same kernel, so it must be exact."""
    X, phi_gk, theta, order, starts, _ = _case(seed=2)
    Z = expected_z_merged(X, phi_gk, theta, order, starts, n_jobs=1)

    Z_gt, mal = expected_z_stats(X, phi_gk, theta, order, starts, mal_idx=mal_idx, n_jobs=n_jobs)

    assert mal is not None
    np.testing.assert_array_equal(mal, Z[:, :, mal_idx])
    np.testing.assert_allclose(Z_gt, Z.sum(axis=0), rtol=1e-13, atol=0)


def test_zero_mass_genes_give_zero_rather_than_nan():
    """A gene with no reference mass makes denom exactly 0 in the kernel."""
    X, phi_gk, theta, order, starts, _ = _case(seed=3)
    phi_gk = phi_gk.copy()
    phi_gk[7, :] = 0.0  # no state has mass at gene 7
    Z = expected_z_merged(X, phi_gk, theta, order, starts, n_jobs=1)

    Z_gt, mal = expected_z_stats(X, phi_gk, theta, order, starts, mal_idx=0, n_jobs=1)

    assert np.isfinite(Z_gt).all()
    assert np.isfinite(mal).all()
    np.testing.assert_array_equal(Z_gt[7], np.zeros(starts.shape[0] - 1))
    np.testing.assert_array_equal(mal[:, 7], np.zeros(X.shape[0]))
    np.testing.assert_allclose(Z_gt, Z.sum(axis=0), rtol=1e-13, atol=0)


def test_single_sample():
    X, phi_gk, theta, order, starts, _ = _case(N=1, seed=4)
    Z = expected_z_merged(X, phi_gk, theta, order, starts, n_jobs=1)

    Z_gt, mal = expected_z_stats(X, phi_gk, theta, order, starts, mal_idx=0, n_jobs=4)

    np.testing.assert_allclose(Z_gt, Z.sum(axis=0), rtol=1e-13, atol=0)
    np.testing.assert_array_equal(mal, Z[:, :, 0])


def test_rejects_an_out_of_range_malignant_index():
    X, phi_gk, theta, order, starts, cell_types = _case()
    with pytest.raises(ValueError, match="mal_idx must be -1 or a cell-type index"):
        expected_z_stats(X, phi_gk, theta, order, starts, mal_idx=len(cell_types))


def test_is_far_smaller_than_the_block_it_replaces():
    """The whole point: the statistics are orders of magnitude smaller."""
    X, phi_gk, theta, order, starts, _ = _case(N=20, G=500)
    Z = expected_z_merged(X, phi_gk, theta, order, starts, n_jobs=1)

    gt_only, _ = expected_z_stats(X, phi_gk, theta, order, starts)
    gt, mal = expected_z_stats(X, phi_gk, theta, order, starts, mal_idx=0)

    assert gt_only.nbytes < Z.nbytes / 15
    # Tumor mode cannot beat (N, G): RefTumor.psi_mal is that shape.
    assert gt.nbytes + mal.nbytes < Z.nbytes / 2


# ---------------------------------------------------------------------------
# End to end: run_prism keeps the statistics, and the block is rebuildable
# ---------------------------------------------------------------------------


def _tumor_prism(N: int = 4, G: int = 30, seed: int = 7):
    from scprism.types import Prism, RefPhi

    rng = np.random.default_rng(seed)
    state_names = ("t0", "t1", "i0", "s0")
    map_ = {"tumor": ("t0", "t1"), "immune": ("i0",), "stroma": ("s0",)}
    phi_cs = rng.uniform(0.2, 1.0, (len(state_names), G))
    phi_cs /= phi_cs.sum(axis=1, keepdims=True)
    phi_ct = rng.uniform(0.2, 1.0, (len(map_), G))
    phi_ct /= phi_ct.sum(axis=1, keepdims=True)
    gene_names = tuple(f"g{g}" for g in range(G))
    return Prism(
        phi_cell_state=RefPhi(
            phi=phi_cs, cell_names=state_names, gene_names=gene_names, pseudo_min=1e-8
        ),
        phi_cell_type=RefPhi(
            phi=phi_ct, cell_names=tuple(map_), gene_names=gene_names, pseudo_min=1e-8
        ),
        map=map_,
        key="tumor",
        mixture=rng.poisson(400, (N, G)).astype(np.float64),
        sample_names=tuple(f"n{n}" for n in range(N)),
    )


@pytest.mark.parametrize("method", ["instaprism"])
def test_run_prism_keeps_statistics_not_the_block(method):
    from scprism.run_prism import run_prism

    scp = run_prism(_tumor_prism(), method=method, update_gibbs=False)
    jp = scp.posterior_initial_cell_type

    assert jp.Z is None
    assert jp.Z_gt is not None
    assert jp.Z_ng_mal is not None
    assert jp.Z_ng_mal_idx == list(scp.prism.map).index("tumor")
    assert jp.Z_gt.nbytes + jp.Z_ng_mal.nbytes < jp.Z_gt.shape[0] * len(jp.cell_names) * 8 * 40


@pytest.mark.parametrize("method", ["instaprism"])
def test_reference_update_is_unchanged_by_dropping_the_block(method):
    """The statistics path must give the same psi as the full-block path.

    ``keep_cell_state_z=True`` routes through ``run_all_joint`` and so still
    carries an ``(N, G, T)`` block into ``update_reference``; the default now
    carries only the statistics. The reference they produce is what matters.
    """
    from scprism.run_prism import run_prism

    prism = _tumor_prism()
    stats = run_prism(prism, method=method, update_gibbs=True)
    block = run_prism(prism, method=method, update_gibbs=True, keep_cell_state_z=True)

    assert stats.posterior_initial_cell_type.Z is None
    assert block.posterior_initial_cell_type.Z is not None

    # The statistics themselves agree tightly...
    np.testing.assert_allclose(
        stats.posterior_initial_cell_type.z_gt(),
        block.posterior_initial_cell_type.z_gt(),
        rtol=1e-12,
    )
    # ...and psi_mal is a direct row-normalization of one slice, so it inherits
    # that directly.
    np.testing.assert_allclose(
        stats.reference_update.psi_mal, block.reference_update.psi_mal, rtol=1e-10
    )
    # psi_env goes through rcgminu's 500-iteration CG, which amplifies the
    # residual difference between the two ways of reaching the same cell-type
    # sums: summing phi*theta within a type and scaling once (the kernel both
    # paths use per sample) against scaling each cell state and merging
    # afterwards (what keep_cell_state_z=True does). That is documented at
    # 4.1e-16 on the inputs; the optimizer turns it into ~1e-7 relative near a
    # flat optimum, which Tier 5 measured as benign at ~1e-8.
    np.testing.assert_allclose(
        stats.reference_update.psi_env, block.reference_update.psi_env, rtol=1e-5
    )
    np.testing.assert_allclose(
        stats.posterior_theta_f.theta, block.posterior_theta_f.theta, atol=1e-6
    )


@pytest.mark.parametrize("method", ["instaprism"])
def test_get_exp_rebuilds_the_block_on_demand(method):
    """The public accessor keeps working without the block being stored."""
    from scprism.extract import get_exp
    from scprism.run_prism import rebuild_cell_type_z, run_prism

    scp = run_prism(_tumor_prism(), method=method, update_gibbs=False)
    jp = scp.posterior_initial_cell_type
    assert jp.Z is None

    rebuilt = rebuild_cell_type_z(scp)
    assert rebuilt.shape == (4, 30, len(jp.cell_names))
    # The kept statistics must be exactly what the rebuilt block reduces to.
    np.testing.assert_allclose(rebuilt.sum(axis=0), jp.z_gt(), rtol=1e-12)
    np.testing.assert_array_equal(rebuilt[:, :, jp.Z_ng_mal_idx], jp.Z_ng_mal)

    for k, name in enumerate(jp.cell_names):
        df = get_exp(scp, name, state_or_type="type")
        np.testing.assert_allclose(df.to_numpy(), rebuilt[:, :, k], rtol=1e-12)
        assert list(df.index) == list(jp.sample_names)


def test_rebuild_refuses_a_method_whose_z_is_not_determined_by_theta():
    from scprism.run_prism import rebuild_cell_type_z, run_prism

    scp = run_prism(
        _tumor_prism(),
        method="bayesprism",
        update_gibbs=False,
        inference_options=dict(chain_length=20, burn_in=10, thinning=1, seed=1),
    )
    # Gibbs keeps its block, so nothing needs rebuilding...
    assert scp.posterior_initial_cell_type.Z is not None
    # ...and asking anyway says why it cannot be.
    with pytest.raises(ValueError, match="does not determine Z from theta"):
        rebuild_cell_type_z(scp)


def test_z_ng_rejects_a_slice_it_did_not_keep():
    from scprism.run_prism import run_prism

    scp = run_prism(_tumor_prism(), method="instaprism", update_gibbs=False)
    jp = scp.posterior_initial_cell_type
    other = next(k for k in range(len(jp.cell_names)) if k != jp.Z_ng_mal_idx)

    np.testing.assert_array_equal(jp.z_ng(jp.Z_ng_mal_idx), jp.Z_ng_mal)
    with pytest.raises(ValueError, match="carries no Z"):
        jp.z_ng(other)


def test_rebuild_can_target_a_subset_of_cell_types():
    """get_exp wants one type; rebuilding all T for it is pure waste."""
    from scprism.run_prism import rebuild_cell_type_z, run_prism

    scp = run_prism(_tumor_prism(), method="instaprism", update_gibbs=False)
    names = scp.posterior_initial_cell_type.cell_names
    full = rebuild_cell_type_z(scp)

    for k, name in enumerate(names):
        one = rebuild_cell_type_z(scp, cell_names=(name,))
        assert one.shape == (full.shape[0], full.shape[1], 1)
        np.testing.assert_array_equal(one[:, :, 0], full[:, :, k])

    # Order follows the request, not the reference.
    pair = rebuild_cell_type_z(scp, cell_names=(names[2], names[0]))
    assert pair.shape[2] == 2
    np.testing.assert_array_equal(pair[:, :, 0], full[:, :, 2])
    np.testing.assert_array_equal(pair[:, :, 1], full[:, :, 0])


def test_rebuild_rejects_an_unknown_cell_type():
    from scprism.run_prism import rebuild_cell_type_z, run_prism

    scp = run_prism(_tumor_prism(), method="instaprism", update_gibbs=False)
    with pytest.raises(KeyError, match="unknown cell type"):
        rebuild_cell_type_z(scp, cell_names=("not-a-type",))
