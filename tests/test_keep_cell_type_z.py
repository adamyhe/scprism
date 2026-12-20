"""Tests for ``keep_cell_type_z=False`` streaming sufficient-statistic Gibbs paths."""

from __future__ import annotations

import numpy as np
import pytest

import scprism
from scprism.new_prism import new_prism
from scprism.run_prism import run_prism
from scprism.sampler.numpy_backend import NumpyGibbsBackend
from scprism.types import Prism, RefPhi, RefTumor

try:
    import torch

    from scprism.sampler.cuda_ext import cuda_ext_supported
    from scprism.sampler.torch_backend import TorchGibbsBackend

    _HAS_TORCH = True
    _HAS_CUDA = torch.cuda.is_available()
except Exception:  # pragma: no cover
    _HAS_TORCH = False
    _HAS_CUDA = False


def _make_prism(*, tumor: bool, n_samples: int = 6, n_genes: int = 24, seed: int = 7) -> Prism:
    rng = np.random.default_rng(seed)
    # 7 cell states collapsed into 3 cell types (type_A has 3 states, type_B has 2, type_C has 2).
    cell_type_labels = ["type_A"] * 6 + ["type_B"] * 4 + ["type_C"] * 4
    cell_state_labels = (
        ["A_1", "A_1", "A_2", "A_2", "A_3", "A_3"]
        + ["B_1", "B_1", "B_2", "B_2"]
        + ["C_1", "C_1", "C_2", "C_2"]
    )
    ref = rng.poisson(lam=40.0, size=(len(cell_type_labels), n_genes)).astype(np.float64) + 1.0
    # Give each type distinct markers so updates are non-trivial.
    ref[:6, :8] *= 5.0
    ref[6:10, 8:16] *= 5.0
    ref[10:, 16:] *= 5.0
    mix = rng.poisson(lam=200.0, size=(n_samples, n_genes)).astype(np.float64) + 5.0
    genes = [f"G{g}" for g in range(n_genes)]
    samples = [f"S{n}" for n in range(n_samples)]
    return new_prism(
        reference=ref,
        cell_type_labels=cell_type_labels,
        cell_state_labels=cell_state_labels,
        mixture=mix,
        ref_gene_names=genes,
        mixture_gene_names=genes,
        sample_names=samples,
        key="type_A" if tumor else None,
        outlier_cut=1.0,
    )


@pytest.mark.parametrize("tumor", [False, True])
@pytest.mark.parametrize("allocation_sampler", ["exact", "poisson"])
@pytest.mark.parametrize("n_jobs", [1, 2])
def test_numpy_numba_keep_cell_type_z_false_exact_parity(
    tumor: bool, allocation_sampler: str, n_jobs: int
) -> None:
    prism = _make_prism(tumor=tumor)
    opts = {
        "chain_length": 40,
        "burn_in": 10,
        "thinning": 2,
        "seed": 42,
        "allocation_sampler": allocation_sampler,
    }
    opt_opts = {"max_iter": 500}

    res_full = prism.run(
        n_jobs=n_jobs,
        inference_options=opts,
        optimization_options=opt_opts,
        method="bayesprism",
        backend="numpy",
        keep_cell_type_z=True,
    )
    res_slim = prism.run(
        n_jobs=n_jobs,
        inference_options=opts,
        optimization_options=opt_opts,
        method="bayesprism",
        backend="numpy",
        keep_cell_type_z=False,
    )

    assert res_full.posterior_initial_cell_type.Z is not None
    assert res_slim.posterior_initial_cell_type.Z is None
    assert res_slim.posterior_initial_cell_state.Z is None
    assert res_slim.control_param["keep_cell_type_z"] is False
    assert res_full.control_param["keep_cell_type_z"] is True

    # Sufficient statistics match full Z exactly (up to FP64 reduction order).
    assert res_slim.posterior_initial_cell_type.Z_gt is not None
    np.testing.assert_allclose(
        res_slim.posterior_initial_cell_type.Z_gt,
        res_full.posterior_initial_cell_type.Z.sum(axis=0),
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        res_slim.posterior_initial_cell_state.theta,
        res_full.posterior_initial_cell_state.theta,
        rtol=0.0,
        atol=0.0,
    )
    np.testing.assert_allclose(
        res_slim.posterior_initial_cell_type.theta,
        res_full.posterior_initial_cell_type.theta,
        rtol=0.0,
        atol=0.0,
    )

    # Stage-2 reference update and Stage-3 final theta/CV match identically.
    assert res_full.reference_update is not None and res_slim.reference_update is not None
    if tumor:
        assert isinstance(res_full.reference_update, RefTumor)
        assert isinstance(res_slim.reference_update, RefTumor)
        assert res_slim.posterior_initial_cell_type.Z_ng_mal is not None
        mal_idx = res_slim.posterior_initial_cell_type.cell_names.index("type_A")
        np.testing.assert_allclose(
            res_slim.posterior_initial_cell_type.Z_ng_mal,
            res_full.posterior_initial_cell_type.Z[:, :, mal_idx],
            rtol=0.0,
            atol=0.0,
        )
        # Malignant cell type expression is still extractable from Z_ng_mal!
        np.testing.assert_allclose(
            res_slim.get_exp("type_A", "type").to_numpy(),
            res_full.get_exp("type_A", "type").to_numpy(),
            rtol=0.0,
            atol=0.0,
        )
        np.testing.assert_allclose(
            res_slim.reference_update.psi_mal,
            res_full.reference_update.psi_mal,
            rtol=1e-13,
            atol=1e-13,
        )
        np.testing.assert_allclose(
            res_slim.reference_update.psi_env,
            res_full.reference_update.psi_env,
            rtol=1e-7,
            atol=1e-7,
        )
    else:
        assert isinstance(res_full.reference_update, RefPhi)
        assert isinstance(res_slim.reference_update, RefPhi)
        assert res_slim.posterior_initial_cell_type.Z_ng_mal is None
        np.testing.assert_allclose(
            res_slim.reference_update.phi,
            res_full.reference_update.phi,
            rtol=1e-7,
            atol=1e-7,
        )

    assert res_full.posterior_theta_f is not None and res_slim.posterior_theta_f is not None
    np.testing.assert_allclose(
        res_slim.posterior_theta_f.theta,
        res_full.posterior_theta_f.theta,
        rtol=1e-6,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        res_slim.posterior_theta_f.theta_cv,
        res_full.posterior_theta_f.theta_cv,
        rtol=1e-6,
        atol=1e-6,
    )

    # Non-malignant get_exp raises a clear error pointing to keep_cell_type_z=True.
    with pytest.raises(ValueError, match="keep_cell_type_z=True"):
        res_slim.get_exp("type_B", "type")

    # Downstream update_theta works seamlessly without Z.
    res_upd = res_slim.update_theta(inference_options=opts, optimization_options=opt_opts)
    assert res_upd.posterior_theta_f is not None
    np.testing.assert_allclose(
        res_upd.posterior_theta_f.theta,
        res_full.posterior_theta_f.theta,
        rtol=1e-6,
        atol=1e-6,
    )

    # Downstream tumor embedding works seamlessly on tumor-mode keep_cell_type_z=False.
    if tumor:
        emb = res_slim.learn_embedding_nmf(
            n_programs=2,
            cycle=3,
            optimization_options={"max_iter": 10},
            nmf_control=scprism.NMFControl(nrun=2, seed=1, max_iter=50),
        )
        assert emb.omega.shape == (prism.mixture.shape[0], 2)


@pytest.mark.parametrize("tumor", [False, True])
def test_pure_numpy_fallback_run_all_joint_merged_stats(tumor: bool) -> None:
    prism = _make_prism(tumor=tumor, n_samples=4, n_genes=12)
    backend = NumpyGibbsBackend(use_numba=False)
    opts = backend.normalize_options({"chain_length": 20, "burn_in": 5, "thinning": 1, "seed": 9})
    s2t = np.array([0, 0, 0, 1, 1, 2, 2], dtype=np.int32)
    mal_idx = 0 if tumor else -1

    Z_full, th_full, cv_full, elbo_full = backend.run_all_joint(
        prism.mixture, prism.phi_cell_state.phi, opts, n_jobs=1
    )
    Z_gt, Z_mal, th_s, cv_s, elbo_s = backend.run_all_joint_merged_stats(
        prism.mixture,
        prism.phi_cell_state.phi,
        opts,
        s2t,
        n_types=3,
        mal_idx=mal_idx,
        n_jobs=1,
    )

    Z_gt_ref = np.stack([Z_full[:, :, s2t == t].sum(axis=2).sum(axis=0) for t in range(3)], axis=1)
    np.testing.assert_allclose(Z_gt, Z_gt_ref, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(th_s, th_full, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(cv_s, cv_full, rtol=0.0, atol=0.0)
    assert elbo_s == pytest.approx(elbo_full, rel=1e-13)
    if tumor:
        assert Z_mal is not None
        np.testing.assert_allclose(Z_mal, Z_full[:, :, s2t == 0].sum(axis=2), rtol=1e-13)
    else:
        assert Z_mal is None


@pytest.mark.parametrize("tumor", [False, True])
def test_keep_cell_state_z_true_and_keep_cell_type_z_false(tumor: bool) -> None:
    prism = _make_prism(tumor=tumor, n_samples=4, n_genes=16)
    opts = {"chain_length": 25, "burn_in": 5, "thinning": 2, "seed": 11}
    res = run_prism(
        prism,
        inference_options=opts,
        optimization_options={"max_iter": 15},
        keep_cell_state_z=True,
        keep_cell_type_z=False,
    )
    assert res.posterior_initial_cell_state.Z is not None
    assert res.posterior_initial_cell_type.Z is None
    assert res.posterior_initial_cell_type.Z_gt is not None
    assert (res.posterior_initial_cell_type.Z_ng_mal is not None) == tumor
    assert res.posterior_theta_f is not None


def test_instaprism_keep_cell_type_z_false_still_rebuilds() -> None:
    prism = _make_prism(tumor=False, n_samples=4, n_genes=16)
    res = prism.run(method="instaprism", keep_cell_type_z=False)
    assert res.posterior_initial_cell_type.Z is None
    df = res.get_exp("type_B", "type")
    assert df.shape == (4, 16)


@pytest.mark.skipif(not _HAS_TORCH, reason="PyTorch not installed")
@pytest.mark.parametrize("tumor", [False, True])
@pytest.mark.parametrize("allocation_sampler", ["exact", "poisson"])
def test_torch_cpu_eager_keep_cell_type_z_false_parity(
    tumor: bool, allocation_sampler: str
) -> None:
    prism = _make_prism(tumor=tumor, n_samples=6, n_genes=18)
    backend = TorchGibbsBackend(device="cpu", use_triton=False, use_cuda_ext=False)
    opts = backend.normalize_options(
        {
            "chain_length": 30,
            "burn_in": 10,
            "thinning": 2,
            "seed": 17,
            "chunk_size": 2,
            "allocation_sampler": allocation_sampler,
        }
    )
    s2t = np.array([0, 0, 0, 1, 1, 2, 2], dtype=np.int32)
    mal_idx = 0 if tumor else -1

    Z_m, th_m, cv_m, elbo_m = backend.run_all_joint_merged(
        prism.mixture, prism.phi_cell_state.phi, opts, s2t, n_types=3, compute_elbo=True
    )
    Z_gt, Z_mal, th_s, cv_s, elbo_s = backend.run_all_joint_merged_stats(
        prism.mixture,
        prism.phi_cell_state.phi,
        opts,
        s2t,
        n_types=3,
        mal_idx=mal_idx,
        compute_elbo=True,
    )
    np.testing.assert_allclose(Z_gt, Z_m.sum(axis=0), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(th_s, th_m, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(cv_s, cv_m, rtol=0.0, atol=0.0)
    assert elbo_s == pytest.approx(elbo_m, rel=1e-12)
    if tumor:
        assert Z_mal is not None
        np.testing.assert_allclose(Z_mal, Z_m[:, :, 0], rtol=0.0, atol=0.0)
    else:
        assert Z_mal is None


@pytest.mark.skipif(not _HAS_CUDA, reason="CUDA not available")
@pytest.mark.parametrize("tumor", [False, True])
@pytest.mark.parametrize("allocation_sampler", ["exact", "poisson"])
@pytest.mark.parametrize("chunk_size", [6, 2])
def test_torch_cuda_triton_keep_cell_type_z_false_parity(
    tumor: bool, allocation_sampler: str, chunk_size: int
) -> None:
    prism = _make_prism(tumor=tumor, n_samples=6, n_genes=40)
    backend = TorchGibbsBackend(device="cuda", use_triton=True)
    if not backend.uses_triton:
        pytest.skip("Triton not active on this CUDA device")
    opts = backend.normalize_options(
        {
            "chain_length": 40,
            "burn_in": 10,
            "thinning": 2,
            "seed": 123,
            "chunk_size": chunk_size,
            "allocation_sampler": allocation_sampler,
        }
    )
    s2t = np.array([0, 0, 0, 1, 1, 2, 2], dtype=np.int32)
    mal_idx = 0 if tumor else -1

    Z_m, th_m, cv_m, elbo_m = backend.run_all_joint_merged(
        prism.mixture, prism.phi_cell_state.phi, opts, s2t, n_types=3, compute_elbo=True
    )
    Z_gt, Z_mal, th_s, cv_s, elbo_s = backend.run_all_joint_merged_stats(
        prism.mixture,
        prism.phi_cell_state.phi,
        opts,
        s2t,
        n_types=3,
        mal_idx=mal_idx,
        compute_elbo=True,
    )
    # Same chunk_size => identical Philox seeds & draws, fp64 atomic sum order only.
    np.testing.assert_allclose(Z_gt, Z_m.sum(axis=0), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(th_s, th_m, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(cv_s, cv_m, rtol=0.0, atol=0.0)
    assert elbo_s == pytest.approx(elbo_m, rel=1e-12)
    if tumor:
        assert Z_mal is not None
        np.testing.assert_allclose(Z_mal, Z_m[:, :, 0], rtol=1e-12, atol=1e-12)
    else:
        assert Z_mal is None


@pytest.mark.skipif(not _HAS_CUDA, reason="CUDA not available")
@pytest.mark.parametrize("tumor", [False, True])
def test_torch_cuda_end_to_end_keep_cell_type_z_false(tumor: bool) -> None:
    prism = _make_prism(tumor=tumor, n_samples=6, n_genes=40)
    opts = {"chain_length": 40, "burn_in": 10, "thinning": 2, "seed": 23, "chunk_size": 3}
    opt_opts = {"max_iter": 500}

    res_full = prism.run(
        inference_options=opts,
        optimization_options=opt_opts,
        method="bayesprism",
        backend="torch_cuda",
        keep_cell_type_z=True,
    )
    res_slim = prism.run(
        inference_options=opts,
        optimization_options=opt_opts,
        method="bayesprism",
        backend="torch_cuda",
        keep_cell_type_z=False,
    )
    assert res_slim.posterior_initial_cell_type.Z is None
    assert res_full.posterior_initial_cell_type.Z is not None
    assert res_slim.posterior_initial_cell_type.Z_gt is not None
    np.testing.assert_allclose(
        res_slim.posterior_initial_cell_type.Z_gt,
        res_full.posterior_initial_cell_type.Z.sum(axis=0),
        rtol=1e-12,
        atol=1e-12,
    )
    assert res_full.posterior_theta_f is not None and res_slim.posterior_theta_f is not None
    np.testing.assert_allclose(
        res_slim.posterior_theta_f.theta,
        res_full.posterior_theta_f.theta,
        rtol=1e-6,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        res_slim.posterior_theta_f.theta_cv,
        res_full.posterior_theta_f.theta_cv,
        rtol=1e-6,
        atol=1e-6,
    )


@pytest.mark.skipif(not _HAS_CUDA, reason="CUDA not available")
@pytest.mark.parametrize("tumor", [False, True])
def test_torch_cuda_ext_keep_cell_type_z_false_parity(tumor: bool) -> None:
    if not cuda_ext_supported(torch.device("cuda")):
        pytest.skip("CUDA C++ extension not available")
    prism = _make_prism(tumor=tumor, n_samples=6, n_genes=32)
    backend = TorchGibbsBackend(device="cuda", use_cuda_ext=True)
    if not backend.uses_cuda_ext:
        pytest.skip("CUDA C++ extension did not activate")
    opts = backend.normalize_options(
        {"chain_length": 30, "burn_in": 10, "thinning": 2, "seed": 55, "chunk_size": 3}
    )
    s2t = np.array([0, 0, 0, 1, 1, 2, 2], dtype=np.int32)
    mal_idx = 0 if tumor else -1

    Z_m, th_m, cv_m, elbo_m = backend.run_all_joint_merged(
        prism.mixture, prism.phi_cell_state.phi, opts, s2t, n_types=3, compute_elbo=True
    )
    Z_gt, Z_mal, th_s, cv_s, elbo_s = backend.run_all_joint_merged_stats(
        prism.mixture,
        prism.phi_cell_state.phi,
        opts,
        s2t,
        n_types=3,
        mal_idx=mal_idx,
        compute_elbo=True,
    )
    np.testing.assert_allclose(Z_gt, Z_m.sum(axis=0), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(th_s, th_m, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(cv_s, cv_m, rtol=0.0, atol=0.0)
    assert elbo_s == pytest.approx(elbo_m, rel=1e-12)
    if tumor:
        assert Z_mal is not None
        np.testing.assert_allclose(Z_mal, Z_m[:, :, 0], rtol=0.0, atol=0.0)
    else:
        assert Z_mal is None
