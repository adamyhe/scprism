"""Tests for numerical stability guards across preprocessing, optimization, and Gibbs samplers.

Each test explicitly constructs an extreme input that triggers the guard path
(verified analytically) so regressions cannot hide behind normal inputs.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from scprism.optimization.map_optim import (
    _map_eval_with_softmax_nb,
    optimize_psi,
)
from scprism.optimization.mle_optim import (
    _mle_eval_with_exp_nb,
    _mle_grad_and_dots_nb,
    optimize_psi_one_gamma,
)
from scprism.optimization.transforms import transform_phi_t
from scprism.preprocessing import norm_to_one
from scprism.sampler.numpy_backend import NumpyGibbsBackend
from scprism.types import RefPhi
from scprism.update_reference import update_reference

try:
    import torch

    from scprism.sampler import cuda_ext
    from scprism.sampler.torch_backend import TorchGibbsBackend
    from scprism.sampler.triton_kernels import triton_kernels_supported

    _HAS_TORCH = True
    _HAS_TRITON = bool(torch.cuda.is_available() and triton_kernels_supported(torch.device("cuda")))
    _HAS_CUDA_EXT = bool(torch.cuda.is_available() and cuda_ext.cuda_ext_supported(torch.device("cuda")))
except ImportError:  # pragma: no cover
    _HAS_TORCH = False
    _HAS_TRITON = False
    _HAS_CUDA_EXT = False


# ---------------------------------------------------------------------------
# Guard 1: norm_to_one & update_reference zero-sum / pseudo_min validation
# ---------------------------------------------------------------------------


def test_norm_to_one_guards_zero_rows_and_invalid_pseudo_min():
    ref = np.array([[0.0, 0.0, 0.0, 0.0], [10.0, 30.0, 0.0, 60.0]], dtype=np.float64)
    phi = norm_to_one(ref, pseudo_min=1e-8)
    assert np.all(np.isfinite(phi))
    np.testing.assert_allclose(phi[0], np.full(4, 0.25), rtol=0, atol=1e-15)
    np.testing.assert_allclose(phi.sum(axis=1), 1.0, rtol=0, atol=1e-14)
    # Normal row matches exact formula
    expected_row1 = ref[1] / 100.0 * (1.0 - 4e-8) + 1e-8
    np.testing.assert_allclose(phi[1], expected_row1, rtol=0, atol=1e-15)

    with pytest.raises(ValueError, match="pseudo_min"):
        norm_to_one(ref, pseudo_min=-1e-8)
    with pytest.raises(ValueError, match="pseudo_min"):
        norm_to_one(ref, pseudo_min=0.25)  # 0.25 * 4 == 1.0


def test_update_reference_zero_malignant_reads_falls_back_to_prior():
    G = 6
    phi_prior = np.array(
        [
            [0.40, 0.30, 0.15, 0.05, 0.05, 0.05],  # tumor
            [0.05, 0.05, 0.10, 0.30, 0.30, 0.20],  # immune
        ],
        dtype=np.float64,
    )
    ref_phi = RefPhi(
        phi=phi_prior,
        cell_names=("tumor", "immune"),
        gene_names=tuple(f"G{i}" for i in range(G)),
        pseudo_min=1e-8,
    )
    # Sample 0 has normal tumor reads; Sample 1 has literally zero malignant reads
    Z_ng_mal = np.array(
        [[100.0, 50.0, 20.0, 5.0, 5.0, 5.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
        dtype=np.float64,
    )
    Z_gt = np.column_stack([Z_ng_mal.sum(axis=0), np.array([10.0, 10.0, 20.0, 80.0, 90.0, 50.0])])
    ref_upd = update_reference(
        Z=None,
        phi_prime=ref_phi,
        map={"tumor": ("t1",), "immune": ("i1",)},
        key="tumor",
        optimization_options={"max_iter": 20},
        sample_names=("s0", "s1"),
        Z_gt=Z_gt,
        Z_ng_mal=Z_ng_mal,
    )
    assert np.all(np.isfinite(ref_upd.psi_mal))
    assert np.all(np.isfinite(ref_upd.psi_env))
    # Sample 1 retains prior malignant profile cleanly
    np.testing.assert_allclose(ref_upd.psi_mal[1], phi_prior[0], rtol=0, atol=1e-15)
    np.testing.assert_allclose(ref_upd.psi_mal.sum(axis=1), 1.0, rtol=0, atol=1e-14)


# ---------------------------------------------------------------------------
# Guard 2: MAP / MLE log-sum-exp fallback when gamma peaks on zero-phi genes
# ---------------------------------------------------------------------------


def test_transform_and_map_lse_fallback_triggers_on_zero_phi_peak():
    # gamma peaks at 1000.0 on gene 0 where phi_t[0] == 0.0.
    # Standard stab=max(gamma)=1000 gives exp(1 - 1000) == 0.0 in float64 -> s == 0.0,
    # guaranteeing the log-domain fallback path executes.
    phi_t = np.array([0.0, 0.25, 0.75], dtype=np.float64)
    gamma_t = np.array([1000.0, 1.0, 2.0], dtype=np.float64)

    # Exact analytical values
    w_exact = np.array([0.0, 0.25 * math.exp(1.0), 0.75 * math.exp(2.0)], dtype=np.float64)
    psi_exact = w_exact / w_exact.sum()
    lse_exact = math.log(w_exact.sum())

    psi_out = transform_phi_t(phi_t, gamma_t)
    assert np.all(np.isfinite(psi_out))
    np.testing.assert_allclose(psi_out, psi_exact, rtol=1e-14, atol=1e-15)

    Z_clean = np.array([0.0, 10.0, 30.0], dtype=np.float64)
    z_dot_phi_log = float(10.0 * math.log(0.25) + 30.0 * math.log(0.75))
    prior_num = -0.125
    w_out = np.empty(3, dtype=np.float64)
    val, s = _map_eval_with_softmax_nb(
        gamma_t, phi_t, Z_clean, float(Z_clean.sum()), z_dot_phi_log, prior_num, w_out
    )
    assert math.isfinite(val) and s > 0.0
    np.testing.assert_allclose(w_out / s, psi_exact, rtol=1e-13, atol=1e-15)
    expected_ll = z_dot_phi_log + float(Z_clean @ gamma_t) - float(Z_clean.sum()) * lse_exact
    expected_val = -(expected_ll + prior_num * float(np.sum(gamma_t**2)))
    np.testing.assert_allclose(val, expected_val, rtol=1e-12, atol=1e-12)

    # End-to-end optimize_psi with zero entries in phi (pseudo_min == 0.0)
    phi_mat = np.array([[0.0, 0.25, 0.75], [0.5, 0.5, 0.0]], dtype=np.float64)
    Z_gt = np.array([[0.0, 20.0], [15.0, 25.0], [35.0, 0.0]], dtype=np.float64)
    psi_opt, opt_val = optimize_psi(phi_mat, Z_gt, -0.125, {"max_iter": 30, "n_jobs": 1})
    assert np.all(np.isfinite(psi_opt)) and math.isfinite(opt_val)
    np.testing.assert_allclose(psi_opt.sum(axis=1), 1.0, rtol=1e-12, atol=1e-12)


def test_mle_lse_and_grad_fallback_triggers_on_zero_phi_peak():
    # Type 0 has phi[0, 0] == 0.0 (triggers fallback when gamma[0] = 1000.0);
    # Type 1 has phi[1, 0] == 0.5 (takes normal fast path).
    phi = np.array([[0.0, 0.25, 0.75], [0.5, 0.25, 0.25]], dtype=np.float64)
    gamma = np.array([1000.0, 1.0, 2.0], dtype=np.float64)
    Z_tg = np.array([[0.0, 10.0, 30.0], [20.0, 5.0, 5.0]], dtype=np.float64)
    Z_g_sum = Z_tg.sum(axis=0)
    Z_t = Z_tg.sum(axis=1)
    z_dot_phi_log = float(
        10.0 * math.log(0.25)
        + 30.0 * math.log(0.75)
        + 20.0 * math.log(0.5)
        + 5.0 * math.log(0.25)
        + 5.0 * math.log(0.25)
    )
    exp_out = np.empty(3, dtype=np.float64)
    s_out = np.empty(2, dtype=np.float64)
    f_val = _mle_eval_with_exp_nb(gamma, phi, Z_g_sum, Z_t, z_dot_phi_log, exp_out, s_out)
    assert math.isfinite(f_val)
    assert s_out[0] < 0.0  # confirms sentinel triggered for type 0
    assert s_out[1] > 0.0  # confirms fast path used for type 1

    # Verify gradient matches exact analytical softmax
    t_dir = np.zeros(3, dtype=np.float64)
    c = np.zeros(3, dtype=np.float64)
    g = np.zeros(3, dtype=np.float64)
    w_t = np.zeros(2, dtype=np.float64)
    _mle_grad_and_dots_nb(phi, gamma, Z_g_sum, Z_t, exp_out, s_out, t_dir, c, g, w_t)
    assert np.all(np.isfinite(g))
    psi0 = transform_phi_t(phi[0], gamma)
    psi1 = transform_phi_t(phi[1], gamma)
    expected_grad = -(Z_g_sum - (Z_t[0] * psi0 + Z_t[1] * psi1))
    np.testing.assert_allclose(g, expected_grad, rtol=1e-12, atol=1e-12)

    # End-to-end optimize_psi_one_gamma with zero entries in phi
    psi_mle, mle_val, _ = optimize_psi_one_gamma(phi, Z_tg.T, {"max_iter": 30, "n_jobs": 1})
    assert np.all(np.isfinite(psi_mle)) and math.isfinite(mle_val)
    np.testing.assert_allclose(psi_mle.sum(axis=1), 1.0, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# Guard 3: Triton float32 sub-1e-30 weights (FLT_MIN floor & overflow-safe Poisson)
# ---------------------------------------------------------------------------


@pytest.mark.torch
@pytest.mark.skipif(not _HAS_TRITON, reason="Triton CUDA unavailable")
@pytest.mark.parametrize("allocation_sampler", ["exact", "poisson"])
def test_triton_gibbs_sub_1e30_weights_no_overflow_or_bias(allocation_sampler: str):
    """Trigger total / p_rem ~ 1e-36 where naive X / total = 2e39 overflows float32."""
    # Construct phi with scale 1e-36 and distinct rows so the posterior concentrates
    # sharply at [0.5, 0.5] (avoiding identical-row random-walk drift) while
    # X / total ~ 2e39 > FLT_MAX (3.4e38) exercises the overflow-safe Poisson path
    # and the FLT_MIN floor in exact binomial sampling.
    X = np.array([[2000.0, 2000.0], [2000.0, 2000.0]], dtype=np.float64)
    phi = np.array([[0.8e-36, 0.2e-36], [0.2e-36, 0.8e-36]], dtype=np.float64)
    be = TorchGibbsBackend(device="cuda", use_triton=True, use_cuda_ext=False)
    opts = dict(
        chain_length=120,
        burn_in=20,
        thinning=1,
        alpha=1.0,
        seed=7,
        allocation_sampler=allocation_sampler,
    )
    Z, theta, theta_cv, _ = be.run_all_joint(X, phi, opts)
    assert np.all(np.isfinite(Z))
    assert np.all(np.isfinite(theta))
    assert np.all(np.isfinite(theta_cv))
    # Symmetric profiles should split mass ~50/50 (old 1e-30 clamp forced pk ~ 1e-3 -> all on k=1!)
    np.testing.assert_allclose(theta.sum(axis=1), 1.0, atol=1e-5)
    assert np.all(np.abs(theta[:, 0] - 0.5) < 0.08), f"Biased split under 1e-36 phi: {theta}"


# ---------------------------------------------------------------------------
# Guard 4: Welford online variance & removal of 1e-12 CV clamp bias
# ---------------------------------------------------------------------------


@pytest.mark.torch
@pytest.mark.skipif(not _HAS_TORCH, reason="PyTorch unavailable")
def test_torch_welford_cv_no_small_mean_clamp_bias():
    """Verify _cv_from_welford preserves exact CV when 0 < theta_mean < 1e-12."""
    from scprism.sampler._torch_gibbs_kernels import _cv_from_welford

    # True draws oscillating around 1e-15 with SD = 1e-15 -> true CV == 1.0.
    # Old clamp(min=1e-12) would return 1e-15 / 1e-12 = 1e-3 (1000x bias!).
    draws = torch.tensor([[0.0, 1e-15], [2e-15, 1e-15]], dtype=torch.float64)
    mean = torch.zeros(1, 2, dtype=torch.float64)
    m2 = torch.zeros(1, 2, dtype=torch.float64)
    for n_ret in range(1, 3):
        x = draws[n_ret - 1 : n_ret]
        delta = x - mean
        mean = mean + delta / n_ret
        m2 = m2 + delta * (x - mean)
    cv = _cv_from_welford(mean, m2, 2)
    np.testing.assert_allclose(cv[0, 0].item(), 1.0, rtol=1e-12, atol=1e-12)
    assert cv[0, 1].item() == 0.0  # positive mean with zero variance stays 0.0 cleanly

    # Zero-mean free component (0/0) must return NaN (undefined CV), matching R BayesPrism.
    cv_zero = _cv_from_welford(
        torch.tensor([[0.0, 1.0]], dtype=torch.float64),
        torch.tensor([[0.0, 0.0]], dtype=torch.float64),
        2,
    )
    assert math.isnan(cv_zero[0, 0].item())
    assert cv_zero[0, 1].item() == 0.0


def test_zero_mean_free_cv_is_nan_and_fixed_cv_is_zero_across_backends():
    """Zero-mean free components (tau > 0) emit NaN CV; fixed and tau==0 components emit 0.0."""
    # Two-read symmetric problem at alpha=1e-8 pins one free component at 0 and the other at 1,
    # while row 1 has tau=0 (all mass fixed) so free components are deterministically 0.0.
    X = np.array([[1.0, 1.0], [10.0, 10.0]], dtype=np.float64)
    phi = np.array([[0.75, 0.25], [0.25, 0.75], [0.5, 0.5]], dtype=np.float64)
    theta_fixed = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    fixed_mask = np.array([False, False, True], dtype=bool)
    opts = dict(
        chain_length=150,
        burn_in=50,
        thinning=1,
        alpha=1e-8,
        seed=123,
        allocation_sampler="exact",
    )
    backends = [
        ("numpy_numba", NumpyGibbsBackend(use_numba=True)),
        ("numpy_py", NumpyGibbsBackend(use_numba=False)),
    ]
    if _HAS_TORCH:
        backends.append(("torch_cpu", TorchGibbsBackend(device="cpu")))
    if _HAS_TRITON:
        backends.append(
            ("triton_cuda", TorchGibbsBackend(device="cuda", use_triton=True, use_cuda_ext=False))
        )
    if _HAS_CUDA_EXT:
        backends.append(("cuda_ext", TorchGibbsBackend(device="cuda", use_cuda_ext=True)))

    for name, be in backends:
        _, th, cv, _ = be.run_all_joint_conditional(X, phi, opts, theta_fixed, fixed_mask)
        # Fixed component (k=2) always has CV == 0.0
        assert cv[0, 2] == 0.0 and cv[1, 2] == 0.0, f"Fixed CV != 0 on {name}: {cv}"
        # Zero-tau sample (row 1): free weights are deterministically 0 -> CV == 0.0
        assert cv[1, 0] == 0.0 and cv[1, 1] == 0.0, f"Zero-tau CV != 0 on {name}: {cv}"
        # Positive-tau sample (row 0): any free component with mean == 0 must report NaN CV
        for k in (0, 1):
            if th[0, k] == 0.0:
                assert math.isnan(float(cv[0, k])), f"Expected NaN CV at zero mean on {name}: {cv}"


def test_conditional_elbo_tiny_alpha_log_space_across_backends():
    """Conditional compute_elbo=True stays accurate at alpha=1e-8 even when exp(log_theta)==0."""
    from scipy.special import digamma

    # One read, two free components with B = [[.75, .25], [.25, .75]], fixed row 2 at weight 0.
    # Assigned weight U ~ Beta(1+a, a); expected ELBO contribution:
    #   a*(digamma(1+a) - digamma(1+2a)) + (a-1)*(digamma(a) - digamma(1+2a)) ~ 1e8 at a=1e-8.
    X = np.array([[1.0, 0.0]], dtype=np.float64)
    phi = np.array([[0.75, 0.25], [0.25, 0.75], [0.5, 0.5]], dtype=np.float64)
    theta_fixed = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
    fixed_mask = np.array([False, False, True], dtype=bool)
    a = 1e-8
    expected_elbo = float(
        a * (digamma(1.0 + a) - digamma(1.0 + 2.0 * a))
        + (a - 1.0) * (digamma(a) - digamma(1.0 + 2.0 * a))
    )
    opts = dict(
        chain_length=2050,
        burn_in=50,
        thinning=1,
        alpha=a,
        seed=123,
        allocation_sampler="exact",
    )
    backends = [
        ("numpy_numba", NumpyGibbsBackend(use_numba=True)),
        ("numpy_py", NumpyGibbsBackend(use_numba=False)),
    ]
    if _HAS_TORCH:
        backends.append(("torch_cpu", TorchGibbsBackend(device="cpu")))
    if _HAS_TRITON:
        backends.append(
            ("triton_cuda", TorchGibbsBackend(device="cuda", use_triton=True, use_cuda_ext=False))
        )
    if _HAS_CUDA_EXT:
        backends.append(("cuda_ext", TorchGibbsBackend(device="cuda", use_cuda_ext=True)))

    for name, be in backends:
        _, _, _, elbo = be.run_all_joint_conditional(
            X, phi, opts, theta_fixed, fixed_mask, compute_elbo=True
        )
        assert math.isfinite(elbo), f"Non-finite ELBO on {name}: {elbo}"
        # Old exp->log path returned 0.0; exact log-space path matches E[...] ~ 1e8 within MC error.
        assert abs(elbo - expected_elbo) / expected_elbo < 0.15, (
            f"ELBO mismatch on {name}: got {elbo:.3e}, expected {expected_elbo:.3e}"
        )


def test_welford_variance_precision_at_high_depth_across_backends():
    """Verify finite, consistent, accurate CVs at ultra-high count depth (small CV ~ 1e-4)."""
    # 10^8 counts/gene with sharply separated profiles -> theta ~ [0.5, 0.5], CV ~ 1e-4
    X = np.array([[100_000_000.0, 100_000_000.0]], dtype=np.float64)
    phi = np.array([[0.9, 0.1], [0.1, 0.9]], dtype=np.float64)
    opts = dict(
        chain_length=150,
        burn_in=30,
        thinning=1,
        alpha=1.0,
        seed=42,
        allocation_sampler="exact",
    )
    backends = [
        ("numpy_numba", NumpyGibbsBackend(use_numba=True)),
        ("numpy_py", NumpyGibbsBackend(use_numba=False)),
    ]
    if _HAS_TORCH:
        backends.append(("torch_cpu", TorchGibbsBackend(device="cpu")))
    if _HAS_TRITON:
        backends.append(
            ("triton_cuda", TorchGibbsBackend(device="cuda", use_triton=True, use_cuda_ext=False))
        )
    if _HAS_CUDA_EXT:
        backends.append(("cuda_ext", TorchGibbsBackend(device="cuda", use_cuda_ext=True)))

    for name, be in backends:
        th, cv = be.run_all_theta_only(X, phi, opts)
        assert np.all(np.isfinite(th)) and np.all(np.isfinite(cv)), f"Non-finite on {name}"
        np.testing.assert_allclose(th[0], [0.5, 0.5], atol=1e-3)
        # Expected binomial/Dirichlet CV at 2e8 reads is O(1e-4); verify positive and in range
        assert np.all((cv[0] > 1e-5) & (cv[0] < 1e-2)), f"Unexpected CV on {name}: {cv}"
