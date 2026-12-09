"""The batched GEMM fixed point against the per-sample forms it replaces.

``_batched_fixed_point`` reorders the gene sums, so these compare to 1e-13
rather than bitwise. The per-sample references are the Numba theta kernels
(still used for CSR input and the tumor pass) and the NumPy conditional
function (``sample_joint_conditional_instaprism``).
"""

from __future__ import annotations

import numpy as np
import pytest

from scprism.sampler import _batched_fixed_point as bfp
from scprism.sampler import instaprism_backend as ip
from scprism.sampler.instaprism_backend import InstaPrismBackend

ATOL = 1e-13


def _data(seed=0, N=9, K=5, G=300, depth=5e4):
    rng = np.random.default_rng(seed)
    phi = rng.dirichlet(np.full(G, 0.3), size=K)
    theta = rng.dirichlet(np.ones(K), size=N)
    X = rng.poisson(theta @ phi * depth).astype(np.float64)
    X[0] = 0.0  # an empty sample
    return X, phi, theta


# (name, reference per-sample kernel, phi as the fixed point sees it (K, G), alpha)
CASES = [
    ("instaprism", ip._instaprism_batch_theta_nb, ip._phi_with_offset, 0.0),
]


@pytest.mark.parametrize("name,kernel,prep,alpha", CASES)
@pytest.mark.parametrize("tol", [0.0, 1e-6, 1e-3])
def test_matches_per_sample_kernel(name, kernel, prep, alpha, tol):
    """Per-sample stopping included: at tol=1e-3 samples stop at different iterations."""
    X, phi, _ = _data()
    phi_kg = prep(phi)
    want, _ = kernel(X, np.ascontiguousarray(phi_kg.T), 200, tol, alpha)
    got, _ = bfp.batched_fixed_point(X, phi_kg, 200, tol, alpha, 1)
    np.testing.assert_allclose(got, want, rtol=0, atol=ATOL)


def test_converged_samples_stop_updating():
    """A sample's result must not depend on which samples share its batch.

    Catches a stop decided per batch (e.g. ``break`` once any or all rows
    converge). Whether a converged row keeps updating is caught instead by
    ``test_matches_per_sample_kernel`` at ``tol > 0``.
    """
    X, phi, _ = _data(seed=1)
    tol = 1e-4
    together, _ = bfp.batched_fixed_point(X, phi, 500, tol, 1e-8, 1)
    for n in range(X.shape[0]):
        alone, _ = bfp.batched_fixed_point(X[n : n + 1], phi, 500, tol, 1e-8, 1)
        np.testing.assert_allclose(together[n], alone[0], rtol=0, atol=ATOL)


def test_max_iter_zero_returns_the_initial_state():
    X, phi, _ = _data()
    theta, eta = bfp.batched_fixed_point(X, phi, 0, 1e-6, 0.5, 1)
    np.testing.assert_array_equal(theta, np.full_like(theta, 1.0 / phi.shape[0]))
    want = np.broadcast_to(0.5 + X.sum(1, keepdims=True) / phi.shape[0], eta.shape)
    np.testing.assert_allclose(eta, want)


def test_blocks_give_the_same_answer(monkeypatch):
    X, phi, _ = _data()
    whole, _ = bfp.batched_fixed_point(X, phi, 50, 1e-6, 1e-8, 1)
    monkeypatch.setattr(bfp, "_BLOCK_BYTES", 2 * 8 * X.shape[1])  # two rows per block
    blocked, _ = bfp.batched_fixed_point(X, phi, 50, 1e-6, 1e-8, 1)
    np.testing.assert_allclose(blocked, whole, rtol=0, atol=ATOL)


def test_blas_threads_are_capped_at_n_jobs(monkeypatch):
    seen = []
    real = bfp.threadpool_limits

    def spy(limits=None, user_api=None):
        seen.append((limits, user_api))
        return real(limits=limits, user_api=user_api)

    monkeypatch.setattr(bfp, "threadpool_limits", spy)
    X, phi, _ = _data()
    InstaPrismBackend().run_all_theta_only(X, phi, dict(max_iter=5, alpha=1e-8), n_jobs=3)
    assert seen == [(3, "blas")]


def _conditional(seed=2, N=6, K=6, G=250):
    X, phi, theta = _data(seed=seed, N=N, K=K, G=G)
    mask = np.zeros(K, dtype=bool)
    mask[[1, 4]] = True
    theta_fixed = np.zeros((N, K))
    theta_fixed[:, mask] = theta[:, mask]
    theta_fixed[1, mask] = [0.6, 0.4]  # no free mass: tau = 0
    return X, phi, theta_fixed, mask


@pytest.mark.parametrize(
    "backend,reference",
    [
        (InstaPrismBackend(tol=1e-8), ip.sample_joint_conditional_instaprism),
    ],
    ids=["instaprism"],
)
def test_conditional_matches_per_sample_reference(backend, reference):
    X, phi, theta_fixed, mask = _conditional()
    opts = backend.normalize_options(dict(max_iter=150, alpha=1e-8))
    Z, theta, theta_cv, _ = backend.run_all_joint_conditional(X, phi, opts, theta_fixed, mask)
    for n in range(X.shape[0]):
        ref = reference(X[n], phi, opts, theta_fixed[n], mask, tol=float(opts["tol"]))
        np.testing.assert_allclose(theta[n], ref.theta, rtol=0, atol=ATOL)
        np.testing.assert_allclose(Z[n], ref.Z, rtol=1e-12, atol=1e-9)
        if n != 1:
            np.testing.assert_allclose(theta_cv[n], ref.theta_cv, rtol=1e-10, equal_nan=True)
    np.testing.assert_array_equal(theta[:, mask], theta_fixed[:, mask])
    assert np.all(theta[1, ~mask] == 0.0)
