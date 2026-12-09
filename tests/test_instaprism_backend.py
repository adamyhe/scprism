"""Tests for the InstaPrism-style fixed-point backend."""

from __future__ import annotations

import numpy as np

from scprism.sampler.instaprism_backend import InstaPrismBackend
from scprism.sampler.protocol import SamplerBackend
from tests.test_torch_backend import _make_tumor_reference, _old_per_sample_loop_theta


def _make_batch(
    rng: np.random.Generator,
    N: int = 5,
    K: int = 3,
    G: int = 60,
    depth: int = 10_000,
):
    phi_raw = np.ones((K, G))
    block = G // K
    for k in range(K):
        phi_raw[k, k * block : (k + 1) * block] = 200.0
    phi = phi_raw / phi_raw.sum(axis=1, keepdims=True)
    theta_true = rng.dirichlet(np.ones(K), size=N)
    X = np.array([rng.poisson(theta_true[n] @ phi * depth) for n in range(N)], dtype=np.float64)
    return phi, X, theta_true


def _make_conditional_batch(rng: np.random.Generator, N: int = 4, K: int = 5, G: int = 40):
    phi = rng.dirichlet(np.ones(G), size=K)
    fixed_mask = np.array([False, False, True, True, True])
    theta_fixed = np.zeros((N, K), dtype=np.float64)
    theta_fixed[:, 2:] = rng.dirichlet(np.ones(3) * 5, size=N) * 0.6
    X = np.array(
        [rng.poisson(rng.dirichlet(np.ones(K)) @ phi * 3000) for _ in range(N)], dtype=np.float64
    )
    return phi, X, theta_fixed, fixed_mask


def _backend() -> InstaPrismBackend:
    return InstaPrismBackend()


def test_instaprism_implements_protocol():
    assert isinstance(_backend(), SamplerBackend)


def test_theta_sums_to_one_and_z_sums_to_x():
    rng = np.random.default_rng(0)
    phi, X, _ = _make_batch(rng, N=3)
    Z, theta, theta_cv, elbo = _backend().run_all_joint(X, phi, dict(max_iter=100, alpha=1e-8))

    assert Z.shape == (3, phi.shape[1], phi.shape[0])
    np.testing.assert_allclose(theta.sum(axis=1), np.ones(3), atol=1e-12)
    np.testing.assert_allclose(Z.sum(axis=2), X, atol=1e-10)
    assert np.isnan(theta_cv).all()
    assert elbo == 0.0


def test_same_input_same_output():
    rng = np.random.default_rng(1)
    phi, X, _ = _make_batch(rng, N=2)
    ctrl = dict(max_iter=80, alpha=1e-8)
    result1 = _backend().run_all_joint(X, phi, ctrl)
    result2 = _backend().run_all_joint(X, phi, ctrl)

    for left, right in zip(result1[:3], result2[:3]):
        np.testing.assert_array_equal(left, right)


class TestConditional:
    def test_preserves_fixed_theta_and_expected_z_sums(self):
        rng = np.random.default_rng(30)
        phi, X, theta_fixed, fixed_mask = _make_conditional_batch(rng, N=3)
        r = _backend().sample_joint_conditional(
            X[1], phi, dict(max_iter=100, alpha=1e-8, tol=1e-8), theta_fixed[1], fixed_mask
        )
        np.testing.assert_allclose(r.theta[fixed_mask], theta_fixed[1, fixed_mask])
        np.testing.assert_allclose(
            r.theta[~fixed_mask].sum(), 1.0 - theta_fixed[1, fixed_mask].sum(), atol=1e-12
        )
        assert np.isnan(r.theta_cv).all()
        np.testing.assert_allclose(r.Z.sum(axis=1), X[1], atol=1e-8)

    def test_batch_conditional_shapes_and_constraints(self):
        rng = np.random.default_rng(31)
        phi, X, theta_fixed, fixed_mask = _make_conditional_batch(rng, N=3)
        Z, theta, theta_cv, elbo = _backend().run_all_joint_conditional(
            X, phi, dict(max_iter=100, alpha=1e-8, tol=1e-8), theta_fixed, fixed_mask
        )
        assert Z.shape == (X.shape[0], X.shape[1], phi.shape[0])
        assert theta.shape == theta_fixed.shape
        assert elbo == 0.0
        assert np.isnan(theta_cv).all()
        np.testing.assert_allclose(theta[:, fixed_mask], theta_fixed[:, fixed_mask])
        np.testing.assert_allclose(Z.sum(axis=2), X, atol=1e-8)

    def test_batch_conditional_matches_per_sample(self):
        rng = np.random.default_rng(32)
        phi, X, theta_fixed, fixed_mask = _make_conditional_batch(rng)
        ctrl = dict(max_iter=100, alpha=1e-8, tol=1e-8)
        backend = _backend()

        Z, theta, _, _ = backend.run_all_joint_conditional(X, phi, ctrl, theta_fixed, fixed_mask)
        per_sample = [
            backend.sample_joint_conditional(X[n], phi, ctrl, theta_fixed[n], fixed_mask)
            for n in range(X.shape[0])
        ]
        np.testing.assert_allclose(theta, np.stack([r.theta for r in per_sample]), atol=1e-8)
        np.testing.assert_allclose(Z, np.stack([r.Z for r in per_sample]), atol=1e-6)


class TestThreadCap:
    def test_run_all_joint_caps_threads_to_n(self, monkeypatch):
        import numba

        calls = []
        monkeypatch.setattr(numba, "set_num_threads", calls.append)

        rng = np.random.default_rng(60)
        N = 2
        phi, X, _ = _make_batch(rng, N=N)
        _backend().run_all_joint(X, phi, dict(max_iter=10, alpha=1e-8), n_jobs=16)
        assert calls == [N]

    def test_run_all_joint_sets_dynamic_chunksize(self, monkeypatch):
        import numba

        calls = []
        monkeypatch.setattr(numba, "set_parallel_chunksize", calls.append)

        rng = np.random.default_rng(61)
        phi, X, _ = _make_batch(rng, N=2)
        _backend().run_all_joint(X, phi, dict(max_iter=10, alpha=1e-8))
        assert calls == [1]


# ---------------------------------------------------------------------------
# run_all_theta_only_tumor (Tier 9: batched tumor-mode final theta pass)
# ---------------------------------------------------------------------------


class TestBatchedTumorTheta:
    """The Numba deterministic backends batch tumor mode's per-sample reference.

    Before Tier 9 they had no ``run_all_theta_only_tumor``, so
    ``_run_final_inference`` fell back to a per-sample loky loop even though
    both backends already had ``prange`` batch kernels for the shared-``phi``
    case. These tests pin the equivalence that makes the batched path safe to
    prefer.
    """

    @staticmethod
    def _options():
        # tol=0.0 so batched and per-sample runs take the same fixed iteration
        # count. Compared to 1e-13, not bitwise: the per-sample path goes
        # through the shared-phi dense path, which is the batched GEMM form
        # (Tier 12) and reorders the gene sums. The tumor kernel itself is
        # still the per-sample loop; a masking or offset bug changes which
        # genes count, which moves theta by orders of magnitude more than this.
        return dict(max_iter=40, tol=0.0, alpha=1e-8)

    def test_matches_per_sample_loop(self):
        psi_mal, psi_env, X, _, _ = _make_tumor_reference(np.random.default_rng(0))
        backend = InstaPrismBackend()
        opts = self._options()

        batched, _ = backend.run_all_theta_only_tumor(X, psi_mal, psi_env, opts, n_jobs=2)
        per_sample = _old_per_sample_loop_theta(backend, X, psi_mal, psi_env, opts)

        np.testing.assert_allclose(batched, per_sample, rtol=0, atol=1e-13)

    def test_ignores_counts_at_genes_with_an_all_zero_reference(self):
        """Excluded genes are zeroed, not dropped -- the equivalence hinges on it.

        ``_make_tumor_reference`` injects a large count at each sample's own
        dropped genes. The per-sample path drops those columns entirely; the
        batched path keeps the gene axis rectangular and must neutralize them
        instead. InstaPrism's positive offset makes those columns positive, so
        without zeroing the counts they would contribute to every ``eta[k]``.
        """
        psi_mal, psi_env, X, _, drop_genes = _make_tumor_reference(np.random.default_rng(1))
        backend = InstaPrismBackend()
        opts = self._options()

        base, _ = backend.run_all_theta_only_tumor(X, psi_mal, psi_env, opts)

        perturbed = X.copy()
        for n, genes in drop_genes.items():
            for g in genes:
                perturbed[n, g] = 99_999.0
        after, _ = backend.run_all_theta_only_tumor(perturbed, psi_mal, psi_env, opts)

        assert any(genes for genes in drop_genes.values())  # the test would be vacuous
        np.testing.assert_array_equal(base, after)

    def test_offset_is_computed_per_sample(self):
        """psi_mal varies per sample, so _phi_with_offset's offset does too.

        Rescaling one sample's malignant row changes only that sample's
        smallest positive value. If the kernel hoisted a single shared offset
        out of the loop, the untouched samples would move too.
        """
        psi_mal, psi_env, X, _, _ = _make_tumor_reference(np.random.default_rng(2))
        backend = InstaPrismBackend()
        opts = self._options()

        base, _ = backend.run_all_theta_only_tumor(X, psi_mal, psi_env, opts)

        nudged = psi_mal.copy()
        nudged[0] = nudged[0] * 0.5
        after, _ = backend.run_all_theta_only_tumor(X, nudged, psi_env, opts)

        assert not np.array_equal(base[0], after[0])
        np.testing.assert_array_equal(base[1:], after[1:])

    def test_theta_rows_are_simplex_and_cv_is_nan(self):
        psi_mal, psi_env, X, _, _ = _make_tumor_reference(np.random.default_rng(3))
        theta, theta_cv = InstaPrismBackend().run_all_theta_only_tumor(
            X, psi_mal, psi_env, self._options()
        )

        assert theta.shape == (X.shape[0], psi_env.shape[0] + 1)
        assert (theta >= 0).all()
        np.testing.assert_allclose(theta.sum(axis=1), np.ones(X.shape[0]), atol=1e-12)
        assert np.isnan(theta_cv).all()

    def test_single_sample_batch(self):
        psi_mal, psi_env, X, _, _ = _make_tumor_reference(np.random.default_rng(4))
        backend = InstaPrismBackend()
        opts = self._options()

        batched, _ = backend.run_all_theta_only_tumor(X[:1], psi_mal[:1], psi_env, opts, n_jobs=8)
        per_sample = _old_per_sample_loop_theta(backend, X[:1], psi_mal[:1], psi_env, opts)

        np.testing.assert_allclose(batched, per_sample, rtol=0, atol=1e-13)

    def test_thread_count_is_capped_by_sample_count(self, monkeypatch):
        """Tier 6 item 1: never ask for more threads than there are samples.

        Patched at ``set_numba_threads`` rather than at ``numba`` itself,
        because that helper also clamps to the process's thread ceiling -- so
        asserting on the raw Numba call would only reproduce the ceiling on a
        machine with fewer cores than this fixture has samples.
        """
        from scprism.sampler import instaprism_backend

        calls: list[int] = []
        monkeypatch.setattr(instaprism_backend, "set_numba_threads", lambda n: calls.append(n) or n)
        psi_mal, psi_env, X, _, _ = _make_tumor_reference(np.random.default_rng(5))

        InstaPrismBackend().run_all_theta_only_tumor(
            X, psi_mal, psi_env, self._options(), n_jobs=64
        )
        assert calls == [X.shape[0]]

    def test_run_final_inference_uses_batched_path(self):
        """_run_final_inference must take the batched call, not the loky loop.

        Mirrors ``test_torch_backend``'s equivalent for the Torch backends.
        This is the routing that Tier 9 was about: both Numba deterministic
        backends already batched the shared-``phi`` case, so the per-sample
        fallback here was silent.
        """
        from unittest.mock import MagicMock

        from scprism.run_prism import _run_final_inference
        from scprism.types import RefTumor

        psi_mal, psi_env, X, _, _ = _make_tumor_reference(
            np.random.default_rng(6), N=3, K_env=2, G=20
        )
        reference = RefTumor(
            psi_mal=psi_mal,
            psi_env=psi_env,
            key="tumor",
            sample_names=tuple(f"s{n}" for n in range(3)),
            cell_names=("env-a", "env-b"),
            gene_names=tuple(f"g{g}" for g in range(20)),
            pseudo_min=1e-8,
        )

        for backend in (InstaPrismBackend(),):
            spy = MagicMock(wraps=backend.run_all_theta_only_tumor)
            backend.run_all_theta_only_tumor = spy

            result = _run_final_inference(
                reference, X, reference.sample_names, self._options(), backend, n_jobs=1
            )

            spy.assert_called_once()
            assert result.cell_names == ("tumor", "env-a", "env-b")
            assert result.theta.shape == (3, 3)
            np.testing.assert_allclose(result.theta.sum(axis=1), np.ones(3), atol=1e-12)
