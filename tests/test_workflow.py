"""End-to-end workflow tests for run_prism and update_theta."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse

from scprism.new_prism import new_prism
from scprism.preprocessing import collapse, norm_to_one
from scprism.run_prism import _METHOD_BACKEND_LOADERS, run_prism, update_theta
from scprism.sampler.numpy_backend import NumpyGibbsBackend
from scprism.types import Prism, RefPhi, SCPrism

# ---------------------------------------------------------------------------
# Synthetic fixture helpers
# ---------------------------------------------------------------------------


def _make_prism(
    rng: np.random.Generator,
    K_state: int = 4,
    K_type: int = 2,
    G: int = 60,
    N: int = 4,
    depth: int = 3000,
    seed: int = 77,
) -> tuple[Prism, np.ndarray]:
    """Build a Prism object + ground-truth theta for a marker-gene reference."""
    assert K_state % K_type == 0
    states_per_type = K_state // K_type

    # Reference: block marker structure so types are clearly separable
    ref_raw = np.ones((K_state, G))
    genes_per_type = G // K_type
    for t in range(K_type):
        for s in range(states_per_type):
            row = t * states_per_type + s
            ref_raw[row, t * genes_per_type : (t + 1) * genes_per_type] = 200.0

    state_labels = [f"T{t + 1}s{s + 1}" for t in range(K_type) for s in range(states_per_type)]
    type_labels = [f"T{t + 1}" for t in range(K_type) for _ in range(states_per_type)]
    gene_names = tuple(f"G{g}" for g in range(G))

    phi_cs_raw = ref_raw.copy()
    phi_ct_raw, ct_names = collapse(phi_cs_raw, type_labels)

    phi_cs = norm_to_one(phi_cs_raw, pseudo_min=1e-8)
    phi_ct = norm_to_one(phi_ct_raw, pseudo_min=1e-8)

    phi_cs_ref = RefPhi(
        phi=phi_cs, cell_names=tuple(state_labels), gene_names=gene_names, pseudo_min=1e-8
    )
    phi_ct_ref = RefPhi(phi=phi_ct, cell_names=ct_names, gene_names=gene_names, pseudo_min=1e-8)

    map_ = {}
    for t_idx, ct in enumerate(ct_names):
        map_[ct] = tuple(state_labels[t_idx * states_per_type + s] for s in range(states_per_type))

    theta_true = rng.dirichlet(np.ones(K_type), size=N)
    mixture = np.zeros((N, G))
    for n in range(N):
        mean_expr = theta_true[n] @ phi_ct * depth
        mixture[n] = rng.poisson(mean_expr)

    sample_names = tuple(f"s{n}" for n in range(N))

    prism = Prism(
        phi_cell_state=phi_cs_ref,
        phi_cell_type=phi_ct_ref,
        map=map_,
        key=None,
        mixture=mixture,
        sample_names=sample_names,
    )
    return prism, theta_true


# ---------------------------------------------------------------------------
# Fast end-to-end: no_update path
# ---------------------------------------------------------------------------


class TestRunPrismNoUpdate:
    def test_returns_scprism(self):
        rng = np.random.default_rng(0)
        prism, _ = _make_prism(rng, K_state=4, K_type=2, G=40, N=3)
        ctrl_g = dict(chain_length=200, burn_in=100, thinning=1, seed=0)
        bp = run_prism(prism, update_gibbs=False, inference_options=ctrl_g)
        assert isinstance(bp, SCPrism)
        assert bp.reference_update is None
        assert bp.posterior_theta_f is None

    def test_initial_theta_rows_sum_to_one(self):
        rng = np.random.default_rng(1)
        prism, _ = _make_prism(rng, K_state=4, K_type=2, G=40, N=3)
        ctrl_g = dict(chain_length=200, burn_in=100, thinning=1, seed=1)
        bp = run_prism(prism, update_gibbs=False, inference_options=ctrl_g)
        np.testing.assert_allclose(
            bp.posterior_initial_cell_type.theta.sum(axis=1),
            np.ones(3),
            atol=1e-10,
        )

    def test_cell_state_z_shape(self):
        """The cell-state Z is dropped by default (it is the largest object the
        pipeline builds and nothing internal reads it) and returned on request."""
        rng = np.random.default_rng(2)
        prism, _ = _make_prism(rng, K_state=4, K_type=2, G=40, N=3)
        ctrl_g = dict(chain_length=100, burn_in=50, thinning=1, seed=2)
        N, G, K = 3, 40, 4

        bp = run_prism(prism, update_gibbs=False, inference_options=ctrl_g)
        assert bp.posterior_initial_cell_state.Z is None
        assert bp.posterior_initial_cell_type.Z.shape == (N, G, 2)

        kept = run_prism(
            prism, update_gibbs=False, inference_options=ctrl_g, keep_cell_state_z=True
        )
        assert kept.posterior_initial_cell_state.Z.shape == (N, G, K)
        np.testing.assert_allclose(
            kept.posterior_initial_cell_type.Z, bp.posterior_initial_cell_type.Z, atol=1e-10
        )

    def test_cell_names_propagated(self):
        rng = np.random.default_rng(3)
        prism, _ = _make_prism(rng)
        ctrl_g = dict(chain_length=100, burn_in=50, thinning=1, seed=3)
        bp = run_prism(prism, update_gibbs=False, inference_options=ctrl_g)
        assert bp.posterior_initial_cell_type.cell_names == prism.phi_cell_type.cell_names


class TestSamplerBackendResolution:
    def _small_run(
        self,
        method: str = "bayesprism",
        backend: str | None = None,
        inference_options: dict[str, object] | None = None,
    ) -> SCPrism:
        rng = np.random.default_rng(30)
        prism, _ = _make_prism(rng, K_state=4, K_type=2, G=20, N=2, depth=1000)
        ctrl_g = inference_options or dict(chain_length=40, burn_in=20, thinning=1, seed=30)
        return run_prism(
            prism,
            update_gibbs=False,
            inference_options=ctrl_g,
            method=method,
            backend=backend,
        )

    def test_method_backend_numpy_records_metadata(self):
        bp = self._small_run(method="bayesprism", backend="numpy")
        assert bp.control_param["backend_requested"] == "numpy"
        assert bp.control_param["backend_used"] == "NumpyGibbsBackend"
        assert bp.control_param["backend_fallback"] is False
        assert bp.control_param["backend_uses_triton"] is False
        assert bp.control_param["method_used"] == "bayesprism"

    def test_backend_uses_triton_recorded(self, monkeypatch):
        class _Fake(NumpyGibbsBackend):
            uses_triton = True

        monkeypatch.setitem(_METHOD_BACKEND_LOADERS["bayesprism"], "torch", _Fake)
        bp = self._small_run(method="bayesprism", backend="torch")
        assert bp.control_param["backend_uses_triton"] is True

    def test_default_method_records_bayesprism_metadata(self):
        rng = np.random.default_rng(31)
        prism, _ = _make_prism(rng, K_state=4, K_type=2, G=20, N=2, depth=1000)
        bp = run_prism(
            prism,
            update_gibbs=False,
            inference_options=dict(chain_length=40, burn_in=20, thinning=1, seed=31),
        )
        assert bp.control_param["method_requested"] == "bayesprism"
        assert bp.control_param["method_used"] == "bayesprism"
        assert bp.control_param["backend_requested"] == "numpy"
        assert bp.control_param["backend_used"] == "NumpyGibbsBackend"

    def test_backend_falls_back_when_construction_fails(self, monkeypatch):
        def _raise_import_error():
            raise ImportError("forced missing backend")

        monkeypatch.setitem(_METHOD_BACKEND_LOADERS["bayesprism"], "torch", _raise_import_error)
        with pytest.warns(RuntimeWarning, match="Falling back to NumpyGibbsBackend"):
            bp = self._small_run(method="bayesprism", backend="torch")

        assert bp.control_param["backend_requested"] == "torch"
        assert bp.control_param["backend_used"] == "NumpyGibbsBackend"
        assert bp.control_param["backend_fallback"] is True
        assert bp.control_param["method_used"] == "bayesprism"

    def test_invalid_backend_raises(self):
        with pytest.raises(ValueError, match="backend must be one of"):
            self._small_run(method="bayesprism", backend="bogus")

    def test_invalid_method_raises(self):
        with pytest.raises(ValueError, match="method must be one of"):
            self._small_run(method="bogus")

    def test_deterministic_method_records_metadata(self):
        bp = self._small_run(
            method="instaprism",
            backend="numpy",
            inference_options={"max_iter": 30, "tol": 1e-6, "alpha": 1e-8},
        )
        assert bp.control_param["method_requested"] == "instaprism"
        assert bp.control_param["method_used"] == "instaprism"
        assert bp.control_param["backend_requested"] == "numpy"
        assert bp.control_param["backend_used"] == "InstaPrismBackend"


# ---------------------------------------------------------------------------
# Full pipeline (update_gibbs=True) — correctness
# ---------------------------------------------------------------------------


class TestRunPrismFull:
    def _run(self, seed: int = 5) -> tuple[SCPrism, np.ndarray]:
        rng = np.random.default_rng(seed)
        prism, theta_true = _make_prism(rng, K_state=4, K_type=2, G=60, N=4, depth=5000)
        ctrl_g = dict(chain_length=1000, burn_in=500, thinning=2, alpha=1e-8, seed=seed)
        ctrl_o = dict(sigma=2.0, optimizer="MAP", n_jobs=1)
        bp = run_prism(
            prism, update_gibbs=True, inference_options=ctrl_g, optimization_options=ctrl_o
        )
        return bp, theta_true

    def test_reference_update_is_refphi(self):
        bp, _ = self._run()
        assert isinstance(bp.reference_update, RefPhi)

    def test_final_theta_rows_sum_to_one(self):
        bp, _ = self._run()
        assert bp.posterior_theta_f is not None
        np.testing.assert_allclose(
            bp.posterior_theta_f.theta.sum(axis=1),
            np.ones(bp.posterior_theta_f.theta.shape[0]),
            atol=1e-10,
        )

    def test_final_theta_shape(self):
        bp, _ = self._run()
        N, K = 4, 2
        assert bp.posterior_theta_f is not None
        assert bp.posterior_theta_f.theta.shape == (N, K)

    def test_final_theta_recovers_ground_truth(self):
        """Final theta should be within atol=0.10 of true theta for well-posed problems."""
        bp, theta_true = self._run()
        assert bp.posterior_theta_f is not None
        np.testing.assert_allclose(
            bp.posterior_theta_f.theta,
            theta_true,
            atol=0.10,
            err_msg="Final theta too far from ground truth",
        )

    def test_initial_theta_improves_or_stable(self):
        """Final theta should not be much worse than initial theta (sanity check)."""
        bp, theta_true = self._run()
        assert bp.posterior_theta_f is not None
        err_initial = np.abs(bp.posterior_initial_cell_type.theta - theta_true).mean()
        err_final = np.abs(bp.posterior_theta_f.theta - theta_true).mean()
        # allow final to be at most 0.05 worse (reference update can slightly adjust)
        assert err_final <= err_initial + 0.05, (
            f"Final theta error {err_final:.3f} significantly worse than initial {err_initial:.3f}"
        )


class TestRunPrismMethods:
    def test_instaprism_workflow_runs_with_method_defaults(self):
        rng = np.random.default_rng(40)
        prism, _ = _make_prism(rng, K_state=4, K_type=2, G=40, N=3, depth=3000)
        bp = run_prism(
            prism,
            method="instaprism",
            update_gibbs=True,
            optimization_options=dict(sigma=2.0, optimizer="MAP", n_jobs=1),
        )
        assert bp.posterior_theta_f is not None
        assert bp.control_param["method_used"] == "instaprism"
        assert bp.control_param["inference_options"]["max_iter"] == 100
        assert bp.control_param["instaprism_scaler_available"] is False
        np.testing.assert_allclose(bp.posterior_theta_f.theta.sum(axis=1), np.ones(3))

    def test_deterministic_method_rejects_gibbs_only_options(self):
        rng = np.random.default_rng(42)
        prism, _ = _make_prism(rng, K_state=4, K_type=2, G=20, N=2, depth=1000)
        with pytest.raises(ValueError, match="InstaPrismBackend.*seed.*supported options"):
            run_prism(
                prism,
                method="instaprism",
                update_gibbs=False,
                inference_options=dict(seed=42),
            )


# ---------------------------------------------------------------------------
# MLE optimizer variant
# ---------------------------------------------------------------------------


class TestRunPrismMLE:
    def test_mle_optimizer_runs(self):
        rng = np.random.default_rng(10)
        prism, _ = _make_prism(rng, K_state=4, K_type=2, G=40, N=3, depth=3000)
        ctrl_g = dict(chain_length=500, burn_in=250, thinning=2, seed=10)
        ctrl_o = dict(sigma=2.0, optimizer="MLE", n_jobs=1)
        bp = run_prism(
            prism, update_gibbs=True, inference_options=ctrl_g, optimization_options=ctrl_o
        )
        assert isinstance(bp.reference_update, RefPhi)
        assert bp.posterior_theta_f is not None
        np.testing.assert_allclose(
            bp.posterior_theta_f.theta.sum(axis=1),
            np.ones(3),
            atol=1e-10,
        )


# ---------------------------------------------------------------------------
# update_theta
# ---------------------------------------------------------------------------


class TestUpdateTheta:
    def test_update_theta_reruns_final_gibbs(self):
        rng = np.random.default_rng(20)
        prism, _ = _make_prism(rng, K_state=4, K_type=2, G=40, N=3, depth=3000)
        ctrl_g = dict(chain_length=200, burn_in=100, thinning=1, seed=20)
        ctrl_o = dict(sigma=2.0, optimizer="MAP", n_jobs=1)
        bp = run_prism(
            prism, update_gibbs=True, inference_options=ctrl_g, optimization_options=ctrl_o
        )

        # update with different seed — should produce a valid SCPrism
        ctrl_g2 = dict(chain_length=200, burn_in=100, thinning=1, seed=99)
        bp2 = update_theta(bp, inference_options=ctrl_g2)
        assert bp2.posterior_theta_f is not None
        np.testing.assert_allclose(
            bp2.posterior_theta_f.theta.sum(axis=1),
            np.ones(3),
            atol=1e-10,
        )

    def test_update_theta_preserves_initial_gibbs(self):
        rng = np.random.default_rng(21)
        prism, _ = _make_prism(rng, K_state=4, K_type=2, G=40, N=3, depth=3000)
        ctrl_g = dict(chain_length=200, burn_in=100, thinning=1, seed=21)
        ctrl_o = dict(sigma=2.0, optimizer="MAP", n_jobs=1)
        bp = run_prism(
            prism, update_gibbs=True, inference_options=ctrl_g, optimization_options=ctrl_o
        )
        bp2 = update_theta(bp, n_jobs=1)

        # Initial Gibbs results are unchanged
        np.testing.assert_array_equal(
            bp2.posterior_initial_cell_type.theta,
            bp.posterior_initial_cell_type.theta,
        )
        assert bp2.control_param["inference_options"] == bp.control_param["inference_options"]
        assert bp2.control_param["optimization_options"] == bp.control_param["optimization_options"]

    def test_update_theta_reuses_stored_method(self):
        rng = np.random.default_rng(24)
        prism, _ = _make_prism(rng, K_state=4, K_type=2, G=40, N=3, depth=3000)
        bp = run_prism(
            prism,
            method="instaprism",
            update_gibbs=True,
            optimization_options=dict(sigma=2.0, optimizer="MAP", n_jobs=1),
        )
        bp2 = update_theta(bp, n_jobs=1)

        assert bp2.posterior_theta_f is not None
        assert bp2.control_param["method_used"] == "instaprism"
        assert bp2.control_param["inference_options"]["max_iter"] == 100

    def test_run_prism_does_not_mutate_option_mappings(self):
        rng = np.random.default_rng(23)
        prism, _ = _make_prism(rng, K_state=4, K_type=2, G=20, N=2, depth=1000)
        inference_options = {
            "chain_length": 40,
            "burn_in": 20,
            "thinning": 1,
            "seed": 23,
        }
        optimization_options = {"optimizer": "MAP", "n_jobs": 2}

        result = run_prism(
            prism,
            update_gibbs=False,
            inference_options=inference_options,
            optimization_options=optimization_options,
            n_jobs=1,
        )

        assert inference_options == {
            "chain_length": 40,
            "burn_in": 20,
            "thinning": 1,
            "seed": 23,
        }
        assert optimization_options == {"optimizer": "MAP", "n_jobs": 2}
        assert result.control_param["optimization_options"]["n_jobs"] == 1

    def test_update_theta_accepts_method_backend_and_records_metadata(self):
        rng = np.random.default_rng(22)
        prism, _ = _make_prism(rng, K_state=4, K_type=2, G=40, N=3, depth=3000)
        ctrl_g = dict(chain_length=200, burn_in=100, thinning=1, seed=22)
        ctrl_o = dict(sigma=2.0, optimizer="MAP", n_jobs=1)
        bp = run_prism(
            prism, update_gibbs=True, inference_options=ctrl_g, optimization_options=ctrl_o
        )
        bp2 = update_theta(bp, method="bayesprism", backend="numpy")

        assert bp2.control_param["backend_requested"] == "numpy"
        assert bp2.control_param["backend_used"] == "NumpyGibbsBackend"
        assert bp2.control_param["backend_fallback"] is False


class TestSparseIngestionPeak:
    """Ingestion never densifies a sparse *mixture* at all.

    The reference still widens to float64 before densifying (``toarray()``
    returns the source dtype, so the other order keeps two dense copies live),
    but it is only ``(K, G)``. The mixture is the one input whose dense form
    can exceed host memory -- a Visium HD 2 um slide is 1,545 GB dense float64
    against ~1 GB as CSR, and 8 um is already 96.7 GB against a typical host --
    so it stays sparse and chunked backends densify one chunk at a time via
    ``sampler.protocol.dense_rows``. Backends that consume the whole mixture
    (NumPy/Numba) call ``ensure_dense`` and behave exactly as before.
    """

    @staticmethod
    def _inputs(N=12, G=40, K=4, density=0.4, seed=515):
        import scipy.sparse as sp

        rng = np.random.default_rng(seed)
        ref = sp.random(K, G, density=1.0, format="csr", dtype=np.float32, random_state=seed)
        ref = sp.csr_matrix(np.abs(ref.toarray()) * 100.0 + 1.0)
        mix = sp.random(N, G, density=density, format="csr", dtype=np.float32, random_state=seed)
        mix = sp.csr_matrix(np.rint(np.abs(mix.toarray()) * 500.0))
        genes = [f"g{i}" for i in range(G)]
        types = [f"t{i % 2}" for i in range(K)]
        _ = rng
        return ref, mix, genes, types

    def test_sparse_and_dense_input_agree_exactly(self):
        """Keeping the mixture sparse must be a pure memory change.

        Values must match the dense path bitwise -- nothing here reorders an
        arithmetic reduction, so unlike the gene-dropping tests this one *can*
        assert exact equality.
        """
        ref, mix, genes, types = self._inputs()
        kwargs = dict(
            cell_type_labels=types,
            cell_state_labels=[f"s{i}" for i in range(ref.shape[0])],
            ref_gene_names=genes,
            mixture_gene_names=genes,
            key="t0",
        )
        from_sparse = new_prism(reference=ref, mixture=mix, **kwargs)
        from_dense = new_prism(
            reference=ref.toarray().astype(np.float64),
            mixture=mix.toarray().astype(np.float64),
            **kwargs,
        )
        # Sparse in -> sparse out: that is the point of the change, so assert
        # the type as well as the values.
        assert scipy.sparse.issparse(from_sparse.mixture)
        assert not scipy.sparse.issparse(from_dense.mixture)
        np.testing.assert_array_equal(from_sparse.mixture.toarray(), from_dense.mixture)
        np.testing.assert_array_equal(from_sparse.phi_cell_state.phi, from_dense.phi_cell_state.phi)

    def test_densify_holds_only_one_dense_copy(self):
        """The property itself, measured rather than asserted structurally.

        A float32 source at 10% density costs 12 bytes/element the old way and
        ~9.2 the new way (8 for the dense result plus the converted nonzeros).
        """
        import tracemalloc

        import scipy.sparse as sp

        from scprism.new_prism import _densify_float64

        N, G = 400, 600
        X = sp.random(N, G, density=0.1, format="csr", dtype=np.float32, random_state=3)
        tracemalloc.start()
        out = _densify_float64(X)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        assert out.dtype == np.float64
        assert peak / (N * G) < 11.0, peak / (N * G)
        np.testing.assert_array_equal(out, X.toarray().astype(np.float64))

    def test_dense_input_is_not_copied_when_already_float64(self):
        from scprism.new_prism import _densify_float64

        X = np.zeros((4, 5), dtype=np.float64)
        assert _densify_float64(X) is X
