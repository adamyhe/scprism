"""Tests for the Triton batched-GEMV capability gate.

All tests here run without a GPU or Triton installed — they either exercise
pure Python logic (``triton_shape_supported``) or monkeypatch ``torch.cuda``/
the module's ``_TRITON_AVAILABLE`` flag, mirroring
``test_torch_backend.py::TestCudaArchSupported``. Kernel *correctness* tests
(comparing ``triton_denom_y``/``triton_z`` against the ``torch.matmul``
reference) require real CUDA compute-capability >= 7.0 hardware and live
separately, gated behind a ``triton_cuda_only`` marker — see
``test_torch_backend.py``.
"""

from __future__ import annotations

import numpy as np
import pytest

try:
    import torch

    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False

from scprism.sampler import triton_kernels

torch_only = pytest.mark.skipif(not _TORCH_AVAILABLE, reason="torch not installed")
triton_cuda_only = pytest.mark.skipif(
    not (
        _TORCH_AVAILABLE
        and torch.cuda.is_available()
        and triton_kernels.triton_kernels_supported(torch.device("cuda"))
    ),
    reason="Triton-capable CUDA (compute capability >= 7.0) not available",
)
pytestmark = pytest.mark.torch


def test_import_is_safe_without_triton():
    """Importing the module and calling the always-available names must not
    raise, *whether or not* Triton is installed.

    This once read "this dev/CI environment has no Triton installed", which
    stopped being true the first time the suite ran on a CUDA box with Triton
    present. The assertions never depended on absence -- that is the point of
    the ``_TRITON_AVAILABLE`` gate -- so the test is unchanged; only the claim
    about the environment was wrong."""
    assert isinstance(triton_kernels._TRITON_AVAILABLE, bool)
    assert triton_kernels.triton_shape_supported(10) is True


class TestTritonShapeSupported:
    def test_true_for_typical_k(self):
        assert triton_kernels.triton_shape_supported(10) is True
        assert triton_kernels.triton_shape_supported(73) is True

    def test_false_for_zero_or_negative(self):
        assert triton_kernels.triton_shape_supported(0) is False
        assert triton_kernels.triton_shape_supported(-1) is False

    def test_false_above_cap(self):
        assert triton_kernels.triton_shape_supported(triton_kernels._MAX_TRITON_K + 1) is False


class TestTritonBatchSizeSupported:
    def test_false_below_threshold(self):
        assert triton_kernels.triton_batch_size_supported(1) is False
        assert triton_kernels.triton_batch_size_supported(triton_kernels._MIN_TRITON_N - 1) is False

    def test_true_at_or_above_threshold(self):
        assert triton_kernels.triton_batch_size_supported(triton_kernels._MIN_TRITON_N) is True
        assert triton_kernels.triton_batch_size_supported(triton_kernels._MIN_TRITON_N + 1) is True


@torch_only
class TestTritonKernelsSupported:
    def test_false_when_triton_not_installed(self, monkeypatch):
        monkeypatch.setattr(triton_kernels, "_TRITON_AVAILABLE", False)
        assert triton_kernels.triton_kernels_supported(torch.device("cuda")) is False

    def test_false_on_cpu_device(self, monkeypatch):
        monkeypatch.setattr(triton_kernels, "_TRITON_AVAILABLE", True)
        assert triton_kernels.triton_kernels_supported(torch.device("cpu")) is False

    def test_false_on_mps_device(self, monkeypatch):
        monkeypatch.setattr(triton_kernels, "_TRITON_AVAILABLE", True)
        assert triton_kernels.triton_kernels_supported(torch.device("mps")) is False

    def test_false_below_cc_7_0(self, monkeypatch):
        monkeypatch.setattr(triton_kernels, "_TRITON_AVAILABLE", True)
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (6, 1))
        assert triton_kernels.triton_kernels_supported(torch.device("cuda")) is False

    def test_true_at_or_above_cc_7_0(self, monkeypatch):
        monkeypatch.setattr(triton_kernels, "_TRITON_AVAILABLE", True)
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (7, 0))
        assert triton_kernels.triton_kernels_supported(torch.device("cuda")) is True
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (9, 0))
        assert triton_kernels.triton_kernels_supported(torch.device("cuda")) is True

    def test_fails_closed_on_detection_error(self, monkeypatch):
        """Unlike _cuda_arch_supported's fail-open convention, an old GPU
        isn't something pip can fix -- assume-unsupported on any error."""
        monkeypatch.setattr(triton_kernels, "_TRITON_AVAILABLE", True)

        def _raise(device):
            raise RuntimeError("no CUDA driver")

        monkeypatch.setattr(torch.cuda, "get_device_capability", _raise)
        assert triton_kernels.triton_kernels_supported(torch.device("cuda")) is False


@triton_cuda_only
class TestTritonKernelCorrectness:
    """Kernel-level correctness against the existing torch.matmul formulation
    on synthetic (N, K, G) data. Requires real Triton-capable CUDA hardware
    (compute capability >= 7.0) -- cannot run on CPU/MPS/older-GPU CI.
    """

    def _reference_denom_y(self, phi, theta, x, eps=1e-40):
        # phi is (N, K, G); the production torch.matmul path transposes it to
        # (N, G, K) first (_broadcast_phi_T) -- triton_denom_y instead indexes
        # the untransposed (N, K, G) tensor directly via strides, so the
        # reference must transpose to match what the kernel computes.
        phi_T = phi.transpose(-2, -1)  # (N, G, K)
        denom = torch.matmul(phi_T, theta.unsqueeze(2)).squeeze(2)
        return x / denom.clamp(min=eps)

    def _reference_z(self, y, phi):
        phi_T = phi.transpose(-2, -1)  # (N, G, K)
        return torch.matmul(y.unsqueeze(1), phi_T).squeeze(1)

    def _make_inputs(self, rng, n=5, k=7, g=200):
        phi = torch.as_tensor(
            rng.dirichlet(np.ones(g), size=(n, k)), dtype=torch.float32, device="cuda"
        )
        theta = torch.as_tensor(
            rng.dirichlet(np.ones(k), size=n), dtype=torch.float32, device="cuda"
        )
        x = torch.as_tensor(rng.poisson(50.0, size=(n, g)), dtype=torch.float32, device="cuda")
        return phi, theta, x

    def test_denom_y_matches_reference(self):
        rng = np.random.default_rng(1001)
        phi, theta, x = self._make_inputs(rng)
        y_triton = triton_kernels.triton_denom_y(phi, theta, x)
        y_reference = self._reference_denom_y(phi, theta, x)
        torch.testing.assert_close(y_triton, y_reference, atol=1e-4, rtol=1e-4)

    def test_z_matches_reference(self):
        rng = np.random.default_rng(1002)
        phi, theta, x = self._make_inputs(rng)
        y = self._reference_denom_y(phi, theta, x)
        z_triton = triton_kernels.triton_z(y, phi)
        z_reference = self._reference_z(y, phi)
        torch.testing.assert_close(z_triton, z_reference, atol=1e-4, rtol=1e-4)

    def test_non_multiple_of_block_size_shapes(self):
        """G/K deliberately not a power of 2 or multiple of any autotune
        BLOCK_G config, exercising the masking paths in both kernels."""
        rng = np.random.default_rng(1003)
        phi, theta, x = self._make_inputs(rng, n=3, k=11, g=173)
        y_triton = triton_kernels.triton_denom_y(phi, theta, x)
        y_reference = self._reference_denom_y(phi, theta, x)
        torch.testing.assert_close(y_triton, y_reference, atol=1e-4, rtol=1e-4)
        z_triton = triton_kernels.triton_z(y_triton, phi)
        z_reference = self._reference_z(y_reference, phi)
        torch.testing.assert_close(z_triton, z_reference, atol=1e-4, rtol=1e-4)

    def test_fused_z_matches_reference(self):
        rng = np.random.default_rng(1004)
        phi, theta, x = self._make_inputs(rng)
        z_fused = triton_kernels.triton_fused_z(phi, theta, x)
        y_reference = self._reference_denom_y(phi, theta, x)
        z_reference = self._reference_z(y_reference, phi)
        torch.testing.assert_close(z_fused, z_reference, atol=1e-4, rtol=1e-4)

    def test_fused_z_matches_two_kernel_composition(self):
        """The fused single-pass kernel must agree with the decomposed
        triton_denom_y + triton_z it replaces in production, not just with
        the torch.matmul reference -- this is the actual regression check
        for the fusion itself (different reduction order/tiling than either
        the two-kernel version or the reference)."""
        rng = np.random.default_rng(1005)
        phi, theta, x = self._make_inputs(rng, n=6, k=13, g=317)
        z_fused = triton_kernels.triton_fused_z(phi, theta, x)
        y_two_kernel = triton_kernels.triton_denom_y(phi, theta, x)
        z_two_kernel = triton_kernels.triton_z(y_two_kernel, phi)
        torch.testing.assert_close(z_fused, z_two_kernel, atol=1e-4, rtol=1e-4)

    def test_fused_z_non_multiple_of_block_size_shapes(self):
        rng = np.random.default_rng(1006)
        phi, theta, x = self._make_inputs(rng, n=3, k=11, g=173)
        z_fused = triton_kernels.triton_fused_z(phi, theta, x)
        y_reference = self._reference_denom_y(phi, theta, x)
        z_reference = self._reference_z(y_reference, phi)
        torch.testing.assert_close(z_fused, z_reference, atol=1e-4, rtol=1e-4)

    def test_fused_z_tumor_matches_reference(self):
        rng = np.random.default_rng(1007)
        n, k_env, g = 8, 5, 317
        psi_mal = torch.tensor(
            rng.dirichlet(np.ones(g), size=n), device="cuda", dtype=torch.float32
        )
        psi_env = torch.tensor(
            rng.dirichlet(np.ones(g), size=k_env), device="cuda", dtype=torch.float32
        )
        offset = torch.tensor(
            rng.uniform(1e-7, 1e-5, size=(n,)), device="cuda", dtype=torch.float32
        )
        theta = torch.tensor(
            rng.dirichlet(np.ones(k_env + 1), size=n), device="cuda", dtype=torch.float32
        )
        x = torch.tensor(rng.poisson(50, size=(n, g)), device="cuda", dtype=torch.float32)
        z_tumor = triton_kernels.triton_fused_z_tumor(psi_mal, psi_env, offset, theta, x)
        phi_dense = torch.cat(
            [psi_mal.unsqueeze(1), psi_env.unsqueeze(0).expand(n, -1, -1)], dim=1
        ) + offset[:, None, None]
        z_ref = triton_kernels.triton_fused_z(phi_dense, theta, x)
        torch.testing.assert_close(z_tumor, z_ref, atol=1e-4, rtol=1e-4)

    @pytest.mark.parametrize("k_env,g,tol", [(1, 173, 0.0), (5, 317, 0.0), (5, 317, 1e-6)])
    def test_persistent_tumor_fixed_point_matches_reference(self, k_env, g, tol):
        from scprism.sampler.instaprism_backend import InstaPrismBackend
        from scprism.sampler.torch_backend import TorchInstaPrismBackend

        rng = np.random.default_rng(1008 + k_env)
        n = 12
        psi_mal = rng.dirichlet(np.ones(g), size=n)
        psi_env = rng.dirichlet(np.ones(g), size=k_env)
        x = rng.poisson(40, size=(n, g)).astype(np.float64)
        x[0, :] = 0.0  # all-zero count sample edge case

        opts = dict(max_iter=60, tol=tol, alpha=1e-8)
        th_tri, _ = TorchInstaPrismBackend(
            device="cuda", dtype=torch.float32, use_triton=True
        ).run_all_theta_only_tumor(x, psi_mal, psi_env, opts)
        th_torch, _ = TorchInstaPrismBackend(
            device="cuda", dtype=torch.float32, use_triton=False
        ).run_all_theta_only_tumor(x, psi_mal, psi_env, opts)
        th_nb, _ = InstaPrismBackend().run_all_theta_only_tumor(x, psi_mal, psi_env, opts)

        atol = 1e-5 if tol == 0.0 else 5e-5
        np.testing.assert_allclose(th_tri, th_torch, atol=atol)
        np.testing.assert_allclose(th_tri, th_nb, atol=atol)

    @pytest.mark.parametrize("k_free,g,tol", [(1, 173, 0.0), (4, 317, 0.0), (4, 317, 1e-6)])
    def test_persistent_conditional_fixed_point_matches_reference(self, k_free, g, tol):
        from scprism.sampler.instaprism_backend import InstaPrismBackend
        from scprism.sampler.torch_backend import TorchInstaPrismBackend

        rng = np.random.default_rng(1020 + k_free)
        n, k_env = 12, 3
        k = k_free + k_env
        phi = rng.dirichlet(np.ones(g), size=k)
        x = rng.poisson(40, size=(n, g)).astype(np.float64)
        fixed_mask = np.array([False] * k_free + [True] * k_env, dtype=bool)
        theta_fixed = np.zeros((n, k), dtype=np.float64)
        theta_fixed[:, fixed_mask] = rng.uniform(0.05, 0.2, size=(n, k_env))
        theta_fixed[0, fixed_mask] = [0.4, 0.3, 0.3]  # zero free mass row (tau == 0)

        opts = dict(max_iter=60, tol=tol, alpha=1e-8)
        be_tri = TorchInstaPrismBackend(device="cuda", dtype=torch.float32, use_triton=True)
        be_ref = TorchInstaPrismBackend(device="cuda", dtype=torch.float32, use_triton=False)
        be_nb = InstaPrismBackend()

        Z_tri, th_tri, _, _ = be_tri.run_all_joint_conditional(
            x, phi, opts, theta_fixed, fixed_mask
        )
        Z_ref, th_ref, _, _ = be_ref.run_all_joint_conditional(
            x, phi, opts, theta_fixed, fixed_mask
        )
        _, th_nb, _, _ = be_nb.run_all_joint_conditional(x, phi, opts, theta_fixed, fixed_mask)

        atol = 1e-5 if tol == 0.0 else 5e-5
        np.testing.assert_array_equal(th_tri[0, ~fixed_mask], 0.0)
        np.testing.assert_allclose(th_tri, th_ref, atol=atol)
        np.testing.assert_allclose(th_tri, th_nb, atol=atol)
        np.testing.assert_allclose(Z_tri, Z_ref, rtol=1e-4, atol=1e-3)

        Zgt_tri, ths_tri, _, _ = be_tri.run_all_joint_conditional_stats(
            x, phi, opts, theta_fixed, fixed_mask
        )
        Zgt_ref, ths_ref, _, _ = be_ref.run_all_joint_conditional_stats(
            x, phi, opts, theta_fixed, fixed_mask
        )
        np.testing.assert_allclose(ths_tri, ths_ref, atol=atol)
        np.testing.assert_allclose(Zgt_tri, Zgt_ref, rtol=1e-4, atol=1e-3)
