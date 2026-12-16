"""Deterministic fixed-point kernels for Torch InstaPrism.

Split out of ``torch_backend.py``. Contains the factored two-GEMM shared-phi
step, the structured tumor-mode step, the never-detected-gene gate, and the
InstaPrism wrappers built on top.

``torch_backend`` re-exports these, so import sites are unchanged.
"""

from __future__ import annotations

from typing import Any

from ._torch_device import (
    _broadcast_phi_T,
    _conditional_free_setup,
    _denom_floor,
    _iterate_fixed_point,
)
from ._torch_optional import _TORCH_AVAILABLE, torch
from ._torch_z_stats import _deterministic_z_ngk

if _TORCH_AVAILABLE:
    from .cuda_ext import (
        cuda_ext_shape_supported,
        cuda_instaprism_conditional,
        cuda_instaprism_shared,
        cuda_instaprism_tumor,
    )
    from .triton_kernels import (
        triton_batch_size_supported,
        triton_conditional_fixed_point,
        triton_fused_z,
        triton_shape_supported,
        triton_tumor_fixed_point,
    )



if _TORCH_AVAILABLE:

    def _zero_mass_genes(phi: "torch.Tensor") -> "torch.Tensor":
        """Genes with no reference mass at all: ``phi[:, g] == 0`` for every ``k``.

        The matmul reformulation of these fixed points divides by
        ``denom = theta @ phi``, and such a gene makes that denominator exactly
        zero. The form it replaced produced 0 there (``0 / clamp(0, 1e-40)``),
        which is also what the NumPy/Numba backends do explicitly
        (``if denom <= 0: out = 0``), but a bare ``clamp`` does not reproduce it:
        in float32, ``X / 1e-40`` overflows to ``inf`` for any count above ~3e-2,
        and the following multiply by ``phi[k, g] == 0`` turns that into NaN. A
        single such gene therefore poisons every sample's theta on float32 --
        i.e. on every CUDA and MPS run -- while float64 CPU is unaffected, since
        1e40 is comfortably inside its range.

        Returns a ``(G,)`` mask for a shared ``(K, G)`` reference, or ``(N, G)``
        for a per-sample ``(N, K, G)`` one.
        """
        return phi.amax(dim=-2) <= 0

    def _mask_zero_mass_genes(X: "torch.Tensor", phi: "torch.Tensor") -> "torch.Tensor":
        """Zero the counts at genes carrying no reference mass.

        Cheaper than guarding the division inside the loop: which genes have no
        mass is a property of ``phi`` alone, so it is decided once here instead
        of costing an extra ``(N, G)`` pass per iteration. ``X[n, g] == 0`` makes
        that gene contribute nothing to any component, which is exactly what a
        zero denominator meant -- the same equivalence Tier 2's tumor-mode gene
        masking relies on (see ``run_all_theta_only_tumor``).
        """
        zero_mass = _zero_mass_genes(phi)
        if not bool(zero_mass.any()):
            return X
        return torch.where(zero_mass, 0.0, X)

    def _live_gene_index(
        X: "torch.Tensor",
        max_iter: int,
        dead: "torch.Tensor | None" = None,
    ) -> "torch.Tensor | None":
        """``(G',)`` index of the genes the fixed point needs, or ``None`` for all of them.

        A gene with no counts in any sample makes ``Y[n, g] = X[n, g] / denom``
        exactly zero for every sample, so it contributes nothing to ``Z`` and
        nothing to theta. It can therefore be sliced out of the *dense*
        iteration outright. A dropped column contributed exactly ``0.0`` to
        every sum, so the arithmetic is unchanged -- though *not* bitwise: the
        drop shortens the reduction, and a BLAS may block the surviving terms
        differently at a different length. Which paths come out bit-identical
        varies by vendor and inverts between them (Accelerate and MKL disagree
        about it), so only agreement within tolerance is portable; see
        ``test_agreement_is_within_tolerance_not_bitwise_guaranteed``. The
        transformation is available on every device, MPS included, where the
        sparse formulation of the same idea is not (``aten::_to_sparse_csr`` is
        unimplemented there).

        This matters when many genes are never detected across the batch:
        dropping zero-count columns shrinks the GEMMs without changing the
        arithmetic (up to BLAS blocking order).

        ``dead`` folds in genes the caller knows are irrelevant for its own
        reason -- for a shared reference, ``_zero_mass_genes``, whose counts
        ``_mask_zero_mass_genes`` would otherwise merely zero. Dropping strictly
        beats zeroing: the same arithmetic, less of it.

        **The bulk case must not pay for this**, and it doesn't: the GBM
        mixture is 2.4% zeros with no empty genes at all, so nothing is dropped
        and the only cost is the test. Two things keep that honest:

        * The test is one ``(N, G)`` reduction per *call*, against ``max_iter``
          iterations that each make ~5 passes over ``(N, G)``.
        * Slicing is a copy, ~2 more passes over what it keeps, so it is gated
          on the saving covering it. Dropping a fraction ``f`` saves ``5 * f``
          passes per iteration, so ``f * max_iter`` has to clear ~0.6; the gate
          below asks for 1.0. At the pipeline's ``max_iter >= 100`` that is
          ``f > 1%``.

        Counts are non-negative, so ``amax <= 0`` means "no counts anywhere" --
        the same assumption ``_zero_mass_genes`` makes about ``phi``. An
        all-empty ``X`` is left alone rather than sliced to zero genes: it is a
        degenerate input, and the existing path already handles it (``Y = 0``,
        so ``theta`` never moves off uniform), so it is not worth exposing
        zero-size matmuls to it.
        """
        G = X.shape[-1]
        live = X.amax(dim=0) > 0  # (G,)
        if dead is not None:
            live = live & ~dead
        # One host sync per call, not per iteration -- and the same one
        # ``_mask_zero_mass_genes`` already forces.
        n_live = int(live.sum())
        if n_live == G or n_live == 0 or (G - n_live) * max_iter < G:
            return None
        return live.nonzero(as_tuple=True)[0]

    def _shared_phi_step(
        X: "torch.Tensor",  # (N, G)
        phi: "torch.Tensor",  # (K, G)
        phi_T_2d: "torch.Tensor",  # (G, K), a transposed view of phi
        theta: "torch.Tensor",  # (N, K)
        alpha: float,
        floor: float,
    ) -> "tuple[torch.Tensor, torch.Tensor]":
        """One deterministic fixed-point iteration on a shared reference.

        Returns ``(eta, theta)``. Split out of the loop so ``compile=True`` has
        a clean graph-break-free unit to trace.
        """
        denom = torch.addmm(X.new_full((), floor), theta, phi)  # (N, G)
        Y = torch.div(X, denom, out=denom)
        Z = torch.matmul(Y, phi_T_2d)  # (N, K)
        eta = alpha + theta * Z if alpha else theta * Z
        return eta, eta / eta.sum(dim=1, keepdim=True).clamp(min=floor)

    def _tumor_step(
        X: "torch.Tensor",  # (N, G)
        psi_mal: "torch.Tensor",  # (N, G), the only per-sample part
        psi_env: "torch.Tensor",  # (K_env, G), shared
        psi_env_aug: "torch.Tensor",  # (G, K_env + 1), transpose plus a ones column
        theta: "torch.Tensor",  # (N, K), K = K_env + 1
        alpha: float,
        floor: float,
        offset: "torch.Tensor | None",  # (N, 1) for InstaPrism, None otherwise
    ) -> "tuple[torch.Tensor, torch.Tensor]":
        """One deterministic fixed-point iteration on a tumor-mode reference.

        Tumor mode's reference is ``[psi_mal[n]; psi_env]`` where only row 0
        varies per sample. Splitting the two reductions avoids materializing
        ``(N, K, G)`` and keeps the shared environment rows as 2D GEMMs::

            denom[n, g] = theta[n, 0] * psi_mal[n, g] + (theta[:, 1:] @ psi_env)[n, g]
            Z[n, 0]     = sum_g Y[n, g] * psi_mal[n, g]      , Y = X / denom
            Z[n, 1:]    = (Y @ psi_env.T)[n, :]

        ``offset`` carries InstaPrism's per-sample reference offset folded into
        the ``addmm`` bias and an appended ones column on ``psi_env_aug``.
        """
        K_env = psi_env.shape[0]
        # Two elementwise passes folded away, as in ``_shared_phi_step``:
        #
        # * the denominator floor rides in as ``addmm``'s bias (joining the
        #   offset term when there is one), so no separate clamp kernel runs;
        # * the per-sample malignant term becomes ``addcmul_``, a fused
        #   multiply-add straight into ``denom``, rather than a temporary
        #   ``(N, G)`` product followed by an ``(N, G)`` addition.
        #
        # Measured 1.41x/1.36x on CPU float64 and 1.42x/1.41x on MPS float32
        # (no-offset / offset) at N=800, G=18,000, K=10, bitwise identical on
        # both branches and both devices. See ``_shared_phi_step`` for the exact
        # domain on which ``floor + d`` equals ``max(d, floor)``.
        bias = (
            X.new_full((), floor)
            if offset is None
            else offset * theta.sum(dim=1, keepdim=True) + floor
        )
        denom = torch.addmm(bias, theta[:, 1:], psi_env)
        denom.addcmul_(theta[:, :1], psi_mal)
        # In place, with ``Y`` aliasing ``denom``: a fresh output nothing else
        # holds, and ``Y`` is read twice below but never written.
        Y = torch.div(X, denom, out=denom)
        Z_env_sum = torch.matmul(Y, psi_env_aug)  # (N, K_env + 1): [Z_env | sum_g Y]
        # Y is dead after Z_mal, so multiply in place to avoid a second (N, G) buffer.
        Y.mul_(psi_mal)
        Z_mal = Y.sum(dim=1, keepdim=True)
        if offset is None:
            Z = torch.cat([Z_mal, Z_env_sum[:, :K_env]], dim=1)
        else:
            scaled = offset * Z_env_sum[:, K_env:]
            Z = torch.cat([Z_mal + scaled, Z_env_sum[:, :K_env] + scaled], dim=1)
        eta = alpha + theta * Z
        return eta, eta / eta.sum(dim=1, keepdim=True).clamp(min=floor)

    def _instaprism_tumor_offset(
        psi_mal: "torch.Tensor", psi_env: "torch.Tensor"
    ) -> "torch.Tensor":
        """Per-sample ``_instaprism_phi_torch`` offset, without building phi.

        ``_instaprism_phi_torch`` reduces over ``dim=(1, 2)`` of the dense
        ``(N, K, G)`` reference, i.e. the smallest positive entry of sample
        ``n``'s whole stacked reference. That is the minimum of a per-sample
        part and a shared one, so it is computable from the two factors
        directly. The ``1e-40`` fallback for an all-zero reference matches
        ``_instaprism_phi_torch`` exactly.
        """
        inf = torch.tensor(torch.inf, device=psi_mal.device, dtype=psi_mal.dtype)
        mal_min = torch.where(psi_mal > 0, psi_mal, inf).amin(dim=1, keepdim=True)
        env_min = torch.where(psi_env > 0, psi_env, inf).amin()
        offset = torch.minimum(mal_min, env_min)
        return torch.where(torch.isfinite(offset), offset, torch.full_like(offset, 1e-40))

    def _tumor_eta_theta_torch(
        X: "torch.Tensor",
        psi_mal: "torch.Tensor",
        psi_env: "torch.Tensor",
        max_iter: int,
        tol: float,
        alpha: float,
        offset: "torch.Tensor | None",
        check_every: int = 1,
        step_fn: "Any | None" = None,
    ) -> "tuple[torch.Tensor, torch.Tensor]":
        """Tumor-mode fixed point, returning ``(eta, theta)``.

        Tumor-mode fixed point using ``_tumor_step`` with per-sample ``offset``.

        Counts at genes whose stacked reference has no mass are zeroed by the
        caller (``run_all_theta_only_tumor``), which can compute that mask
        from the two factors without a dense reference; this loop therefore
        does not repeat ``_mask_zero_mass_genes``.
        """
        N = X.shape[0]
        K = psi_env.shape[0] + 1
        device, dtype = X.device, X.dtype
        theta = torch.full((N, K), 1.0 / K, device=device, dtype=dtype)
        eta = torch.full((N, K), alpha, device=device, dtype=dtype)
        eta = eta + X.sum(dim=1, keepdim=True) / K
        # The caller has already zeroed the counts at no-mass genes, so those
        # show up here as never-detected and are dropped by the same test
        # rather than iterated over. ``offset`` was computed by the caller from
        # the full psi factors, so slicing cannot perturb it.
        live = _live_gene_index(X, max_iter)
        if live is not None:
            X = X.index_select(1, live)
            psi_mal = psi_mal.index_select(1, live)
            psi_env = psi_env.index_select(1, live)
        floor = _denom_floor(dtype)
        # (G, K_env + 1): transposed view of [psi_env; ones], so the GEMM
        # producing Z's environment block also produces sum_g Y without
        # materializing a transposed copy -- see _tumor_step.
        psi_env_aug = torch.cat(
            [
                psi_env,
                torch.ones(1, psi_env.shape[1], device=device, dtype=dtype),
            ],
            dim=0,
        ).transpose(0, 1)
        step = step_fn or _tumor_step

        eta, theta = _iterate_fixed_point(
            lambda state: step(X, psi_mal, psi_env, psi_env_aug, state[1], alpha, floor, offset),
            (eta, theta),
            max_iter,
            tol,
            check_every,
            graphable=step_fn is None,
        )
        return eta, theta

    def _compiled_inner_fns(enabled: bool) -> "tuple[Any | None, Any | None, Any | None]":
        """Return ``torch.compile``-wrapped (fixed-point step, Z build, tumor step), or Nones."""
        if not enabled:
            return None, None, None
        return (
            torch.compile(_shared_phi_step),
            torch.compile(_deterministic_z_ngk),
            torch.compile(_tumor_step),
        )


# ---------------------------------------------------------------------------
# Torch InstaPrism functions
# ---------------------------------------------------------------------------

    def _instaprism_phi_torch(phi: "torch.Tensor") -> "torch.Tensor":
        """Add a small positive offset so every entry is > 0.

        Computed independently per sample when ``phi`` is batched
        ``(N, K, G)`` -- used by tumor-mode final inference, where each
        sample stacks its own malignant row against the shared
        non-malignant rows -- matching what a separate per-sample call
        would have computed for that sample alone.
        """
        dims = tuple(range(1, phi.ndim)) if phi.ndim == 3 else tuple(range(phi.ndim))
        inf = torch.tensor(torch.inf, device=phi.device, dtype=phi.dtype)
        masked = torch.where(phi > 0, phi, inf)
        offset = masked.amin(dim=dims, keepdim=True)
        offset = torch.where(torch.isfinite(offset), offset, 1e-40)
        return phi + offset

    def _instaprism_theta_tumor_torch(
        X: "torch.Tensor",
        psi_mal: "torch.Tensor",
        psi_env: "torch.Tensor",
        max_iter: int,
        tol: float,
        alpha: float,
        check_every: int = 1,
        step_fn: "Any | None" = None,
        use_triton: bool = False,
        use_cuda_ext: bool = False,
    ) -> "tuple[torch.Tensor, torch.Tensor]":
        """Tumor-mode theta-only InstaPrism.

        ``alpha`` is accepted and forced to 0.0: this fixed point has no
        additive pseudocount at theta accumulation (see
        ``_instaprism_theta_nb``), and the reference regularization it does
        use is the per-sample offset instead.
        """
        offset = _instaprism_tumor_offset(psi_mal, psi_env)
        if (
            use_cuda_ext
            and step_fn is None
            and X.is_cuda
            and X.dtype in (torch.float32, torch.float64)
            and psi_env.shape[0] > 0
            and cuda_ext_shape_supported(psi_env.shape[0] + 1)
        ):
            N = X.shape[0]
            live = _live_gene_index(X, max_iter)
            if live is not None:
                X = X.index_select(1, live)
                psi_mal = psi_mal.index_select(1, live)
                psi_env = psi_env.index_select(1, live)
            floor = _denom_floor(X.dtype)
            theta = cuda_instaprism_tumor(
                psi_mal.contiguous(),
                psi_env.contiguous(),
                offset.reshape(N).contiguous(),
                X.contiguous(),
                max_iter=max_iter,
                tol=tol,
                eps=floor,
            )
            return _instaprism_stats_torch(theta)
        if (
            use_triton
            and step_fn is None
            and X.is_cuda
            and X.dtype == torch.float32
            and psi_env.shape[0] > 0
            and triton_shape_supported(psi_env.shape[0] + 1)
        ):
            N = X.shape[0]
            live = _live_gene_index(X, max_iter)
            if live is not None:
                X = X.index_select(1, live)
                psi_mal = psi_mal.index_select(1, live)
                psi_env = psi_env.index_select(1, live)
            X_c = X.contiguous()
            mal_c = psi_mal.contiguous()
            env_c = psi_env.contiguous()
            off_c = offset.reshape(N).contiguous()
            floor = _denom_floor(X.dtype)
            theta = triton_tumor_fixed_point(
                mal_c, env_c, off_c, X_c, max_iter=max_iter, tol=tol, eps=floor
            )
            return _instaprism_stats_torch(theta)

        _, theta = _tumor_eta_theta_torch(
            X,
            psi_mal,
            psi_env,
            max_iter,
            tol,
            0.0,
            offset=offset,
            check_every=check_every,
            step_fn=step_fn,
        )
        return _instaprism_stats_torch(theta)

    def _instaprism_stats_torch(
        theta: "torch.Tensor",
    ) -> "tuple[torch.Tensor, torch.Tensor]":
        theta_cv = torch.full_like(theta, torch.nan)
        return theta, theta_cv

    def _instaprism_theta_values_torch(
        X: "torch.Tensor",
        phi_positive: "torch.Tensor",
        max_iter: int,
        tol: float,
        alpha: float,
        use_triton: bool = False,
        check_every: int = 1,
        step_fn: "Any | None" = None,
        use_cuda_ext: bool = False,
    ) -> "torch.Tensor":
        """InstaPrism fixed-point update on the positive-offset reference.

        Factors the allocation denominator and gene sum into two 2D GEMMs when
        ``phi_positive`` is shared (2D), avoiding any ``(N, G, K)`` intermediate.
        For per-sample ``(N, K, G)`` references, dispatches to the fused Triton
        kernel when ``use_triton`` is enabled and supported.

        ``alpha`` is accepted but unused: R InstaPrism's fixed point has no
        additive pseudocount at theta accumulation. See ``_instaprism_phi_torch``
        for the reference-offset regularization this method uses.
        """
        N = X.shape[0]
        K = phi_positive.shape[-2]
        device, dtype = X.device, X.dtype

        theta = torch.full((N, K), 1.0 / K, device=device, dtype=dtype)
        # No _mask_zero_mass_genes call: the positive offset makes every entry
        # of phi_positive strictly positive, so no gene can have zero mass.
        # That leaves only the never-detected genes to drop, and the offset was
        # taken over the full gene axis by the caller, so slicing here cannot
        # perturb it.
        live = _live_gene_index(X, max_iter)
        if live is not None:
            X = X.index_select(1, live)
            phi_positive = phi_positive.index_select(-1, live)
        floor = _denom_floor(dtype)

        shared_phi = phi_positive.ndim == 2
        if (
            use_cuda_ext
            and shared_phi
            and step_fn is None
            and X.is_cuda
            and dtype in (torch.float32, torch.float64)
            and cuda_ext_shape_supported(K)
        ):
            return cuda_instaprism_shared(
                X.contiguous(),
                phi_positive.contiguous(),
                max_iter=max_iter,
                tol=tol,
                eps=floor,
            )
        triton_ok = (
            use_triton
            and not shared_phi
            and phi_positive.dtype == torch.float32
            and triton_shape_supported(K)
            and triton_batch_size_supported(N)
        )
        if shared_phi:
            phi_T_2d = phi_positive.transpose(-2, -1)  # (G, K)
        elif triton_ok:
            phi_c = phi_positive.contiguous()
        else:
            phi_T = _broadcast_phi_T(phi_positive)

        def step(state):
            (theta,) = state
            if shared_phi:
                # alpha=0.0: InstaPrism's fixed point has no additive pseudocount.
                _eta, theta = (step_fn or _shared_phi_step)(
                    X, phi_positive, phi_T_2d, theta, 0.0, floor
                )
                return (theta,)
            if triton_ok:
                Z = triton_fused_z(phi_c, theta, X)
            else:
                denom = torch.matmul(phi_T, theta.unsqueeze(2)).squeeze(2)
                Y = X / denom.clamp(min=floor)
                Z = torch.matmul(Y.unsqueeze(1), phi_T).squeeze(1)
            eta = theta * Z
            return (eta / eta.sum(dim=1, keepdim=True).clamp(min=floor),)

        (theta,) = _iterate_fixed_point(
            step,
            (theta,),
            max_iter,
            tol,
            check_every,
            graphable=step_fn is None and not triton_ok,
        )

        return theta

    def _instaprism_joint_torch(
        X: "torch.Tensor",
        phi: "torch.Tensor",
        max_iter: int,
        tol: float,
        alpha: float,
        use_triton: bool = False,
        check_every: int = 1,
        step_fn: "Any | None" = None,
        z_fn: "Any | None" = None,
        use_cuda_ext: bool = False,
    ) -> "tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]":
        phi_positive = _instaprism_phi_torch(phi)
        theta = _instaprism_theta_values_torch(
            X,
            phi_positive,
            max_iter,
            tol,
            alpha,
            use_triton=use_triton,
            check_every=check_every,
            step_fn=step_fn,
            use_cuda_ext=use_cuda_ext,
        )
        theta, theta_cv = _instaprism_stats_torch(theta)
        Z_NGK = (z_fn or _deterministic_z_ngk)(phi_positive.transpose(-2, -1), theta, X)
        return Z_NGK, theta, theta_cv, 0.0

    def _instaprism_theta_torch(
        X: "torch.Tensor",
        phi: "torch.Tensor",
        max_iter: int,
        tol: float,
        alpha: float,
        use_triton: bool = False,
        check_every: int = 1,
        step_fn: "Any | None" = None,
        z_fn: "Any | None" = None,
        use_cuda_ext: bool = False,
    ) -> "tuple[torch.Tensor, torch.Tensor]":
        theta = _instaprism_theta_values_torch(
            X,
            _instaprism_phi_torch(phi),
            max_iter,
            tol,
            alpha,
            use_triton=use_triton,
            check_every=check_every,
            step_fn=step_fn,
            use_cuda_ext=use_cuda_ext,
        )
        return _instaprism_stats_torch(theta)

    def _instaprism_joint_conditional_torch(
        X: "torch.Tensor",
        phi: "torch.Tensor",
        theta_fixed: "torch.Tensor",
        fixed_mask: "torch.Tensor",
        max_iter: int,
        tol: float,
        alpha: float,
        check_every: int = 1,
        z_gt_only: bool = False,
        use_triton: bool = False,
        use_cuda_ext: bool = False,
    ) -> "tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]":
        """``alpha`` is accepted but unused -- see ``_instaprism_theta_values_torch``."""
        fixed_mask, free_idx, tau = _conditional_free_setup(X, phi, theta_fixed, fixed_mask)
        N = X.shape[0]
        K = phi.shape[0]
        K_free = free_idx.numel()
        device, dtype = X.device, X.dtype

        theta = torch.zeros(N, K, device=device, dtype=dtype)
        theta[:, fixed_mask] = theta_fixed[:, fixed_mask]
        phi_positive = _instaprism_phi_torch(phi)
        phi_T = phi_positive.T
        floor = _denom_floor(dtype)

        # Factors the allocation denominator and gene sum into K_free-sized
        # GEMMs with a loop-invariant fixed-component denominator term.
        phi_free = phi_positive[free_idx].contiguous()  # (K_free, G)
        denom_fixed = torch.matmul(theta_fixed[:, fixed_mask], phi_positive[fixed_mask])
        denom_fixed += floor

        if (
            use_cuda_ext
            and X.is_cuda
            and dtype in (torch.float32, torch.float64)
            and cuda_ext_shape_supported(K_free)
        ):
            theta_free = cuda_instaprism_conditional(
                phi_free,
                denom_fixed.contiguous(),
                X.contiguous(),
                tau.contiguous(),
                max_iter=max_iter,
                tol=tol,
                eps=floor,
            )
        elif (
            use_triton
            and X.is_cuda
            and X.dtype == torch.float32
            and triton_shape_supported(K_free)
        ):
            theta_free = triton_conditional_fixed_point(
                phi_free,
                denom_fixed.contiguous(),
                X.contiguous(),
                tau.contiguous(),
                max_iter=max_iter,
                tol=tol,
                eps=floor,
            )
        else:
            phi_free_T = phi_free.transpose(-2, -1)  # (G, K_free)
            tau_col = tau.unsqueeze(1)
            # Materialized rather than left as (N, 1): the loop below feeds it to a
            # matmul, which will not broadcast the component axis the way the
            # previous scatter into theta[:, free_idx] did.
            theta_free = (tau_col / K_free).expand(-1, K_free).contiguous()

            def step(state):
                (theta_free,) = state
                denom = torch.addmm(denom_fixed, theta_free, phi_free)  # (N, G)
                Y = torch.div(X, denom, out=denom)  # aliases denom; read-only after
                eta = theta_free * torch.matmul(Y, phi_free_T)  # (N, K_free)
                eta_sum = eta.sum(dim=1, keepdim=True)
                return (
                    torch.where(
                        tau_col > 0,
                        tau_col * eta / eta_sum.clamp(min=floor),
                        0.0,
                    ),
                )

            (theta_free,) = _iterate_fixed_point(step, (theta_free,), max_iter, tol, check_every)

        theta[:, free_idx] = theta_free

        if z_gt_only:
            denom = torch.matmul(theta, phi_positive)
            zero_denom = denom <= 0
            denom.clamp_(min=floor)
            scale = torch.div(X, denom, out=denom)
            scale.masked_fill_(zero_denom, 0.0)
            Z_out = torch.matmul(scale.t(), theta) * phi_T
        else:
            Z_out = _deterministic_z_ngk(phi_T, theta, X)
        theta_cv = torch.full_like(theta, torch.nan)
        return Z_out, theta, theta_cv, 0.0


