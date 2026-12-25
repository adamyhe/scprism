"""Exact-multinomial and Poisson Gibbs chain kernels.

Split out of ``torch_backend.py``. These are the sampling inner loops --
``TorchGibbsBackend`` binds them and nothing else does. Kept apart from the
deterministic fixed-point steps because they share no code and have very
different cost profiles: this is the path that hammers ``torch.binomial`` in a
sequential loop over K, and the one measured at ~411 ms per iteration at the
GBM cell-state shape against 0.029 s for an entire deterministic pass.

``torch_backend`` re-exports these, so import sites are unchanged.
"""

from __future__ import annotations

from ._torch_device import _broadcast_phi_T, _conditional_free_setup
from ._torch_optional import _TORCH_AVAILABLE, torch
from .triton_gibbs import _iteration_seeds, triton_dirichlet_step, triton_gibbs_z

if _TORCH_AVAILABLE:

    def _sample_dirichlet_torch(
        shapes: "torch.Tensor",
        scale: "torch.Tensor | float" = 1.0,
    ) -> "torch.Tensor":
        """Sample ``scale * Dirichlet(shapes)`` row-wise without small-shape underflow."""
        out_dtype = shapes.dtype
        gammas = torch._standard_gamma(shapes)
        gamma_sum = gammas.sum(dim=1, keepdim=True)
        # Rows where every component has shape < 1 (or sum underflowed) use exact
        # log-space Marsaglia-Tsang boost: log G_a = log G_{a+1} + log(U) / a.
        all_small = (shapes < 1.0).all(dim=1)
        bad = (gamma_sum.squeeze(1) <= 0.0) | all_small
        if bad.any():
            work_dtype = torch.float32 if shapes.device.type == "mps" else torch.float64
            s_bad = shapes[bad].to(work_dtype)
            small = s_bad < 1.0
            base_s = torch.where(small, s_bad + 1.0, s_bad)
            base = torch._standard_gamma(base_s)
            u = 1.0 - torch.rand_like(s_bad)
            log_g = torch.log(base.clamp(min=1e-30)) + torch.where(
                small, torch.log(u) / torch.where(small, s_bad, torch.ones_like(s_bad)), 0.0
            )
            e = torch.exp(log_g - log_g.max(dim=1, keepdim=True).values)
            repaired = (e / e.sum(dim=1, keepdim=True)).to(out_dtype)
            res = gammas / gamma_sum.clamp(min=1e-30)
            res[bad] = repaired
        else:
            res = gammas / gamma_sum
        if isinstance(scale, torch.Tensor):
            return res * scale.to(out_dtype)
        return res if scale == 1.0 else res * scale

    def _sample_dirichlet_torch_with_log(
        shapes: "torch.Tensor",
        scale: "torch.Tensor | float" = 1.0,
    ) -> "tuple[torch.Tensor, torch.Tensor]":
        """Sample ``scale * Dirichlet(shapes)`` and exact fp64 ``log(theta)`` row-wise."""
        out_dtype = shapes.dtype
        work_dtype = torch.float32 if shapes.device.type == "mps" else torch.float64
        s = shapes.to(work_dtype)
        small = s < 1.0
        base_s = torch.where(small, s + 1.0, s)
        base = torch._standard_gamma(base_s)
        u = 1.0 - torch.rand_like(s)
        log_g = torch.log(base.clamp(min=1e-300 if work_dtype == torch.float64 else 1e-30)) + (
            torch.where(small, torch.log(u) / torch.where(small, s, torch.ones_like(s)), 0.0)
        )
        max_lg = log_g.max(dim=1, keepdim=True).values
        e = torch.exp(log_g - max_lg)
        e_sum = e.sum(dim=1, keepdim=True)
        log_norm = max_lg + torch.log(e_sum)
        res = e / e_sum
        if isinstance(scale, torch.Tensor):
            sc = scale.to(work_dtype)
            log_res = torch.log(sc.clamp(min=1e-300 if work_dtype == torch.float64 else 1e-30)) + (
                log_g - log_norm
            )
            return (res * sc).to(out_dtype), log_res.to(torch.float64)
        sc_f = float(scale)
        log_res = float(torch.log(torch.tensor(max(sc_f, 1e-300))).item()) + (log_g - log_norm)
        return (res if sc_f == 1.0 else res * sc_f).to(out_dtype), log_res.to(torch.float64)

    def _cv_from_welford(
        theta_mean: "torch.Tensor",
        theta_m2: "torch.Tensor",
        n_retained: int,
    ) -> "torch.Tensor":
        """Compute posterior CV from Welford moments; undefined (NaN) at zero mean."""
        var = (theta_m2 / n_retained).clamp(min=0.0)
        pos = theta_mean > 0.0
        return torch.where(
            pos,
            var.sqrt() / torch.where(pos, theta_mean, 1.0),
            torch.full_like(theta_mean, float("nan")),
        )

    def _gibbs_joint_iteration(
        phi_T: "torch.Tensor",  # (G, K), fixed for the whole chain
        X: "torch.Tensor",  # (N, G), fixed for the whole chain
        alpha: float,
        theta: "torch.Tensor",  # (N, K) — read AND written in place
        Z_n: "torch.Tensor",  # (N, G, K) — written in place
        remaining: "torch.Tensor",  # (N, G) scratch, written in place
        p_rem: "torch.Tensor",  # (N, G) scratch, written in place
    ) -> None:
        """One exact-multinomial Gibbs iteration, entirely in place.

        Every input/output is a pre-allocated buffer mutated in place (no
        Python-level rebinding). That shape was originally adopted so the
        iteration could be captured once with ``torch.cuda.graph`` and replayed
        ``chain_length`` times; **that path no longer exists.**
        ``_GibbsJointGraph``/``_make_graphed_joint_fn``/``use_cuda_graph`` were
        built, measured, and deliberately reverted -- at realistic sizes each
        ``torch.binomial`` in the K-loop processes millions of elements, so the
        iteration is compute-bound and there was little launch overhead for a
        graph to remove. The in-place buffers are kept anyway: they avoid
        reallocating an ``(N, G, K)`` tensor per iteration, which is the real
        cost here.

        **This is the expensive path, by a wide margin.** At the GBM cell-state
        shape (N=169, G=16,145, K=73, float32 on an RTX 3080) one iteration is
        ~411 ms and peak VRAM is 4.8 GB, against 0.029 s *total* for the
        deterministic ``run_all_theta_only`` fixed point at ``max_iter=100`` --
        so a ``chain_length=1000`` chain is ~411 s, ~14,000x the deterministic
        path. Two reasons: ``probs`` below is ``(N, G, K)`` = 199M elements
        where the deterministic loop never exceeds ``(N, G)`` = 2.7M, and the
        K-loop is 72 *sequential* binomial draws over ``(N, G)``, i.e. 196M
        draws per iteration. Anything reaching for a fast GBM deconvolution
        wants the deterministic backends; this exists for R equivalence, where
        BayesPrism itself is a Gibbs sampler.

        Only the exact-multinomial path is covered; the Poisson-relaxation path
        is already a single vectorized ``torch.poisson`` call with no per-K
        launch overhead to eliminate.
        """
        K = phi_T.shape[1]
        # probs[n, g, k] = phi[k, g] * theta[n, k]  →  (N, G, K)
        probs = phi_T.unsqueeze(0) * theta.unsqueeze(1)
        # In place: the broadcast multiply above just produced ``probs``, so
        # nothing else aliases it. Written as ``probs = probs / ...`` this
        # allocated a *second* ``(N, G, K)`` tensor every iteration -- 797 MB
        # at the GBM cell-state shape, churned ``chain_length`` times -- which
        # ``bytes_per_sample`` in ``run_all_joint`` never accounted for.
        probs /= probs.sum(dim=2, keepdim=True).clamp(min=1e-40)

        # Exact multinomial via sequential conditional binomials over K
        # (all K slices of Z_n are overwritten below, so no zero_() needed).
        remaining.copy_(X)  # (N, G)
        p_rem.fill_(1.0)
        for k in range(K - 1):
            pk = (probs[:, :, k] / p_rem.clamp(min=1e-40)).clamp(0.0, 1.0)
            draws = torch.binomial(remaining, pk)  # (N, G)
            Z_n[:, :, k] = draws
            remaining -= draws
            p_rem -= probs[:, :, k]
        Z_n[:, :, K - 1] = remaining

        # Theta update via Gamma / Dirichlet trick (underflow-safe)
        Z_nk = Z_n.sum(dim=1)  # (N, K)
        theta.copy_(_sample_dirichlet_torch(Z_nk + alpha, 1.0))

    def _fused_gibbs_chain(
        X: "torch.Tensor",
        phi: "torch.Tensor",
        chain_length: int,
        burn_in: int,
        thinning: int,
        alpha: float,
        accumulate_z: bool,
        conditional: "tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None" = None,
        state_to_type: "torch.Tensor | None" = None,
        n_types: int = 0,
        z_gt_only: bool = False,
        z_mal_out: "torch.Tensor | None" = None,
        mal_idx: int = -1,
        psi_mal: "torch.Tensor | None" = None,
        use_poisson: bool = False,
        return_ntg_fp64: bool = False,
        compute_elbo: bool = False,
        theta_init: "torch.Tensor | None" = None,
    ) -> "tuple[torch.Tensor | None, torch.Tensor, torch.Tensor, float]":
        """Shared chain loop for the fused Triton exact-multinomial path.

        Same chain as the torch path -- exact multinomial Z draw, then the
        Gamma/Dirichlet theta update through ``torch._standard_gamma`` -- but
        the Z draw is one ``triton_gibbs_z`` launch that never materializes
        ``probs`` or ``Z_n``.

        When ``accumulate_z`` is True:
        - default: returns ``(N, G, K)`` posterior mean Z.
        - ``state_to_type`` + ``n_types``: accumulates directly into merged
          cell-type ``(N, G, n_types)``, avoiding the ``(N, G, K)`` block.
        - ``z_gt_only=True``: accumulates directly into ``(K, G)`` on device
          and returns ``(G, K)`` ``Z_gt`` (used by ``learn_embedding``).

        When ``psi_mal`` (``(N, G)``) is given, ``phi`` is ``(K-1, G)``
        ``psi_env`` and the kernel reads row 0 from ``psi_mal`` without
        materializing a dense ``(N, K, G)`` reference.
        """
        N, G = X.shape
        K = (phi.shape[0] + 1) if psi_mal is not None else phi.shape[-2]
        device, dtype = X.device, X.dtype
        sum_dtype = torch.float64
        X32 = X.to(torch.float32).contiguous()
        phi32 = phi.to(torch.float32).contiguous()
        psi_mal32 = psi_mal.to(torch.float32).contiguous() if psi_mal is not None else None
        s2t_i32 = (
            state_to_type.to(device=device, dtype=torch.int32).contiguous()
            if state_to_type is not None
            else None
        )
        if conditional is None:
            if theta_init is not None:
                theta = theta_init.to(device=device, dtype=torch.float32).clone().contiguous()
            else:
                theta = torch.full((N, K), 1.0 / K, device=device, dtype=torch.float32)
            free_sel: "slice | torch.Tensor | None" = None
        else:
            theta_fixed, fixed_mask, free_idx, tau = conditional
            tau32 = tau.to(torch.float32).unsqueeze(1)  # (N, 1)
            K_free = free_idx.numel()
            free_list = free_idx.tolist()
            # Use a zero-copy slice when free columns are contiguous (the
            # learn_embedding case: 0..K_free-1) to avoid GPU gather/scatter.
            free_sel = (
                slice(free_list[0], free_list[-1] + 1)
                if free_list == list(range(free_list[0], free_list[-1] + 1))
                else free_idx
            )
            # Loop-invariant, hoisted to avoid a device sync per iteration.
            tau_has_free = bool(tau.max().item() > 0.0)
            if theta_init is not None:
                theta = theta_init.to(device=device, dtype=torch.float32).clone().contiguous()
                theta[:, fixed_mask] = theta_fixed[:, fixed_mask].to(torch.float32)
            else:
                theta = torch.zeros(N, K, device=device, dtype=torch.float32)
                theta[:, fixed_mask] = theta_fixed[:, fixed_mask].to(torch.float32)
                theta[:, free_sel] = tau32 / K_free
        Z_nk = torch.zeros(N, K, device=device, dtype=sum_dtype)
        Z_sum_raw: torch.Tensor | None = None
        if not accumulate_z:
            Z_sum = None
        elif z_gt_only:
            out_k = int(n_types) if s2t_i32 is not None else K
            Z_sum = torch.zeros(out_k, G, device=device, dtype=sum_dtype)
        elif s2t_i32 is not None:
            # Store (N, T, G) so retained writes along G are unit-stride coalesced.
            Z_sum_raw = torch.zeros(N, n_types, G, device=device, dtype=sum_dtype)
            Z_sum = Z_sum_raw.permute(0, 2, 1)
        else:
            Z_sum_raw = torch.zeros(N, K, G, device=device, dtype=sum_dtype)
            Z_sum = Z_sum_raw.permute(0, 2, 1)
        # Precompute denominator ``total = theta @ phi`` via exact FP32 cuBLAS
        # GEMM so the Triton kernel skips its first pass over ``phi``. Disabled
        # if TF32 is globally enabled so precision matches the in-kernel sum.
        use_gemm_total = (
            phi32.ndim == 2
            and K > 1
            and not bool(torch.backends.cuda.matmul.allow_tf32)
        )
        total_buf = (
            torch.empty((N, G), device=device, dtype=torch.float32) if use_gemm_total else None
        )
        # Draw high-mass categories first when K is large in exact multinomial
        # mode so remaining counts exhaust early across the K loop.
        use_sorted_k = (not use_poisson) and K > 8 and psi_mal32 is None and phi32.ndim == 2
        use_triton_dirichlet = K <= 1024
        order_buf = (
            (
                torch.argsort(theta, dim=1, descending=True, stable=True)
                .to(torch.int32)
                .contiguous()
                if theta_init is not None
                else torch.arange(K, device=device, dtype=torch.int32)
                .unsqueeze(0)
                .expand(N, K)
                .contiguous()
            )
            if (use_sorted_k and use_triton_dirichlet)
            else None
        )
        fixed_mask_i8 = (
            conditional[1].to(device=device, dtype=torch.int8).contiguous()
            if (conditional is not None and use_triton_dirichlet)
            else None
        )
        tau_1d = (
            conditional[3].to(device=device, dtype=torch.float32).contiguous()
            if (conditional is not None and use_triton_dirichlet)
            else None
        )
        theta_sum = torch.zeros(N, K, device=device, dtype=sum_dtype)
        theta2_sum = torch.zeros(N, K, device=device, dtype=sum_dtype)
        track_elbo = bool(compute_elbo and not use_poisson)
        elbo_lfact = (
            torch.zeros(N, device=device, dtype=sum_dtype) if track_elbo else None
        )
        elbo_sum = (
            torch.zeros(N, device=device, dtype=sum_dtype) if track_elbo else None
        )
        n_retained = 0
        seeds = _iteration_seeds(N, K)
        dir_seeds = _iteration_seeds(N, 1) if use_triton_dirichlet else None

        for i in range(chain_length):
            retain = i >= burn_in and (i - burn_in) % thinning == 0
            if not use_triton_dirichlet:
                Z_nk.zero_()
                if track_elbo and retain and elbo_lfact is not None:
                    elbo_lfact.zero_()
            if total_buf is not None:
                if psi_mal32 is not None:
                    torch.matmul(theta[:, 1:], phi32, out=total_buf)
                    total_buf.addcmul_(psi_mal32, theta[:, 0:1])
                else:
                    torch.matmul(theta, phi32, out=total_buf)
            if use_sorted_k:
                order = (
                    order_buf
                    if use_triton_dirichlet
                    else torch.argsort(theta, dim=1, descending=True, stable=True).to(torch.int32)
                )
            else:
                order = None
            triton_gibbs_z(
                phi32,
                theta,
                X32,
                Z_nk,
                Z_sum if retain else None,
                next(seeds),
                state_to_type=s2t_i32,
                z_gt_mode=z_gt_only,
                Z_mal=z_mal_out if (retain and z_mal_out is not None) else None,
                mal_idx=mal_idx,
                psi_mal=psi_mal32,
                total=total_buf,
                order=order,
                poisson=use_poisson,
                elbo_lfact=elbo_lfact if (track_elbo and retain) else None,
            )
            if use_triton_dirichlet:
                assert dir_seeds is not None
                if retain:
                    n_retained += 1
                triton_dirichlet_step(
                    Z_nk,
                    theta,
                    theta_sum,
                    theta2_sum,
                    alpha,
                    next(dir_seeds),
                    retain=retain,
                    ret_count=n_retained if retain else 1,
                    order=order_buf if (use_sorted_k and i + 1 < chain_length) else None,
                    fixed_mask=fixed_mask_i8,
                    tau=tau_1d,
                    k_free=K_free if conditional is not None else K,
                    elbo_lfact=elbo_lfact if (track_elbo and retain) else None,
                    elbo_sum=elbo_sum if (track_elbo and retain) else None,
                )
            else:
                log_th_free_fb: "torch.Tensor | None" = None
                if conditional is None:
                    theta.copy_(_sample_dirichlet_torch(Z_nk.to(torch.float32).add_(alpha), 1.0))
                elif tau_has_free:
                    assert free_sel is not None
                    if retain and track_elbo:
                        th_f, log_th_free_fb = _sample_dirichlet_torch_with_log(
                            Z_nk[:, free_sel].to(torch.float32).add_(alpha), tau32
                        )
                        theta[:, free_sel] = th_f
                    else:
                        theta[:, free_sel] = _sample_dirichlet_torch(
                            Z_nk[:, free_sel].to(torch.float32).add_(alpha), tau32
                        )
                else:
                    assert free_sel is not None
                    theta[:, free_sel] = 0.0
                if retain:
                    n_retained += 1
                    theta64 = theta.to(sum_dtype)
                    delta = theta64 - theta_sum
                    theta_sum.add_(delta / n_retained)
                    theta2_sum.addcmul_(delta, theta64 - theta_sum)
                    if track_elbo and elbo_lfact is not None and elbo_sum is not None:
                        if conditional is not None:
                            elbo_step = -elbo_lfact
                            if tau_has_free and log_th_free_fb is not None:
                                assert free_sel is not None
                                tau_pos = (conditional[3] > 0.0).unsqueeze(1)
                                elbo_step = elbo_step + torch.where(
                                    tau_pos,
                                    (Z_nk[:, free_sel] + (alpha - 1.0)) * log_th_free_fb,
                                    0.0,
                                ).sum(dim=1)
                            fmask = conditional[1]
                            if fmask.any():
                                th_fix = theta64[:, fmask]
                                pos_fix = th_fix > 0.0
                                lth_fix = torch.where(
                                    pos_fix, torch.log(torch.where(pos_fix, th_fix, 1.0)), 0.0
                                )
                                elbo_step = elbo_step + torch.where(
                                    pos_fix, (Z_nk[:, fmask] + (alpha - 1.0)) * lth_fix, 0.0
                                ).sum(dim=1)
                            elbo_sum += elbo_step
                        else:
                            elbo_sum += torch.lgamma(Z_nk + 1.0).sum(dim=1) - elbo_lfact

        if n_retained == 0:
            raise ValueError("Gibbs control retains no samples")
        theta_mean = theta_sum
        theta_cv = _cv_from_welford(theta_mean, theta2_sum, n_retained)
        if conditional is not None:
            theta_cv[:, conditional[1]] = 0.0
            zero_tau = conditional[3] <= 0.0
            if zero_tau.any():
                theta_cv[zero_tau] = 0.0
        Z_mean = None
        if Z_sum is not None:
            if z_gt_only:
                Z_sum.div_(n_retained)
                Z_mean = Z_sum.T.contiguous()  # (G, K or n_types) fp64
                if z_mal_out is not None:
                    z_mal_out.div_(n_retained)
                del Z_sum
            elif return_ntg_fp64:
                assert Z_sum_raw is not None
                Z_sum_raw.div_(n_retained)
                Z_mean = Z_sum_raw  # (N, T_OUT, G) fp64; caller copies/transposes in slices
                del Z_sum
            else:
                assert Z_sum_raw is not None
                Z_sum_raw.div_(n_retained)
                Z_cast = Z_sum_raw.to(dtype)
                del Z_sum_raw, Z_sum
                Z_mean = Z_cast.permute(0, 2, 1).contiguous()
                del Z_cast
        elbo_total = (
            float((elbo_sum / n_retained).sum().item())
            if (track_elbo and elbo_sum is not None)
            else 0.0
        )
        return Z_mean, theta_mean.to(dtype), theta_cv.to(dtype), elbo_total

    def _gibbs_joint_merged_batch_triton(
        X: "torch.Tensor",
        phi: "torch.Tensor",
        state_to_type: "torch.Tensor",
        n_types: int,
        chain_length: int,
        burn_in: int,
        thinning: int,
        alpha: float,
        use_poisson: bool = False,
        return_ntg_fp64: bool = False,
        compute_elbo: bool = False,
        theta_init: "torch.Tensor | None" = None,
    ) -> "tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]":
        Z_mean, theta_mean, theta_cv, elbo = _fused_gibbs_chain(
            X,
            phi,
            chain_length,
            burn_in,
            thinning,
            alpha,
            accumulate_z=True,
            state_to_type=state_to_type,
            n_types=n_types,
            use_poisson=use_poisson,
            return_ntg_fp64=return_ntg_fp64,
            compute_elbo=compute_elbo,
            theta_init=theta_init,
        )
        assert Z_mean is not None
        return Z_mean, theta_mean, theta_cv, elbo

    def _gibbs_joint_merged_stats_batch_triton(
        X: "torch.Tensor",
        phi: "torch.Tensor",
        state_to_type: "torch.Tensor",
        n_types: int,
        mal_idx: int,
        chain_length: int,
        burn_in: int,
        thinning: int,
        alpha: float,
        use_poisson: bool = False,
        compute_elbo: bool = False,
        theta_init: "torch.Tensor | None" = None,
    ) -> "tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor, float]":
        N, G = X.shape
        z_mal = (
            torch.zeros(N, G, device=X.device, dtype=torch.float64) if int(mal_idx) >= 0 else None
        )
        Z_gt, theta_mean, theta_cv, elbo = _fused_gibbs_chain(
            X,
            phi,
            chain_length,
            burn_in,
            thinning,
            alpha,
            accumulate_z=True,
            state_to_type=state_to_type,
            n_types=n_types,
            z_gt_only=True,
            z_mal_out=z_mal,
            mal_idx=int(mal_idx),
            use_poisson=use_poisson,
            compute_elbo=compute_elbo,
            theta_init=theta_init,
        )
        assert Z_gt is not None
        return Z_gt, z_mal, theta_mean, theta_cv, elbo

    def _gibbs_theta_tumor_batch_triton(
        X: "torch.Tensor",
        psi_mal: "torch.Tensor",
        psi_env: "torch.Tensor",
        chain_length: int,
        burn_in: int,
        thinning: int,
        alpha: float,
        use_poisson: bool = False,
        theta_init: "torch.Tensor | None" = None,
    ) -> "tuple[torch.Tensor, torch.Tensor]":
        _, theta_mean, theta_cv, _ = _fused_gibbs_chain(
            X,
            psi_env,
            chain_length,
            burn_in,
            thinning,
            alpha,
            accumulate_z=False,
            psi_mal=psi_mal,
            use_poisson=use_poisson,
            theta_init=theta_init,
        )
        return theta_mean, theta_cv

    def _gibbs_joint_conditional_stats_batch_triton(
        X: "torch.Tensor",
        phi: "torch.Tensor",
        theta_fixed: "torch.Tensor",
        fixed_mask: "torch.Tensor",
        chain_length: int,
        burn_in: int,
        thinning: int,
        alpha: float,
        use_poisson: bool = False,
        compute_elbo: bool = False,
        theta_init: "torch.Tensor | None" = None,
    ) -> "tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]":
        fixed_mask, free_idx, tau = _conditional_free_setup(X, phi, theta_fixed, fixed_mask)
        Z_gt, theta_mean, theta_cv, elbo = _fused_gibbs_chain(
            X,
            phi,
            chain_length,
            burn_in,
            thinning,
            alpha,
            accumulate_z=True,
            conditional=(theta_fixed, fixed_mask, free_idx, tau),
            z_gt_only=True,
            use_poisson=use_poisson,
            compute_elbo=compute_elbo,
            theta_init=theta_init,
        )
        assert Z_gt is not None
        return Z_gt, theta_mean, theta_cv, elbo

    def _gibbs_joint_batch_triton(
        X: "torch.Tensor",
        phi: "torch.Tensor",
        chain_length: int,
        burn_in: int,
        thinning: int,
        alpha: float,
        use_poisson: bool = False,
        return_ntg_fp64: bool = False,
        compute_elbo: bool = False,
        theta_init: "torch.Tensor | None" = None,
    ) -> "tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]":
        Z_mean, theta_mean, theta_cv, elbo = _fused_gibbs_chain(
            X,
            phi,
            chain_length,
            burn_in,
            thinning,
            alpha,
            accumulate_z=True,
            use_poisson=use_poisson,
            return_ntg_fp64=return_ntg_fp64,
            compute_elbo=compute_elbo,
            theta_init=theta_init,
        )
        assert Z_mean is not None
        return Z_mean, theta_mean, theta_cv, elbo

    def _gibbs_theta_batch_triton(
        X: "torch.Tensor",
        phi: "torch.Tensor",
        chain_length: int,
        burn_in: int,
        thinning: int,
        alpha: float,
        use_poisson: bool = False,
        theta_init: "torch.Tensor | None" = None,
    ) -> "tuple[torch.Tensor, torch.Tensor]":
        _, theta_mean, theta_cv, _ = _fused_gibbs_chain(
            X,
            phi,
            chain_length,
            burn_in,
            thinning,
            alpha,
            accumulate_z=False,
            use_poisson=use_poisson,
            theta_init=theta_init,
        )
        return theta_mean, theta_cv

    def _gibbs_joint_conditional_batch_triton(
        X: "torch.Tensor",
        phi: "torch.Tensor",
        theta_fixed: "torch.Tensor",
        fixed_mask: "torch.Tensor",
        chain_length: int,
        burn_in: int,
        thinning: int,
        alpha: float,
        use_poisson: bool = False,
        compute_elbo: bool = False,
        theta_init: "torch.Tensor | None" = None,
    ) -> "tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]":
        fixed_mask, free_idx, tau = _conditional_free_setup(X, phi, theta_fixed, fixed_mask)
        Z_mean, theta_mean, theta_cv, elbo = _fused_gibbs_chain(
            X,
            phi,
            chain_length,
            burn_in,
            thinning,
            alpha,
            accumulate_z=True,
            conditional=(theta_fixed, fixed_mask, free_idx, tau),
            use_poisson=use_poisson,
            compute_elbo=compute_elbo,
            theta_init=theta_init,
        )
        assert Z_mean is not None
        return Z_mean, theta_mean, theta_cv, elbo

    def _gibbs_joint_batch(
        X: "torch.Tensor",  # (N, G) float counts
        phi: "torch.Tensor",  # (K, G)
        chain_length: int,
        burn_in: int,
        thinning: int,
        alpha: float,
        use_poisson: bool,
        use_triton: bool = False,
        state_to_type: "torch.Tensor | None" = None,
        n_types: int = 0,
        compute_elbo: bool = False,
        theta_init: "torch.Tensor | None" = None,
    ) -> "tuple[torch.Tensor, torch.Tensor, torch.Tensor, float | torch.Tensor]":
        """Joint Gibbs (Z + theta) for all N samples in one batched pass.

        ``use_triton=True`` routes the exact-multinomial and Poisson paths
        through the fused kernels in ``triton_gibbs`` (same distribution,
        different RNG stream). The caller is responsible for having checked
        ``triton_kernels_supported`` and float32.

        When ``state_to_type`` and ``n_types`` are supplied, retained draws are
        collapsed on device into ``Z_sum`` of shape ``(N, G, n_types)`` rather
        than accumulating ``(N, G, K)``, shrinking both VRAM and host memory by
        ``K / n_types``.

        Returns (Z_mean: (N,G,K) or (N,G,n_types), theta_mean: (N,K), theta_cv: (N,K), elbo).
        """
        if use_triton:
            if state_to_type is not None:
                return _gibbs_joint_merged_batch_triton(
                    X,
                    phi,
                    state_to_type,
                    n_types,
                    chain_length,
                    burn_in,
                    thinning,
                    alpha,
                    use_poisson=use_poisson,
                    compute_elbo=compute_elbo,
                    theta_init=theta_init,
                )
            return _gibbs_joint_batch_triton(
                X,
                phi,
                chain_length,
                burn_in,
                thinning,
                alpha,
                use_poisson=use_poisson,
                compute_elbo=compute_elbo,
                theta_init=theta_init,
            )
        N, G = X.shape
        K = phi.shape[0]
        device, dtype = X.device, X.dtype
        sum_dtype = torch.float64
        merge_types = state_to_type is not None
        out_k = int(n_types) if merge_types else K
        track_elbo = bool(compute_elbo and not use_poisson)

        theta = (
            theta_init.to(device=device, dtype=dtype).clone()
            if theta_init is not None
            else torch.full((N, K), 1.0 / K, device=device, dtype=dtype)
        )
        Z_sum = torch.zeros(N, G, out_k, device=device, dtype=sum_dtype)
        theta_sum = torch.zeros(N, K, device=device, dtype=sum_dtype)
        theta2_sum = torch.zeros(N, K, device=device, dtype=sum_dtype)
        elbo_acc = torch.zeros((), device=device, dtype=sum_dtype) if track_elbo else None
        n_retained = 0

        s2t_long: "torch.Tensor | None" = None
        merge_mat: "torch.Tensor | None" = None
        Z_merged_tmp: "torch.Tensor | None" = None
        if merge_types:
            assert state_to_type is not None
            s2t_long = state_to_type.to(device=device, dtype=torch.long)
            Z_merged_tmp = torch.empty(N, G, out_k, device=device, dtype=dtype)
            # Indicator GEMM is ~3.3x faster than atomic index_add_ on dim=2;
            # skip only if TF32 is enabled on fp32 CUDA so counts stay exact.
            if not (
                device.type == "cuda"
                and dtype == torch.float32
                and bool(torch.backends.cuda.matmul.allow_tf32)
            ):
                merge_mat = torch.zeros(K, out_k, device=device, dtype=dtype)
                merge_mat[torch.arange(K, device=device), s2t_long] = 1.0

        phi_T = phi.T  # (G, K) — reused every iteration
        if use_poisson:
            # ``torch.poisson`` has no ``out=``, so the branch below has to
            # rebind ``Z_n`` every iteration; preallocating it here would hold a
            # second ``(N, G, K)`` block live for nothing, and ``remaining`` /
            # ``p_rem`` are exact-path scratch it never touches.
            Z_n = remaining = p_rem = None
        else:
            Z_n = torch.empty(N, G, K, device=device, dtype=dtype)
            remaining = torch.empty_like(X)
            p_rem = torch.empty_like(X)

        for i in range(chain_length):
            if use_poisson:
                # Stochastic Poisson Gibbs: same probabilities as exact Gibbs,
                # but independent component draws relax the per-gene count sum.
                # Both steps in place, for the reason documented on the exact
                # path's ``probs /=`` in ``_gibbs_joint_iteration``: written out
                # of place these allocated two further ``(N, G, K)`` tensors per
                # iteration -- the normalized copy and the ``probs * X`` rate --
                # which is one more than ``bytes_per_sample`` accounts for in
                # ``run_all_joint``. Measured by allocator stats at N=128,
                # G=8,000, K=40: **2.00 blocks live at the draw, now 1.00**
                # (one block = 164 MB), plus the preallocation dropped above.
                # Peak RSS cannot see this -- it spans ~190 MB run to run at
                # this shape, wider than the block being removed. Values are
                # unchanged: both are elementwise, so this is bit-for-bit, and
                # the md5 of all three returns is identical across the change.
                probs = phi_T.unsqueeze(0) * theta.unsqueeze(1)
                probs /= probs.sum(dim=2, keepdim=True).clamp(min=1e-40)
                probs *= X.unsqueeze(2)  # now a rate, not a probability
                Z_n = torch.poisson(probs)
                del probs  # or it stays live across the accumulate below
                Z_nk = Z_n.sum(dim=1)  # (N, K)
                theta = _sample_dirichlet_torch(Z_nk + alpha, 1.0)
            else:
                _gibbs_joint_iteration(phi_T, X, alpha, theta, Z_n, remaining, p_rem)

            if i >= burn_in and (i - burn_in) % thinning == 0:
                if merge_types:
                    assert Z_n is not None and Z_merged_tmp is not None
                    if merge_mat is not None:
                        torch.matmul(
                            Z_n.reshape(-1, K),
                            merge_mat,
                            out=Z_merged_tmp.reshape(-1, out_k),
                        )
                    else:
                        assert s2t_long is not None
                        Z_merged_tmp.zero_()
                        Z_merged_tmp.index_add_(2, s2t_long, Z_n)
                    Z_sum.add_(Z_merged_tmp)
                else:
                    # NOT ``Z_sum += Z_n.to(sum_dtype)``: that materialized a full
                    # ``(N, G, K)`` float64 copy of ``Z_n`` on every retained
                    # iteration -- 1.59 GB at the GBM cell-state shape (N=169,
                    # G=16,145, K=73), the single largest allocation in the call and
                    # the reason measured peak VRAM ran ~1.5x over
                    # ``bytes_per_sample``'s estimate. ``add_`` promotes
                    # float32 -> float64 inside the kernel, so the accumulation is
                    # still exact in fp64 with no temporary.
                    Z_sum.add_(Z_n)
                n_retained += 1
                theta64 = theta.to(sum_dtype)
                delta = theta64 - theta_sum
                theta_sum.add_(delta / n_retained)
                theta2_sum.addcmul_(delta, theta64 - theta_sum)
                if track_elbo and elbo_acc is not None:
                    assert Z_n is not None
                    Z_nk64 = Z_n.sum(dim=1, dtype=sum_dtype)
                    elbo_acc = elbo_acc + (
                        torch.lgamma(Z_nk64 + 1.0).sum()
                        - torch.lgamma(Z_n.to(sum_dtype) + 1.0).sum()
                    )

        theta_mean = theta_sum
        theta_cv = _cv_from_welford(theta_mean, theta2_sum, n_retained)
        del Z_n, remaining, p_rem, Z_merged_tmp, merge_mat
        Z_sum.div_(n_retained)
        Z_mean = Z_sum.to(dtype)
        del Z_sum
        elbo_out: float | torch.Tensor = (
            elbo_acc / n_retained if (track_elbo and elbo_acc is not None) else 0.0
        )
        return Z_mean, theta_mean.to(dtype), theta_cv.to(dtype), elbo_out

    def _gibbs_theta_batch(
        X: "torch.Tensor",
        phi: "torch.Tensor",
        chain_length: int,
        burn_in: int,
        thinning: int,
        alpha: float,
        use_poisson: bool,
        use_triton: bool = False,
        theta_init: "torch.Tensor | None" = None,
    ) -> "tuple[torch.Tensor, torch.Tensor]":
        """Theta-only Gibbs for all N samples (final pass; Z not accumulated).

        See ``_broadcast_phi_T`` for the shared-vs-per-sample ``phi`` shapes.
        ``use_triton`` as in ``_gibbs_joint_batch``; both phi shapes are
        supported by the fused kernel.

        Returns (theta_mean: (N,K), theta_cv: (N,K)).
        """
        if use_triton:
            return _gibbs_theta_batch_triton(
                X,
                phi,
                chain_length,
                burn_in,
                thinning,
                alpha,
                use_poisson=use_poisson,
                theta_init=theta_init,
            )
        N, G = X.shape
        K = phi.shape[-2]
        device, dtype = X.device, X.dtype
        sum_dtype = torch.float64

        theta = (
            theta_init.to(device=device, dtype=dtype).clone()
            if theta_init is not None
            else torch.full((N, K), 1.0 / K, device=device, dtype=dtype)
        )
        theta_sum = torch.zeros(N, K, device=device, dtype=sum_dtype)
        theta2_sum = torch.zeros(N, K, device=device, dtype=sum_dtype)
        n_retained = 0

        phi_T = _broadcast_phi_T(phi)
        if use_poisson:
            remaining = p_rem = Z_nk = None
        else:
            remaining = torch.empty_like(X)
            p_rem = torch.empty_like(X)
            Z_nk = torch.empty(N, K, device=device, dtype=dtype)

        for i in range(chain_length):
            probs = phi_T * theta.unsqueeze(1)  # (N, G, K)
            probs /= probs.sum(dim=2, keepdim=True).clamp(min=1e-40)

            if use_poisson:
                probs *= X.unsqueeze(2)
                Z_nk = torch.poisson(probs).sum(dim=1)
                del probs
            else:
                assert remaining is not None and p_rem is not None and Z_nk is not None
                # Only accumulate Z_nk (K,) per sample — skip full (N,G,K) Z_n
                remaining.copy_(X)
                p_rem.fill_(1.0)
                Z_nk.zero_()
                for k in range(K - 1):
                    pk = (probs[:, :, k] / p_rem.clamp(min=1e-40)).clamp(0.0, 1.0)
                    draws = torch.binomial(remaining, pk)  # (N, G)
                    Z_nk[:, k] = draws.sum(dim=1)
                    remaining -= draws
                    p_rem -= probs[:, :, k]
                Z_nk[:, K - 1] = remaining.sum(dim=1)
                del probs

            theta = _sample_dirichlet_torch(Z_nk + alpha, 1.0)

            if i >= burn_in and (i - burn_in) % thinning == 0:
                n_retained += 1
                theta64 = theta.to(sum_dtype)
                delta = theta64 - theta_sum
                theta_sum.add_(delta / n_retained)
                theta2_sum.addcmul_(delta, theta64 - theta_sum)

        theta_mean = theta_sum
        theta_cv = _cv_from_welford(theta_mean, theta2_sum, n_retained)
        return theta_mean.to(dtype), theta_cv.to(dtype)

    def _gibbs_joint_conditional_batch(
        X: "torch.Tensor",  # (N, G)
        phi: "torch.Tensor",  # (K, G)
        theta_fixed: "torch.Tensor",  # (N, K)
        fixed_mask: "torch.Tensor",  # (K,)
        chain_length: int,
        burn_in: int,
        thinning: int,
        alpha: float,
        use_poisson: bool,
        use_triton: bool = False,
        compute_elbo: bool = False,
        theta_init: "torch.Tensor | None" = None,
    ) -> "tuple[torch.Tensor, torch.Tensor, torch.Tensor, float | torch.Tensor]":
        """Embedding E-step: joint Gibbs with ``theta[:, fixed_mask]`` pinned.

        ``use_triton`` as in ``_gibbs_joint_batch``.
        """
        if use_triton:
            return _gibbs_joint_conditional_batch_triton(
                X,
                phi,
                theta_fixed,
                fixed_mask,
                chain_length,
                burn_in,
                thinning,
                alpha,
                use_poisson=use_poisson,
                compute_elbo=compute_elbo,
                theta_init=theta_init,
            )
        fixed_mask, free_idx, tau = _conditional_free_setup(X, phi, theta_fixed, fixed_mask)
        N, G = X.shape
        K = phi.shape[0]
        K_free = free_idx.numel()
        device, dtype = X.device, X.dtype
        sum_dtype = torch.float64
        track_elbo = bool(compute_elbo and not use_poisson)
        # tau is fixed for the whole chain, so this check is loop-invariant —
        # hoisted here to avoid a device sync on every iteration.
        tau_has_free = bool(tau.max().item() > 0.0)

        if theta_init is not None:
            theta = theta_init.to(device=device, dtype=dtype).clone()
            theta[:, fixed_mask] = theta_fixed[:, fixed_mask]
        else:
            theta = torch.zeros(N, K, device=device, dtype=dtype)
            theta[:, fixed_mask] = theta_fixed[:, fixed_mask]
            theta[:, free_idx] = tau.unsqueeze(1) / K_free
        Z_sum = torch.zeros(N, G, K, device=device, dtype=sum_dtype)
        theta_sum = torch.zeros(N, K, device=device, dtype=sum_dtype)
        theta2_sum = torch.zeros(N, K, device=device, dtype=sum_dtype)
        elbo_acc = torch.zeros((), device=device, dtype=sum_dtype) if track_elbo else None
        n_retained = 0

        phi_T = phi.T
        if use_poisson:
            Z_n = remaining = p_rem = None
        else:
            Z_n = torch.empty(N, G, K, device=device, dtype=dtype)
            remaining = torch.empty_like(X)
            p_rem = torch.empty_like(X)

        for i in range(chain_length):
            probs = phi_T.unsqueeze(0) * theta.unsqueeze(1)
            # In place: one (N, G, K) allocation per iteration, not two.
            probs.div_(probs.sum(dim=2, keepdim=True).clamp(min=1e-40))

            if use_poisson:
                probs.mul_(X.unsqueeze(2))
                Z_n = torch.poisson(probs)
                del probs
            else:
                assert Z_n is not None and remaining is not None and p_rem is not None
                remaining.copy_(X)
                p_rem.fill_(1.0)
                for k in range(K - 1):
                    pk = (probs[:, :, k] / p_rem.clamp(min=1e-40)).clamp(0.0, 1.0)
                    draws = torch.binomial(remaining, pk)
                    Z_n[:, :, k] = draws
                    remaining -= draws
                    p_rem -= probs[:, :, k]
                Z_n[:, :, K - 1] = remaining
                del probs

            retain_step = i >= burn_in and (i - burn_in) % thinning == 0
            log_th_free_eager: "torch.Tensor | None" = None
            if tau_has_free:
                Z_free = Z_n[:, :, free_idx].sum(dim=1)
                if retain_step and track_elbo:
                    th_f, log_th_free_eager = _sample_dirichlet_torch_with_log(
                        Z_free + alpha, tau.unsqueeze(1)
                    )
                    theta[:, free_idx] = th_f
                else:
                    theta[:, free_idx] = _sample_dirichlet_torch(Z_free + alpha, tau.unsqueeze(1))
            else:
                theta[:, free_idx] = 0.0
            # theta[:, fixed_mask] is set once before the loop and never
            # touched here, so re-asserting it every iteration is dead code —
            # and boolean-mask indexing is a costly GPU sync (torch.nonzero()
            # under the hood), especially expensive on MPS.

            if retain_step:
                # NOT ``Z_sum += Z_n.to(sum_dtype)``: that materialized a full
                # ``(N, G, K)`` float64 copy of ``Z_n`` on every retained
                # iteration -- 1.59 GB at the GBM cell-state shape (N=169,
                # G=16,145, K=73), the single largest allocation in the call and
                # the reason measured peak VRAM ran ~1.5x over
                # ``bytes_per_sample``'s estimate. ``add_`` promotes
                # float32 -> float64 inside the kernel, so the accumulation is
                # still exact in fp64 with no temporary.
                Z_sum.add_(Z_n)
                n_retained += 1
                theta64 = theta.to(sum_dtype)
                delta = theta64 - theta_sum
                theta_sum.add_(delta / n_retained)
                theta2_sum.addcmul_(delta, theta64 - theta_sum)
                if track_elbo and elbo_acc is not None:
                    assert Z_n is not None
                    Z_nk64 = Z_n.sum(dim=1, dtype=sum_dtype)
                    step_elbo = -torch.lgamma(Z_n.to(sum_dtype) + 1.0).sum()
                    if tau_has_free and log_th_free_eager is not None:
                        tau_pos = (tau > 0.0).unsqueeze(1)
                        step_elbo = step_elbo + torch.where(
                            tau_pos,
                            (Z_nk64[:, free_idx] + (alpha - 1.0)) * log_th_free_eager,
                            0.0,
                        ).sum()
                    if fixed_mask.any():
                        th_fix = theta64[:, fixed_mask]
                        pos_fix = th_fix > 0.0
                        lth_fix = torch.where(
                            pos_fix, torch.log(torch.where(pos_fix, th_fix, 1.0)), 0.0
                        )
                        step_elbo = step_elbo + torch.where(
                            pos_fix, (Z_nk64[:, fixed_mask] + (alpha - 1.0)) * lth_fix, 0.0
                        ).sum()
                    elbo_acc = elbo_acc + step_elbo

        if n_retained == 0:
            raise ValueError("Gibbs control retains no samples")
        theta_mean = theta_sum
        theta_cv = _cv_from_welford(theta_mean, theta2_sum, n_retained)
        theta_cv[:, fixed_mask] = 0.0
        zero_tau = tau <= 0.0
        if zero_tau.any():
            theta_cv[zero_tau] = 0.0
        del Z_n, remaining, p_rem
        Z_sum.div_(n_retained)
        Z_mean = Z_sum.to(dtype)
        del Z_sum
        elbo_out: float | torch.Tensor = (
            elbo_acc / n_retained if (track_elbo and elbo_acc is not None) else 0.0
        )
        return Z_mean, theta_mean.to(dtype), theta_cv.to(dtype), elbo_out


# ---------------------------------------------------------------------------
# Backend class
# ---------------------------------------------------------------------------


