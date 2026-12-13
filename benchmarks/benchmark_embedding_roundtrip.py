"""Isolate the embedding EM loop's per-cycle CPU M-step round-trip cost.

``learn_embedding``'s cycle does E-step (GPU-capable, ``run_all_joint_conditional``)
-> M-step (CPU-only, ``optimize_psi``) -> next E-step. The Numba-jitted CG core
made the M-step's own compute meaningfully faster, which raised a follow-up
question: is there a *separate* round-trip tax (sync to fetch ``Z``, host-side
reduction, ``phi_hat`` re-transfer next cycle) that a Torch-resident M-step
would additionally eliminate?

This script answers that by monkeypatching ``optimize_psi`` (as imported into
``scprism.embedding``) with a same-signature replacement that returns instantly --
same array shape/dtype, same "fresh object every call" behavior as the real
implementation, so every other part of the cycle (E-step call, ``Z`` retrieval,
``phi_hat`` construction/transfer for the next cycle) runs exactly as it does in
production. Comparing real-vs-zeroed per-cycle time isolates the M-step's own
compute; comparing zeroed-per-cycle time against a single *isolated* E-step call
(outside the loop) isolates whatever round-trip cost is left over once the M-step
itself is free.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import scprism.embedding as embedding_mod  # noqa: E402
from benchmarks.benchmark_backends import resolve_data_dir  # noqa: E402
from benchmarks.benchmark_tumor_embedding import (  # noqa: E402
    DEFAULT_N_PROGRAMS,
    _eta_prior_from_psi_mal,
    build_tumor_result,
)
from scprism.embedding import (  # noqa: E402
    _resolve_options,
    _run_embedding_e_step,
    _theta_env_from_result,
)
from scprism.run_prism import _resolve_method_backend  # noqa: E402
from scprism.types import Prism, RefTumor, SCPrism, ThetaPost  # noqa: E402

DEFAULT_CYCLE = 20
DEFAULT_WARMUP_CYCLES = 2
DEFAULT_E_STEP_REPEATS = 20


def _subsample(scp_result: SCPrism, n_samples: int) -> SCPrism:
    """Slice ``scp_result`` down to the first ``n_samples`` mixture rows.

    Only shrinks -- getting more samples than the underlying fixture provides
    means picking a fixture that has them (``--full`` has the most, N=169 for
    GBM). Fixture construction itself runs real NumPy exact-Gibbs inference
    (see ``build_tumor_result``), so its cost scales with the *source*
    fixture's N/chain length regardless of ``n_samples`` -- that one-time setup
    cost is unrelated to what this script measures.
    """
    prism = scp_result.prism
    if n_samples > prism.mixture.shape[0]:
        raise ValueError(
            f"n_samples={n_samples} exceeds the fixture's {prism.mixture.shape[0]} samples; "
            "use --full for more source samples"
        )
    sub_prism = Prism(
        phi_cell_state=prism.phi_cell_state,
        phi_cell_type=prism.phi_cell_type,
        map=prism.map,
        key=prism.key,
        mixture=prism.mixture[:n_samples],
        sample_names=prism.sample_names[:n_samples],
    )
    theta_f = scp_result.posterior_theta_f
    assert theta_f is not None
    sub_theta_f = ThetaPost(
        theta=theta_f.theta[:n_samples],
        theta_cv=theta_f.theta_cv[:n_samples],
        sample_names=theta_f.sample_names[:n_samples],
        cell_names=theta_f.cell_names,
    )
    return dataclasses.replace(scp_result, prism=sub_prism, posterior_theta_f=sub_theta_f)


def _zeroed_optimize_psi(
    eta_prior_arr: np.ndarray,
    Z_tumor: np.ndarray,
    prior_num: float,
    optimization_options: dict[str, object],
    progress: bool = False,
) -> tuple[np.ndarray, float]:
    """Drop-in ``optimize_psi`` replacement with the CG solve removed.

    Same return contract (a *fresh* (T, G) array plus a float), so every
    downstream consumer -- including whatever transfer-caching keys off array
    identity -- sees exactly what it would from a real (if fictionally
    instant) M-step.
    """
    return np.array(eta_prior_arr, copy=True), 0.0


def _time_cycles(
    scp_result: SCPrism,
    eta_prior: np.ndarray,
    control: dict[str, object],
    optimization_options: dict[str, object],
    method: str,
    api_backend: str,
    n_jobs: int,
    cycle: int,
    warmup: int,
) -> float:
    from scprism.embedding import learn_embedding

    emb_method = "fixed_point" if method == "instaprism" else method

    def run(c: int):
        return learn_embedding(
            scp_result,
            eta_prior=eta_prior,
            cycle=c,
            inference_options=control,
            optimization_options=optimization_options,
            method=emb_method,
            backend=api_backend,
            n_jobs=n_jobs,
            progress=False,
        )

    if warmup:
        run(warmup)
    start = time.perf_counter()
    run(cycle)
    return time.perf_counter() - start


def _time_isolated_e_step(
    scp_result: SCPrism,
    reference: RefTumor,
    eta_prior: np.ndarray,
    control: dict[str, object],
    optimization_options: dict[str, object],
    method: str,
    api_backend: str,
    n_jobs: int,
    repeats: int,
    warmup: int,
) -> list[float]:
    """Time single E-step calls outside the loop, bypassing the M-step entirely.

    Builds the same ``theta_fixed``/``fixed_mask`` setup ``learn_embedding``
    computes once per call (see its body), then calls
    ``_run_embedding_e_step`` directly with a *fresh* ``eta`` array each
    repeat -- matching the real loop's per-cycle behavior, where ``eta``
    genuinely differs every cycle. This has no M-step in it at all, not even
    a zeroed one, so it's the floor a perfectly free, perfectly GPU-resident
    M-step could never beat: E-step compute plus whatever transfers it
    necessarily does on its own.
    """
    theta_f = scp_result.posterior_theta_f
    assert theta_f is not None
    theta_env = _theta_env_from_result(theta_f, reference)
    K_tumor = eta_prior.shape[0]
    K_total = K_tumor + reference.psi_env.shape[0]
    fixed_mask = np.zeros(K_total, dtype=bool)
    fixed_mask[K_tumor:] = True
    theta_fixed = np.zeros((scp_result.prism.mixture.shape[0], K_total), dtype=np.float64)
    theta_fixed[:, K_tumor:] = theta_env

    backend_resolution = _resolve_method_backend(method, api_backend)
    backend_obj = backend_resolution.backend
    normalized_inference, _ = _resolve_options(
        scp_result, backend_obj, control, optimization_options, n_jobs
    )
    program_names = tuple(f"program-{i + 1}" for i in range(K_tumor))

    def one_call(eta: np.ndarray):
        return _run_embedding_e_step(
            X=scp_result.prism.mixture,
            eta=eta,
            psi_env=reference.psi_env,
            theta_fixed=theta_fixed,
            fixed_mask=fixed_mask,
            sample_names=scp_result.prism.sample_names,
            gene_names=reference.gene_names,
            program_names=program_names,
            env_cell_names=reference.cell_names,
            inference_options=normalized_inference,
            backend=backend_obj,
            n_jobs=n_jobs,
            progress=False,
        )

    for _ in range(warmup):
        one_call(np.array(eta_prior, copy=True))

    times: list[float] = []
    for _ in range(repeats):
        eta_fresh = np.array(eta_prior, copy=True)  # fresh object, like a real cycle's eta_post
        start = time.perf_counter()
        one_call(eta_fresh)
        times.append(time.perf_counter() - start)
    return times


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sample_group = parser.add_mutually_exclusive_group()
    sample_group.add_argument(
        "--quick", action="store_true", help="Use two samples and a short chain for a fast run."
    )
    sample_group.add_argument(
        "--full", action="store_true", help="Use all GBM samples and the fixture Gibbs control."
    )
    source_group = parser.add_mutually_exclusive_group()
    source_group.add_argument(
        "--generated",
        action="store_true",
        help="Use server-generated GBM fixtures under tests/generated/gbm.",
    )
    source_group.add_argument("--data-dir", type=Path, help="Override the GBM fixture directory.")
    parser.add_argument(
        "--n-samples",
        type=int,
        help=(
            "Subsample the built fixture down to this many mixture rows -- e.g. "
            "'--full --n-samples 30' for a middle ground between --quick's N=2 and "
            "--full's N=169 without waiting on a longer exact-Gibbs fixture build. "
            "Cannot exceed the source fixture's sample count."
        ),
    )
    parser.add_argument(
        "--method",
        default="instaprism",
        choices=("bayesprism", "instaprism"),
        help="Deconvolution method for the E-step (default instaprism -- fast, deterministic).",
    )
    parser.add_argument(
        "--backend",
        default="torch_cpu",
        help=(
            "E-step backend: numpy, torch, torch_cpu, torch_cuda, or torch_mps "
            "(availability depends on method and hardware)."
        ),
    )
    parser.add_argument("--n-programs", type=int, default=DEFAULT_N_PROGRAMS)
    parser.add_argument("--cycle", type=int, default=DEFAULT_CYCLE)
    parser.add_argument("--warmup-cycles", type=int, default=DEFAULT_WARMUP_CYCLES)
    parser.add_argument("--e-step-repeats", type=int, default=DEFAULT_E_STEP_REPEATS)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument(
        "--max-iter", type=int, help="Override max_iter for deterministic E-step methods."
    )
    parser.add_argument("--json-out", type=Path, help="Optional path for machine-readable results.")
    args = parser.parse_args(argv)

    scp_result, base_control = build_tumor_result(
        quick=args.quick, full=args.full, data_dir=args.data_dir, generated=args.generated
    )
    if args.n_samples is not None:
        scp_result = _subsample(scp_result, args.n_samples)
    reference = scp_result.reference_update
    if not isinstance(reference, RefTumor):
        raise ValueError("this benchmark requires tumor-mode GBM fixtures")
    eta_prior = _eta_prior_from_psi_mal(reference, args.n_programs)
    optimization_options = scp_result.control_param["optimization_options"]
    control: dict[str, object] = {"alpha": base_control["alpha"]}
    if args.max_iter is not None:
        control["max_iter"] = args.max_iter
    elif args.method == "instaprism":
        control["max_iter"] = max(100, 2 * (eta_prior.shape[0] + reference.psi_env.shape[0]))

    N, G = scp_result.prism.mixture.shape
    K_tumor = eta_prior.shape[0]
    K_total = K_tumor + reference.psi_env.shape[0]
    fixture_dir = resolve_data_dir(args.data_dir, args.generated)
    print(
        f"Fixture: {fixture_dir} (N={N} samples, G={G} genes, K_tumor={K_tumor} programs, "
        f"K_total={K_total}); method={args.method}, backend={args.backend}, n_jobs={args.n_jobs}"
    )

    print(f"Timing learn_embedding with the real M-step, cycle={args.cycle}...")
    seconds_real = _time_cycles(
        scp_result,
        eta_prior,
        control,
        optimization_options,
        args.method,
        args.backend,
        args.n_jobs,
        args.cycle,
        args.warmup_cycles,
    )

    print("Timing learn_embedding with the M-step zeroed out (round-trip only)...")
    real_optimize_psi = embedding_mod.optimize_psi
    embedding_mod.optimize_psi = _zeroed_optimize_psi
    try:
        seconds_zeroed = _time_cycles(
            scp_result,
            eta_prior,
            control,
            optimization_options,
            args.method,
            args.backend,
            args.n_jobs,
            args.cycle,
            args.warmup_cycles,
        )
    finally:
        embedding_mod.optimize_psi = real_optimize_psi

    print(f"Timing {args.e_step_repeats} isolated E-step calls (no M-step at all)...")
    e_step_times = _time_isolated_e_step(
        scp_result,
        reference,
        eta_prior,
        control,
        optimization_options,
        args.method,
        args.backend,
        args.n_jobs,
        args.e_step_repeats,
        args.warmup_cycles,
    )

    ms_per_cycle_real = seconds_real / args.cycle * 1000.0
    ms_per_cycle_zeroed = seconds_zeroed / args.cycle * 1000.0
    ms_isolated_e_step = statistics.mean(e_step_times) * 1000.0
    m_step_compute = ms_per_cycle_real - ms_per_cycle_zeroed
    round_trip_overhead = ms_per_cycle_zeroed - ms_isolated_e_step

    print()
    print("| metric | ms/cycle |")
    print("| --- | --- |")
    print(f"| real M-step (current production) | {ms_per_cycle_real:.2f} |")
    print(f"| M-step zeroed out | {ms_per_cycle_zeroed:.2f} |")
    print(f"| -> M-step's own compute (real - zeroed) | {m_step_compute:.2f} |")
    print(
        f"| isolated single E-step call (no M-step, mean of {args.e_step_repeats}) | "
        f"{ms_isolated_e_step:.2f} |"
    )
    print(
        f"| -> round-trip overhead beyond isolated E-step (zeroed - isolated) | "
        f"{round_trip_overhead:.2f} |"
    )
    print()
    print(
        "Interpretation: 'M-step's own compute' is what the Numba CG port already "
        "targets. 'Round-trip overhead beyond isolated E-step' is what a Torch-resident "
        "M-step would additionally buy -- if it's small relative to the isolated "
        "E-step call, the round trip isn't the bottleneck."
    )

    if args.json_out is not None:
        payload = {
            "fixture_dir": str(fixture_dir),
            "n_samples": N,
            "n_genes": G,
            "k_tumor": K_tumor,
            "k_total": K_total,
            "method": args.method,
            "backend": args.backend,
            "n_jobs": args.n_jobs,
            "cycle": args.cycle,
            "e_step_repeats": args.e_step_repeats,
            "ms_per_cycle_real": ms_per_cycle_real,
            "ms_per_cycle_zeroed": ms_per_cycle_zeroed,
            "ms_m_step_compute": m_step_compute,
            "ms_isolated_e_step": ms_isolated_e_step,
            "ms_round_trip_overhead": round_trip_overhead,
            "e_step_call_times_s": e_step_times,
        }
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
