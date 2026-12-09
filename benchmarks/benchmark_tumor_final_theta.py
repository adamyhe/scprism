"""Benchmark Tier 2's batched tumor-mode final theta pass against the
per-sample joblib loop it replaces.

``run_prism._run_final_inference``'s tumor branch used to run
``backend.sample_theta_only`` once per bulk sample via
``joblib.Parallel(n_jobs=..., backend="loky")``. The Torch backends now
expose ``run_all_theta_only_tumor``, which zeros each sample's excluded
genes (mathematically identical to slicing them away) and runs all N
samples in one batched call instead.

``--method`` selects which backend to benchmark: ``bayesprism`` (Gibbs,
default; CUDA-only among GPU backends -- no MPS kernels for
torch.poisson/binomial/_standard_gamma) or ``instaprism`` (deterministic,
supports CUDA *and* MPS).

On CPU, this is close to a wash: PyTorch's CPU elementwise ops already
parallelize across a tensor's total element count, so batching doesn't
reduce total FLOPs, only per-call Python/dispatch overhead -- and at
realistic gene counts that overhead is small relative to the ATen-side cost
either way. Measured on real CUDA hardware, the Gibbs path saw a genuine
2.6-3.5x speedup (per-call kernel-launch/transfer overhead dominates there).
The deterministic backends haven't been benchmarked on real GPU/MPS hardware
yet -- that's what --method is for.

Usage (run from the repo root):

    uv run python benchmarks/benchmark_tumor_final_theta.py --tile-to 169
    uv run python benchmarks/benchmark_tumor_final_theta.py --tile-to 169 --device cuda --n-jobs -1
    uv run python benchmarks/benchmark_tumor_final_theta.py --method instaprism --device mps

The untimed setup step (one full NumPy bayesprism pass, to get a realistic
RefTumor) scales with both the fixture's sample count and its chain length --
at ``--full`` (all 169 GBM samples, chain_length=1000) it takes 15-30 minutes,
regardless of the device/method being benchmarked, since that pass always
runs on NumpyGibbsBackend/CPU. ``--tile-to N`` decouples this: it builds the
reference from the small, fast default fixture (5 samples, chain_length=500 --
or 2 samples with --quick) and then replicates those samples (cyclically) up
to N for the *timed* comparison only. This keeps the per-sample count that
matters for launch-overhead realism while skipping the slow, N-scaling setup
cost -- e.g. ``--quick --tile-to 169`` builds the reference from 2 samples in
seconds, then times the loop/batched call as if there were 169.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.benchmark_backends import _build_prism_and_options, resolve_data_dir  # noqa: E402
from scprism.run_prism import run_prism  # noqa: E402
from scprism.types import RefTumor  # noqa: E402


def _get_realistic_reference(prism, gibbs_control, optimization_options) -> RefTumor:
    """Run one untimed NumPy bayesprism pass to obtain a realistic RefTumor."""
    bp = run_prism(
        prism,
        update_gibbs=True,
        inference_options=gibbs_control,
        optimization_options=optimization_options,
        backend="numpy",
    )
    if not isinstance(bp.reference_update, RefTumor):
        raise TypeError("fixture did not produce a RefTumor -- is it tumor mode?")
    return bp.reference_update


def _old_per_sample_loop(backend, mixture, psi_mal, psi_env, options, n_jobs) -> np.ndarray:
    def _run_one(n: int) -> np.ndarray:
        phi_n = np.vstack([psi_mal[n], psi_env])
        nonzero = phi_n.max(axis=0) > 0
        return backend.sample_theta_only(mixture[n][nonzero], phi_n[:, nonzero], options).theta

    thetas = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(_run_one)(n) for n in range(mixture.shape[0])
    )
    return np.stack(thetas)


def _tile_to_n(
    mixture: np.ndarray, psi_mal: np.ndarray, target_n: int
) -> tuple[np.ndarray, np.ndarray]:
    """Cyclically replicate samples up to ``target_n``, for timing only.

    Keeps N separate samples (each with its own psi_mal row, so the old
    per-sample loop still does N distinct calls/transfers/launches) without
    paying the reference-update setup cost, which scales with N. Duplicate
    samples make theta_old/theta_new repeat every ``n`` rows -- irrelevant
    for a launch-overhead timing comparison, but not a correctness check
    across duplicates (see tests/test_torch_backend.py for that instead).
    """
    n = mixture.shape[0]
    if target_n < n:
        raise ValueError(f"--tile-to ({target_n}) must be >= the fixture's sample count ({n})")
    reps = -(-target_n // n)  # ceil division
    mixture_tiled = np.tile(mixture, (reps, 1))[:target_n]
    psi_mal_tiled = np.tile(psi_mal, (reps, 1))[:target_n]
    return mixture_tiled, psi_mal_tiled


def _time_repeats(fn, repeats, synchronize=None) -> tuple[list[float], np.ndarray]:
    times: list[float] = []
    result = None
    for _ in range(repeats):
        if synchronize is not None:
            synchronize()
        start = time.perf_counter()
        result = fn()
        if synchronize is not None:
            synchronize()
        times.append(time.perf_counter() - start)
    return times, result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sample_group = parser.add_mutually_exclusive_group()
    sample_group.add_argument(
        "--quick", action="store_true", help="2 samples, short chain -- fast smoke test only."
    )
    sample_group.add_argument(
        "--full",
        action="store_true",
        help="All GBM samples with the fixture chain length -- representative of real usage.",
    )
    source_group = parser.add_mutually_exclusive_group()
    source_group.add_argument(
        "--generated",
        action="store_true",
        help="Use server-generated GBM fixtures under tests/generated/gbm.",
    )
    source_group.add_argument("--data-dir", type=Path, help="Override the GBM fixture directory.")
    parser.add_argument(
        "--repeats", type=int, default=3, help="Timed repeats per variant (default 3)."
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=1,
        help="n_jobs for the OLD per-sample loop (default 1, matching run_prism's default).",
    )
    parser.add_argument(
        "--method",
        choices=["bayesprism", "instaprism"],
        default="bayesprism",
        help="Which backend to benchmark (default bayesprism/Gibbs). "
        "instaprism also supports --device mps.",
    )
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda", "mps"],
        default=None,
        help="Device to benchmark (default: cuda if available, else cpu; "
        "mps only valid with --method other than bayesprism).",
    )
    parser.add_argument(
        "--max-iter",
        type=int,
        default=100,
        help="max_iter for instaprism's timed pass (default 100; ignored for "
        "--method bayesprism, which uses the fixture's chain_length/burn_in/thinning).",
    )
    parser.add_argument(
        "--tol",
        type=float,
        default=0.0,
        help="Convergence tol for instaprism (default 0.0 -- always run "
        "max_iter, avoiding a per-iteration device sync; ignored for --method bayesprism).",
    )
    parser.add_argument(
        "--json-out", type=Path, default=None, help="Optional path to write raw timings as JSON."
    )
    parser.add_argument(
        "--tile-to",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Replicate the fixture's samples (cyclically) up to N samples for "
            "the timed comparison only, skipping the slow (N-scaling) "
            "reference-update setup cost. E.g. --quick --tile-to 169."
        ),
    )
    parser.add_argument(
        "--use-triton",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Only for --method instaprism: force the per-sample-phi "
            "Triton kernel on (--use-triton) or off (--no-use-triton). "
            "Default: backend's own default (True, silently falls back where "
            "Triton/CC>=7.0 isn't available). Ignored for --method bayesprism."
        ),
    )
    args = parser.parse_args(argv)

    from scprism.sampler.torch_backend import (
        TorchGibbsBackend,
        TorchInstaPrismBackend,
        cuda_is_available,
        mps_is_available,
    )

    backend_cls = {
        "bayesprism": TorchGibbsBackend,
        "instaprism": TorchInstaPrismBackend,
    }[args.method]

    device = args.device or ("cuda" if cuda_is_available() else "cpu")
    if device == "cuda" and not cuda_is_available():
        parser.error("--device cuda requested but CUDA is not available/usable")
    if device == "mps" and not mps_is_available():
        parser.error("--device mps requested but MPS is not available")
    if device == "mps" and args.method == "bayesprism":
        parser.error(
            "--method bayesprism (Gibbs) has no MPS kernels for torch.poisson/binomial/"
            "_standard_gamma -- use --method instaprism for --device mps"
        )
    if args.use_triton is not None and args.method != "instaprism":
        parser.error("--use-triton/--no-use-triton only applies to --method instaprism")

    prism, gibbs_control, optimization_options = _build_prism_and_options(
        quick=args.quick, full=args.full, data_dir=args.data_dir, generated=args.generated
    )
    fixture_dir = resolve_data_dir(args.data_dir, args.generated)
    n_fixture, G = prism.mixture.shape
    print(f"Fixture: {fixture_dir} ({n_fixture} samples, {G} genes)")
    print("Running one NumPy bayesprism pass (untimed) to obtain a realistic RefTumor...")
    reference = _get_realistic_reference(prism, gibbs_control, optimization_options)
    K = 1 + reference.psi_env.shape[0]
    print(f"Reference: K={K} ('{reference.key}' + {len(reference.cell_names)} env cell types)")

    mixture, psi_mal = prism.mixture, reference.psi_mal
    if args.tile_to is not None:
        mixture, psi_mal = _tile_to_n(mixture, psi_mal, args.tile_to)
        print(f"Tiled {n_fixture} fixture samples up to N={args.tile_to} for timing.")
    N = mixture.shape[0]

    backend_kwargs = {} if args.use_triton is None else {"use_triton": args.use_triton}
    backend = backend_cls(device=device, **backend_kwargs)
    triton_note = f" (_use_triton={backend._use_triton})" if hasattr(backend, "_use_triton") else ""
    control = (
        gibbs_control
        if args.method == "bayesprism"
        else dict(max_iter=args.max_iter, tol=args.tol, alpha=gibbs_control["alpha"])
    )

    synchronize = None
    if device == "cuda":
        import torch

        synchronize = torch.cuda.synchronize
    elif device == "mps":
        import torch

        synchronize = torch.mps.synchronize

    print(
        f"Timing OLD per-sample loop on {device} (n_jobs={args.n_jobs}), {args.repeats} repeats..."
    )
    old_times, theta_old = _time_repeats(
        lambda: _old_per_sample_loop(
            backend, mixture, psi_mal, reference.psi_env, control, args.n_jobs
        ),
        args.repeats,
        synchronize,
    )

    # Untimed warmup: the OLD per-sample loop calls sample_theta_only with a
    # per-sample 2D phi, so it always takes the shared-phi GEMM path and never
    # touches Triton -- only this genuinely-per-sample (3D phi) batched call
    # does. With use_triton, triton.autotune runs a real on-device kernel-config
    # search the first time it sees a given (G, K) shape, cached per-process
    # after that; without a warmup call, that one-time cost lands inside the
    # timed average instead of being excluded from it.
    print("Warming up NEW batched call once (untimed; primes Triton autotune/kernel caches)...")
    backend.run_all_theta_only_tumor(mixture, psi_mal, reference.psi_env, control)
    if synchronize is not None:
        synchronize()

    print(f"Timing NEW batched call on {device}, {args.repeats} repeats...")
    new_times, theta_new = _time_repeats(
        lambda: backend.run_all_theta_only_tumor(mixture, psi_mal, reference.psi_env, control)[0],
        args.repeats,
        synchronize,
    )

    old_mean = statistics.mean(old_times)
    new_mean = statistics.mean(new_times)
    old_sd = statistics.stdev(old_times) if len(old_times) > 1 else 0.0
    new_sd = statistics.stdev(new_times) if len(new_times) > 1 else 0.0
    max_delta = float(np.abs(theta_old - theta_new).max())
    # bayesprism (Gibbs) draws independently in the batched call vs. N
    # separate calls, so max_delta reflects sampling noise, not correctness
    # -- see TestRunAllThetaOnlyTumor for the actual correctness checks. The
    # deterministic method (instaprism) has no RNG, so
    # max_delta there should be ~0 given tol=0.0 -- see TestRunAllThetaOnlyTumor's
    # sibling classes for those exact-agreement checks.
    delta_note = "sampling noise" if args.method == "bayesprism" else "should be ~0, no RNG"

    print()
    print(f"| variant | device | mean seconds | stdev |{triton_note}")
    print("| --- | --- | --- | --- |")
    print(
        f"| old per-sample loop (n_jobs={args.n_jobs}) | {device} | {old_mean:.3f} | {old_sd:.3f} |"
    )
    print(f"| new batched call | {device} | {new_mean:.3f} | {new_sd:.3f} |")
    print()
    print(f"speedup (old/new): {old_mean / new_mean:.2f}x")
    print(f"max |theta_old - theta_new| across independent runs: {max_delta:.4f} ({delta_note})")

    if args.json_out is not None:
        payload = {
            "fixture_dir": str(fixture_dir),
            "method": args.method,
            "device": device,
            "use_triton": getattr(backend, "_use_triton", None),
            "n_samples": N,
            "n_genes": G,
            "K": K,
            "n_jobs_old": args.n_jobs,
            "repeats": args.repeats,
            "old_seconds": old_times,
            "new_seconds": new_times,
            "speedup": old_mean / new_mean,
            "max_theta_delta": max_delta,
        }
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"\nWrote {args.json_out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
