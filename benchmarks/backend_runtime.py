"""Shared backend registry and CLI helpers for scprism benchmarks."""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from typing import Iterator, Literal

from scprism.sampler.instaprism_backend import InstaPrismBackend
from scprism.sampler.numpy_backend import NumpyGibbsBackend
from scprism.sampler.protocol import SamplerBackend

BackendName = Literal[
    "numpy",
    "torch",
    "instaprism",
    "torch_instaprism",
]
Device = Literal["n/a", "cpu", "cuda", "mps"]
MethodName = Literal["bayesprism", "instaprism"]
Variant = Literal["exact", "poisson", "instaprism"]
Workload = Literal["sampler", "workflow", "embedding"]
Parallelism = Literal["serial", "samples", "torch", "native"]
Acceleration = Literal["cpu", "numba", "torch_cpu", "cuda", "mps"]

GIBBS_VARIANTS: tuple[Variant, ...] = ("exact", "poisson")
INSTAPRISM_VARIANTS: tuple[Variant, ...] = ("instaprism",)
ALL_VARIANTS: tuple[Variant, ...] = (
    "exact",
    "poisson",
    "instaprism",
)
ALL_BACKENDS: tuple[BackendName, ...] = (
    "numpy",
    "torch",
    "instaprism",
    "torch_instaprism",
)
ALL_DEVICES: tuple[Device, ...] = ("n/a", "cpu", "cuda", "mps")
ALL_PARALLELISM: tuple[Parallelism, ...] = ("serial", "samples", "torch", "native")
_BLAS_THREAD_VARS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


@dataclass(frozen=True)
class BackendSpec:
    backend: BackendName
    device: Device
    factory: Callable[[], SamplerBackend]
    variants: tuple[Variant, ...]
    synchronize: Callable[[], None] | None = None
    method: MethodName = "bayesprism"
    acceleration: Acceleration = "cpu"


@dataclass(frozen=True)
class BenchmarkSkip:
    method: MethodName
    backend: BackendName
    device: Device
    variant: Variant | None
    workload: Workload | None
    reason: str


@dataclass(frozen=True)
class ThreadConfig:
    parallelism: Parallelism
    sample_n_jobs: int
    blas_threads: int | None
    torch_threads: int | None
    torch_interop_threads: int | None
    cpu_count: int
    threadpoolctl_available: bool


def _numba_available() -> bool:
    try:
        import numba  # noqa: F401

        return True
    except ImportError:
        return False


def _deterministic_cpu_acceleration() -> Acceleration:
    return "numba" if _numba_available() else "cpu"


def resolve_thread_config(
    parallelism: Parallelism = "serial",
    n_jobs: int | None = None,
    blas_threads: int | None = None,
    torch_threads: int | None = None,
    torch_interop_threads: int | None = None,
) -> ThreadConfig:
    if parallelism not in ALL_PARALLELISM:
        known = ", ".join(ALL_PARALLELISM)
        raise ValueError(f"parallelism must be one of {known}, got {parallelism!r}")
    cpu_count = os.cpu_count() or 1
    if parallelism == "serial":
        sample_n_jobs = n_jobs or 1
        resolved_blas = 1 if blas_threads is None else blas_threads
        resolved_torch = 1 if torch_threads is None else torch_threads
        resolved_interop = 1 if torch_interop_threads is None else torch_interop_threads
    elif parallelism == "samples":
        sample_n_jobs = n_jobs or cpu_count
        resolved_blas = 1 if blas_threads is None else blas_threads
        resolved_torch = 1 if torch_threads is None else torch_threads
        resolved_interop = 1 if torch_interop_threads is None else torch_interop_threads
    elif parallelism == "torch":
        sample_n_jobs = n_jobs or 1
        resolved_blas = 1 if blas_threads is None else blas_threads
        resolved_torch = cpu_count if torch_threads is None else torch_threads
        resolved_interop = 1 if torch_interop_threads is None else torch_interop_threads
    else:
        sample_n_jobs = n_jobs or 1
        resolved_blas = blas_threads
        resolved_torch = torch_threads
        resolved_interop = torch_interop_threads

    for name, value in {
        "n_jobs": sample_n_jobs,
        "blas_threads": resolved_blas,
        "torch_threads": resolved_torch,
        "torch_interop_threads": resolved_interop,
    }.items():
        if value is not None and value <= 0:
            raise ValueError(f"{name} must be positive")

    try:
        import threadpoolctl  # noqa: F401

        threadpoolctl_available = True
    except ImportError:
        threadpoolctl_available = False

    return ThreadConfig(
        parallelism=parallelism,
        sample_n_jobs=sample_n_jobs,
        blas_threads=resolved_blas,
        torch_threads=resolved_torch,
        torch_interop_threads=resolved_interop,
        cpu_count=cpu_count,
        threadpoolctl_available=threadpoolctl_available,
    )


@contextmanager
def thread_context(config: ThreadConfig) -> Iterator[None]:
    old_env = {name: os.environ.get(name) for name in _BLAS_THREAD_VARS}
    if config.blas_threads is not None:
        for name in _BLAS_THREAD_VARS:
            os.environ[name] = str(config.blas_threads)

    if config.blas_threads is not None and config.threadpoolctl_available:
        from threadpoolctl import threadpool_limits

        blas_context = threadpool_limits(limits=config.blas_threads)
    else:
        blas_context = nullcontext()

    old_torch_threads = None
    old_torch_interop_threads = None
    torch_mod = None
    try:
        import torch

        torch_mod = torch
        if config.torch_threads is not None:
            old_torch_threads = torch.get_num_threads()
            torch.set_num_threads(config.torch_threads)
        if config.torch_interop_threads is not None:
            old_torch_interop_threads = torch.get_num_interop_threads()
            try:
                torch.set_num_interop_threads(config.torch_interop_threads)
            except RuntimeError:
                old_torch_interop_threads = None
    except ImportError:
        pass

    try:
        with blas_context:
            yield
    finally:
        if torch_mod is not None and old_torch_threads is not None:
            torch_mod.set_num_threads(old_torch_threads)
        if torch_mod is not None and old_torch_interop_threads is not None:
            try:
                torch_mod.set_num_interop_threads(old_torch_interop_threads)
            except RuntimeError:
                pass
        for name, value in old_env.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def warm_up_devices(specs: Sequence[BackendSpec]) -> None:
    """Pay each device's one-time initialization before anything is timed.

    CUDA context creation, the cuBLAS handle and the caching allocator's first
    arena cost seconds on a discrete GPU, and they are properties of the
    *process*, not of any backend. Whichever spec runs first otherwise absorbs
    all of it and looks slow for a reason unrelated to its own code.

    Deliberately warms the device only, not each backend's first call: a
    backend's own host-to-device transfers and JIT are real costs it should be
    charged for. Silent when torch is absent or a device is unavailable, since a
    warm-up failure is never a reason to fail a benchmark.
    """
    devices = {spec.device for spec in specs if spec.device not in ("n/a", "cpu")}
    if not devices:
        return
    try:
        import torch
    except ImportError:
        return
    for device in sorted(devices):
        try:
            with torch.inference_mode():
                probe = torch.ones((32, 32), device=device)
                torch.matmul(probe, probe).sum().item()
        except Exception:
            continue


def _available_backends(
    workload: Workload | None,
) -> tuple[list[BackendSpec], list[BenchmarkSkip]]:
    specs: list[BackendSpec] = [
        BackendSpec("numpy", "n/a", NumpyGibbsBackend, GIBBS_VARIANTS, method="bayesprism"),
        BackendSpec(
            "instaprism",
            "n/a",
            InstaPrismBackend,
            INSTAPRISM_VARIANTS,
            method="instaprism",
            acceleration=_deterministic_cpu_acceleration(),
        ),
    ]
    skips: list[BenchmarkSkip] = []
    try:
        import torch

        from scprism.sampler.torch_backend import (
            TorchGibbsBackend,
            TorchInstaPrismBackend,
            cuda_is_available,
            mps_is_available,
        )
    except ImportError:
        skips.extend(
            [
                BenchmarkSkip(
                    "bayesprism", "torch", "cpu", None, workload, "torch is not installed"
                ),
                BenchmarkSkip(
                    "bayesprism", "torch", "cuda", None, workload, "torch is not installed"
                ),
                BenchmarkSkip(
                    "instaprism",
                    "torch_instaprism",
                    "cpu",
                    None,
                    workload,
                    "torch is not installed",
                ),
                BenchmarkSkip(
                    "instaprism",
                    "torch_instaprism",
                    "cuda",
                    None,
                    workload,
                    "torch is not installed",
                ),
                BenchmarkSkip(
                    "instaprism",
                    "torch_instaprism",
                    "mps",
                    None,
                    workload,
                    "torch is not installed",
                ),
            ]
        )
        return specs, skips

    if not cuda_is_available():
        specs.extend(
            [
                BackendSpec(
                    "torch",
                    "cpu",
                    lambda: TorchGibbsBackend(device="cpu", dtype=torch.float64, compile=False),
                    GIBBS_VARIANTS,
                    method="bayesprism",
                    acceleration="torch_cpu",
                ),
                BackendSpec(
                    "torch_instaprism",
                    "cpu",
                    lambda: TorchInstaPrismBackend(
                        device="cpu", dtype=torch.float64, compile=False
                    ),
                    INSTAPRISM_VARIANTS,
                    method="instaprism",
                    acceleration="torch_cpu",
                ),
            ]
        )
    if cuda_is_available():
        skips.extend(
            [
                BenchmarkSkip(
                    "bayesprism",
                    "torch",
                    "cpu",
                    None,
                    workload,
                    "CUDA is available; skipping torch cpu",
                ),
                BenchmarkSkip(
                    "instaprism",
                    "torch_instaprism",
                    "cpu",
                    None,
                    workload,
                    "CUDA is available; skipping torch cpu",
                ),
            ]
        )
        specs.extend(
            [
                BackendSpec(
                    "torch",
                    "cuda",
                    lambda: TorchGibbsBackend(device="cuda", dtype=torch.float32, compile=False),
                    GIBBS_VARIANTS,
                    synchronize=torch.cuda.synchronize,
                    method="bayesprism",
                    acceleration="cuda",
                ),
                BackendSpec(
                    "torch_instaprism",
                    "cuda",
                    lambda: TorchInstaPrismBackend(
                        device="cuda", dtype=torch.float32, compile=False
                    ),
                    INSTAPRISM_VARIANTS,
                    synchronize=torch.cuda.synchronize,
                    method="instaprism",
                    acceleration="cuda",
                ),
            ]
        )
    else:
        skips.extend(
            [
                BenchmarkSkip(
                    "bayesprism", "torch", "cuda", None, workload, "CUDA is not available"
                ),
                BenchmarkSkip(
                    "instaprism",
                    "torch_instaprism",
                    "cuda",
                    None,
                    workload,
                    "CUDA is not available",
                ),
            ]
        )
    if mps_is_available():
        specs.append(
            BackendSpec(
                "torch_instaprism",
                "mps",
                lambda: TorchInstaPrismBackend(device="mps", dtype=torch.float32, compile=False),
                INSTAPRISM_VARIANTS,
                synchronize=torch.mps.synchronize,
                method="instaprism",
                acceleration="mps",
            )
        )
    else:
        skips.append(
            BenchmarkSkip(
                "instaprism", "torch_instaprism", "mps", None, workload, "MPS is not available"
            )
        )
    return specs, skips


def available_deconvolution_backends() -> tuple[list[BackendSpec], list[BenchmarkSkip]]:
    return _available_backends(None)


def available_embedding_backends() -> tuple[list[BackendSpec], list[BenchmarkSkip]]:
    return _available_backends("embedding")


def filter_backend_specs(
    specs: Sequence[BackendSpec],
    backend_names: Sequence[str] | None = None,
    devices: Sequence[str] | None = None,
    variants: Sequence[Variant] | None = None,
) -> list[BackendSpec]:
    requested_backends = set(backend_names) if backend_names is not None else None
    requested_devices = set(devices) if devices is not None else None
    requested_variants = set(variants) if variants is not None else set(ALL_VARIANTS)
    unknown_backends = sorted((requested_backends or set()) - set(ALL_BACKENDS))
    if unknown_backends:
        raise ValueError(f"unknown backend(s): {', '.join(unknown_backends)}")
    unknown_devices = sorted((requested_devices or set()) - set(ALL_DEVICES))
    if unknown_devices:
        raise ValueError(f"unknown device(s): {', '.join(unknown_devices)}")

    filtered: list[BackendSpec] = []
    for spec in specs:
        if requested_backends is not None and spec.backend not in requested_backends:
            continue
        if requested_devices is not None and spec.device not in requested_devices:
            continue
        spec_variants = tuple(v for v in spec.variants if v in requested_variants)
        if spec_variants:
            filtered.append(
                BackendSpec(
                    backend=spec.backend,
                    device=spec.device,
                    factory=spec.factory,
                    variants=spec_variants,
                    synchronize=spec.synchronize,
                    method=spec.method,
                    acceleration=spec.acceleration,
                )
            )
    return filtered


def filter_skips(
    skips: Sequence[BenchmarkSkip],
    backend_names: Sequence[str] | None = None,
    devices: Sequence[str] | None = None,
    variants: Sequence[Variant] | None = None,
    workload: Workload | None = None,
) -> list[BenchmarkSkip]:
    requested_backends = set(backend_names) if backend_names is not None else None
    requested_devices = set(devices) if devices is not None else None
    requested_variants = set(variants) if variants is not None else None
    out: list[BenchmarkSkip] = []
    for skip in skips:
        if requested_backends is not None and skip.backend not in requested_backends:
            continue
        if requested_devices is not None and skip.device not in requested_devices:
            continue
        if requested_variants is not None and skip.variant not in requested_variants | {None}:
            continue
        if workload is not None and skip.workload not in (workload, None):
            continue
        out.append(skip)
    return out


def parse_csv_values(value: str | None) -> list[str] | None:
    if value is None or value.strip() == "":
        return None
    return [part.strip() for part in value.split(",") if part.strip()]


def parse_variants(value: str | None) -> list[Variant] | None:
    parsed = parse_csv_values(value)
    if parsed is None:
        return None
    unknown = sorted(set(parsed) - set(ALL_VARIANTS))
    if unknown:
        raise ValueError(f"unknown variant(s): {', '.join(unknown)}")
    return [v for v in parsed if v in ALL_VARIANTS]  # type: ignore[list-item]
