"""Optional CUDA C++ extension for single-launch warp-parallel Gibbs and InstaPrism.

Provides single-launch block-per-sample CUDA kernels supporting both ``float32``
and ``float64`` on NVIDIA GPUs (compute capability >= 6.0), including
environments where Triton is unavailable (e.g. Pascal/Volta/older glibc) or
unsupported (``torch.float64`` mode).

Compilation happens lazily on first use and is cached on disk by source hash,
``nvcc`` version, and target architecture:

1. When ``ninja`` is installed and ``nvcc`` matches PyTorch's CUDA major/minor
   version, builds via :func:`torch.utils.cpp_extension.load`
   (``-DSCPRISM_WITH_TORCH``).
2. Otherwise, compiles the same ``scprism_cuda_kernels.cu`` source directly with
   ``nvcc --shared -Xcompiler -fPIC`` and calls the ``extern "C"`` launchers via
   :mod:`ctypes` on PyTorch's current CUDA stream (zero ``ninja`` or ATen header
   version coupling).

This module is import-safe everywhere (CPU-only, macOS, ROCm, or systems without
a CUDA toolkit).
"""

from __future__ import annotations

import ctypes
import glob
import hashlib
import os
import re
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Any

from ._torch_optional import _TORCH_AVAILABLE, torch

_KERNEL_SRC = Path(__file__).resolve().parent / "cuda_ext" / "scprism_cuda_kernels.cu"
_MIN_CUDA_EXT_CC = (6, 0)
_MAX_CUDA_EXT_K = 1024

_NVCC_PROBE_LOCK = threading.Lock()
_NVCC_INFO: tuple[str, tuple[int, int]] | None | bool = False
_EXT_LOCK = threading.Lock()
_LOADED_EXT: _CudaExtHandle | None = None
_LOAD_FAILED: str | None = None


def _is_rocm() -> bool:
    return bool(_TORCH_AVAILABLE and getattr(torch.version, "hip", None))


def _parse_nvcc_version(nvcc_path: str) -> tuple[int, int] | None:
    try:
        out = subprocess.check_output(
            [nvcc_path, "--version"], stderr=subprocess.STDOUT, text=True, timeout=10
        )
    except Exception:
        return None
    m = re.search(r"release\s+(\d+)\.(\d+)", out)
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


def find_nvcc() -> tuple[str, tuple[int, int]] | None:
    """Locate the newest usable ``nvcc`` binary and return ``(path, (major, minor))``."""
    global _NVCC_INFO
    with _NVCC_PROBE_LOCK:
        if _NVCC_INFO is not False:
            return _NVCC_INFO if isinstance(_NVCC_INFO, tuple) else None

        candidates: list[str] = []
        for env_key in ("CUDA_HOME", "CUDA_PATH"):
            root = os.environ.get(env_key)
            if root:
                candidates.append(os.path.join(root, "bin", "nvcc"))
        if _TORCH_AVAILABLE:
            try:
                from torch.utils.cpp_extension import CUDA_HOME as torch_cuda_home

                if torch_cuda_home:
                    candidates.append(os.path.join(torch_cuda_home, "bin", "nvcc"))
            except Exception:
                pass
        candidates.append("/usr/local/cuda/bin/nvcc")
        candidates.extend(sorted(glob.glob("/usr/local/cuda-*/bin/nvcc"), reverse=True))
        which_nvcc = shutil.which("nvcc")
        if which_nvcc:
            candidates.append(which_nvcc)

        seen: set[str] = set()
        best: tuple[tuple[int, int], str] | None = None
        for path in candidates:
            if not path or not os.path.isfile(path) or not os.access(path, os.X_OK):
                continue
            real = os.path.realpath(path)
            if real in seen:
                continue
            seen.add(real)
            ver = _parse_nvcc_version(path)
            if ver is None:
                continue
            if best is None or ver > best[0]:
                best = (ver, path)

        _NVCC_INFO = (best[1], best[0]) if best is not None else None
        return _NVCC_INFO


def _max_nvcc_arch(nvcc_ver: tuple[int, int]) -> tuple[int, int]:
    """Highest compute capability supported by ``nvcc`` version ``(major, minor)``."""
    maj, min_ = nvcc_ver
    if (maj, min_) >= (12, 8):
        return (12, 0)
    if (maj, min_) >= (12, 0):
        return (9, 0)
    if (maj, min_) >= (11, 8):
        return (9, 0)
    if (maj, min_) >= (11, 1):
        return (8, 6)
    if (maj, min_) >= (11, 0):
        return (8, 0)
    if (maj, min_) >= (10, 0):
        return (7, 5)
    return (7, 0)


def cuda_ext_shape_supported(k: int) -> bool:
    """Whether ``K`` fits the CUDA extension's shared-memory layout."""
    return 0 < k <= _MAX_CUDA_EXT_K


def cuda_ext_supported(device: "torch.device") -> bool:
    """Whether the optional CUDA extension can compile and run on ``device``."""
    if not _TORCH_AVAILABLE or device.type != "cuda" or _is_rocm():
        return False
    if not _KERNEL_SRC.is_file():
        return False
    if _LOAD_FAILED is not None:
        return False
    try:
        major, minor = torch.cuda.get_device_capability(device)
    except Exception:
        return False
    if (major, minor) < _MIN_CUDA_EXT_CC:
        return False
    return find_nvcc() is not None


def _cache_dir() -> Path:
    for env_key in ("SCPRISM_CUDA_CACHE_DIR", "TORCH_EXTENSIONS_DIR"):
        raw = os.environ.get(env_key)
        if raw:
            p = Path(raw)
            try:
                p.mkdir(parents=True, exist_ok=True)
                return p
            except OSError:
                pass
    home_cache = Path.home() / ".cache" / "scprism_cuda"
    try:
        home_cache.mkdir(parents=True, exist_ok=True)
        test_file = home_cache / ".write_test"
        test_file.touch()
        test_file.unlink()
        return home_cache
    except OSError:
        tmp_cache = Path(tempfile.gettempdir()) / "scprism_cuda_cache"
        tmp_cache.mkdir(parents=True, exist_ok=True)
        return tmp_cache


def get_cpp_extension(name: str = "scprism_cuda_ext") -> Any:
    """Return a :class:`torch.utils.cpp_extension.CUDAExtension` for AOT builds."""
    from torch.utils.cpp_extension import CUDAExtension

    return CUDAExtension(  # type: ignore[no-untyped-call]
        name=name,
        sources=[str(_KERNEL_SRC)],
        extra_compile_args={
            "cxx": ["-O3"],
            "nvcc": ["-O3", "-DSCPRISM_WITH_TORCH", "--use_fast_math=false"],
        },
    )


class _CudaExtHandle:
    """Uniform wrapper over either a ``torch.utils.cpp_extension`` module or ``ctypes`` CDLL."""

    def __init__(self, backend: str, obj: Any) -> None:
        self.backend = backend  # "cpp_extension" or "ctypes"
        self.obj = obj
        if backend == "ctypes":
            self._bind_ctypes(obj)

    @staticmethod
    def _bind_ctypes(lib: ctypes.CDLL) -> None:
        p = ctypes.c_void_p
        i32 = ctypes.c_int32
        u64 = ctypes.c_uint64
        f64 = ctypes.c_double
        for fn_name in ("scprism_gibbs_shared_f32", "scprism_gibbs_shared_f64"):
            fn = getattr(lib, fn_name)
            fn.argtypes = [
                p, p, p, p, p, p,
                i32, i32, i32, i32, i32, i32, i32, i32, i32,
                f64, f64, u64, i32,
                p, p, p, p, p,
            ]
            fn.restype = i32
        for fn_name in ("scprism_gibbs_tumor_f32", "scprism_gibbs_tumor_f64"):
            fn = getattr(lib, fn_name)
            fn.argtypes = [
                p, p, p, p,
                i32, i32, i32, i32, i32, i32, i32,
                f64, f64, u64,
                p, p, p,
            ]
            fn.restype = i32
        for fn_name in ("scprism_instaprism_shared_f32", "scprism_instaprism_shared_f64"):
            fn = getattr(lib, fn_name)
            fn.argtypes = [p, p, i32, i32, i32, i32, f64, f64, p, p]
            fn.restype = i32
        for fn_name in ("scprism_instaprism_tumor_f32", "scprism_instaprism_tumor_f64"):
            fn = getattr(lib, fn_name)
            fn.argtypes = [p, p, p, p, i32, i32, i32, i32, f64, f64, p, p]
            fn.restype = i32
        for fn_name in (
            "scprism_instaprism_conditional_f32",
            "scprism_instaprism_conditional_f64",
        ):
            fn = getattr(lib, fn_name)
            fn.argtypes = [p, p, p, p, i32, i32, i32, i32, f64, f64, p, p]
            fn.restype = i32


def _try_load_cpp_extension(
    nvcc_path: str, nvcc_ver: tuple[int, int], cache_root: Path
) -> _CudaExtHandle | None:
    """Try building via ``torch.utils.cpp_extension.load`` when ``ninja`` & CUDA match."""
    try:
        import torch.utils.cpp_extension as ce
    except Exception:
        return None
    if not ce.is_ninja_available():
        return None
    torch_cuda = getattr(torch.version, "cuda", None) or ""
    if not torch_cuda.startswith(f"{nvcc_ver[0]}.{nvcc_ver[1]}"):
        return None
    build_dir = cache_root / f"cpp_ext_cu{nvcc_ver[0]}{nvcc_ver[1]}"
    build_dir.mkdir(parents=True, exist_ok=True)
    prev_cuda_home = os.environ.get("CUDA_HOME")
    os.environ["CUDA_HOME"] = str(Path(nvcc_path).resolve().parent.parent)
    try:
        mod = ce.load(
            name="scprism_cuda_ext",
            sources=[str(_KERNEL_SRC)],
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3", "-DSCPRISM_WITH_TORCH"],
            build_directory=str(build_dir),
            verbose=False,
        )
        return _CudaExtHandle("cpp_extension", mod)
    except Exception:
        return None
    finally:
        if prev_cuda_home is None:
            os.environ.pop("CUDA_HOME", None)
        else:
            os.environ["CUDA_HOME"] = prev_cuda_home


def _build_and_load_ctypes(
    nvcc_path: str,
    nvcc_ver: tuple[int, int],
    dev_cc: tuple[int, int],
    cache_root: Path,
) -> _CudaExtHandle:
    src_hash = hashlib.sha256(_KERNEL_SRC.read_bytes()).hexdigest()[:16]
    max_cc = _max_nvcc_arch(nvcc_ver)
    if dev_cc <= max_cc:
        arch_tag = f"sm_{dev_cc[0]}{dev_cc[1]}"
        gencode = f"arch=compute_{dev_cc[0]}{dev_cc[1]},code=sm_{dev_cc[0]}{dev_cc[1]}"
    else:
        arch_tag = f"ptx_{max_cc[0]}{max_cc[1]}"
        gencode = f"arch=compute_{max_cc[0]}{max_cc[1]},code=compute_{max_cc[0]}{max_cc[1]}"

    so_name = f"libscprism_cuda_{src_hash}_cu{nvcc_ver[0]}{nvcc_ver[1]}_{arch_tag}.so"
    so_path = cache_root / so_name
    if not so_path.is_file():
        tmp_so = cache_root / f".{so_name}.{os.getpid()}.tmp"
        cmd = [
            nvcc_path,
            "--shared",
            "-O3",
            "-Xcompiler",
            "-fPIC",
            "-gencode",
            gencode,
            str(_KERNEL_SRC),
            "-o",
            str(tmp_so),
        ]
        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=180)
            os.replace(tmp_so, so_path)
        finally:
            if tmp_so.exists():
                tmp_so.unlink(missing_ok=True)
    return _CudaExtHandle("ctypes", ctypes.CDLL(str(so_path)))


def load_cuda_ext(device: "torch.device | None" = None) -> _CudaExtHandle:
    """Compile (if needed) and return the cached CUDA extension handle."""
    global _LOADED_EXT, _LOAD_FAILED
    with _EXT_LOCK:
        if _LOADED_EXT is not None:
            return _LOADED_EXT
        if _LOAD_FAILED is not None:
            raise RuntimeError(f"CUDA extension previously failed to build: {_LOAD_FAILED}")

        nvcc_info = find_nvcc()
        if nvcc_info is None:
            _LOAD_FAILED = "nvcc not found"
            raise RuntimeError(_LOAD_FAILED)
        nvcc_path, nvcc_ver = nvcc_info
        dev = device or torch.device("cuda")
        dev_cc = torch.cuda.get_device_capability(dev)
        cache_root = _cache_dir()

        handle = _try_load_cpp_extension(nvcc_path, nvcc_ver, cache_root)
        if handle is None:
            try:
                handle = _build_and_load_ctypes(nvcc_path, nvcc_ver, dev_cc, cache_root)
            except Exception as exc:
                _LOAD_FAILED = str(exc)
                raise RuntimeError(f"Failed to compile scprism CUDA extension: {exc}") from exc

        _LOADED_EXT = handle
        return handle


def _draw_base_seed() -> int:
    return int(torch.randint(0, 2**62, (1,)).item())


def _chain_schedule(chain_length: int, burn_in: int, thinning: int) -> tuple[int, float]:
    idxs = range(burn_in, chain_length, thinning)
    n_ret = len(idxs)
    if n_ret == 0:
        raise ValueError("Gibbs control retains no samples")
    return idxs[-1] + 1, 1.0 / float(n_ret)


def _check_rc(rc: int, name: str) -> None:
    if rc != 0:
        raise RuntimeError(f"{name} CUDA kernel launch failed with cudaError_t={rc}")


# ---------------------------------------------------------------------------
# High-level tensor entrypoints
# ---------------------------------------------------------------------------


def cuda_gibbs_shared(
    X: "torch.Tensor",
    phi: "torch.Tensor",
    chain_length: int,
    burn_in: int,
    thinning: int,
    alpha: float,
    *,
    use_poisson: bool = False,
    accumulate_z: bool = True,
    state_to_type: "torch.Tensor | None" = None,
    n_types: int = 0,
    z_gt_only: bool = False,
    theta_fixed: "torch.Tensor | None" = None,
    fixed_mask: "torch.Tensor | None" = None,
    theta_init: "torch.Tensor | None" = None,
    compute_elbo: bool = False,
) -> "tuple[torch.Tensor | None, torch.Tensor, torch.Tensor, float]":
    """Single-launch warp-parallel Gibbs chain on shared ``phi`` (FP32 or FP64)."""
    ext = load_cuda_ext(X.device)
    max_iter, inv_ret = _chain_schedule(chain_length, burn_in, thinning)
    N, G = X.shape
    K = phi.shape[0]
    dtype = X.dtype
    if dtype not in (torch.float32, torch.float64):
        raise ValueError(f"cuda_gibbs_shared requires float32 or float64, got {dtype}")
    X_c = X.contiguous()
    phi_c = phi.to(dtype=dtype).contiguous()
    col_map = (
        state_to_type.to(device=X.device, dtype=torch.int32).contiguous()
        if state_to_type is not None
        else None
    )
    tf_c = (
        theta_fixed.to(device=X.device, dtype=dtype).contiguous()
        if theta_fixed is not None
        else None
    )
    fm_c = (
        fixed_mask.to(device=X.device, dtype=torch.uint8).contiguous()
        if fixed_mask is not None
        else None
    )
    ti_c = (
        theta_init.to(device=X.device, dtype=dtype).contiguous()
        if theta_init is not None
        else None
    )

    if not accumulate_z:
        z_mode = 0
        m_out = K
        out_z = None
    elif z_gt_only:
        z_mode = 2
        m_out = int(n_types) if col_map is not None else K
        out_z = torch.zeros((G, m_out), device=X.device, dtype=torch.float64)
    elif col_map is not None:
        z_mode = 1
        m_out = int(n_types)
        out_z = torch.zeros((N, G, m_out), device=X.device, dtype=torch.float64)
    else:
        z_mode = 1
        m_out = K
        out_z = torch.zeros((N, G, K), device=X.device, dtype=torch.float64)

    out_theta = torch.empty((N, K), device=X.device, dtype=torch.float64)
    out_cv = torch.empty((N, K), device=X.device, dtype=torch.float64)
    track_elbo = bool(compute_elbo and not use_poisson)
    out_elbo = torch.zeros((N,), device=X.device, dtype=torch.float64) if track_elbo else None
    base_seed = _draw_base_seed()
    sampler = 1 if use_poisson else 0

    if ext.backend == "cpp_extension":
        ext.obj.gibbs_shared(
            X_c,
            phi_c,
            col_map,
            tf_c,
            fm_c,
            ti_c,
            m_out,
            z_mode,
            sampler,
            max_iter,
            int(burn_in),
            int(thinning),
            inv_ret,
            float(alpha),
            base_seed,
            track_elbo,
            out_z,
            out_theta,
            out_cv,
            out_elbo,
        )
    else:
        stream = torch.cuda.current_stream(X.device).cuda_stream
        fn = (
            ext.obj.scprism_gibbs_shared_f64
            if dtype == torch.float64
            else ext.obj.scprism_gibbs_shared_f32
        )
        rc = fn(
            X_c.data_ptr(),
            phi_c.data_ptr(),
            col_map.data_ptr() if col_map is not None else 0,
            tf_c.data_ptr() if tf_c is not None else 0,
            fm_c.data_ptr() if fm_c is not None else 0,
            ti_c.data_ptr() if ti_c is not None else 0,
            N,
            G,
            K,
            m_out,
            z_mode,
            sampler,
            max_iter,
            int(burn_in),
            int(thinning),
            inv_ret,
            float(alpha),
            base_seed,
            1 if track_elbo else 0,
            out_z.data_ptr() if out_z is not None else 0,
            out_theta.data_ptr(),
            out_cv.data_ptr(),
            out_elbo.data_ptr() if out_elbo is not None else 0,
            stream,
        )
        _check_rc(rc, "scprism_gibbs_shared")

    elbo_val = float(out_elbo.sum().item()) if out_elbo is not None else 0.0
    return out_z, out_theta.to(dtype), out_cv.to(dtype), elbo_val


def cuda_gibbs_tumor(
    X: "torch.Tensor",
    psi_mal: "torch.Tensor",
    psi_env: "torch.Tensor",
    chain_length: int,
    burn_in: int,
    thinning: int,
    alpha: float,
    *,
    use_poisson: bool = False,
    theta_init: "torch.Tensor | None" = None,
) -> "tuple[torch.Tensor, torch.Tensor]":
    """Single-launch warp-parallel tumor-mode theta-only Gibbs (FP32 or FP64)."""
    ext = load_cuda_ext(X.device)
    max_iter, inv_ret = _chain_schedule(chain_length, burn_in, thinning)
    N, G = X.shape
    K_env = psi_env.shape[0]
    K = K_env + 1
    dtype = X.dtype
    X_c = X.contiguous()
    mal_c = psi_mal.to(dtype=dtype).contiguous()
    env_c = psi_env.to(dtype=dtype).contiguous()
    ti_c = (
        theta_init.to(device=X.device, dtype=dtype).contiguous()
        if theta_init is not None
        else None
    )
    out_theta = torch.empty((N, K), device=X.device, dtype=torch.float64)
    out_cv = torch.empty((N, K), device=X.device, dtype=torch.float64)
    base_seed = _draw_base_seed()
    sampler = 1 if use_poisson else 0

    if ext.backend == "cpp_extension":
        ext.obj.gibbs_tumor(
            X_c,
            mal_c,
            env_c,
            ti_c,
            sampler,
            max_iter,
            int(burn_in),
            int(thinning),
            inv_ret,
            float(alpha),
            base_seed,
            out_theta,
            out_cv,
        )
    else:
        stream = torch.cuda.current_stream(X.device).cuda_stream
        fn = (
            ext.obj.scprism_gibbs_tumor_f64
            if dtype == torch.float64
            else ext.obj.scprism_gibbs_tumor_f32
        )
        rc = fn(
            X_c.data_ptr(),
            mal_c.data_ptr(),
            env_c.data_ptr(),
            ti_c.data_ptr() if ti_c is not None else 0,
            N,
            G,
            K_env,
            sampler,
            max_iter,
            int(burn_in),
            int(thinning),
            inv_ret,
            float(alpha),
            base_seed,
            out_theta.data_ptr(),
            out_cv.data_ptr(),
            stream,
        )
        _check_rc(rc, "scprism_gibbs_tumor")

    return out_theta.to(dtype), out_cv.to(dtype)


def cuda_instaprism_shared(
    X: "torch.Tensor",
    phi_pos: "torch.Tensor",
    max_iter: int,
    tol: float = 0.0,
    eps: float = 1e-40,
) -> "torch.Tensor":
    """Single-launch warp-parallel InstaPrism fixed point on shared ``phi_pos``."""
    ext = load_cuda_ext(X.device)
    N, G = X.shape
    K = phi_pos.shape[0]
    dtype = X.dtype
    out_theta = torch.empty((N, K), device=X.device, dtype=dtype)
    if N == 0:
        return out_theta
    X_c = X.contiguous()
    phi_c = phi_pos.to(dtype=dtype).contiguous()
    if ext.backend == "cpp_extension":
        ext.obj.instaprism_shared(X_c, phi_c, int(max_iter), float(tol), float(eps), out_theta)
    else:
        stream = torch.cuda.current_stream(X.device).cuda_stream
        fn = (
            ext.obj.scprism_instaprism_shared_f64
            if dtype == torch.float64
            else ext.obj.scprism_instaprism_shared_f32
        )
        rc = fn(
            X_c.data_ptr(),
            phi_c.data_ptr(),
            N,
            G,
            K,
            int(max_iter),
            float(tol),
            float(eps),
            out_theta.data_ptr(),
            stream,
        )
        _check_rc(rc, "scprism_instaprism_shared")
    return out_theta


def cuda_instaprism_tumor(
    psi_mal: "torch.Tensor",
    psi_env: "torch.Tensor",
    offset: "torch.Tensor",
    X: "torch.Tensor",
    max_iter: int,
    tol: float = 0.0,
    eps: float = 1e-40,
) -> "torch.Tensor":
    """Single-launch warp-parallel tumor-mode InstaPrism fixed point (FP32 or FP64)."""
    ext = load_cuda_ext(X.device)
    N, G = X.shape
    K_env = psi_env.shape[0]
    dtype = X.dtype
    out_theta = torch.empty((N, K_env + 1), device=X.device, dtype=dtype)
    if N == 0:
        return out_theta
    X_c = X.contiguous()
    mal_c = psi_mal.to(dtype=dtype).contiguous()
    env_c = psi_env.to(dtype=dtype).contiguous()
    off_c = offset.reshape(N).to(dtype=dtype).contiguous()
    if ext.backend == "cpp_extension":
        ext.obj.instaprism_tumor(
            X_c, mal_c, env_c, off_c, int(max_iter), float(tol), float(eps), out_theta
        )
    else:
        stream = torch.cuda.current_stream(X.device).cuda_stream
        fn = (
            ext.obj.scprism_instaprism_tumor_f64
            if dtype == torch.float64
            else ext.obj.scprism_instaprism_tumor_f32
        )
        rc = fn(
            X_c.data_ptr(),
            mal_c.data_ptr(),
            env_c.data_ptr(),
            off_c.data_ptr(),
            N,
            G,
            K_env,
            int(max_iter),
            float(tol),
            float(eps),
            out_theta.data_ptr(),
            stream,
        )
        _check_rc(rc, "scprism_instaprism_tumor")
    return out_theta


def cuda_instaprism_conditional(
    phi_free: "torch.Tensor",
    denom_fixed: "torch.Tensor",
    X: "torch.Tensor",
    tau: "torch.Tensor",
    max_iter: int,
    tol: float = 0.0,
    eps: float = 1e-40,
) -> "torch.Tensor":
    """Single-launch warp-parallel conditional InstaPrism fixed point (FP32 or FP64)."""
    ext = load_cuda_ext(X.device)
    N, G = X.shape
    K_free = phi_free.shape[0]
    dtype = X.dtype
    out_theta = torch.empty((N, K_free), device=X.device, dtype=dtype)
    if N == 0 or K_free == 0:
        return out_theta
    pf_c = phi_free.to(dtype=dtype).contiguous()
    df_c = denom_fixed.to(dtype=dtype).contiguous()
    X_c = X.contiguous()
    tau_c = tau.reshape(N).to(dtype=dtype).contiguous()
    if ext.backend == "cpp_extension":
        ext.obj.instaprism_conditional(
            pf_c, df_c, X_c, tau_c, int(max_iter), float(tol), float(eps), out_theta
        )
    else:
        stream = torch.cuda.current_stream(X.device).cuda_stream
        fn = (
            ext.obj.scprism_instaprism_conditional_f64
            if dtype == torch.float64
            else ext.obj.scprism_instaprism_conditional_f32
        )
        rc = fn(
            pf_c.data_ptr(),
            df_c.data_ptr(),
            X_c.data_ptr(),
            tau_c.data_ptr(),
            N,
            G,
            K_free,
            int(max_iter),
            float(tol),
            float(eps),
            out_theta.data_ptr(),
            stream,
        )
        _check_rc(rc, "scprism_instaprism_conditional")
    return out_theta
