"""Shared utilities, hardware metadata, memory tracking, and metrics for paper benchmarks."""

from __future__ import annotations

import datetime as _dt
import json
import math
import os
import platform
import resource
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from scprism.types import Prism, RefPhi

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_GBM_DIR = REPO_ROOT / "tests" / "data" / "gbm"
GENERATED_GBM_DIR = REPO_ROOT / "tests" / "generated" / "gbm"


def _sanitize_json(obj: Any) -> Any:
    """Convert numpy scalars/arrays and non-finite floats into strict JSON types."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _sanitize_json(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(_sanitize_json(payload), indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _cpu_model() -> str:
    if sys.platform.startswith("linux"):
        cpuinfo = Path("/proc/cpuinfo")
        if cpuinfo.exists():
            for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    elif sys.platform == "darwin":
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True, timeout=2
            ).strip()
            if out:
                return out
        except Exception:
            pass
    return platform.processor() or platform.machine()


def _ram_gb() -> float | None:
    if sys.platform.startswith("linux"):
        meminfo = Path("/proc/meminfo")
        if meminfo.exists():
            for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return round(kb / (1024 * 1024), 2)
    elif sys.platform == "darwin":
        try:
            b = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=2))
            return round(b / (1024**3), 2)
        except Exception:
            pass
    return None


def _git_info() -> tuple[str | None, bool | None]:
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, text=True, timeout=3
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], cwd=REPO_ROOT, text=True, timeout=3
            ).strip()
        )
        return sha, dirty
    except Exception:
        return None, None


def collect_system_metadata(*, probe_torch: bool = True) -> dict[str, Any]:
    """Collect reproducible hardware and software metadata."""
    import numba
    import scipy

    git_sha, git_dirty = _git_info()
    try:
        layer = str(numba.threading_layer())
    except Exception:
        layer = "uninitialized"

    meta: dict[str, Any] = {
        "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "hostname": socket.gethostname(),
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "python_version": platform.python_version(),
        "cpu_model": _cpu_model(),
        "cpu_count_logical": os.cpu_count() or 1,
        "ram_gb": _ram_gb(),
        "git_sha": git_sha,
        "git_dirty": git_dirty,
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "numba_version": numba.__version__,
        "numba_threading_layer": layer,
        "torch_version": None,
        "triton_version": None,
        "cuda_available": False,
        "cuda_version": None,
        "gpu_name": None,
        "gpu_cc": None,
        "gpu_vram_gb": None,
        "mps_available": False,
    }
    if probe_torch:
        try:
            import torch

            meta["torch_version"] = torch.__version__
            meta["cuda_version"] = getattr(torch.version, "cuda", None)
            if torch.cuda.is_available():
                meta["cuda_available"] = True
                props = torch.cuda.get_device_properties(0)
                meta["gpu_name"] = props.name
                meta["gpu_cc"] = f"{props.major}.{props.minor}"
                meta["gpu_vram_gb"] = round(props.total_memory / (1024**3), 2)
            mps_backend = getattr(torch.backends, "mps", None)
            meta["mps_available"] = bool(mps_backend is not None and mps_backend.is_available())
        except Exception:
            pass
        try:
            import triton

            meta["triton_version"] = triton.__version__
        except Exception:
            pass
    return meta


def peak_rss_mb() -> float:
    """Process high-water mark RSS in MiB (ru_maxrss)."""
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(ru) / (1024.0 * 1024.0)
    return float(ru) / 1024.0


def current_rss_mb() -> float | None:
    """Current process RSS in MiB on Linux (/proc/self/status VmRSS)."""
    status = Path("/proc/self/status")
    if status.exists():
        for line in status.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("VmRSS:"):
                return float(int(line.split()[1])) / 1024.0
    return None


def sync_device(backend_name: str) -> None:
    if not backend_name.startswith("torch"):
        return
    try:
        import torch

        if "cuda" in backend_name or (backend_name == "torch" and torch.cuda.is_available()):
            if torch.cuda.is_available():
                torch.cuda.synchronize()
        elif "mps" in backend_name or (
            backend_name == "torch"
            and getattr(torch.backends, "mps", None) is not None
            and torch.backends.mps.is_available()
        ):
            torch.mps.synchronize()
    except Exception:
        pass


def reset_gpu_peak(backend_name: str) -> None:
    if not backend_name.startswith("torch"):
        return
    try:
        import torch

        if torch.cuda.is_available() and ("cuda" in backend_name or backend_name == "torch"):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


def peak_gpu_vram_mb(backend_name: str) -> tuple[float | None, float | None]:
    """Return (max_memory_allocated_mb, max_memory_reserved_mb) on CUDA, else (None, None)."""
    if not backend_name.startswith("torch"):
        return None, None
    try:
        import torch

        if torch.cuda.is_available() and ("cuda" in backend_name or backend_name == "torch"):
            torch.cuda.synchronize()
            alloc = float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
            res = float(torch.cuda.max_memory_reserved()) / (1024.0 * 1024.0)
            return round(alloc, 3), round(res, 3)
    except Exception:
        pass
    return None, None


def summarize_times(times: list[float]) -> dict[str, Any]:
    arr = np.asarray(times, dtype=np.float64)
    q25, q75 = np.percentile(arr, [25, 75])
    return {
        "median_s": float(np.median(arr)),
        "mean_s": float(np.mean(arr)),
        "min_s": float(np.min(arr)),
        "max_s": float(np.max(arr)),
        "std_s": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "iqr_s": float(q75 - q25),
        "repeats": int(arr.size),
        "raw_s": [float(t) for t in times],
    }


def accuracy_metrics(pred: np.ndarray, ref: np.ndarray) -> dict[str, float | None]:
    """Compute Pearson r, Spearman rho, RMSE, MAE, median/p99/max abs diff."""
    p = np.asarray(pred, dtype=np.float64).ravel()
    r = np.asarray(ref, dtype=np.float64).ravel()
    mask = np.isfinite(p) & np.isfinite(r)
    if mask.sum() < 2:
        return {
            "pearson_r": None,
            "spearman_rho": None,
            "rmse": None,
            "mae": None,
            "median_abs_diff": None,
            "p99_abs_diff": None,
            "max_abs_diff": None,
        }
    p = p[mask]
    r = r[mask]
    diff = np.abs(p - r)
    pearson_r = float(np.corrcoef(p, r)[0, 1]) if np.std(p) > 0 and np.std(r) > 0 else None
    spearman_rho = (
        float(stats.spearmanr(p, r).statistic) if np.std(p) > 0 and np.std(r) > 0 else None
    )
    return {
        "pearson_r": pearson_r,
        "spearman_rho": spearman_rho,
        "rmse": float(np.sqrt(np.mean((p - r) ** 2))),
        "mae": float(np.mean(diff)),
        "median_abs_diff": float(np.median(diff)),
        "p99_abs_diff": float(np.percentile(diff, 99)),
        "max_abs_diff": float(np.max(diff)),
    }


def load_gbm_fixture(
    data_dir: Path | None = None,
    n_samples: int | None = None,
) -> tuple[Prism, dict[str, pd.DataFrame], dict[str, Any], dict[str, Any]]:
    """Load the committed (or generated) TCGA-GBM fixture and R reference outputs."""
    d = DEFAULT_GBM_DIR if data_dir is None else Path(data_dir)
    mixture_df = pd.read_csv(d / "gbm_mixture.csv.gz", index_col=0)
    if n_samples is not None:
        mixture_df = mixture_df.iloc[:n_samples]
    phi_cs_df = pd.read_csv(d / "gbm_phi_cs.csv.gz", index_col=0)
    phi_ct_df = pd.read_csv(d / "gbm_phi_ct.csv.gz", index_col=0)
    map_df = pd.read_csv(d / "gbm_map.csv.gz")
    key = (d / "gbm_key.txt").read_text(encoding="utf-8").strip()
    pseudo_min = float((d / "gbm_pseudo_min.txt").read_text(encoding="utf-8").strip())
    ctrl_row = pd.read_csv(d / "gbm_ctrl.csv.gz").iloc[0]

    sample_names = tuple(mixture_df.index.astype(str))
    gene_names = tuple(mixture_df.columns.astype(str))
    cs_names = tuple(phi_cs_df.index.astype(str))
    ct_names = tuple(phi_ct_df.index.astype(str))
    map_dict = {
        ct: tuple(map_df.loc[map_df["cell_type"] == ct, "cell_state"].astype(str).tolist())
        for ct in ct_names
    }
    prism = Prism(
        phi_cell_state=RefPhi(
            phi=np.ascontiguousarray(phi_cs_df.loc[:, list(gene_names)].to_numpy(dtype=np.float64)),
            cell_names=cs_names,
            gene_names=gene_names,
            pseudo_min=pseudo_min,
        ),
        phi_cell_type=RefPhi(
            phi=np.ascontiguousarray(phi_ct_df.loc[:, list(gene_names)].to_numpy(dtype=np.float64)),
            cell_names=ct_names,
            gene_names=gene_names,
            pseudo_min=pseudo_min,
        ),
        map=map_dict,
        key=key,
        mixture=np.ascontiguousarray(mixture_df.to_numpy(dtype=np.float64)),
        sample_names=sample_names,
    )

    r_refs: dict[str, pd.DataFrame] = {}
    for ref_key, fname in (
        ("r_bayesprism_theta_ini_ct", "gbm_theta_ini_ct.csv.gz"),
        ("r_bayesprism_theta_final", "gbm_theta_final.csv.gz"),
        ("r_bayesprism_theta_cv_final", "gbm_theta_cv_final.csv.gz"),
        ("r_instaprism_theta_ct", "gbm_theta_instaprism_ct.csv.gz"),
        ("r_instaprism_theta_cs", "gbm_theta_instaprism_cs.csv.gz"),
    ):
        p = d / fname
        if p.exists():
            df = pd.read_csv(p, index_col=0)
            r_refs[ref_key] = df.loc[list(sample_names)]

    gibbs_ctrl = {
        "chain_length": int(ctrl_row["chain_length"]),
        "burn_in": int(ctrl_row["burn_in"]),
        "thinning": int(ctrl_row["thinning"]),
        "seed": int(ctrl_row["seed"]),
        "alpha": float(ctrl_row["alpha"]),
    }
    opt_ctrl = {
        "sigma": float(ctrl_row["sigma"]),
        "optimizer": str(ctrl_row["optimizer"]),
        "max_iter": 500,
    }
    return prism, r_refs, gibbs_ctrl, opt_ctrl


def make_scaled_gbm_prism(
    base_prism: Prism,
    target_n: int,
    *,
    seed: int = 42,
    tumor_mode: bool = True,
) -> Prism:
    """Create a realistic bulk cohort of ``target_n`` samples from TCGA-GBM profiles.

    For ``target_n <= N_base``, takes the first ``target_n`` samples unchanged.
    For ``target_n > N_base``, tiles the real bulk samples and applies mild
    Poisson resampling around each sample's counts so realistic gene-expression
    dynamic range, zero fraction, and library sizes are preserved.
    """
    N_base = base_prism.mixture.shape[0]
    if target_n <= N_base:
        mix = np.ascontiguousarray(base_prism.mixture[:target_n], dtype=np.float64)
        names = base_prism.sample_names[:target_n]
    else:
        rng = np.random.default_rng(seed)
        idx = np.arange(target_n) % N_base
        base_rows = base_prism.mixture[idx]
        # Keep the first N_base rows exact; Poisson-resample tiled rows for realism.
        mix = np.empty_like(base_rows, dtype=np.float64)
        mix[:N_base] = base_prism.mixture
        mix[N_base:] = rng.poisson(np.maximum(base_rows[N_base:], 0.0)).astype(np.float64)
        names = tuple(f"sample-{i + 1}" for i in range(target_n))

    return Prism(
        phi_cell_state=base_prism.phi_cell_state,
        phi_cell_type=base_prism.phi_cell_type,
        map=base_prism.map,
        key=base_prism.key if tumor_mode else None,
        mixture=mix,
        sample_names=names,
    )
