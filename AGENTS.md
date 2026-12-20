# AGENTS.md

This file provides guidance to coding agents when working with code in this repository.

## Project Overview

**scprism** is a Python port of [BayesPrism](https://github.com/Danko-Lab/BayesPrism) (*Nature Cancer*, 2022) with [InstaPrism](https://github.com/humengying0907/InstaPrism) (*Bioinformatics*, 2024) fast deterministic deconvolution and optional PyTorch/Triton GPU acceleration.

An R reference checkout may exist locally under `references/` in some development environments, but `references/` is gitignored and never a runtime dependency.

## Python Module Map

| Module | Purpose |
|---|---|
| `types.py` | Public classes `Prism`, `SCPrism`, `EmbeddingResult`, `NMFControl`, plus `RefPhi`, `RefTumor`, and posterior dataclasses |
| `pp.py` | Public preprocessing namespace (`scprism.pp`: `cleanup_genes`, `select_gene_type`, `get_exp_stat`, `select_marker`) |
| `preprocessing.py` | Validation, normalization, sparse-indicator collapsing, bulk outlier filtering |
| `new_prism.py` | Reference/mixture ingestion (`Prism.from_counts`) and gene-cleanup helpers |
| `run_prism.py` | Main orchestration for initial inference, reference update, and final theta pass (`Prism.run`, `SCPrism.update_theta`, `SCPrism.rebuild_cell_type_z`) |
| `embedding.py` | Tumor embedding EM workflow (`SCPrism.learn_embedding`, `SCPrism.learn_embedding_nmf`) |
| `update_reference.py` | Reference updating logic |
| `joint_post.py` | Posterior utilities such as state-to-type merging |
| `extract.py` | Accessors (`SCPrism.get_fraction`, `SCPrism.get_exp`, `scprism.pp.get_exp_stat`) |
| `optimization/` | MAP/MLE objectives and Numba-accelerated `rcgminu` optimizer |
| `sampler/` | Backend protocol and implementations (`NumpyGibbsBackend`, `TorchGibbsBackend`, `InstaPrismBackend`, `TorchInstaPrismBackend`) |
| `anndata_api.py` | AnnData I/O wrapper layer (`Prism.from_adata`, `SCPrism.to_adata`) |

## Backend Guidance

Sampler backends are swappable through the protocol in `src/scprism/sampler/protocol.py`.

Current backends:

- `NumpyGibbsBackend` (`method="bayesprism"`, `backend="numpy"`)
- `TorchGibbsBackend` (`method="bayesprism"`, `backend="torch"` / `"torch_cpu"` / `"torch_cuda"`)
- `InstaPrismBackend` (`method="instaprism"`, `backend="numpy"`)
- `TorchInstaPrismBackend` (`method="instaprism"`, `backend="torch"` / `"torch_cpu"` / `"torch_cuda"` / `"torch_mps"`)

Important implementation details:

- `TorchGibbsBackend` and `TorchInstaPrismBackend` default to `compile=False`.
- Numba (`numba>=0.58`) is a core dependency used by `optimize_psi` (threaded over cell types), fused SIMD-tiled CPU Gibbs kernels (`sampler/numba_gibbs.py`, default in `NumpyGibbsBackend(use_numba=True)`), `InstaPrismBackend` CSR/tumor/Z kernels, and host-side expected-Z statistics in `sampler/_allocation.py`.
- `InstaPrismBackend` runs dense shared-phi input through a batched two-GEMM fixed point (`sampler/_batched_fixed_point.py`) with BLAS threads capped at `n_jobs` via `threadpoolctl`. CSR input (joint, theta-only, tumor, and conditional passes with worker-local `Z_gt` accumulators) and the dense tumor final pass use per-sample Numba kernels without densifying sparse mixtures.
- `TorchInstaPrismBackend` stops at the exact first converging iteration regardless of `check_every` (`_StopRule`), replays CUDA graphs on NVIDIA CUDA (`_iterate_fixed_point`), and dispatches single-launch persistent Triton fixed-point loops (`sampler/triton_kernels.py`) for tumor-mode and conditional fixed-point passes when `use_triton` is `None`/`True`.
- Gibbs backends support `inference_options={"allocation_sampler": "poisson"}` as an explicit approximate allocation mode across NumPy and Torch; `allocation_sampler="exact"` remains the default. Optional exact BayesPrism Gibbs ELBO (`compute_elbo=True`) is supported across Numba CPU, Triton GPU (FP32 `lgamma` accumulated in FP64), and CUDA-ext kernels. All Gibbs backends also accept optional `theta_init` (validated/normalized via `prepare_theta_init`) for MAP warm-starting; hybrid `compute_cv=True` (in both `Prism.run(method="instaprism", compute_cv=True)` and `learn_embedding(method="fixed_point", compute_cv=True)`) warm-starts from the tightly converged fixed-point MAP (`tol=1e-6, max_iter>=1000`) and defaults to `burn_in=50, chain_length=550, thinning=1` (`HYBRID_CV_DEFAULT_OPTIONS`), whereas full `method="bayesprism"` / `method="gibbs"` keeps uniform $1/K$ initialization for R parity.
- `TorchGibbsBackend` supports direct cell-type-merged `Z` accumulation (`run_all_joint_merged`) on both Triton and eager PyTorch paths, and both `NumpyGibbsBackend` and `TorchGibbsBackend` support streaming cell-type sufficient-statistic accumulation (`run_all_joint_merged_stats`, enabled by `keep_cell_type_z=False` in `Prism.run` / `run_prism`) to avoid materializing `(N, G, C)` on large-cohort Gibbs runs. It uses fused Triton kernels (`sampler/triton_gibbs.py`, with BINV/BTRS + Poisson CDF inversion/PTRS and zero-squeezes) for exact-multinomial and Poisson allocation plus the Gamma/Dirichlet step (joint, merged-type, theta-only, tumor, and conditional chains) by default (`use_triton=None`) on NVIDIA CUDA cc >= 7.0, float32, `compile=False`. ROCm is excluded from automatic dispatch; `control_param["backend_uses_triton"]` records which path ran. Its binomial/Poisson kernels must use `libdevice.log`/`tl.div_rn`/`log1p` (and pure-FP32 Stirling PTRS for Poisson), not approximate `tl.log`/`/`.
- Both `TorchGibbsBackend` and `TorchInstaPrismBackend` also support an optional single-launch warp-parallel CUDA C++ extension (`sampler/cuda_ext.py`, `use_cuda_ext=True`, or auto-selected on `float64` CUDA / non-Triton cc >= 6.0 when `nvcc` is available).
- Mixtures may arrive as `scipy.sparse` and stay sparse through `new_prism`; backends access them via `sampler.protocol`'s `dense_rows`/`ensure_dense`/`as_sorted_csr`.
- Do not add hardware-tuned constants to dispatch decisions; cross-backend choice is always explicit by the caller.
- Final theta-only passes do not produce `Z`; any exported `Z` comes from the initial cell-type posterior.
- AnnData support is optional and must remain a wrapper layer using the `scprism_*` metadata prefix.
- In tumor embedding (`learn_embedding`, `learn_embedding_nmf`), `omega` rows sum to inferred tumor mass, not to one; `method="fixed_point"` (constrained fixed-point E-step) is the default and `method="gibbs"` (alias `"bayesprism"`) runs BayesPrism-equivalent conditional Gibbs MCEM (`"instaprism"` is not accepted).

## Testing & Benchmarks

- Core suite: `uv run pytest`
- GBM R-equivalence tests: `uv run pytest -m slow`
- Full 169-sample equivalence tests (manual): `uv run pytest -m fullequiv`
- Deconvolution benchmark: `uv run python benchmarks/benchmark_backends.py --quick`
- Tumor embedding benchmark: `uv run python benchmarks/benchmark_tumor_embedding.py --quick`
- Server-generated R fixtures live under gitignored `tests/generated/`; never commit them.
