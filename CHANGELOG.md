# Changelog

All notable changes to `scprism` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.5.1] - 2026-12-25

### Fixed

- **Exact log-space Gamma/Dirichlet sampling and conditional ELBO at small `alpha`:**
  - Replaced standard Gamma sampling with exact log-space Marsaglia–Tsang Gamma/Dirichlet normalization across all five Gibbs backends (pure NumPy, Numba CPU, eager PyTorch, Triton CUDA, and CUDA C++), eliminating `float64` underflow when all free components receive zero reads at small Dirichlet `alpha` (e.g., `alpha=1e-8`).
  - Preserved normalized `log(theta)` directly from log-Gamma draws before exponentiation when `compute_elbo=True` in conditional Gibbs mode across all five backends, preventing `exp` underflow from dropping ELBO terms at tiny `alpha` with zero overhead when `compute_elbo=False`.
- **Numerical stability guards and Welford online variance across all backends:**
  - Switched all five Gibbs backends to Welford's online variance recurrence and removed the `1e-12` `theta_mean` clamp bias in PyTorch CV computation.
  - Restored R BayesPrism parity by returning `NaN` for zero-mean free components (`tau > 0`) while keeping `0.0` for fixed components, `tau <= 0`, and positive-mean zero-variance entries across all five Gibbs backends.
  - Guarded `norm_to_one` against all-zero rows and invalid `pseudo_min * G >= 1`, added a fallback to the prior malignant profile in `update_reference` when a tumor receives zero Stage-1 malignant reads, added a zero-overhead log-domain fallback in MAP/MLE softmax and objective evaluation when `pseudo_min == 0`, and made Triton `float32` Poisson rate scaling overflow-safe down to `FLT_MIN`.
- **Paper benchmark & documentation updates:**
  - Updated `benchmarks/paper/` (four-chain dispersed multi-`alpha` warm-start convergence diagnostics in `bench_hybrid_cv.py`, training-fold LDO/LPO filtering in `bench_gtex_cohort.py` and `bench_brca_cohort.py`, real-atlas CSR subsampling with separated bulk/reference gene labels in `bench_scaling.py`).
  - Aligned warm-start and hybrid-mode documentation in `README.md`, `docs/inference_methods.md`, `docs/api_reference.md`, `run_prism.py`, and `embedding.py`, and added comprehensive edge-case tests in `tests/test_numerical_guards.py`.

## [0.5.0] - 2026-12-20

### Added

- **Streaming cell-type sufficient-statistic accumulation for Gibbs sampling (`keep_cell_type_z=False`):**
  - Added `keep_cell_type_z: bool = True` to `Prism.run()` and `run_prism()` (recorded in `control_param["keep_cell_type_z"]`). When set to `False` under `method="bayesprism"`, Stage-1 Gibbs streams cell-type allocations directly into `Z_gt` `(G, C)` (plus `Z_ng_mal` `(N, G)` in tumor mode) without materializing the `(N, G, C)` tensor in host RAM or GPU VRAM.
  - Implemented `run_all_joint_merged_stats` across `NumpyGibbsBackend` (fused Numba CPU kernels and pure-NumPy fallback) and `TorchGibbsBackend` (extended Triton `RETAIN_MODE == 2` with `MAP_TYPES` + optional `SAVE_MAL`, CUDA C++ extension `z_gt_only` + `col_map`, and chunked eager PyTorch), yielding identical Stage-2 `reference_update`, Stage-3 `theta` / `theta_cv`, and downstream `update_theta()` / `learn_embedding()` outputs.
  - On the 4,288-sample GTEx v8 cohort (`16,495` genes, `114` states, `44` cell types), `keep_cell_type_z=False` reduces Stage-1 Gibbs host allocation from **24.9 GB to 5.8 MB**, enabling full BayesPrism CUDA Gibbs on all 4,288 samples in **171.8 s** at **311 MB** peak VRAM.
- **Reproducible population-scale & oncology real-cohort benchmarks (`benchmarks/paper/`):**
  - Added `fetch_real_cohorts.py` (open-access downloader + SHA-256 manifest verifier), `bench_gtex_cohort.py` (B7: Eraslan et al. 2022 209,126-nucleus snRNA-seq sparse collapse + 4,288 GTEx v8 bulk samples, organ-signature AUROC, 4-fold leave-donor-out pseudobulks, and full-cohort 4,288-sample BayesPrism CUDA Gibbs parity), and `bench_brca_cohort.py` (B8: Wu et al. 2021 100,064-cell scRNA-seq sparse collapse + 1,095 PAM50-labeled TCGA-BRCA primary tumors and 113 matched normals, PanCanAtlas DNA ABSOLUTE purity validation, 5-fold leave-patient-out pseudobulks, and 20-cycle tumor-program embedding).

## [0.4.0] - 2026-12-18

MAP warm-starting for hybrid Gibbs uncertainty estimation and its 100,000-iteration convergence validation were developed from the theoretical insight and benchmark design suggested by [@tinyi](https://github.com/tinyi) and [@wnattt](https://github.com/wnattt).

### Added

- **MAP warm-starting (`theta_init`) for Gibbs sampling across all backends:**
  - Added optional `theta_init` initialization (validated and normalized via `prepare_theta_init`) across `NumpyGibbsBackend` (Numba and pure-NumPy), `TorchGibbsBackend` (Triton GPU, eager PyTorch CPU/CUDA, and optional CUDA C++ extension in FP32/FP64) for all Gibbs modes (joint, merged-type, theta-only, tumor-mode, and conditional embedding).
  - Hybrid `compute_cv=True` in both `Prism.run(method="instaprism", compute_cv=True)` and `SCPrism.learn_embedding(method="fixed_point", compute_cv=True)` now warm-starts the post-convergence Gibbs chain directly at the tightly converged fixed-point MAP estimate (`tol=1e-6, max_iter>=1000`) on the updated reference (`psi`) or converged tumor programs (`eta`), eliminating uniform-start burn-in and recording `control_param["cv_warm_start"] = True`.
  - Default hybrid `compute_cv=True` Gibbs schedule updated to `burn_in=50, chain_length=550, thinning=1` (500 consecutive post-burn-in draws), matching standard 1,000-iteration uniform-start BayesPrism CV accuracy vs. 100,000-iteration ground truth across all 169 TCGA-GBM tumors while cutting hybrid wall time to **0.50 s** GPU / **23.7 s** CPU (13.1–13.5× faster than full Gibbs) for deconvolution and **1.35 s** GPU / **43.1 s** CPU (22.0× faster than 20-cycle GPU Gibbs) for embedding. Callers wanting ~27–28% tighter CVs at standard 1,000-iteration runtime can pass `cv_inference_options={"chain_length": 1000}` (keeping `burn_in=50, thinning=1`). Full `method="bayesprism"` / `method="gibbs"` retains uniform $1/K$ initialization for strict R parity.
  - Extended `benchmarks/paper/bench_hybrid_cv.py` (B6) with 100,000-iteration ground-truth burn-in and CV convergence curves (`map_warmstart_convergence`) and Option B (`L=1000`) measurements.

## [0.3.0] - 2026-12-16

Several of the GPU, sparse-CSR, and Gibbs optimizations in this release were inspired by [`rec3141/scprism-rs`](https://github.com/rec3141/scprism-rs) by [@rec3141](https://github.com/rec3141).

### Added

- **Optional single-launch warp-parallel CUDA C++ extension (`src/scprism/sampler/cuda_ext.py`, `src/scprism/sampler/cuda_ext/scprism_cuda_kernels.cu`):**
  - Provides warp-parallel single-launch CUDA kernels for exact/Poisson Gibbs sampling (joint, merged-type, theta-only, tumor-mode, and conditional embedding) and InstaPrism fixed-point inference (shared, tumor-mode, and conditional) in both `float32` and `float64` on NVIDIA GPUs (compute capability >= 6.0).
  - Supports JIT compilation via `torch.utils.cpp_extension` with a zero-ninja `nvcc --shared` + `ctypes` fallback. Opt-in via `use_cuda_ext=True` on `TorchGibbsBackend` / `TorchInstaPrismBackend`, or auto-dispatched when `use_cuda_ext=None` in `float64` CUDA mode or when Triton is unavailable.
- **Optional exact BayesPrism Gibbs ELBO (`compute_elbo=True`):**
  - Added exact BayesPrism conditional-EM ELBO evaluation inside Numba CPU (`numba_gibbs.py`), fused Triton GPU (`triton_gibbs.py`, computing per-gene `lgamma` in FP32 with FP64 accumulation to avoid consumer GeForce FP64 stalls), and CUDA-extension Gibbs kernels.

### Changed

- **Python version support (`3.11–3.15`):** Dropped support for end-of-life Python 3.10 (`requires-python = ">=3.11"`) and added Python 3.15 support and CI coverage, aligning with SPEC 0 and current scientific Python / scverse releases. Users on Python 3.10 can continue installing `scprism==0.2.0`.
- **Fused persistent Triton fixed-point loops (`src/scprism/sampler/triton_kernels.py`):**
  - Fused tumor-mode final theta and conditional tumor-embedding E-steps into single-launch persistent Triton kernels (pipelined without per-tile max branches when `tol == 0`).
  - On TCGA-GBM (`N=169, G=16,145, K=73, C=6`), cuts CUDA InstaPrism end-to-end deconvolution from **0.092 s to 0.067 s** (`final_theta` 25.6 ms → 8.0 ms; **517× faster** than R InstaPrism), 5,000-tumor cohort scaling from **0.93 s to 0.87 s**, and 20-cycle CUDA fixed-point tumor-program embedding from **0.65 s to 0.46 s** (**71× faster** than 20-cycle GPU Gibbs MCEM; E-step 332 ms → 126 ms).
- **Faster Triton GPU Gibbs sampling (`src/scprism/sampler/triton_gibbs.py`):**
  - Replaced geometric binomial inversion with exact BINV + Bernoulli zero-squeeze and added Poisson CDF inversion + zero-squeeze inside the fused Triton allocation kernel.
  - On TCGA-GBM, cuts exact GPU Gibbs deconvolution from **8.06 s to 7.10 s** (**517× faster** than 8-core R BayesPrism), 5,000-tumor scaling from **4.0 min to 3.48 min**, and 20-cycle GPU Gibbs embedding from **35.9 s to 32.9 s** (even with exact ELBO enabled on every cycle), and speeds up hybrid `compute_cv=True` GPU deconvolution (**0.92 s**) and embedding (**2.10 s**).
- **Zero-densification sparse CSR paths & worker-local `Z_gt` accumulators (`instaprism_backend.py`, `_allocation.py`, `numpy_backend.py`):**
  - Extended `InstaPrismBackend` with native zero-densification Numba CSR kernels for `run_all_joint`, `run_all_theta_only_tumor`, `run_all_joint_conditional`, and `run_all_joint_conditional_stats`, using worker-local `(n_workers, G, K)` accumulators so sparse mixtures stay sparse end-to-end.
- **Non-Triton `TorchGibbsBackend.run_all_joint_merged` (`torch_backend.py`, `_torch_gibbs_kernels.py`):**
  - Supported direct cell-type-merged `Z` accumulation on eager PyTorch CPU/CUDA/ROCm Gibbs paths, avoiding `(N, G, K_state)` materialization when `keep_cell_state_z=False`.

### Fixed

- `TorchInstaPrismBackend(use_triton=None)` now auto-enables Triton consistently with `TorchGibbsBackend` rather than treating `None` as falsy.

## [0.2.0] - 2026-12-12

### Added

- **Fused SIMD-tiled Numba CPU Gibbs sampler (`src/scprism/sampler/numba_gibbs.py`):**
  - Default CPU Gibbs backend (`NumpyGibbsBackend(use_numba=True)`, with `use_numba=False` retaining the pure-NumPy reference path) covering all five Gibbs modes: full joint (`run_all_joint`), direct cell-type merged joint (`run_all_joint_merged`), shared-reference theta-only (`run_all_theta_only`), per-patient tumor-mode theta-only (`run_all_theta_only_tumor`), and conditional tumor-embedding Gibbs (`run_all_joint_conditional` and `run_all_joint_conditional_stats`).
  - Streams native `(K, G)` references in `B = 64` unit-stride tiles with `error_model="numpy"` and architecture-independent LLVM IR (`llvm.cttz`, bitcasts, zero-multiply lane-parallel Xoshiro256++ PRNG), auto-vectorizing cleanly across AVX-512, AVX2, AVX1, SSE2, and ARM64 NEON.
  - Uses exact Bernoulli/exponential zero-squeezes (`V > n * p` / `V > lam`), branchless 64-bit bitmasks, vectorized BTRS/PTRS first-attempt fast and slow acceptance tests with inlined `log` and Stirling tails, and per-sample deterministic seeding (bitwise reproducible across `n_jobs` and sparse CSR row chunks).
  - Eliminates the `(N, G, K_state)` intermediate block during initial inference (`keep_cell_state_z=False`) and uses `O(n_workers * K * G)` accumulators for conditional embedding statistics.
  - On full TCGA-GBM (`N=169, G=16,145, K=73, C=6`, 8 CPU threads), runs exact CPU Gibbs in **320.2 s (5.34 min)** (**11.5× faster** than 8-core R BayesPrism at 3,669.9 s; `r = 1.00000`, `max|Δ| = 2.19e-4`) and Poisson CPU Gibbs in **185.0 s (3.08 min)** (**19.8× faster**; `r = 1.00000`, `max|Δ| = 2.64e-4`), cutting peak host RSS **>6×** from 4.78 GB (parent R process excluding 8 workers) to 758 MB.
- **Hybrid fixed-point + final Gibbs uncertainty shortcut (`Prism.run(..., method="instaprism", compute_cv=True)`):**
  - Added `compute_cv: bool = False` (and optional `cv_inference_options`) to `Prism.run()` / `run_prism()`, mirroring `learn_embedding(..., compute_cv=True)`. When enabled with `method="instaprism"`, Stages 1–2 run fast deterministic InstaPrism inference and reference updating while Stage 3 switches directly to a single BayesPrism Gibbs pass to emit final posterior `theta_cv` (matched-seed GPU `ρ = 0.9996`, median ratio `1.001` vs. full GPU Gibbs; `ρ = 0.994` vs. R BayesPrism on TCGA-GBM, running in 1.04 s on GPU / 43.1 s on 8-thread CPU — 7.4–7.7× faster than full BayesPrism).
- **Benchmark harness:** Added `benchmarks/paper/bench_hybrid_cv.py` (B6, wired into `run_all.sh`), extended B2 cohort scaling for GPU BayesPrism to `N = 5,000` (`N = 50–5,000`), and added per-repeat garbage collection and `VmRSS` / `VmHWM` memory snapshots to `benchmarks/paper/bench_r_gbm.R`.

### Changed

- **Tumor-program embedding defaults, method naming & `omega_cv` (`learn_embedding`, `learn_embedding_nmf`, `EmbeddingResult`):**
  - Renamed embedding E-step methods to `method="fixed_point"` (our deterministic constrained fixed-point E-step, now the **default** even on `SCPrism` results produced with BayesPrism Gibbs) and `method="gibbs"` (accepting `"bayesprism"` as an alias for BayesPrism-equivalent Monte Carlo EM).
  - Removed `method="instaprism"` on `learn_embedding()` / `learn_embedding_nmf()` since InstaPrism does not implement tumor-program embedding.
  - Exposed posterior coefficients of variation on `EmbeddingResult.omega_cv` (exported to `adata.obsm["scprism_embedding_omega_cv"]` in `to_adata()`): automatically populated for `method="gibbs"`, and opt-in via `compute_cv=True` (with optional `cv_inference_options`) for `method="fixed_point"`, running a single post-convergence conditional Gibbs pass on the converged programs (matched-seed GPU `ρ = 0.999`, median ratio `0.998` vs. 20-cycle Gibbs MCEM on TCGA-GBM; 2.44 s vs. 35.8 s, 14.7× faster on GPU).
  - When `backend=None`, `learn_embedding()` and `SCPrism.update_theta()` inherit the compatible compute `backend` from the `SCPrism` result without leaking method-specific `inference_options` across fixed-point and Gibbs calls (enabling hybrid workflows such as `prism.run(method="instaprism").update_theta(method="bayesprism")`).

## [0.1.1] - 2026-12-10

### Changed

- **Accelerated MAP/MLE reference updating and tumor-embedding M-steps (~2× faster):**
  - Added a branchless LLVM `nnan nsz` select intrinsic (`_fast_max_f64`) so Pass 1 max-plus-dot reductions in MAP and MLE emit SIMD `vmaxpd` instead of falling back to scalar loops.
  - Extracted shared SIMD and CG kernels into `src/scprism/optimization/_kernels.py`, replacing duplicated nested Horner `exp` blocks with an inlined degree-12 Estrin Cody–Waite `exp` helper (`_exp_nonpos_f64`) and named mathematical constants, and removed three unused legacy Numba helpers from `map_optim.py`.
  - Replaced per-iteration buffer copies in `_rcgminu_map_nb` and `_rcgminu_mle_nb` with zero-copy pointer swaps.
  - Replaced the strided `phi[t, i]` inner loops in `_mle_eval_with_exp_nb` and `_mle_grad_and_dots_nb` with BLAS `dgemv` (`phi @ exp_out`, `w_t @ phi`) bounded by `n_jobs` via `threadpoolctl`.
  - Accelerated generic `rcgminu()` vector operations with fused Numba helpers (`_cg_dots_nb`, `_update_dir_nb`, `_step_and_changed_nb`) and zero-copy buffer swaps while preserving the arbitrary Python callable interface.
  - On TCGA-GBM (`N=169, G=16,145`), cuts multi-threaded reference updates from ~40 ms to ~19–20 ms (bringing CUDA InstaPrism end-to-end deconvolution under 100 ms at 92 ms) and speeds up 20-cycle CUDA InstaPrism tumor-program embedding from 1.07 s to 0.65 s.
- **Notebooks:** Updated the Colab tutorials under `notebooks/` to install `scprism` directly from PyPI.

## [0.1.0] - 2026-12-09

Initial public release of `scprism`.

### Added

- **Class-based public API & `scprism.pp`:**
  - `Prism` (`Prism.from_counts()`, `Prism.from_adata()`, `prism.run()`) and `SCPrism` (`res.update_theta()`, `res.get_fraction()`, `res.get_exp()`, `res.rebuild_cell_type_z()`, `res.learn_embedding()`, `res.learn_embedding_nmf()`, `res.to_adata()`), plus `EmbeddingResult` and `NMFControl`.
  - Preprocessing namespace `scprism.pp` (`cleanup_genes()`, `select_gene_type()`, `get_exp_stat()`, `select_marker()`), with vendored GENCODE v22 and human/mouse gene-group tables (`src/scprism/data/`) and optional custom gene-list/category overrides.
- **Tumor-program embedding:** `SCPrism.learn_embedding()` and `SCPrism.learn_embedding_nmf()` implementing conditional-EM malignant gene-program learning with `scikit-learn` NMF initialization.
- **BayesPrism Gibbs backends (`method="bayesprism"`):**
  - `NumpyGibbsBackend` (`backend="numpy"`) with exact-multinomial (`allocation_sampler="exact"`) and independent-Poisson (`allocation_sampler="poisson"`) modes.
  - `TorchGibbsBackend` (`backend="torch"`, `"torch_cpu"`, `"torch_cuda"`) with automatic fused Triton CUDA kernels (`triton_gibbs_z` + `triton_dirichlet_step`) on NVIDIA Volta+ (compute capability >= 7.0, `float32`, `compile=False`) for both exact-multinomial and Poisson allocation plus the Gamma/Dirichlet update, skipping `(N, G, K_state)` materialization when `keep_cell_state_z=False`.
- **InstaPrism deterministic fixed-point backends (`method="instaprism"`):**
  - `InstaPrismBackend` (`backend="numpy"`) using batched BLAS two-GEMM updates on dense shared references (with BLAS thread capping via `threadpoolctl`) and compacted Numba kernels for sparse CSR mixtures, tumor final passes, and on-demand `Z` reconstruction.
  - `TorchInstaPrismBackend` (`backend="torch"`, `"torch_cpu"`, `"torch_cuda"`, `"torch_mps"`) with CUDA-graphed fixed-point blocks, exact first-iteration convergence stopping, factored two-GEMM sufficient statistics, factored Triton tumor passes (`triton_fused_z_tumor` for `N >= 500`), and Apple Silicon MPS support.
- **Fast reference updating & sparse ingestion:**
  - Multi-threaded Numba Dai–Yuan conjugate gradient (`rcgminu`) MAP/MLE reference optimization with branchless Cody–Waite SIMD `exp` and automatic `workqueue` threading-layer pinning when PyTorch is installed.
  - Zero-copy single-pass Numba CSR collapse in `Prism.from_counts()` and sparse CSR Welch *t*-statistics via Welford/Chan updates in `scprism.pp.get_exp_stat()`.
- **Direct scverse / `AnnData` I/O:** `Prism.from_adata()` and `SCPrism.to_adata()` using the `scprism_` metadata prefix without requiring `anndata` or `scanpy` as package dependencies.
- **Validation & benchmarks:** Unit, workflow, Torch/Triton, and R BayesPrism / R InstaPrism equivalence suites (`tests/`), plus the portable benchmark suite under `benchmarks/paper/` (B1–B5 and companion R harness) and Colab tutorials under `notebooks/`.
- **Packaging & licensing:** `hatchling` (PEP 639) build backend supporting Python 3.10–3.14, licensed under `GPL-3.0-or-later` (`LICENSE` and third-party attributions in `NOTICE`).

[0.5.1]: https://github.com/adamyhe/scprism/compare/v0.5.0...v0.5.1
[0.5.0]: https://github.com/adamyhe/scprism/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/adamyhe/scprism/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/adamyhe/scprism/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/adamyhe/scprism/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/adamyhe/scprism/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/adamyhe/scprism/releases/tag/v0.1.0
