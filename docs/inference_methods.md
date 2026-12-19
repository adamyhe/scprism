# Inference methods

[Documentation index](README.md) | [Public API](api_reference.md) |
[Testing and benchmarking](testing_and_benchmarking.md)

scprism unifies **BayesPrism** stochastic Gibbs sampling and **InstaPrism**
deterministic fixed-point estimation across Numba CPU and PyTorch/Triton GPU
backends, and extends deterministic fixed-point inference to **conditional-EM
tumor-program embedding** and **hybrid fixed-point + conditional Gibbs
uncertainty estimation (`compute_cv=True`)**.

- **BayesPrism (`method="bayesprism"`)**: samples latent allocations and
  posterior fractions via a Dirichlet-multinomial Gibbs chain (exact
  multinomial or optional independent-Poisson allocation approximation).
- **InstaPrism (`method="instaprism"`)**: deterministic fixed-point fraction
  updates matching the R InstaPrism algorithm to ~2.7e-14 on CPU float64.
- **Hybrid deconvolution (`method="instaprism", compute_cv=True`)**: runs fast
  deterministic InstaPrism for Stages 1–2 (initial inference + MAP/MLE
  reference update), then runs a single BayesPrism Gibbs pass in Stage 3 to
  emit final posterior coefficients of variation (`theta_cv`).
- **Constrained fixed-point tumor embedding (`learn_embedding(method="fixed_point")`)**:
  default deterministic E-step for conditional-EM malignant program learning,
  matching 20-cycle Gibbs Monte Carlo EM (`r = 0.9999`) ~71× faster on GPU,
  with optional `compute_cv=True` to emit `omega_cv` via a single
  post-convergence conditional Gibbs pass.

In practice, InstaPrism produces cell proportion estimates very close to
scprism Gibbs and R BayesPrism while substantially reducing runtime. Its main
differences from full Gibbs are how `Z` is formed and that `theta_cv` is
NaN-filled unless `compute_cv=True` is enabled.

## Method configurations

| Task / mode | Backends | Update style | Main option |
| --- | --- | --- | --- |
| Deconvolution: `method="bayesprism"` | `"numpy"`, `"torch"`, `"torch_cpu"`, `"torch_cuda"` | Full Gibbs sampling | `allocation_sampler="exact"` or `"poisson"` |
| Deconvolution: `method="instaprism"` | `"numpy"`, `"torch"`, `"torch_cpu"`, `"torch_cuda"`, `"torch_mps"` | Deterministic fixed point | `max_iter=max(100, 2*K)` by default |
| Deconvolution: `method="instaprism", compute_cv=True` | `"numpy"`, `"torch"`, `"torch_cpu"`, `"torch_cuda"` (`"torch_mps"` uses CPU Gibbs for Stage 3) | Fixed-point Stages 1–2 + Gibbs Stage 3 | `cv_inference_options` (optional Gibbs dict) |
| Tumor embedding: `method="fixed_point"` (default) | `"numpy"`, `"torch"`, `"torch_cpu"`, `"torch_cuda"`, `"torch_mps"` | Constrained fixed-point E-step + MAP M-step | `compute_cv=True` for post-convergence Gibbs `omega_cv` |
| Tumor embedding: `method="gibbs"` (alias `"bayesprism"`) | `"numpy"`, `"torch"`, `"torch_cpu"`, `"torch_cuda"` | Conditional Gibbs MCEM + MAP M-step | Always populates `omega_cv` |

## Which mode should I choose?

- **Laptops, Colab CPU, or rapid exploration (point estimates):**
  `prism.run(method="instaprism", backend="numpy", n_jobs=...)` and
  `res.learn_embedding(method="fixed_point")` (the default). Completes 169
  TCGA-GBM tumors in <1 s (deconvolution) and ~3–4 s (20-cycle embedding) on
  8 CPU threads.
- **Fast fractions + posterior uncertainty (`theta_cv` / `omega_cv`):**
  Pass `compute_cv=True` on `prism.run(method="instaprism", compute_cv=True)`
  and `res.learn_embedding(method="fixed_point", compute_cv=True)`. Warm-starting
  the final Gibbs chain at the converged fixed-point MAP estimate eliminates
  uniform-start burn-in (`burn_in=50, chain_length=550, thinning=1` by
  default), running 13–22× faster than full Gibbs (~0.50 s deconvolution and
  ~1.35 s 20-cycle embedding on a single GPU; ~23.7 s and ~43.1 s on 8 CPU
  threads) while matching full Gibbs posterior CVs (`ρ = 0.987–0.994`). Pass
  `cv_inference_options={"chain_length": 1000}` for ~27–28% tighter CVs at the
  same runtime as a standard 1,000-iteration Gibbs pass.
- **Exact R BayesPrism parity or cell-state posterior distributions:**
  Use full `method="bayesprism"` with `allocation_sampler="exact"` (and
  `method="gibbs"` for embedding). On NVIDIA CUDA GPUs, fused Triton kernels
  finish full 169-sample TCGA-GBM deconvolution in ~7.1 s; on CPU, fused Numba
  kernels finish in ~5.3 min (11.5× faster than 8-core R BayesPrism).
- **Faster full Gibbs when ~4% CV inflation is acceptable:**
  Pass `inference_options={"allocation_sampler": "poisson"}` for a 1.3–1.7×
  speedup over exact multinomial sampling across CPU and GPU.

Exact NumPy example:

```python
result = prism.run(
    method="bayesprism",
    backend="numpy",
    inference_options=dict(
        chain_length=1000,
        burn_in=500,
        thinning=2,
        seed=123,
        allocation_sampler="exact",
    ),
)
```

InstaPrism accepts only `max_iter`, `tol`, and `alpha` (plus `chunk_size` on
Torch backends). Gibbs-only fields such as `burn_in`, `thinning`, `seed`, and
`allocation_sampler` are rejected rather than ignored.

The `backend="numpy"` InstaPrism implementation uses a batched BLAS two-GEMM
fixed point on dense input and Numba CSR kernels on sparse input (Numba is a
core dependency). The `backend="torch"` implementations batch samples on Torch
tensors and choose CUDA (including ROCm) when available, then Apple GPUs via
MPS (for InstaPrism), otherwise CPU. Use `backend="torch_cpu"`,
`backend="torch_cuda"`, or `backend="torch_mps"` to request a specific Torch
device explicitly.

### GPU vendor support

- **NVIDIA CUDA**: supported by both `"bayesprism"` and `"instaprism"` via
  `backend="torch"` / `"torch_cuda"`.
  - `TorchGibbsBackend` automatically uses fused Triton kernels for both
    exact-multinomial and Poisson allocation (BINV/BTRS and CDF-inversion/PTRS
    with Bernoulli/exponential zero-squeezes and optional exact ELBO) plus the
    Gamma/Dirichlet update on NVIDIA CUDA compute capability >= 7.0 in
    `float32` (`compile=False`), giving ~26x faster exact Gibbs and ~8x faster
    Poisson Gibbs than eager PyTorch with ~6x less GPU VRAM while avoiding
    `(N, G, K)` allocation tensors. Non-Triton PyTorch Gibbs paths also support
    direct cell-type-merged `Z` accumulation when `keep_cell_state_z=False`.
  - `TorchInstaPrismBackend` uses CUDA graphs for shared-reference fixed-point
    blocks and single-launch persistent Triton fixed-point kernels for
    tumor-mode final passes and conditional tumor-program embedding so no
    `(N, C, G)` reference tensor is materialized.
  - Both Torch GPU backends also include an optional single-launch warp-parallel
    CUDA C++ extension (`use_cuda_ext=True`, or auto-selected for `float64`
    CUDA or non-Triton NVIDIA GPUs with compute capability >= 6.0 when `nvcc`
    is available).
- **AMD ROCm**: PyTorch's ROCm builds reuse the `torch.cuda` API, so
  `backend="torch"` / `"torch_cuda"` targets AMD GPUs transparently when a ROCm
  build of `torch` is installed (untested on ROCm hardware in this project;
  automatic Triton Gibbs dispatch is disabled on ROCm unless explicitly
  requested with `use_triton=True`).
- **Apple MPS**: supported by `"instaprism"` via `backend="torch_mps"` (or
  auto-detected by plain `backend="torch"` when no CUDA/ROCm device is
  present), using `float32`. `"bayesprism"` does **not** support MPS because
  `torch.poisson`, `torch.binomial`, and `torch._standard_gamma` lack MPS
  kernels in current PyTorch releases; `TorchGibbsBackend(device="mps")` raises
  a clear `ValueError`.

## Shared notation

For sample `n`, gene `g`, and cell type or state `k`:

```text
X_ng      observed bulk count
Phi_kg    reference expression probability
theta_nk  sample fraction
Z_ngk     latent count assigned to component k
```

Both methods use allocation probabilities of the same form:

```text
pi_ngk = theta_nk * Phi_kg / sum_j (theta_nj * Phi_jg)
```

## Exact Gibbs

Exact Gibbs is the BayesPrism-compatible reference path. It treats the latent
allocations for each observed gene count as constrained multinomial draws:

```text
Z_ng. | X_ng, theta_n, Phi ~ Multinomial(X_ng, pi_ng.)
```

This preserves the per-gene count constraint exactly:

```text
sum_k Z_ngk = X_ng
```

After drawing `Z`, Gibbs samples `theta` from the conjugate Dirichlet posterior:

```text
theta_n. | Z_n.. ~ Dirichlet(alpha + sum_g Z_ng.)
```

scprism's CPU Gibbs backend (`NumpyGibbsBackend`) dispatches exact-multinomial
and independent-Poisson sampling by default to fused, SIMD-tiled Numba kernels
(`use_numba=True`) parallelized across samples with deterministic per-sample
seeding, portable LLVM vectorization across x86 and ARM CPUs, and zero
`(N, G, K_state)` materialization when `keep_cell_state_z=False` (~11.5–19.8×
faster than 8-core R BayesPrism on CPU). `TorchGibbsBackend` targets the same
posterior in batched tensor operations (using fused Triton kernels by default
on NVIDIA Volta+ GPUs in `float32`, ~517–577× faster than R BayesPrism).

## Poisson Gibbs

The `allocation_sampler="poisson"` option is a stochastic approximation inside
the Gibbs framework. Instead of drawing constrained multinomial allocations, it
draws independent Poisson allocations:

```text
Z_ngk ~ Poisson(X_ng * pi_ngk)
```

This relaxes the exact per-gene constraint (`sum_k Z_ngk = X_ng` holds in
expectation rather than per draw) while still running a full Gibbs chain. It
runs ~1.7× faster on CPU (Numba) and ~1.3× faster on Volta+ NVIDIA GPUs (fused
Triton Knuth + cancellation-free `float32` Stirling PTRS kernel) at the cost of
an expected ~4% inflation in posterior `theta_cv`.

## InstaPrism

The InstaPrism method is a deterministic fixed-point estimator ported to match
the [R InstaPrism package](https://github.com/humengying0907/InstaPrism)
(verified against real R output to `max|Δ| = 2.7e-14` on CPU float64 — see
`tests/test_instaprism_equivalence.py`). It uses current fraction estimates
directly in the allocation update:

```text
pi_ngk proportional to theta_nk * Phi_kg
```

`Phi` here is `phi + offset`, where `offset` is the smallest positive value
already present in `phi` — matching R's reference-normalization step exactly.
Theta accumulation each iteration is `theta_nk <- sum_g E[Z_ngk]` with no
additive pseudocount (`alpha` is accepted in `inference_options` for API
consistency but has no effect on InstaPrism's output).

scprism computes expected `Z` statistics on demand for the BayesPrism workflow,
and fills `theta_cv` with NaN unless `compute_cv=True` is requested.

## Constrained fixed-point tumor-program embedding

In BayesPrism, learning `K_prog` shared malignant gene programs `(eta, omega)`
via conditional EM runs a full conditional Gibbs Markov chain inside every EM
E-step, whereas R InstaPrism does not implement tumor-program embedding.
Because the MAP M-step depends only on expected malignant sufficient statistics
`Z_gp`, `scprism` introduces a deterministic constrained fixed-point E-step as
the default solver (`res.learn_embedding(method="fixed_point")`).

Holding inferred non-malignant fractions `theta_env` and updated non-malignant
profiles `psi_env` fixed, each tumor's residual malignant mass
`tau_n = 1 - sum_e theta_{ne}` is redistributed across programs
`eta in R_+^{K_prog x G}` by iterating:

```text
d_ng      = sum_{p=1}^{K_prog} omega_np * eta_pg + sum_e theta_ne * psi_eg
Z_hat_np  = omega_np * sum_g (X_ng * eta_pg / d_ng)
omega_np <- tau_n * Z_hat_np / sum_{p'=1}^{K_prog} Z_hat_np'
```

These iterations execute as batched matrix products on CPU and CUDA-graphed
iterations on GPU. At convergence, expected malignant sufficient statistics are
accumulated directly via a single factored matrix product without materializing
an `(N, G, K_prog)` tensor:

```text
Z_gp = eta_pg * sum_{n=1}^N (omega_np * X_ng / d_ng)
```

`Z_gp` is passed to the exact same multi-threaded Numba Dai–Yuan MAP M-step as
BayesPrism's Monte Carlo EM Gibbs E-step (`method="gibbs"`). On 20-cycle
TCGA-GBM embedding (`K_prog=5`, `N=169`), `method="fixed_point"` matches
20-cycle exact Gibbs MCEM to `r = 0.99992` on program weights `omega` and
`r = 0.99989` on log-profiles `log(1 + 1e6 * eta)` while running ~71× faster on
GPU (0.46 s vs. 32.9 s) and finishing in ~3.6 s on 8 CPU threads.

## Hybrid fixed-point inference with conditional Gibbs uncertainty (`compute_cv=True`)

Both final cell-type uncertainty (`theta_cv`) and tumor-program weight
uncertainty (`omega_cv`) are empirical-Bayes conditional posteriors evaluated
at fixed MAP/MLE-updated profiles (`psi_hat` or `eta_hat`). Full BayesPrism
spends ~88% of deconvolution time sampling the `K_state`-component initial
chain and ~95% of 20-cycle embedding time sampling transient EM cycles whose
intermediate `eta^(t)` are discarded.

Passing `compute_cv=True` unlocks a unified **MAP-warm-started hybrid path**
across both workflows. Because the fixed-point solution on a fixed reference
(`psi_hat` or `eta_hat`) solves for the MAP estimate of the log-concave
unimodal posterior under a uniform Dirichlet prior (`alpha=1`), initializing
the Gibbs chain directly at that tightly converged MAP estimate (`tol=1e-6`,
up to `max_iter=1000`) places the chain in the stationary distribution on
iteration 1 (`max|theta_1 - theta_GT| <= 4.0e-4` vs. `0.59–0.70` from uniform
initialization across all 169 TCGA-GBM tumors). Because consecutive Gibbs draws
remain correlated, hybrid `compute_cv=True` defaults to `burn_in=50,
chain_length=550, thinning=1` (500 consecutive draws, matching 1,000-iteration
uniform-start BayesPrism CV accuracy vs. 100,000-iteration ground truth in
~1.8× fewer iterations). Callers who prefer higher precision at standard
1,000-iteration runtime can pass `cv_inference_options={"chain_length": 1000}`
(keeping `burn_in=50, thinning=1`, 950 draws) to reduce CV relative MAE by
~27–28%.

1. **Deconvolution (`prism.run(method="instaprism", compute_cv=True)`):**
   Stages 1–2 run fast deterministic InstaPrism and MAP/MLE reference updating,
   then Stage 3 solves the fixed-point MAP on `psi_hat` and runs a single
   MAP-warm-started BayesPrism Gibbs pass to emit final `theta_f` and
   `theta_cv`. On TCGA-GBM, this runs 13.1–13.5× faster than full Gibbs
   (0.50 s on GPU, 23.7 s on 8 CPU threads; 0.85 s on GPU with
   `chain_length=1000`) while closely matching full Gibbs `theta_cv`
   (`ρ = 0.994` vs. R BayesPrism; independent-seed GPU `ρ = 0.994`, median
   ratio `1.000`). Note that InstaPrism's positive reference offset slightly
   shifts the updated `psi_hat` relative to full Gibbs (`max|Δtheta_f| = 2.8e-3`
   vs. `4.0e-4` for full Gibbs).
2. **Tumor embedding (`res.learn_embedding(method="fixed_point", compute_cv=True)`):**
   Runs all EM cycles with the constrained fixed-point E-step to obtain
   converged `eta_hat` and `omega`, solves the exact conditional fixed-point
   MAP on the final `eta_hat` (leaving `omega` unchanged), and runs a single
   MAP-warm-started post-convergence conditional Gibbs pass at `eta_hat` to
   emit `omega_cv`. On 20-cycle TCGA-GBM embedding, this runs 22.0× faster
   than 20-cycle GPU Gibbs (1.35 s vs. 29.8 s; 43.1 s on 8 CPU threads; 2.05 s
   on GPU with `chain_length=1000`) and matches 20-cycle Gibbs `omega_cv`
   (independent-seed GPU `ρ = 0.987`, median ratio `1.001`).

As in BayesPrism Stage 3, both `theta_cv` and `omega_cv` quantify conditional
posterior uncertainty given fixed updated profiles (and fixed `theta_env` for
`omega_cv`) rather than propagating full reference uncertainty.

## Comparison

| Method | Allocation model | Theta / omega update | Z semantics | `theta_cv` / `omega_cv` semantics |
| --- | --- | --- | --- | --- |
| BayesPrism exact Gibbs (`method="bayesprism"` / `"gibbs"`) | Constrained multinomial | Sampled Dirichlet chain | Sampled posterior mean | Empirical Gibbs CV |
| BayesPrism Poisson Gibbs (`allocation_sampler="poisson"`) | Independent Poisson draws inside Gibbs | Sampled Dirichlet chain | Sampled posterior mean (row sums exact in expectation) | Empirical Gibbs CV (~4% higher than exact) |
| InstaPrism / Fixed-point (`method="instaprism"` / `"fixed_point"`) | Deterministic mean allocations | Fixed-point update | Expected `Z` (reconstructed on demand) | NaN / `None` placeholder |
| Hybrid (`compute_cv=True`) | Deterministic for Stages 1–2 / EM cycles; Gibbs at convergence | Fixed-point then single Gibbs pass | Expected `Z` (reconstructed on demand) | Empirical conditional Gibbs CV at converged `psi` / `eta` |

## Reproducibility

For every run, inspect:

```python
result.control_param["method_requested"]
result.control_param["method_used"]
result.control_param["backend_requested"]
result.control_param["backend_used"]
result.control_param["backend_fallback"]
result.control_param["backend_uses_triton"]
result.control_param["inference_options"]
result.control_param["optimization_options"]
```

Optional backend construction can fall back to NumPy with a warning. Runtime
errors after successful construction still raise.

For empirical speed and drift comparisons, see
[Testing and benchmarking](testing_and_benchmarking.md#backend-runtime-benchmarks).
