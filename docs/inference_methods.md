# Inference methods

[Documentation index](README.md) | [Public API](api_reference.md) |
[Testing and benchmarking](testing_and_benchmarking.md)

scprism provides BayesPrism Gibbs sampling and the InstaPrism deterministic
fixed-point estimator. Both use the same bulk counts `X`, reference expression
`Phi`, and sample fractions `theta`, but make different choices about the
latent allocation matrix `Z` and posterior uncertainty.

- **BayesPrism (`method="bayesprism"`)**: samples latent allocations and
  posterior fractions via a Dirichlet-multinomial Gibbs chain (exact
  multinomial or optional Poisson allocation approximation).
- **InstaPrism (`method="instaprism"`)**: deterministic fixed-point fraction
  updates matching the R InstaPrism algorithm to ~1e-13 on CPU float64.

In practice, InstaPrism produces cell proportion estimates very close to
scprism Gibbs and R BayesPrism while substantially reducing runtime. Its main
differences from Gibbs are how `Z` is formed and that `theta_cv` is not
estimated (NaN-filled).

## Method configurations

| Method | Backends | Update style | Main option |
| --- | --- | --- | --- |
| `"bayesprism"` | `"numpy"`, `"torch"`, `"torch_cpu"`, `"torch_cuda"` | Gibbs sampling | `allocation_sampler="exact"` or `"poisson"` |
| `"instaprism"` | `"numpy"`, `"torch"`, `"torch_cpu"`, `"torch_cuda"`, `"torch_mps"` | deterministic fixed point | `max_iter=max(100, 2*K)` by default |

Exact NumPy example:

```python
from scprism import run_prism

result = run_prism(
    prism,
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
    exact-multinomial and Poisson allocation plus the Gamma/Dirichlet update on
    NVIDIA CUDA compute capability >= 7.0 in `float32` (`compile=False`), giving
    ~26x faster exact Gibbs and ~8x faster Poisson Gibbs than eager PyTorch with
    ~6x less GPU VRAM while avoiding `(N, G, K)` allocation tensors.
  - `TorchInstaPrismBackend` uses CUDA graphs for shared-reference fixed-point
    blocks and a factored Triton kernel (`triton_fused_z_tumor`) for large
    tumor-mode cohorts (`N >= 500`) so no `(N, C, G)` reference tensor is
    materialized.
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

scprism's exact NumPy Gibbs backend implements this behavior in
`NumpyGibbsBackend` with `allocation_sampler="exact"`. `TorchGibbsBackend`
targets the same posterior in batched tensor operations (using the fused Triton
kernel by default on NVIDIA Volta+ GPUs in `float32`).

## Poisson Gibbs

The `allocation_sampler="poisson"` option is a stochastic approximation inside
the Gibbs framework. Instead of drawing constrained multinomial allocations, it
draws independent Poisson allocations:

```text
Z_ngk ~ Poisson(X_ng * pi_ngk)
```

This relaxes the exact per-gene constraint (`sum_k Z_ngk = X_ng` holds in
expectation rather than per draw) while still running a full Gibbs chain. On
Volta+ NVIDIA GPUs both exact-multinomial and Poisson modes dispatch to fused
Triton kernels (Knuth + cancellation-free `float32` Stirling PTRS for Poisson),
matching the same low VRAM footprint while running ~1.25x faster than exact
multinomial.

## InstaPrism

The InstaPrism method is a deterministic fixed-point estimator ported to match
the [R InstaPrism package](https://github.com/humengying0907/InstaPrism)
(verified against real R output to ~1e-13 — see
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
and fills `theta_cv` with NaN because InstaPrism is a point estimator rather
than a posterior sampler.

## Comparison

| Method | Allocation model | Theta update | Z semantics | `theta_cv` semantics |
| --- | --- | --- | --- | --- |
| BayesPrism exact Gibbs | constrained multinomial | sampled Dirichlet chain | sampled posterior mean | empirical CV |
| BayesPrism Poisson Gibbs | independent Poisson draws inside Gibbs | sampled Dirichlet chain | sampled posterior mean (row sums exact in expectation) | empirical CV |
| InstaPrism | deterministic mean allocations | fixed-point fraction update | expected `Z` (reconstructed on demand) | NaN placeholder |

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
