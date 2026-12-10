# Contributing

Thanks for helping with `scprism`. Keep changes focused, run the relevant test
slice, and be explicit about which backend path a change affects.

## Source Install With uv

Use `uv` for local development from a source checkout:

```bash
git clone https://github.com/adamyhe/scprism.git
cd scprism
uv sync --group dev
```

That creates or updates the local virtual environment and installs the package
from the working tree with contributor tooling (pytest, coverage, ruff, mypy,
pre-commit, matplotlib, ipykernel). `numba` and `scikit-learn` are core
dependencies, so no extra is needed for CPU acceleration or NMF initialization.

The only optional extra is `torch`:

```bash
uv sync --group dev --extra torch
```

Run commands through `uv run` so they use the project environment:

```bash
uv run pytest
uv run python benchmarks/benchmark_backends.py --quick
```

## Regular CI Tests

The main CI workflow runs on pushes to `main` and pull requests for Python 3.10
through 3.14:

```bash
uv run pytest -m "not slow and not fullequiv and not torch" \
  --cov=scprism --cov-report=term-missing
```

## Nightly Equivalence Tests

The `Equivalence` workflow runs nightly at `03:00 UTC` and on manual dispatch.
It installs the `torch` extra and runs:

```bash
NUMBA_THREADING_LAYER=workqueue uv run pytest -m slow -v
```

These are the fast GBM equivalence checks in `tests/test_equivalence.py`.
`NUMBA_THREADING_LAYER=workqueue` prevents OpenMP runtime conflicts between
Numba and PyTorch on Linux/macOS (also pinned automatically at `import scprism`
in `scprism/_threading.py`).

## Other Useful Test Slices

```bash
uv run pytest                                            # default non-slow suite
uv run pytest -m torch                                   # Torch CPU/GPU/Triton tests
uv run pytest tests/test_equivalence_full.py -m fullequiv -v  # full 169-sample equivalence
```

Full equivalence and embedding equivalence tests depend on generated GBM
fixtures under `tests/generated/` (gitignored):

```bash
Rscript tests/fixtures/generate_gbm_fixtures.R
```

Pre-generated fixtures are also available from Zenodo:
<https://zenodo.org/records/20652140> (extract into `tests/generated/gbm/`).

## Backend Guidance

Prefer the public `method` and `backend` API:

- `method="bayesprism"`, `backend="numpy"` — reference Gibbs sampler.
- `method="bayesprism"`, `backend="torch"` / `"torch_cpu"` / `"torch_cuda"` —
  batched PyTorch Gibbs sampler (uses fused Triton exact-multinomial and
  Poisson allocation plus Gamma/Dirichlet kernels by default on NVIDIA Volta+
  CUDA GPUs in `float32`).
- `method="instaprism"`, `backend="numpy"` — deterministic InstaPrism fixed
  point (batched BLAS two-GEMM on dense input, Numba CSR/tumor kernels on
  sparse input and tumor final passes).
- `method="instaprism"`, `backend="torch"` / `"torch_cpu"` / `"torch_cuda"` /
  `"torch_mps"` — batched PyTorch InstaPrism fixed point (CUDA-graphed fixed
  point and factored Triton tumor passes for `N >= 500` on NVIDIA CUDA, plus
  ROCm and Apple Silicon MPS).

## Development Notes

- When a local R reference checkout exists under `references/`, use it as an
  algorithmic reference only. Never make the package, tests, or docs depend on
  `references/` being present.
- The most numerically sensitive code is the MAP/MLE reference optimization
  (`src/scprism/optimization/`) and the Gibbs sampler (`numpy_backend.py`,
  `_torch_gibbs_kernels.py`, `triton_gibbs.py`).
- Keep core code independent of optional dependencies: AnnData and PyTorch
  logic stay inside wrapper/backend modules.
