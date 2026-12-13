# Testing and benchmarking

[Documentation index](README.md) | [Public API](api_reference.md) |
[Inference methods](inference_methods.md)

This page collects the heavier development commands for scprism: pytest suites,
R equivalence fixtures, and runtime benchmarks.

## Development environment

Install the core test and development dependencies. `uv` manages the project
`.venv`. The contributor tooling lives in the `dev` dependency group (pytest,
coverage, ruff, mypy, pre-commit, matplotlib, and `ipykernel` for the notebook
tutorials):

```bash
uv sync --group dev
```

Torch backend tests require the optional `torch` extra:

```bash
uv sync --group dev --extra torch
```

A plain `uv sync` (or one without `--extra torch`) uninstalls torch again,
because extras are opt-in.

### Torch install issues

The `torch` extra keeps the broad `torch>=2.1` version range and follows the
project lock/index configuration rather than pinning a CUDA wheel family. If the
locked Torch build does not match your driver or GPU, repair the local
environment with uv's PyTorch backend selector:

```bash
uv pip install --reinstall torch --torch-backend auto
```

Use an explicit backend such as `--torch-backend cu126`, `--torch-backend cu128`,
or `--torch-backend cpu` when needed. A plain `uv sync` restores the locked
Torch build, so use `uv run --no-sync ...` to keep a local override intact.

**Pascal-era cards (GTX 10-series, TITAN Xp, Tesla P100).** Current CUDA 12.8+
PyTorch wheels drop `sm_60`/`sm_61` kernels. `scprism` detects this up front:
`cuda_is_available()` returns `False` and an explicit `device="cuda"` raises an
error naming your card's compute capability rather than crashing mid-run with
`no kernel image is available for execution on the device`. Reinstall with
`cu126` (the most recent wheel family that still ships Pascal kernels) and
confirm your card's `sm_XY` appears:

```bash
uv pip install --reinstall torch --torch-backend cu126
uv run --no-sync python -c "import torch; print(torch.cuda.get_arch_list())"
```

**Read-only home directories / HPC clusters (Triton cache).** On systems where
`~/.triton` is read-only or on a slow network filesystem, redirect Triton's JIT
cache to fast local scratch:

```bash
export TRITON_CACHE_DIR=/tmp/triton_cache
```

### GPU vendor coverage

- **CUDA (NVIDIA)**: primary tested GPU path, exercised by `cuda_only` and
  `triton_cuda_only` tests in `tests/test_torch_backend.py` and
  `tests/test_triton_gibbs.py`.
- **ROCm (AMD)**: expected to work via PyTorch's `torch.cuda` namespace
  (untested on ROCm hardware in this project).
- **MPS (Apple GPUs)**: supported for `TorchInstaPrismBackend` (`device="mps"`
  or auto-detected), gated in tests behind `mps_only`. `TorchGibbsBackend`
  raises `ValueError` on `device="mps"` since its Gibbs chain depends on
  `torch.poisson`/`torch.binomial`/`torch._standard_gamma`, which lack MPS
  kernels in current PyTorch releases.

Long-running workflows and benchmark scripts are quiet by default. Pass
`progress=True` in Python APIs such as `prism.run()` / `res.learn_embedding()`, or
use `--progress` on benchmark CLIs, to show progress bars.

## Standard test suite

Run the standard test suite. By default this excludes slow GBM equivalence and
manual full-equivalence tests:

```bash
uv run pytest
```

The default marker expression is configured in `pyproject.toml` as
`not slow and not fullequiv`.

### Before pushing

```bash
uv run pytest                                    # fast unit + workflow tests
uv run pytest -m slow                            # GBM R-equivalence tests
NUMBA_NUM_THREADS=2 uv run pytest                # small-runner thread cap check
```

## Change-specific test guide

| Change area | First test command |
| --- | --- |
| Input validation and preprocessing | `uv run pytest tests/test_preprocessing.py -q` |
| NumPy Gibbs or shared sampler protocol | `uv run pytest tests/test_gibbs.py tests/test_workflow.py -q` |
| Result accessors | `uv run pytest tests/test_extract.py -q` |
| InstaPrism CPU path | `uv run pytest tests/test_instaprism_backend.py tests/test_batched_fixed_point.py -q` |
| Torch and GPU backends | `uv run pytest tests/test_torch_backend.py tests/test_triton_gibbs.py -q` |
| Tumor embedding | `uv run pytest tests/test_embedding.py -q` |
| AnnData wrappers | `uv run pytest tests/test_anndata_api.py -q` |
| MAP/MLE reference update | `uv run pytest tests/test_optimization.py tests/test_workflow.py -q` |

## Equivalence tests

Marker-based runs:

```bash
uv run pytest -m "not slow and not fullequiv"
uv run pytest -m slow
uv run pytest tests/test_equivalence_full.py -m fullequiv -v
```

Fixture-backed equivalence tests compare the Python implementation against R
BayesPrism outputs. The fast GBM tests live in `tests/test_equivalence.py` and
use committed smoke fixtures under `tests/data/gbm`.

The full 169-sample manual/server tests live in
`tests/test_equivalence_full.py`. They consume gitignored generated fixtures
under `tests/generated/` and can be prepared with:

```bash
Rscript tests/fixtures/generate_gbm_fixtures.R
uv run pytest -m fullequiv
```

Pre-generated fixtures are also available from Zenodo:
<https://zenodo.org/records/20652140>. Extract the archive into
`tests/generated/gbm/`. Do not commit files under `tests/generated/`.

### InstaPrism equivalence

`tests/test_instaprism_equivalence.py` compares the Python `InstaPrismBackend`
against real R InstaPrism output. Because InstaPrism is deterministic, both
the fast (5-sample) and full (169-sample) tiers use a tight `atol=1e-6`
(observed agreement is ~2.7e-14 on float64 CPU):

```bash
Rscript tests/fixtures/generate_instaprism_fixtures.R
uv run pytest tests/test_instaprism_equivalence.py -m "not fullequiv"  # fast tier
uv run pytest tests/test_instaprism_equivalence.py -m fullequiv        # full tier
```

## Benchmark index

| Script | Question it answers |
| --- | --- |
| `benchmark_backends.py` | Per-backend wall-clock and accuracy on the GBM fixture |
| `benchmark_run_prism_phases.py` | `run_prism` phase breakdown (initial inference, reference update, final theta) |
| `benchmark_reference_update.py` | M-step (`optimize_psi`) timing and `n_jobs` scaling in isolation |
| `benchmark_tumor_embedding.py` | Conditional-EM speed plus `eta`/`omega` drift against NumPy exact Gibbs |
| `benchmark_tumor_final_theta.py` | Batched tumor final-theta pass vs per-sample loop (and Triton gate) |
| `benchmark_embedding_roundtrip.py` | Embedding EM loop per-cycle M-step round-trip cost |
| `paper/run_all.sh` | Portable technical-note suite (B1–B6): TCGA-GBM parity/runtime, cohort/sparse scaling, ablations, embedding, ground truth, hybrid `compute_cv` |

## Backend runtime benchmarks

Benchmark deconvolution runtime across available backends on the GBM fixture:

```bash
uv run python benchmarks/benchmark_backends.py --quick
```

The output separates method family (`bayesprism`, `instaprism`), backend,
device, and variant (`exact`, `poisson`, `instaprism`). Use `--mode sampler`
to isolate initial inference, `--mode workflow` to include the reference update
and final theta pass, or `--mode all` for both.

To focus on accelerated exact Gibbs and InstaPrism rows:

```bash
uv run python benchmarks/benchmark_backends.py --quick --mode sampler --accelerated
```

Benchmarks default to `--parallelism serial`; use `--parallelism samples`,
`--parallelism torch`, or `--parallelism native` to compare thread strategies.
Use `--json-out` for summary rows and metadata, and `--npz-out` for raw output
arrays plus an embedded manifest.

To run all GBM samples with the fixture/equivalence Gibbs settings:

```bash
uv run python benchmarks/benchmark_backends.py --full
```

## Tumor embedding benchmarks

```bash
uv run python benchmarks/benchmark_tumor_embedding.py --quick
uv run python benchmarks/benchmark_tumor_embedding.py --full
```

To benchmark against server-generated fixtures instead of committed smoke
fixtures, pass `--generated`:

```bash
Rscript tests/fixtures/generate_gbm_fixtures.R --deconvolution-only
uv run python benchmarks/benchmark_backends.py --full --generated
uv run python benchmarks/benchmark_tumor_embedding.py --full --generated
```

## Numba and Torch in one process

Numba's OpenMP threading layer and PyTorch's cannot both initialize in one
process. `import scprism` therefore pins Numba's threading layer once at import
time in `scprism/_threading.py` (keeping `omp` when PyTorch is not installed, or
selecting `workqueue` whenever `torch` is loaded or importable). Setting
`NUMBA_THREADING_LAYER=workqueue` (or `tbb`) explicitly is always respected.

## Continuous integration

- `.github/workflows/ci.yml` runs the core suite on Python 3.10 through 3.14
  (excluding `slow`, `fullequiv`, and `torch`).
- `.github/workflows/equivalence.yml` runs the slow GBM equivalence suite
  nightly and on manual dispatch.
- `.github/workflows/publish.yml` builds and publishes distributions to PyPI
  when a GitHub Release matching `pyproject.toml`'s version is published.
