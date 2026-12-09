# scprism

[![PyPI](https://img.shields.io/pypi/v/scprism.svg)](https://pypi.org/project/scprism/)
[![CI](https://github.com/adamyhe/scprism/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/adamyhe/scprism/actions/workflows/ci.yml)
[![Downloads](https://img.shields.io/pypi/dm/scprism.svg)](https://pypi.org/project/scprism/)

`scprism` is a Python port of BayesPrism ([paper](https://www.nature.com/articles/s43018-022-00356-3) | [code](https://github.com/Danko-Lab/BayesPrism)), a Bayesian cell type deconvolution method for bulk RNA-seq using single-cell RNA-seq references. It also integrates fast approximations inspired by InstaPrism ([paper](https://academic.oup.com/bioinformatics/article/40/7/btae440/7708397) | [code](https://github.com/humengying0907/InstaPrism/)) and adds optional further GPU-based acceleration through PyTorch.

The project mirrors the published BayesPrism workflow closely:

1. Build a reference from scRNA-seq counts and cell labels.
2. Run an initial inference pass to estimate cell-state and cell-type fractions.
3. Update the reference with MAP or MLE optimization.
4. Run a final theta-only pass with the updated reference.

The project is designed to track BayesPrism closely, but does not rely on or require the original package.

## Status

The package is usable for the core BayesPrism workflow and already includes:

- `new_prism()` input construction and preprocessing helpers
- `run_prism()` and `update_theta()`
- labeled result extraction with `get_fraction()`, `get_exp()`, and `get_exp_stat()`
- experimental tumor embedding with `learn_embedding()` and `learn_embedding_nmf()`
- two inference methods:
  BayesPrism Gibbs (exact multinomial + optional Poisson mode, with fused Triton CUDA kernels) and InstaPrism fixed point (CPU BLAS/Numba CSR + GPU/MPS)
- GBM equivalence tests against R BayesPrism and R InstaPrism fixtures
- optional AnnData interoperability helpers

Still planned or incomplete:

- plotting and additional result-summary utilities
- broader scverse-oriented convenience APIs
- production-scale usage guidance.

## Installation

Install from PyPI using pip/[uv](https://docs.astral.sh/uv/):

```bash
pip install scprism
# or
uv add scprism
```

`scprism` also offers an optional `torch` backend for GPU acceleration of all
inference methods:

```bash
pip install 'scprism[torch]'
# or
uv add 'scprism[torch]'
```

The AnnData interoperability functions accept AnnData-like objects and do
not require `anndata` or `scanpy` to be installed by `scprism`.

### Torch install issues

For `uv`-based installs, the `torch` extra keeps the broad `torch>=2.1`
version range and follows the project lock/index configuration rather than
pinning a CUDA wheel family. If the locked Torch build does not work with your
GPU, repair the local environment with uv's PyTorch backend selector:

```bash
uv pip install --reinstall torch --torch-backend cu126
```

`cu126` is the default suggested here because it is the most recent CUDA wheel
family that still ships Pascal (`sm_60`/`sm_61`) kernels; `cu128` and later drop
them. Use `--torch-backend auto` on a newer GPU, an explicit `cu128` when you
need it, or `--torch-backend cpu` for a CPU-only environment. A plain `uv sync`
restores the locked Torch build, so local Torch overrides may need to be
reapplied afterwards or maintained in your own local uv configuration
(`uv run --no-sync ...` avoids the resync).

**Pascal-era cards (GTX 10-series, TITAN Xp, Tesla P100).** Recent PyTorch
wheels compile no kernels for these, and the symptom is confusing: CUDA looks
available but every tensor op fails with `no kernel image is available for
execution on the device`. `scprism` detects this up front rather than letting it
happen mid-run -- `cuda_is_available()` returns False and an explicit
`device="cuda"` raises naming your card's compute capability -- so a benchmark or
workflow will quietly fall back to CPU instead of crashing. Check with:

```bash
python -c "import torch; print(torch.cuda.get_arch_list())"
```

If your card's `sm_XY` is missing from that list, reinstall with `cu126` above and
confirm `sm_61` (or `sm_60`) now appears.

## Documentation

- [Documentation index](docs/README.md)
- [Public API and result objects](docs/api_reference.md)
- [Inference methods](docs/inference_methods.md)
- [Testing, equivalence fixtures, and benchmarks](docs/testing_and_benchmarking.md)

## Public API

Top-level imports currently exposed by the package:

```python
from scprism import (
    cleanup_genes,
    get_exp,
    get_exp_stat,
    get_fraction,
    learn_embedding,
    learn_embedding_nmf,
    new_prism,
    new_prism_from_adata,
    run_prism,
    scprism_to_adata,
    select_gene_type,
    select_marker,
    update_theta,
)
```

See the [API reference](docs/api_reference.md) for what each function does and
its full signature.

## Core workflow

### Construct a `Prism`

`new_prism()` expects:

- `reference`: reference count matrix with shape `(cells_or_states, genes)`
- `cell_type_labels`: one label per reference row
- `cell_state_labels`: optional state label per reference row
- `mixture`: bulk count matrix with shape `(samples, genes)`
- `ref_gene_names` and `mixture_gene_names`

Example:

```python
import numpy as np

from scprism import get_fraction, new_prism, run_prism

reference = np.array(
    [
        [10, 0, 5, 0],
        [8, 0, 4, 1],
        [0, 9, 0, 3],
        [0, 7, 0, 2],
    ],
    dtype=np.float64,
)
mixture = np.array(
    [
        [30, 15, 5, 2],
        [20, 18, 4, 3],
    ],
    dtype=np.float64,
)

prism = new_prism(
    reference=reference,
    cell_type_labels=["A", "A", "B", "B"],
    cell_state_labels=["A_1", "A_2", "B_1", "B_2"],
    mixture=mixture,
    ref_gene_names=["g1", "g2", "g3", "g4"],
    mixture_gene_names=["g4", "g2", "g1", "g3"],
    sample_names=["sample1", "sample2"],
    outlier_cut=1.0,  # Disable bulk outlier filtering for this four-gene toy example.
)

scp_result = run_prism(
    prism,
    inference_options=dict(chain_length=500, burn_in=200, thinning=2, seed=1),
    optimization_options=dict(sigma=2.0, optimizer="MAP", n_jobs=1),
)

theta = get_fraction(scp_result, which_theta="final")
```

What `new_prism()` does internally:

- validates count-like input
- filters extreme outlier genes in the bulk mixture
- removes all-zero genes from the reference
- aligns reference and mixture on their shared gene set
- collapses the reference into cell-state and cell-type matrices
- normalizes those reference matrices to row-stochastic `phi`

Inputs must be non-negative, finite, count-like matrices. Reference rows are
cells or pre-aggregated states; mixture rows are bulk samples. Gene columns do
not need to have the same order because alignment is performed by gene name.
For tumor mode, pass `key="malignant_cell_type_name"` using a value present in
`cell_type_labels`.

## Results

`run_prism()` returns an `SCPrism` result object. Convenience accessors return
labeled pandas DataFrames:

```python
from scprism import get_exp, get_fraction

theta = get_fraction(scp_result, which_theta="final")
cell_expression = get_exp(scp_result, cell_name="macrophage", state_or_type="type")
```

See the [API reference](docs/api_reference.md) for the full result-object
layout, field shapes, and initial/final and state/type selection rules.

One default worth knowing: `posterior_initial_cell_state.Z` — the
cell-state-resolution expected counts — is **not** retained. It is the largest object
the pipeline produces (1.6 GB for the 169-sample GBM reference at K=73) and nothing
inside the library reads it, since the reference update and the final theta pass both
consume the cell-*type* block. Pass `run_prism(..., keep_cell_state_z=True)` if you
need `get_exp(..., state_or_type="state")`, which otherwise raises a message naming
the flag. Cell-state *fractions* come from theta and are always available.

## Inference methods

Choose a method family with `method` (`"bayesprism"` Gibbs sampling or
`"instaprism"` deterministic fixed point) and an implementation with `backend`
(`"numpy"`, or `"torch"` / `"torch_cpu"` / `"torch_cuda"` / `"torch_mps"` for
GPU acceleration):

```python
scp_result = run_prism(
    prism,
    method="instaprism",
    backend="numpy",
    inference_options={"max_iter": 100, "tol": 0.0, "alpha": 1e-8},
)
```

See [Inference methods](docs/inference_methods.md) for the full method/backend
matrix, GPU vendor support, allocation semantics, and uncertainty
interpretation. See [Testing and benchmarking](docs/testing_and_benchmarking.md)
for runtime comparisons.

## Tumor embedding

After running tumor-mode deconvolution with `key=...` and `update_gibbs=True`,
`learn_embedding()` learns malignant gene programs from an explicit prior, or
`learn_embedding_nmf()` initializes them from sample-specific malignant
references with NMF. Embedding supports both BayesPrism and InstaPrism
method families. See the
[API reference](docs/api_reference.md#tumor-embedding) for usage and result
semantics.

## AnnData interoperability

`new_prism_from_adata()` and `scprism_to_adata()` accept and produce
AnnData-like objects without making `anndata` or `scanpy` core dependencies.
See [AnnData interoperability](docs/api_reference.md#anndata-interoperability)
for input fields, count-layer validation, sparse handling, and exported keys.

## Preprocessing helpers

`cleanup_genes()`, `select_gene_type()`, `get_exp_stat()`, and
`select_marker()` are BayesPrism-style helpers for preparing references before
calling `new_prism()` — see the [API reference](docs/api_reference.md#preprocessing).

## Testing and benchmarking

Testing, equivalence fixture, and benchmark commands live in
[docs/testing_and_benchmarking.md](docs/testing_and_benchmarking.md).

## Development notes

- When a local R reference checkout is available in development, use it as an algorithmic reference only. Do not make the package or docs depend on `references/` being present.
- The most numerically sensitive code is the MAP optimization path and the Gibbs sampler.
- Keep core code independent from optional dependencies where possible. AnnData and torch-specific logic should stay in wrapper/backend modules.

## License

This repository is distributed under the terms of the [LICENSE](LICENSE).
