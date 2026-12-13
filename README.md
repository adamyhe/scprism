# scprism

[![PyPI](https://img.shields.io/pypi/v/scprism.svg)](https://pypi.org/project/scprism/)
[![Downloads](https://static.pepy.tech/badge/scprism)](https://pepy.tech/projects/scprism)
[![CI](https://github.com/adamyhe/scprism/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/adamyhe/scprism/actions/workflows/ci.yml)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)

`scprism` is a Python port of **BayesPrism** ([paper](https://www.nature.com/articles/s43018-022-00356-3) | [code](https://github.com/Danko-Lab/BayesPrism)) for Bayesian cell-type deconvolution and tumor-program embedding from bulk RNA-seq and scRNA-seq references. It also implements **InstaPrism** ([paper](https://academic.oup.com/bioinformatics/article/40/7/btae440/7708397) | [code](https://github.com/humengying0907/InstaPrism)) deterministic fixed-point deconvolution and adds optional **PyTorch / Triton** GPU acceleration.

## Features

- Full BayesPrism workflow via class methods on `Prism` (`Prism.from_counts()`, `Prism.from_adata()`, `prism.run()`) and `SCPrism` (`res.update_theta()`, `res.get_fraction()`, `res.get_exp()`, `res.rebuild_cell_type_z()`, `res.to_adata()`), plus scverse-style preprocessing helpers under `scprism.pp` (`cleanup_genes()`, `select_gene_type()`, `get_exp_stat()`, `select_marker()`).
- Tumor-program embedding via conditional EM: `res.learn_embedding()` and `res.learn_embedding_nmf()` (defaults to `method="fixed_point"`, our deterministic constrained fixed-point E-step; pass `method="gibbs"` for BayesPrism-equivalent Monte Carlo EM).
- Two inference families across CPU and GPU:

| Method | Backends | Notes |
| --- | --- | --- |
| `"bayesprism"` | `"numpy"`, `"torch"`, `"torch_cpu"`, `"torch_cuda"` | Exact multinomial and optional `allocation_sampler="poisson"` Gibbs (fused SIMD-tiled Numba CPU kernels + fused Triton CUDA allocation & Dirichlet kernels on NVIDIA Volta+ GPUs) |
| `"instaprism"` | `"numpy"`, `"torch"`, `"torch_cpu"`, `"torch_cuda"`, `"torch_mps"` | Deterministic fixed point matching R InstaPrism to ~1e-14 on CPU (BLAS GEMM / Numba CSR) + CUDA-graphed / factored Triton and MPS GPU |

- Direct scverse / `AnnData` I/O (`Prism.from_adata()`, `res.to_adata()`) without requiring `anndata` or `scanpy` as dependencies.
- Verified against R BayesPrism and R InstaPrism reference outputs.

## Installation

Install with [uv](https://docs.astral.sh/uv/) (recommended):

```bash
uv add scprism
# with optional PyTorch / GPU acceleration:
uv add 'scprism[torch]'
```

Or with `pip`:

```bash
pip install scprism
# or: pip install 'scprism[torch]'
```

For CUDA wheel troubleshooting (e.g., older drivers or Pascal-era GPUs), see [Testing and benchmarking — Torch install issues](docs/testing_and_benchmarking.md#torch-install-issues).

## Quickstart

```python
import numpy as np

from scprism import Prism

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

prism = Prism.from_counts(
    reference=reference,
    cell_type_labels=["A", "A", "B", "B"],
    cell_state_labels=["A_1", "A_2", "B_1", "B_2"],
    mixture=mixture,
    ref_gene_names=["g1", "g2", "g3", "g4"],
    mixture_gene_names=["g4", "g2", "g1", "g3"],
    sample_names=["sample1", "sample2"],
    outlier_cut=1.0,  # Disable bulk outlier filtering for this 4-gene example.
)

# BayesPrism Gibbs (exact multinomial):
result = prism.run(
    n_jobs=4,
    inference_options=dict(chain_length=500, burn_in=200, thinning=2, seed=1),
)

# Or fast deterministic InstaPrism (CPU or GPU via backend="torch"):
result_fast = prism.run(method="instaprism", backend="numpy", n_jobs=4)

theta = result.get_fraction(which_theta="final")
```

## Tutorials

- **GBM Deconvolution:** [notebooks/gbm_deconvolution_colab.ipynb](notebooks/gbm_deconvolution_colab.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/adamyhe/scprism/blob/main/notebooks/gbm_deconvolution_colab.ipynb)
- **GBM Tumor-Program Embedding:** [notebooks/gbm_embedding_colab.ipynb](notebooks/gbm_embedding_colab.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/adamyhe/scprism/blob/main/notebooks/gbm_embedding_colab.ipynb)

## Documentation

- [Documentation index](docs/README.md)
- [Public API and result objects](docs/api_reference.md) — inputs, option dicts, `Z` retention, result accessors, tumor embedding, and AnnData helpers
- [Inference methods](docs/inference_methods.md) — BayesPrism Gibbs, Poisson Gibbs, InstaPrism, GPU/Triton support, and reproducibility
- [Testing and benchmarking](docs/testing_and_benchmarking.md) — test suites, R equivalence fixtures, benchmarks, and Torch install troubleshooting
- [Changelog](CHANGELOG.md) — release history and notable changes
- [Contributing](CONTRIBUTING.md) — source setup, CI workflows, and development guidelines

## Citation

If you use `scprism`, please cite this software (see [CITATION.cff](CITATION.cff)) along with the BayesPrism and InstaPrism papers whose methods it implements:

- **BayesPrism:** Chu, T., Wang, Z., Pe'er, D., & Danko, C. G. (2022). Cell type and gene expression deconvolution with BayesPrism enables Bayesian integrative analysis across bulk and single-cell RNA sequencing in oncology. *Nature Cancer*, 3, 505–517. https://doi.org/10.1038/s43018-022-00356-3
- **InstaPrism:** Hu, M., & Chikina, M. (2024). InstaPrism: an R package for fast implementation of BayesPrism. *Bioinformatics*, 40(7), btae440. https://doi.org/10.1093/bioinformatics/btae440

## License

Distributed under the terms of the [GNU General Public License v3.0 or later](LICENSE) (`GPL-3.0-or-later`). See [NOTICE](NOTICE) for third-party copyright and attribution notices (BayesPrism, InstaPrism, and `Rcgmin`).
