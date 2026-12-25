# scprism

[![PyPI](https://img.shields.io/pypi/v/scprism.svg)](https://pypi.org/project/scprism/)
[![Downloads](https://static.pepy.tech/badge/scprism)](https://pepy.tech/projects/scprism)
[![CI](https://github.com/adamyhe/scprism/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/adamyhe/scprism/actions/workflows/ci.yml)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)

`scprism` is a Python port of **BayesPrism** ([paper](https://www.nature.com/articles/s43018-022-00356-3) | [code](https://github.com/Danko-Lab/BayesPrism)) and **InstaPrism** ([paper](https://academic.oup.com/bioinformatics/article/40/7/btae440/7708397) | [code](https://github.com/humengying0907/InstaPrism)) for Bayesian cell-type deconvolution, gene expression inference, and tumor-program embedding from bulk RNA-seq and scRNA-seq references, with **Numba** CPU and **PyTorch / Triton** GPU acceleration.

## Features

- Full BayesPrism/InstaPrism workflow via class methods on `Prism` (`Prism.from_counts()`, `Prism.from_adata()`, `prism.run()`) and `SCPrism` (`res.update_theta()`, `res.get_fraction()`, `res.get_exp()`, `res.rebuild_cell_type_z()`, `res.to_adata()`), plus scverse-style preprocessing helpers under `scprism.pp` (`cleanup_genes()`, `select_gene_type()`, `get_exp_stat()`, `select_marker()`).
- **Constrained fixed-point tumor-program embedding** via conditional EM: `res.learn_embedding()` and `res.learn_embedding_nmf()` default to `method="fixed_point"`, a deterministic constrained fixed-point E-step (~71× faster on GPU than 20-cycle Gibbs MCEM, `r = 0.9999` on program weights and profiles); pass `method="gibbs"` for BayesPrism-equivalent Monte Carlo EM.
- **Hybrid fast uncertainty (`compute_cv=True`)** across both deconvolution (`prism.run(method="instaprism", compute_cv=True)`) and tumor embedding (`res.learn_embedding(method="fixed_point", compute_cv=True)`): runs fast deterministic fixed-point inference to solve for the updated reference (`psi`) or programs (`eta`), initializes a single conditional Gibbs pass from a finite fixed-point fit to offset profiles (targeting a uniform-prior mode; the default sampler runs on unshifted profiles with `alpha=1e-8`, `burn_in=50, chain_length=550, thinning=1`, empirically assessed on TCGA-GBM; pass `cv_inference_options={"chain_length": 1000}` for tighter CVs at standard 1,000-iteration runtime), and recovers posterior coefficients of variation (`theta_cv` or `omega_cv`) 13–23× faster than full Gibbs.
- Unified CPU and GPU backends:

| Mode | Backends | Notes |
| --- | --- | --- |
| `method="bayesprism"` | `"numpy"`, `"torch"`, `"torch_cpu"`, `"torch_cuda"` | Full Gibbs sampling: exact multinomial or `allocation_sampler="poisson"` (fused SIMD-tiled Numba CPU kernels, fused Triton CUDA kernels on NVIDIA Volta+ GPUs, and optional warp-parallel CUDA C++ extension for FP32/FP64) |
| `method="instaprism"` | `"numpy"`, `"torch"`, `"torch_cpu"`, `"torch_cuda"`, `"torch_mps"` | Deterministic fixed point matching R InstaPrism to ~2.7e-14 on CPU (BLAS GEMM / zero-densification Numba CSR) + CUDA-graphed / persistent Triton, optional CUDA C++ extension, and Apple MPS GPU |
| `method="instaprism", compute_cv=True` | `"numpy"`, `"torch"`, `"torch_cpu"`, `"torch_cuda"` | Hybrid mode: InstaPrism Stages 1–2 + single warm-started BayesPrism Gibbs final pass (`burn_in=50, chain_length=550, thinning=1`) to emit posterior `theta_cv` |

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

# Fast deterministic InstaPrism (CPU or GPU via backend="torch"):
result_fast = prism.run(method="instaprism", backend="numpy", n_jobs=4)

# Hybrid mode: fast InstaPrism + single Gibbs final pass for posterior theta_cv:
result_hybrid = prism.run(method="instaprism", backend="numpy", n_jobs=4, compute_cv=True)

# Or full BayesPrism Gibbs (exact multinomial):
result_gibbs = prism.run(
    method="bayesprism",
    backend="numpy",
    n_jobs=4,
    inference_options=dict(chain_length=500, burn_in=200, thinning=2, seed=1),
)

theta = result_hybrid.get_fraction(which_theta="final")
theta_cv = result_hybrid.posterior_theta_f.theta_cv
```

## Tutorials

- **GBM Deconvolution:** [notebooks/gbm_deconvolution_colab.ipynb](notebooks/gbm_deconvolution_colab.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/adamyhe/scprism/blob/main/notebooks/gbm_deconvolution_colab.ipynb)
- **GBM Tumor-Program Embedding:** [notebooks/gbm_embedding_colab.ipynb](notebooks/gbm_embedding_colab.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/adamyhe/scprism/blob/main/notebooks/gbm_embedding_colab.ipynb)

## Documentation

- [Documentation index](docs/README.md)
- [Public API and result objects](docs/api_reference.md) — inputs, option dicts, `Z` retention, result accessors, tumor embedding, and AnnData helpers
- [Inference methods](docs/inference_methods.md) — BayesPrism Gibbs, Poisson Gibbs, InstaPrism, constrained fixed-point embedding, hybrid `compute_cv=True` uncertainty, GPU/Triton support, and reproducibility
- [Testing and benchmarking](docs/testing_and_benchmarking.md) — test suites, R equivalence fixtures, benchmarks, and Torch install troubleshooting
- [Changelog](CHANGELOG.md) — release history and notable changes
- [Contributing](CONTRIBUTING.md) — source setup, CI workflows, and development guidelines

## Citation

If you use `scprism`, please cite this software (see [CITATION.cff](CITATION.cff)) along with the BayesPrism and InstaPrism papers whose methods it implements:

- **BayesPrism:** Chu, T., Wang, Z., Pe'er, D., & Danko, C. G. (2022). Cell type and gene expression deconvolution with BayesPrism enables Bayesian integrative analysis across bulk and single-cell RNA sequencing in oncology. *Nature Cancer*, 3, 505–517. https://doi.org/10.1038/s43018-022-00356-3
- **InstaPrism:** Hu, M., & Chikina, M. (2024). InstaPrism: an R package for fast implementation of BayesPrism. *Bioinformatics*, 40(7), btae440. https://doi.org/10.1093/bioinformatics/btae440

## License

Distributed under the terms of the [GNU General Public License v3.0 or later](LICENSE) (`GPL-3.0-or-later`). See [NOTICE](NOTICE) for third-party copyright and attribution notices (BayesPrism, InstaPrism, and `Rcgmin`).
