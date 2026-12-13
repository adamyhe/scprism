# scprism documentation

The documentation is organized into three maintained references:

| Page | Contents |
| --- | --- |
| [Public API and result objects](api_reference.md) | Inputs, option dicts, result extraction, `Z` retention, tumor embedding, and AnnData interoperability |
| [Inference methods](inference_methods.md) | BayesPrism Gibbs, Poisson Gibbs, InstaPrism, constrained fixed-point embedding, hybrid `compute_cv=True` uncertainty, GPU/Triton support, and reproducibility |
| [Testing and benchmarking](testing_and_benchmarking.md) | Development setup, Torch install issues, test suites, R equivalence fixtures, benchmarks, and CI |

## Tutorials

- [GBM deconvolution tutorial](../notebooks/gbm_deconvolution_colab.ipynb)
- [GBM malignant-program embedding tutorial](../notebooks/gbm_embedding_colab.ipynb)

Start with the project [README](../README.md) for installation and a minimal
quickstart example, see [CHANGELOG.md](../CHANGELOG.md) for release history,
and [CONTRIBUTING.md](../CONTRIBUTING.md) for contributor setup.
