# Public API and result objects

[Documentation index](README.md) | [Inference methods](inference_methods.md) |
[Testing and benchmarking](testing_and_benchmarking.md)

This page is a practical reference for the supported public API. Top-level
exports are the core classes and the scverse-style preprocessing namespace
`scprism.pp`; inference and optimization settings are configured via plain
`inference_options` and `optimization_options` dictionaries.

```python
from scprism import EmbeddingResult, NMFControl, Prism, SCPrism, pp
```

## Core workflow

### `Prism.from_counts()`

```python
Prism.from_counts(
    reference,
    cell_type_labels,
    cell_state_labels,
    mixture,
    ref_gene_names,
    mixture_gene_names,
    sample_names=None,
    key=None,
    outlier_cut=0.01,
    outlier_fraction=0.1,
    pseudo_min=1e-8,
)
```

Construct a `Prism` from a reference matrix shaped
`(cells_or_states, reference_genes)` and a bulk matrix shaped
`(samples, mixture_genes)`.

- Matrices must contain finite, non-negative, count-like values.
- `cell_state_labels=None` creates one state per cell type.
- Genes are aligned by name and stored in deterministic sorted order.
- `key` enables tumor mode and must name the malignant cell type.
- Sparse inputs are accepted and kept sparse during ingestion.

The returned object contains normalized cell-state and cell-type references,
the aligned mixture, the state-to-type map, and sample/gene labels.

### Input requirements

| Input | Shape | Meaning |
| --- | --- | --- |
| `reference` | `(cells_or_states, reference_genes)` | Raw single-cell counts or pre-aggregated state counts |
| `mixture` | `(samples, mixture_genes)` | Raw bulk RNA-seq counts |
| `cell_type_labels` | `reference.shape[0]` | Cell type for each reference row |
| `cell_state_labels` | `reference.shape[0]` or `None` | Cell state for each reference row |
| `ref_gene_names` | `reference.shape[1]` | Reference gene identifiers |
| `mixture_gene_names` | `mixture.shape[1]` | Mixture gene identifiers |

Both matrices must be finite and non-negative. Gene orders may differ because
`Prism.from_counts()` aligns matrices by shared gene name. The aligned gene set
is sorted for deterministic output.

The default bulk outlier filter is intended for realistic transcriptomes. For
very small synthetic examples, set `outlier_cut=1.0` to prevent every gene from
being classified as an outlier.

### `Prism.run()`

```python
prism.run(
    n_jobs=1,
    update_gibbs=True,
    inference_options=None,
    optimization_options=None,
    method="bayesprism",
    backend=None,
    progress=False,
    keep_cell_state_z=False,
    keep_cell_type_z=True,
    compute_cv=False,
    cv_inference_options=None,
)
```

Run initial joint inference, update the reference, and run a final theta-only
pass. Set `update_gibbs=False` to stop after initial inference.

`compute_cv` enables **hybrid fixed-point + conditional Gibbs uncertainty
estimation** when `method="instaprism"` (requires `update_gibbs=True`):

- Stages 1–2 run fast deterministic InstaPrism inference and MAP/MLE reference
  updating to solve for the updated reference (`psi`), avoiding the expensive
  `K_state`-component initial Markov chain.
- Stage 3 first solves the fixed-point MAP estimate on `psi` (to tight
  tolerance `tol=1e-6`, up to `max_iter=1000`), then initializes a single
  BayesPrism Gibbs pass directly at that MAP estimate on the matching compute
  backend (`torch_cuda` -> `TorchGibbsBackend` with Triton kernels, `numpy` ->
  fused Numba CPU Gibbs, `torch_mps` -> Numba CPU Gibbs) to emit both final
  cell-type fractions (`posterior_theta_f.theta`) and posterior coefficients of
  variation (`posterior_theta_f.theta_cv`).
- Because the fixed-point solution is the MAP estimate of the log-concave
  unimodal posterior under a uniform Dirichlet prior (`alpha=1`), warm-starting
  eliminates the long uniform-start burn-in and defaults to
  `burn_in=50, chain_length=550, thinning=1` (500 consecutive post-burn-in
  draws, ~1.8× fewer iterations than standard 1,000-iteration uniform-start
  Gibbs while matching its CV accuracy). Pass `cv_inference_options` to
  override any key; for example,
  `cv_inference_options={"chain_length": 1000}` (keeping `burn_in=50,
  thinning=1`) gives ~27% lower CV relative error than standard
  1,000-iteration uniform-start BayesPrism at the same runtime.
- When `method="bayesprism"`, Stage 3 already runs Gibbs and emits `theta_cv`,
  so `compute_cv=True` is a no-op unless `cv_inference_options` is supplied to
  override the Stage 3 Gibbs settings (without MAP warm-starting).
- In hybrid mode, `res.control_param` records `"compute_cv": True`,
  `"cv_warm_start": True`, `"final_method_used": "bayesprism"`,
  `"final_backend_used"`, and `"cv_inference_options"`.

`keep_cell_state_z` controls whether the cell-state-resolution posterior `Z`
(`posterior_initial_cell_state.Z`) is retained. It is off by default: that
array is the largest object the pipeline produces — ~1.5 GB for the 169-sample
GBM reference at `K=73` — and nothing inside the library reads it, since the
reference update and final theta pass consume cell-*type* sufficient
statistics. With it off, InstaPrism, fused Numba CPU Gibbs, and fused Triton
CUDA Gibbs all avoid materializing `(N, G, K_state)` altogether (only the
legacy `use_numba=False` / eager Torch paths materialize and free it after
`merge_k`), so it is not carried through the reference update, the final theta
pass, or the returned result. Turn it on if you need
`res.get_exp(..., state_or_type="state")`, which raises a message naming the flag
otherwise. Cell-state *fractions* (`res.get_fraction(..., "state")`) come from
theta and are always available.

`keep_cell_type_z` (default `True`) controls whether `method="bayesprism"`
retains the `(N, G, C)` cell-type posterior `Z` in
`posterior_initial_cell_type.Z`. On large cohorts with many samples and cell
types (for example, `N=4,288, G=16,495, C=44` requires 24.9 GB for `(N, G, C)`),
set `keep_cell_type_z=False` to stream Stage-1 Gibbs allocations directly into
the `(G, C)` sufficient statistic `Z_gt` (plus `(N, G)` `Z_ng_mal` in tumor
mode) without allocating `(N, G, C)` in host RAM or VRAM. Reference updating
(Stage 2), final `theta` / `theta_cv` (Stage 3), `update_theta()`, and
`learn_embedding()` are unaffected; calling `get_exp(..., state_or_type="type")`
for non-malignant cell types requires `keep_cell_type_z=True` under
`method="bayesprism"` (under `method="instaprism"`, `Z` is always reconstructed
on demand from `theta`).

`method` accepts `"bayesprism"` or `"instaprism"`. `backend` selects the
implementation within that method family: `"numpy"` by default, `"torch"` for
auto Torch device selection, or `"torch_cpu"` / `"torch_cuda"` / `"torch_mps"`
for explicit Torch devices. `"torch_cuda"` also targets AMD GPUs transparently
when a ROCm build of `torch` is installed (untested in this project, but
expected to work). `"torch_mps"` (Apple GPUs) is available for `"instaprism"` —
BayesPrism Gibbs supports `"numpy"` and Torch CPU/CUDA backends only, since its
sampler depends on ops without MPS kernels. The CPU InstaPrism backend uses
batched BLAS GEMMs on dense input and Numba CSR kernels on sparse input (Numba
is a core dependency).

Named backends that cannot be imported or constructed warn and fall back to
the NumPy Gibbs backend. Errors raised after backend construction are not
silenced.

`n_jobs` controls CPU parallelism:

- **Reference update (`update_reference`)** on every backend—including Torch
  CUDA—uses Numba threads over cell types. Raising `n_jobs` speeds up the
  reference update on GPU runs as well as CPU runs.
- **NumPy Gibbs** uses fused, SIMD-tiled Numba `prange` threads over samples
  (`NumpyGibbsBackend(use_numba=True)`, the default); the legacy pure-NumPy
  path (`use_numba=False`) uses `joblib` (`loky`) worker processes.
- **CPU InstaPrism** caps BLAS threads to `n_jobs` via `threadpoolctl` during
  the batched dense fixed point and uses Numba threads over samples for sparse
  CSR input, tumor final theta, and expected-`Z` reconstruction.
- **Torch inference** ignores `n_jobs` (GPU kernels or PyTorch intra-op CPU
  threads handle inference parallelism).

`n_jobs` passed to `prism.run()` overrides any `"n_jobs"` key inside
`optimization_options`.

### `SCPrism.update_theta()`

```python
res.update_theta(
    inference_options=None,
    optimization_options=None,
    method=None,
    backend=None,
    n_jobs=1,
    progress=False,
)
```

Reuse the stored initial joint posterior, then repeat only the reference update
and final theta pass. By default it reuses the stored method/backend. This is
useful when changing optimization controls or the backend used for final
fractions (e.g., running `prism.run(method="instaprism", compute_cv=True)` or
`res.update_theta(method="bayesprism")` to combine fast InstaPrism Stages 1–2
with a single BayesPrism Gibbs final pass for posterior `theta_cv`). The
initial allocations are not resampled.

## Option dictionaries

Gibbs backends accept these `inference_options`:

```python

inference_options = dict(
    chain_length=1000,
    burn_in=500,
    thinning=2,
    alpha=1e-8,
    seed=123,
    allocation_sampler="exact",
)
```

`chain_length`, `burn_in`, and `thinning` define retained MCMC states.

`allocation_sampler` applies only to Gibbs backends:

- `"exact"` uses constrained multinomial allocations and is the reference
  BayesPrism-compatible behavior.
- `"poisson"` is an explicit approximate allocation mode that draws independent
  Poisson allocations inside Gibbs.

InstaPrism instead accepts:

```python
inference_options = dict(max_iter=100, tol=0.0, alpha=1e-8)
```

In `prism.run()`, InstaPrism defaults to `max_iter=max(100, 2*K)` and `tol=0.0`,
matching R InstaPrism's fixed iteration count.

Backend-specific validation rejects unknown or ignored fields.

### Precision and backend selection

There is no `backend="auto"`. Pick one explicitly — selecting a backend also
selects a precision (`float64` on CPU, `float32` on CUDA/MPS), so keeping the
choice explicit guarantees consistent numerical behavior across machines.

### Sparse mixtures

`Prism.from_counts()` (and `Prism.from_adata()`) accepts a `scipy.sparse`
mixture and **keeps it sparse** rather than densifying at ingestion.

What each backend does with it:

| backend | behaviour with a sparse mixture |
| --- | --- |
| `torch_*` (CPU/CUDA/MPS) | Densifies **one chunk at a time**; peak host memory is one chunk rather than the full matrix. |
| `instaprism` (NumPy/Numba) | Runs **zero-densification CSR kernels** over stored entries across joint, theta-only, tumor-mode, and conditional embedding passes (with worker-local `Z_gt` accumulators) — nothing is densified, and output matches the dense path. |

Passing a dense array keeps the standard dense path in all cases.

### `chunk_size` (Torch backends)

Torch backends process samples in chunks targeting a **fixed 256 MiB working
set per chunk** by default (`chunk_size=None`), or a user-pinned integer sample
count:

```python
inference_options = dict(max_iter=100, tol=0.0, alpha=1e-8, chunk_size=2000)
```

Pin `chunk_size` to an integer if you need bitwise-reproducible reruns across
different free-memory states. Note that for `TorchGibbsBackend`, a single
`torch.manual_seed` governs each chunk, so changing `chunk_size` also changes
the per-sample RNG stream (the posterior distribution is unchanged).

Reference updates accept these `optimization_options`:

```python
optimization_options = dict(
    max_iter=500,
    trace=0,
    tol=0.0,
    max_na=500,
    sigma=2.0,
    optimizer="MAP",
    n_jobs=1,
)
```

Use `optimizer="MAP"` for the regularized reference update or
`optimizer="MLE"` for the unregularized variant.

> **Note on `max_iter` vs. R BayesPrism:** `optimization_options["max_iter"]`
> defaults to `500` (matching the R equivalence fixtures) rather than R
> BayesPrism's `opt.control$maxit = 100000`. At `500` the conjugate-gradient
> optimizer often stops before full convergence, which is ~4× faster and shifts
> final `theta` by at most ~`2.2e-4` on the 169-sample GBM benchmark. Pass
> `optimization_options={"max_iter": 100000}` to match R's default cap exactly.

## Result objects

`prism.run()` and `res.update_theta()` return an `SCPrism` object.

| Field | Type | Meaning |
| --- | --- | --- |
| `prism` | `Prism` | Aligned inputs and normalized references |
| `posterior_initial_cell_state` | `JointPost` | Initial state-level joint posterior. Its `Z` is `None` unless `prism.run(..., keep_cell_state_z=True)` — see below |
| `posterior_initial_cell_type` | `JointPost` | Initial posterior merged to cell types |
| `reference_update` | `RefPhi` or `RefTumor` or `None` | Updated reference |
| `posterior_theta_f` | `ThetaPost` or `None` | Final cell-type fractions |
| `control_param` | `dict` | Controls and resolved backend metadata |

`JointPost` arrays:

- `Z`: `(samples, genes, states_or_types)`
- `theta`: `(samples, states_or_types)`
- `theta_cv`: `(samples, states_or_types)`

For Gibbs, `Z` and `theta` are posterior means over retained samples and
`theta_cv` is the empirical CV across retained samples. For InstaPrism, `Z`
contains expected allocations (reconstructed on demand) and `theta_cv` is
NaN-filled — unless `compute_cv=True` was passed, in which case
`posterior_theta_f.theta_cv` holds the empirical Gibbs posterior CVs from the
Stage 3 conditional Gibbs pass (while initial `posterior_initial_*.theta_cv`
remains NaN). `ThetaPost` contains only `theta` and `theta_cv`; the final pass
does not create gene-level allocations.

### Choosing an output

| Question | Recommended output |
| --- | --- |
| Final cell-type fractions after reference update | `res.get_fraction(which_theta="final")` |
| Initial cell-type fractions | `res.get_fraction(which_theta="initial", state_or_type="type")` |
| Initial cell-state fractions | `res.get_fraction(which_theta="initial", state_or_type="state")` |
| Allocated expression for one type | `res.get_exp(cell_name=..., state_or_type="type")` |
| Allocated expression for several types | `res.rebuild_cell_type_z(cell_names=(...))` — one call, not a `get_exp` loop |
| Allocated expression for one state | `res.get_exp(cell_name=..., state_or_type="state")` — requires `prism.run(..., keep_cell_state_z=True)` |

Initial fractions come from joint inference against the original reference.
Final fractions come from a theta-only pass against the updated reference and
are available only at cell-type resolution.

Backend resolution is recorded in:

```python
scp_result.control_param["method_requested"]
scp_result.control_param["method_used"]
scp_result.control_param["backend_requested"]
scp_result.control_param["backend_used"]
scp_result.control_param["backend_fallback"]
scp_result.control_param["backend_uses_triton"]
```

Store these values with analysis metadata, especially when requesting optional
Torch backends that may fall back to NumPy.

## Extracting results

### `SCPrism.get_fraction()`

```python
res.get_fraction(which_theta="final", state_or_type="type")
```

Return a labeled samples-by-components `pandas.DataFrame`.

- `which_theta="initial"` or `"first"` selects the initial posterior.
- `which_theta="final"` selects the final theta-only posterior.
- Initial results support `state_or_type="state"` or `"type"`.
- Final results are cell-type only. Requesting final state output warns and
  returns cell-type fractions.

### `SCPrism.get_exp()`

```python
res.get_exp(cell_name, state_or_type="type")
```

Return a samples-by-genes `DataFrame` for one cell state or type. Values always
come from the initial `Z` posterior because the final theta pass has no `Z`.
These values are allocated counts, not normalized expression profiles.

**Cell-type expression is reconstructed on demand, not stored.** For
`instaprism`, the `(N, G, T)` posterior `Z` is a deterministic function of the
theta its own pass returns, so `prism.run()` keeps only the sufficient statistics
the reference update reads (`Z_gt` and, in tumor mode, `Z_ng_mal`). Calling
`res.get_exp()` returns the cached `Z_ng_mal` directly for the malignant cell type
and rebuilds non-malignant slices on demand. That cuts host memory by 131 MB on
the GBM reference while agreeing with a stored block to `3.5e-16`; nothing
about the call changes.

Gibbs is unaffected — its `Z` is sampled rather than determined by theta, so it
is stored as before.

### `SCPrism.rebuild_cell_type_z()`

```python
res.rebuild_cell_type_z(cell_names=None, n_jobs=1)
```

Rebuild the `(N, G, T)` cell-type `Z` that `prism.run()` no longer stores, or
just the types named in `cell_names` (returned in that order). This is what
`res.get_exp(..., state_or_type="type")` calls.

**Ask for every cell type you need in one call.** Restricting `cell_names`
bounds memory — one type is 21.8 MB against the full block's 131 MB on the GBM
reference — but it barely bounds time:

| types requested | one rebuild | via a `get_exp` loop |
| --- | --- | --- |
| 1 | 43 ms | 197 ms |
| 2 | 46 ms | 261 ms |
| 3 | 46 ms | 319 ms |
| 6 (all) | **52 ms** | **485 ms** |

The rebuild is nearly flat in the number of types because the per-gene
denominator `sum_k phi[g, k] * theta[k]` runs over all `K` cell states (73 on
this reference) whichever types are wanted; selecting types only changes which
of those products are accumulated afterwards. So one type costs almost what all
of them do, and looping `get_exp` pays that shared denominator once per type —
about 9x for the six above.

```python
Z = result.rebuild_cell_type_z(cell_names=("tumor", "myeloid"))  # (N, G, 2)
Z_all = result.rebuild_cell_type_z(n_jobs=8)                     # (N, G, T)
```

Use `n_jobs` to thread it. Raises for `bayesprism`, whose `Z` is sampled rather
than determined by theta — those results carry it directly.

## Preprocessing (`scprism.pp`)

### `scprism.pp.get_exp_stat()`

```python
from scprism import pp

pp.get_exp_stat(
    sc_dat,
    cell_type_labels,
    cell_state_labels=None,
    gene_names=None,
    pseudo_count=0.1,
    cell_count_cutoff=50,
)
```

Compute BayesPrism-style marker statistics from a cell-by-gene reference
(dense `ndarray` or `scipy.sparse` matrix; CSR inputs are processed directly
over stored nonzeros via Welford/Chan updates without densifying the full
matrix). Returns one `DataFrame` per cell type with `pval_up_min` and `min_lfc`
columns, ready for `pp.select_marker()`.

- `pp.cleanup_genes()` filters configured gene groups and genes expressed in too
  few reference rows. Pass `custom_genelist={group_name: [gene_ids...]}` to
  filter by your own group→gene mapping instead of the vendored human/mouse
  table (`species` is ignored when this is given).
- `pp.select_gene_type()` retains broad GENCODE categories such as
  `"protein_coding"`, `"pseudogene"`, and `"lincRNA"`. Pass
  `custom_gene_categories={gene_id: category}` to filter by your own
  categorization instead of the vendored GENCODE v22 table.
- `pp.select_marker()` filters a reference to markers passing `pval_up_min` and
  `min_lfc` thresholds in the output of `pp.get_exp_stat()`.

These helpers return filtered matrices and gene names; they do not mutate the
input arrays.

## Tumor embedding

`res.learn_embedding()` requires a completed tumor-mode `SCPrism` result and
either an `eta_prior` matrix or a previous `EmbeddingResult` in `em_result`.
It defaults to `method="fixed_point"` (a deterministic constrained fixed-point
E-step); pass `method="gibbs"` (or alias `"bayesprism"`) for
BayesPrism-equivalent Monte Carlo EM. When `backend` is omitted, it inherits
the compute backend from `res`.

```python
embedding = res.learn_embedding(
    eta_prior=eta_prior,
    cycle=50,
    method="fixed_point",      # default: constrained fixed-point E-step
    backend=None,              # inherits res's compute backend
    compute_cv=False,          # set True for post-convergence Gibbs omega_cv
    cv_inference_options=None, # optional Gibbs options for the CV pass
    n_jobs=4,
)
```

`res.learn_embedding_nmf()` initializes the prior with scikit-learn NMF and then
runs the same conditional EM workflow:

```python
embedding = res.learn_embedding_nmf(
    n_programs=5,
    cycle=50,
    compute_cv=True,           # optional: single Gibbs pass at convergence for omega_cv
    n_jobs=4,
)
```

**How `method="fixed_point"` works:** Holding inferred non-malignant fractions
`theta_env` and updated non-malignant profiles `psi_env` fixed, each tumor's
residual malignant mass `tau_n = 1 - sum_e theta_{ne}` is redistributed across
programs `eta` via batched multiplicative fixed-point iterations (matrix
products on CPU, CUDA-graphed iterations on GPU). At convergence, expected
malignant sufficient statistics `Z_gp` are accumulated directly via a single
factored matrix product without materializing an `(N, G, K_prog)` tensor, and
passed to the exact same Numba Dai–Yuan MAP M-step as `method="gibbs"`. See
[Inference methods](inference_methods.md#constrained-fixed-point-tumor-program-embedding)
for the equations and accuracy/speed benchmarks.

**Hybrid uncertainty (`compute_cv=True`):** In conditional EM, `omega_cv` is
the conditional posterior coefficient of variation of program weights given the
converged program profiles `eta` and fixed non-malignant fractions `theta_env`.
Setting `compute_cv=True` with `method="fixed_point"` solves the exact
conditional fixed-point MAP on the final converged `eta` (`tol=1e-6`, up to
`max_iter=1000`, leaving the returned `omega` untouched), then runs a single
MAP-warm-started post-convergence conditional Gibbs pass on the matching
compute backend (or Numba CPU Gibbs if `backend="torch_mps"`). Because
warm-starting at the unimodal posterior mode eliminates uniform-start burn-in,
`cv_inference_options` defaults to `burn_in=50, chain_length=550, thinning=1`
(recovering `omega_cv` ~23× faster than 20-cycle GPU Gibbs MCEM at matching CV
accuracy); pass `cv_inference_options={"chain_length": 1000}` for ~28% tighter
CV estimates at the same runtime as a standard 1,000-iteration Gibbs pass.

Important result semantics:

- `eta_prior` and `eta` are shaped `(programs, genes)`.
- Each row of `eta` sums to one.
- `omega` is shaped `(samples, programs)`.
- Each `omega` row sums to the inferred malignant fraction `tau_n`, not to one.
- `omega_cv` (`(samples, programs)` or `None`) holds conditional posterior
  coefficients of variation for `omega`. It is always populated for
  `method="gibbs"`, and populated for `method="fixed_point"` when
  `compute_cv=True` (or `cv_inference_options` is passed).
- `control_param` records `method_requested`, `method_used`, `backend_used`,
  `compute_cv`, and (when hybrid CV ran) `cv_backend_used`,
  `cv_inference_options`, and `cv_warm_start`.
- `compute_elbo=True` records every cycle; a positive integer records at that
  interval.
- `em_result` resumes from a previous embedding result while preserving its
  prior and program names.

NMF initialization uses `scikit-learn`, a core `scprism` dependency.

## AnnData interoperability

`Prism.from_adata()` reads reference labels from `.obs`, gene names from
`.var_names`, sample names from the mixture `.obs_names`, and counts from `.X`
or a shared `counts_layer`.

```python
prism = Prism.from_adata(
    reference_adata,
    mixture_adata,
    cell_type_key="cell_type",
    cell_state_key="cell_state",
    malignant_key=None,
    counts_layer="counts",
)
```

If `counts_layer=None`, a guard rejects `.X` matrices whose maximum is at most
one because they are likely normalized rather than raw counts. Sparse matrices
are preserved without premature densification.

`res.to_adata()` returns a copy with labeled theta matrices in `.obsm` and
metadata, initial `Z`, and optional embedding outputs in `.uns`.

```python
adata_out = res.to_adata(
    mixture_adata,
    which_theta="final",
    embedding_result=embedding,
)
```

The input AnnData-like object is not mutated. The exported `Z` always comes
from `posterior_initial_cell_type`.

### Main exported keys

| Location | Key | Contents |
| --- | --- | --- |
| `.obsm` | `scprism_theta` | Initial or final cell-type fractions |
| `.obsm` | `scprism_theta_cv` | Matching coefficient of variation |
| `.uns` | `scprism_initial_cell_type_Z` | Per-type samples-by-genes DataFrames |
| `.obsm` | `scprism_embedding_omega` | Optional absolute tumor-program fractions |
| `.obsm` | `scprism_embedding_omega_cv` | Optional tumor-program posterior CVs |
| `.uns` | `scprism_embedding_eta` | Optional program-by-gene profiles |

All scprism-owned metadata uses the `scprism_` prefix.

## Common problems

- **No shared genes:** verify that reference and mixture use the same identifier
  system and versioning convention.
- **Very few shared genes:** check symbols versus Ensembl IDs before treating
  the result as meaningful.
- **No final theta:** rerun with `update_gibbs=True`, or request initial
  fractions.
- **Backend fallback warning:** inspect `control_param` to confirm which backend
  actually ran.
- **Normalized AnnData input:** provide a raw-count layer with
  `counts_layer=...`.

For statistical differences between backends, continue to
[Inference methods](inference_methods.md).
