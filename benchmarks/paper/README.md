# Technical Note Benchmark Suite (`benchmarks/paper/`)

Reproducible benchmark scripts backing the figures and tables in the `scprism` technical note. Every script writes structured JSON (with hardware/software/git metadata) plus NPZ posterior arrays where needed for plotting.

## Experiments

| Script | Output(s) | Measures |
| --- | --- | --- |
| `bench_gbm_deconv.py` (B1) | `b1_gbm_deconv.json`, `b1_gbm_deconv_arrays.npz` | Isolated-process TCGA-GBM (`N=169, G=16,145, K=73, C=6`) deconvolution wall time, phase breakdown (initial / reference update / final theta), peak host RSS & GPU VRAM, and concordance (`r`, Spearman `rho`, RMSE, MAE, `max_abs_diff`) vs. R BayesPrism & R InstaPrism. |
| `bench_r_gbm.R` (B1-R) | `b1_r_gbm.json` | Companion head-to-head R BayesPrism (`run.prism`, `learn.embedding.nmf`) and R InstaPrism (`InstaPrism`) wall time & peak RSS (`VmHWM`) on the exact committed `tests/data/gbm/` matrices. |
| `bench_scaling.py` (B2) | `b2_scaling.json` | Cohort scaling (`N = 50 -> 5,000`, tumor & non-tumor), sparse scRNA-seq reference collapse (`Prism.from_counts` for `M = 1k -> 250k` cells), and `rebuild_cell_type_z` / `get_exp` latency & memory. |
| `bench_ablations.py` (B3) | `b3_ablations.json` | Strong CPU thread scaling (`n_jobs = 1..max`), `opt_max_iter=500` vs `100000` speed/drift tradeoff, `keep_cell_state_z=False` vs `True` memory savings, and GPU Gibbs ablation (fused Triton exact and Poisson vs eager PyTorch exact and Poisson). |
| `bench_embedding.py` (B4) | `b4_embedding.json`, `b4_embedding_arrays.npz` | Tumor-program embedding (`learn_embedding`, `K=5`, `cycle=20`) wall time, E-step vs M-step split, VRAM, ELBO trajectory, tumor-mass conservation, and cross-method `omega`/`eta` concordance. |
| `bench_ground_truth.py` (B5) | `b5_ground_truth.json`, `b5_ground_truth_arrays.npz` | Multi-regime pseudobulk ground-truth accuracy (non-tumor, heterogeneous tumor, low depth) and posterior uncertainty informativeness (`theta_cv` vs empirical error). |
| `bench_hybrid_cv.py` (B6) | `b6_hybrid_cv.json`, `b6_hybrid_cv_arrays.npz` | Hybrid `compute_cv=True` deconvolution (`theta_cv`) and 20-cycle tumor-program embedding (`omega_cv`) wall time, VRAM, and posterior CV concordance vs. full Gibbs and R BayesPrism. |
| `fetch_real_cohorts.py` | `data/real_benchmarks/manifest.json` | Reproducible open-access downloader and SHA-256 verifier for the GTEx v8 + Eraslan et al. (2022) snRNA-seq cohort and the TCGA-BRCA + Wu et al. (2021) + PanCanAtlas ABSOLUTE/PAM50 cohort. |
| `bench_gtex_cohort.py` (B7) | `b7_gtex_cohort.json`, `b7_gtex_cohort_arrays.npz` | Real population-scale non-tumor benchmark: 209,126-nucleus Eraslan snRNA-seq sparse collapse (114 states / 44 types) + 4,288 site-matched GTEx v8 bulk samples, tissue-signature AUROC, 25 donor-tissue matched snRNA-seq pairs, and 4-fold leave-donor-out pseudobulks. |
| `bench_brca_cohort.py` (B8) | `b8_brca_cohort.json`, `b8_brca_cohort_arrays.npz` | Real oncology cohort benchmark: 100,064-cell Wu et al. (2021) sparse collapse (29 states / 9 types) + 1,095 PAM50-labeled TCGA-BRCA primary tumors (+ 113 matched normals), DNA ABSOLUTE tumor purity validation (`n=1,046`), 5-fold leave-patient-out pseudobulks, and 20-cycle tumor-program embedding vs. PAM50 subtypes. |

## Usage

Quick smoke test (~1–2 min):

```bash
bash benchmarks/paper/run_all.sh --preset quick --n-jobs 8
```

Full paper suite on a GPU workstation:

```bash
bash benchmarks/paper/run_all.sh --preset paper --n-jobs 8 --repeats 3 \
  --out-dir benchmarks/paper/results/workstation_rtx5080
```

Full server run (adds slow NumPy Gibbs, non-Triton CUDA Gibbs, and R BayesPrism/InstaPrism timing when R packages are installed):

```bash
bash benchmarks/paper/run_all.sh --preset server --n-jobs 16 --repeats 3 \
  --run-r-embedding --out-dir benchmarks/paper/results/server_a100
```

Outputs under `benchmarks/paper/results/` are gitignored and designed to be consumed directly by downstream figure-generation scripts.
