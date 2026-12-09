#!/usr/bin/env Rscript
# Generate test fixtures for scprism unit tests.
# Run from the repo root: Rscript tests/fixtures/generate_fixtures.R
# Outputs CSV files to tests/data/
# No external package dependencies — only base R + the local reference sources.
#
# Exact BayesPrism commit used to generate the currently-committed fixtures:
# NOT RECORDED (same gap as generate_gbm_fixtures.R -- see that script's
# header). Record the commit here if you regenerate these.


set.seed(42)

R_SRC <- "references/BayesPrism/BayesPrism/R"
source(file.path(R_SRC, "new_prism.R"))  # norm.to.one, collapse, filter.bulk.outlier

outdir <- "tests/data"
dir.create(outdir, showWarnings = FALSE)

K_state <- 5   # cell states A1, A2, B1, B2, C1
K_type  <- 3   # cell types  A, B, C
G       <- 100
N       <- 5

cell_type_labels  <- c("A", "A", "B", "B", "C")
cell_state_labels <- c("A1", "A2", "B1", "B2", "C1")

# ---------- reference (K_state x G raw counts) ----------
ref_raw <- matrix(
  rpois(K_state * G, lambda = 50),
  nrow = K_state,
  dimnames = list(cell_state_labels, paste0("G", seq_len(G)))
)
write.csv(ref_raw, file.path(outdir, "ref_raw.csv"))

# ---------- norm.to.one ----------
phi_cs <- norm.to.one(ref_raw, pseudo.min = 1e-8)
write.csv(phi_cs, file.path(outdir, "phi_cs_norm.csv"))

# ---------- collapse to cell types + norm ----------
ref_ct_raw <- collapse(ref = ref_raw, labels = cell_type_labels)
write.csv(ref_ct_raw, file.path(outdir, "ref_ct_collapsed.csv"))

phi_ct <- norm.to.one(ref_ct_raw, pseudo.min = 1e-8)
write.csv(phi_ct, file.path(outdir, "phi_ct_norm.csv"))

# ---------- ground-truth theta (Dirichlet via gamma trick, no MCMCpack) ----------
rdirichlet_base <- function(n, alpha) {
  k <- length(alpha)
  x <- matrix(rgamma(n * k, shape = rep(alpha, each = n)), nrow = n, ncol = k)
  x / rowSums(x)
}
theta_true <- rdirichlet_base(N, rep(1, K_type))
rownames(theta_true) <- paste0("sample", seq_len(N))
colnames(theta_true) <- rownames(ref_ct_raw)
write.csv(theta_true, file.path(outdir, "theta_true.csv"))

# ---------- mixture (N x G Poisson counts) ----------
depth <- 1e4
mixture <- matrix(0, nrow = N, ncol = G,
                  dimnames = list(rownames(theta_true), colnames(phi_ct)))
for (n in seq_len(N)) {
  mean_expr <- as.numeric(theta_true[n, ] %*% phi_ct) * depth
  mixture[n, ] <- rpois(G, mean_expr)
}
write.csv(mixture, file.path(outdir, "mixture.csv"))

# ---------- filter_bulk_outlier ----------
mixture_filtered <- filter.bulk.outlier(mixture,
                                        outlier.cut = 0.01,
                                        outlier.fraction = 0.1)
write.csv(mixture_filtered, file.path(outdir, "mixture_filtered.csv"))

# ---------- Gibbs sampling fixtures ----------
# Purpose-built dataset: high depth (concentrated posterior) so R and Python
# chains converge to the same posterior mean despite RNG differences.
source(file.path(R_SRC, "run_gibbs.R"))

set.seed(99)
K_gibbs <- 3
G_gibbs <- 60

# Reference: each cell type highly expresses a distinct 20-gene block.
# This makes the cell types clearly distinguishable and the posterior concentrated.
ref_gibbs <- matrix(1, nrow = K_gibbs, ncol = G_gibbs,
                    dimnames = list(c("T1","T2","T3"), paste0("G", seq_len(G_gibbs))))
ref_gibbs[1,  1:20] <- 200   # T1 marker genes
ref_gibbs[2, 21:40] <- 200   # T2 marker genes
ref_gibbs[3, 41:60] <- 200   # T3 marker genes
phi_gibbs <- norm.to.one(ref_gibbs, pseudo.min = 1e-8)
write.csv(phi_gibbs, file.path(outdir, "gibbs_phi.csv"))

# Fixed theta (not random) to avoid extreme values
theta_gibbs_true <- matrix(
  c(0.60, 0.25, 0.15,
    0.10, 0.55, 0.35,
    0.30, 0.10, 0.60,
    0.45, 0.40, 0.15,
    0.20, 0.30, 0.50),
  nrow = 5, ncol = K_gibbs, byrow = TRUE,
  dimnames = list(paste0("s", seq_len(5)), c("T1","T2","T3"))
)
write.csv(theta_gibbs_true, file.path(outdir, "gibbs_theta_true.csv"))

# Mixture: very high depth so posterior is concentrated → chains converge fast
depth_gibbs <- 5e4
mixture_gibbs <- matrix(0, nrow = 5, ncol = G_gibbs,
                        dimnames = list(rownames(theta_gibbs_true), colnames(phi_gibbs)))
for (n in seq_len(5)) {
  mixture_gibbs[n, ] <- rpois(G_gibbs, as.numeric(theta_gibbs_true[n, ] %*% phi_gibbs) * depth_gibbs)
}
write.csv(mixture_gibbs, file.path(outdir, "gibbs_mixture.csv"))

# Run Gibbs: chain_length=2000, burn_in=1000, thinning=2 → 500 retained samples
chain_length <- 2000
burn_in      <- 1000
thinning     <- 2
alpha        <- 1e-8

gibbs_idx <- get.gibbs.idx(list(chain.length=chain_length, burn.in=burn_in, thinning=thinning))

gibbs_theta <- matrix(NA, nrow=5, ncol=K_gibbs,
                      dimnames=list(rownames(theta_gibbs_true), c("T1","T2","T3")))
for (n in seq_len(5)) {
  set.seed(42 + n)
  res <- sample.Z.theta_n(X_n = mixture_gibbs[n, ], phi = phi_gibbs,
                           alpha = alpha, gibbs.idx = gibbs_idx)
  gibbs_theta[n, ] <- res$theta_n
}
write.csv(gibbs_theta, file.path(outdir, "gibbs_theta_ini.csv"))

cat("Fixtures written to", outdir, "\n")
