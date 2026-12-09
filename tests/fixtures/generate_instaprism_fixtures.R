#!/usr/bin/env Rscript
# Generate R InstaPrism equivalence fixtures for the GBM dataset.
#
# Unlike generate_gbm_fixtures.R, this does NOT re-run BayesPrism's Gibbs
# sampler or reload the tutorial .rdata file. InstaPrism is a deterministic
# fixed-point method, so its reference values only need the already-committed
# phi_cs/phi_ct/mixture/map/key fixtures under tests/data/gbm/ -- reusing them
# directly guarantees byte-identical inputs against the existing BayesPrism
# fixtures, with no risk of drift from re-deriving the reference separately.
#
# Requires the InstaPrism R package (https://github.com/humengying0907/InstaPrism)
# and a local references/BayesPrism checkout for the `prism`/`refPhi` S4 class
# definitions (classes.R) InstaPrism's `input_type = "prism"` path expects.
#
# Exact versions used to generate the committed fixtures (both `references/`
# checkouts are gitignored -- record the commit here, not just the repo URL,
# since neither package pins releases tightly and results could otherwise
# silently drift on a future re-generation from a different commit):
#   references/BayesPrism  @ 19052052a6f30833b27e2148294459b0ba2f923e
#   references/InstaPrism  @ 7d3b57cde9342c5eac7282f4c2d8bff09f21e693
#
# Run from repo root:
#   Rscript tests/fixtures/generate_instaprism_fixtures.R
#
# Outputs to tests/data/gbm/ (committed -- small regardless of N, see the
# generator's own manifest for exact sizes):
#   gbm_theta_instaprism_ct.csv.gz  — R InstaPrism final cell-type theta (N x K_type)
#   gbm_theta_instaprism_cs.csv.gz  — R InstaPrism final cell-state theta (N x K_state)
#   gbm_instaprism_ctrl.csv.gz      — run parameters (n.iter, for Python to match)

DATA_DIR <- "tests/data/gbm"
R_SRC    <- "references/BayesPrism/BayesPrism/R"

if (!requireNamespace("InstaPrism", quietly = TRUE)) {
  stop(
    "InstaPrism R package not installed. Install from source:\n",
    '  install.packages("references/InstaPrism", repos = NULL, type = "source")\n',
    "(clone https://github.com/humengying0907/InstaPrism into references/InstaPrism first)"
  )
}
suppressPackageStartupMessages(library(InstaPrism))

classes_path <- file.path(R_SRC, "classes.R")
if (!file.exists(classes_path)) {
  stop("BayesPrism class definitions not found at ", classes_path,
       " -- clone https://github.com/Danko-Lab/BayesPrism into references/BayesPrism")
}
source(classes_path)

resolve_n_cores <- function() {
  override <- Sys.getenv("SCPRISM_R_N_CORES", unset = "")
  if (nzchar(override)) return(as.integer(override))
  detected <- parallel::detectCores(logical = FALSE)
  if (is.na(detected) || detected < 1) return(1L)
  max(1L, as.integer(floor(detected / 2)))
}
N_CORES <- resolve_n_cores()

read_csv_matrix <- function(path) {
  df <- read.csv(path, row.names = 1, check.names = FALSE)
  as.matrix(df)
}

cat("Loading committed GBM fixtures from", DATA_DIR, "...\n")
phi_cs <- read_csv_matrix(file.path(DATA_DIR, "gbm_phi_cs.csv.gz"))
phi_ct <- read_csv_matrix(file.path(DATA_DIR, "gbm_phi_ct.csv.gz"))
mixture <- read_csv_matrix(file.path(DATA_DIR, "gbm_mixture.csv.gz"))
map_df <- read.csv(file.path(DATA_DIR, "gbm_map.csv.gz"), check.names = FALSE)
key <- trimws(readLines(file.path(DATA_DIR, "gbm_key.txt")))
pseudo_min <- as.numeric(trimws(readLines(file.path(DATA_DIR, "gbm_pseudo_min.txt"))))

map_list <- split(map_df$cell_state, map_df$cell_type)
# Preserve phi_ct's row order (setClass("prism") validity requires
# names(map) == rownames(phi_cellType@phi) exactly, not just as a set).
map_list <- map_list[rownames(phi_ct)]

cat(sprintf(
  "phi_cs: %d x %d, phi_ct: %d x %d, mixture: %d x %d\n",
  nrow(phi_cs), ncol(phi_cs), nrow(phi_ct), ncol(phi_ct), nrow(mixture), ncol(mixture)
))

myPrism <- new(
  "prism",
  phi_cellState = new("refPhi", phi = phi_cs, pseudo.min = pseudo_min),
  phi_cellType  = new("refPhi", phi = phi_ct, pseudo.min = pseudo_min),
  map           = map_list,
  key           = key,
  mixture       = mixture
)
cat("Constructed `prism` object from committed fixtures.\n")

N_ITER <- max(100, 2 * nrow(phi_cs))
cat(sprintf("\nRunning InstaPrism (n.iter=%d, n.core=%d) ...\n", N_ITER, N_CORES))
res <- InstaPrism(
  bulk_Expr = NULL,
  refPhi_cs = NULL,
  input_type = "prism",
  prismObj = myPrism,
  n.iter = N_ITER,
  n.core = N_CORES
)
cat("Done.\n")

theta_ct <- t(res@Post.ini.ct@theta)  # (N x K_type), matching Python's (samples, cell_types)
theta_cs <- t(res@Post.ini.cs@theta)  # (N x K_state)
rownames(theta_ct) <- rownames(mixture)
rownames(theta_cs) <- rownames(mixture)

write.csv(theta_ct, gzfile(file.path(DATA_DIR, "gbm_theta_instaprism_ct.csv.gz")))
write.csv(theta_cs, gzfile(file.path(DATA_DIR, "gbm_theta_instaprism_cs.csv.gz")))

ctrl_df <- data.frame(n_iter = N_ITER, alpha = 1, n_cores = N_CORES)
write.csv(ctrl_df, gzfile(file.path(DATA_DIR, "gbm_instaprism_ctrl.csv.gz")), row.names = FALSE)

cat("\nFixtures written to", DATA_DIR, ":\n")
cat("  gbm_theta_instaprism_ct.csv.gz\n")
cat("  gbm_theta_instaprism_cs.csv.gz\n")
cat("  gbm_instaprism_ctrl.csv.gz\n")
