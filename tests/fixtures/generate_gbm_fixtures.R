#!/usr/bin/env Rscript
# Generate GBM deconvolution and tumor-embedding equivalence fixtures.
#
# Mirrors the published BayesPrism tutorial workflow exactly:
#   1. cleanup.genes  (removes Rb/Mrp/chrM/MALAT1/chrX/chrY, exp.cells=5)
#   2. select.gene.type  (keeps protein_coding genes only)
#   3. new.prism on all 169 bulk samples
#   4. run.prism (chain_length=1000, configurable parallelism)
#   5. learn.embedding.nmf (K=5, cycle=20), unless --deconvolution-only
#
# Requires the tutorial data file at:
#   references/BayesPrism/tutorial.dat/tutorial.gbm.rdata
#
# Exact BayesPrism commit used to generate the currently-committed fixtures
# under tests/data/gbm/: NOT RECORDED. references/ is gitignored and no prior
# run of this script noted which checkout it used (checked git history of
# tests/data/gbm/gbm_phi_cs.csv.gz back to its first commit -- no version
# reference anywhere). If you regenerate these fixtures, record the commit
# you used here (e.g. `git -C references/BayesPrism rev-parse HEAD`) so this
# doesn't happen again.
#
# Run from repo root:
#   /opt/homebrew/bin/Rscript tests/fixtures/generate_gbm_fixtures.R
# Generate only deconvolution fixtures:
#   Rscript tests/fixtures/generate_gbm_fixtures.R --deconvolution-only
# Override the default worker count:
#   SCPRISM_R_N_CORES=8 Rscript tests/fixtures/generate_gbm_fixtures.R
# More workers can increase peak memory use during Gibbs sampling and NMF.
#
# Outputs to tests/generated/gbm/:
#   gbm_raw_reference_counts.csv.gz
#                             — raw scRNA-seq counts from tutorial.gbm.rdata (cells x genes)
#   gbm_raw_bulk_counts.csv.gz
#                             — raw bulk counts from tutorial.gbm.rdata (samples x genes)
#   gbm_cell_metadata.csv.gz  — row-aligned cell_type and cell_state labels for raw reference
#   gbm_reference_counts_filtered_pc.csv.gz
#                             — reference counts after tutorial cleanup + protein-coding filter
#   gbm_phi_cs.csv.gz         — cell-state phi (K_state x G)
#   gbm_phi_ct.csv.gz         — cell-type phi  (K_type x G)
#   gbm_mixture.csv.gz        — bulk counts    (N x G)
#   gbm_map.csv.gz            — cell_type, cell_state mapping
#   gbm_key.txt               — malignant cell type name
#   gbm_pseudo_min.txt        — pseudo.min value
#   gbm_theta_ini_ct.csv.gz   — R initial cell-type theta (N x K_type)
#   gbm_theta_final.csv.gz    — R final theta after reference update (N x K_type)
#   gbm_ctrl.csv.gz           — run parameters (for Python to use identical settings)
#
# Outputs to tests/generated/gbm_embedding/ unless --deconvolution-only:
#   embedding_eta_prior.csv.gz
#   embedding_eta_post.csv.gz
#   embedding_omega.csv.gz
#   embedding_elbo.csv.gz
#   embedding_ctrl.csv.gz
#
# Generated outputs are written to tests/generated/gbm/ and are intentionally
# gitignored. The committed tests/data/gbm/ fixtures are kept for lightweight
# smoke tests only.

TUTORIAL_DAT <- "references/BayesPrism/tutorial.dat/tutorial.gbm.rdata"
R_SRC        <- "references/BayesPrism/BayesPrism/R"
EXTDATA      <- "references/BayesPrism/BayesPrism/inst/extdata"
OUTDIR       <- "tests/generated/gbm"
EMBEDDING_OUTDIR <- "tests/generated/gbm_embedding"

usage <- paste(
  "Usage: Rscript tests/fixtures/generate_gbm_fixtures.R",
  "[--deconvolution-only]"
)
args <- commandArgs(trailingOnly = TRUE)
if (length(args) > 1 || (length(args) == 1 && args[[1]] != "--deconvolution-only")) {
  stop(usage, call. = FALSE)
}
DECONVOLUTION_ONLY <- length(args) == 1

resolve_n_cores <- function() {
  override <- Sys.getenv("SCPRISM_R_N_CORES", unset = "")
  if (nzchar(override)) {
    parsed <- suppressWarnings(as.numeric(override))
    if (!grepl("^[1-9][0-9]*$", override) ||
        !is.finite(parsed) ||
        parsed > .Machine$integer.max) {
      stop("SCPRISM_R_N_CORES must be a positive integer")
    }
    return(as.integer(parsed))
  }

  detected <- parallel::detectCores(logical = FALSE)
  if (is.na(detected) || detected < 1) {
    return(1L)
  }
  max(1L, as.integer(floor(detected / 2)))
}

N_CORES <- resolve_n_cores()

if (!file.exists(TUTORIAL_DAT)) {
  cat("Tutorial data not found:", TUTORIAL_DAT, "\n")
  cat("Skipping GBM fixture generation.\n")
  quit(status = 0)
}

USE_INSTALLED_BAYESPRISM <- requireNamespace("BayesPrism", quietly = TRUE)

if (USE_INSTALLED_BAYESPRISM) {
  cat("Using installed BayesPrism package for fixture generation.\n")
  suppressPackageStartupMessages(library(BayesPrism))
  valid.opt.control <- getFromNamespace("valid.opt.control", "BayesPrism")
  valid.gibbs.control <- getFromNamespace("valid.gibbs.control", "BayesPrism")
} else {
  cat("Installed BayesPrism package not found; falling back to local R sources.\n")

# ---------------------------------------------------------------------------
# Source all needed R files
# ---------------------------------------------------------------------------
for (f in c("classes.R", "JointPost_functions.R", "generic.R",
            "new_prism.R", "process_input.R", "run_gibbs.R", "run_prism.R",
            "Rcgminu.R", "update_reference.R",
            "optim_functions_MAP.R", "optim_functions_MLE.R",
            "extract_result.R")) {
  path <- file.path(R_SRC, f)
  if (file.exists(path)) source(path)
}

# ---------------------------------------------------------------------------
# Patch assign.category to read genelists from local inst/extdata/
# (avoids requiring the BayesPrism package to be installed)
# ---------------------------------------------------------------------------
assign.category <- function(input.genes, species = c("mm", "hs")) {
  stopifnot(length(species) == 1 & species %in% c("hs", "mm"))

  fname <- if (species == "hs") "genelist.hs.new.txt" else "genelist.mm.new.txt"
  gene.list <- read.table(file.path(EXTDATA, fname),
                          sep = "\t", header = FALSE, stringsAsFactors = FALSE)

  gene.list[, 3] <- toupper(gene.list[, 3])
  input.genes    <- toupper(input.genes)

  if (sum(substr(input.genes, 1, 3) == "ENS") > length(input.genes) * 0.8) {
    cat("EMSEMBLE IDs detected.\n")
    input.genes.short <- unlist(lapply(input.genes,
                                       function(gene.id) strsplit(gene.id, split = "\\.")[[1]][1]))
    gene.df <- gene.list[, c(1, 2)]
  } else {
    cat("Gene symbols detected. Recommend to use EMSEMBLE IDs for more unique mapping.\n")
    input.genes.short <- input.genes
    gene.df <- gene.list[, c(1, 3)]
  }

  gene.group.matrix <- do.call(cbind.data.frame,
    lapply(unique(gene.df[, 1]),
           function(gene.group.i)
             input.genes.short %in% gene.df[gene.df[, 1] == gene.group.i, 2]))
  colnames(gene.group.matrix) <- unique(gene.df[, 1])
  rownames(gene.group.matrix) <- input.genes
  return(gene.group.matrix)
}

# ---------------------------------------------------------------------------
# Patch select.gene.type to read gencode annotation from local inst/extdata/
# ---------------------------------------------------------------------------
select.gene.type <- function(input, gene.type) {
  stopifnot(all(gene.type %in% c("protein_coding", "pseudogene", "lincRNA")))

  input.genes <- colnames(input)
  gene.list   <- read.table(file.path(EXTDATA, "gencode.v22.broad.category.txt"),
                             sep = "\t", header = FALSE, stringsAsFactors = FALSE)

  if (sum(substr(input.genes, 1, 3) == "ENS") > length(input.genes) * 0.8) {
    cat("EMSEMBLE IDs detected.\n")
    input.genes <- unlist(lapply(input.genes,
                                 function(gene.id) strsplit(gene.id, split = "\\.")[[1]][1]))
    gene.df <- gene.list[match(input.genes, gene.list[, 8]), c(8, 9)]
  } else {
    cat("Gene symbols detected. Recommend to use EMSEMBLE IDs for more unique mapping.\n")
    gene.df <- gene.list[match(input.genes, gene.list[, 5]), c(5, 9)]
  }
  colnames(gene.df) <- c("gene.name", "category")

  selected.gene.idx <- gene.df$category %in% gene.type
  cat("number of genes retained in each category: \n")
  print(table(gene.df[selected.gene.idx, "category"]))

  return(input[, selected.gene.idx])
}

# ---------------------------------------------------------------------------
# Patch functions to remove BayesPrism::: namespace calls and replace
# snowfall with parallel::mclapply for multi-core support
# ---------------------------------------------------------------------------
cat(sprintf("Using %d cores\n", N_CORES))

# optimize.psi: replaces snowfall version in optim_functions_MAP.R
optimize.psi <- function(phi, Z_gt, prior.num, opt.control) {
  phi.dimnames <- dimnames(phi)
  dimnames(phi) <- NULL
  dimnames(Z_gt) <- NULL
  opt.control$n.cores <- NULL
  Z_t <- colSums(Z_gt)

  cpu.fun <- function(t) {
    Rcgminu(par = rep(0, ncol(phi)),
            fn  = log.posterior.gamma,
            gr  = log.posterior.gamma.grad,
            control   = opt.control,
            phi_t     = phi[t, ],
            phi_t.log = log(phi[t, ]),
            Z_gt.t    = Z_gt[, t],
            Z_t.t     = Z_t[t],
            prior.num = prior.num)
  }
  opt.res   <- parallel::mclapply(seq_len(nrow(phi)), cpu.fun, mc.cores = N_CORES)
  value     <- sum(unlist(lapply(opt.res, "[[", "value")))
  opt.gamma <- do.call(rbind, lapply(opt.res, "[[", "par"))
  opt.gamma[apply(abs(opt.gamma), 1, max) > 20, ] <- 0
  psi <- transform.phi(phi, opt.gamma)
  dimnames(psi) <- phi.dimnames
  list(psi = psi, value = value)
}

# run.gibbs.refPhi.ini: removes BayesPrism::: calls, uses mclapply
run.gibbs.refPhi.ini <- function(gibbsSampler.obj, compute.elbo) {
  phi          <- gibbsSampler.obj@reference@phi
  X            <- gibbsSampler.obj@X
  gibbs.control <- gibbsSampler.obj@gibbs.control
  alpha        <- gibbs.control$alpha
  gibbs.idx    <- get.gibbs.idx(gibbs.control)
  seed         <- gibbs.control$seed

  cat("Start run... \n")
  cpu.fun <- function(n) {
    if (!is.null(seed)) set.seed(seed)
    cat(n, " ")
    sample.Z.theta_n(X_n = X[n, ], phi = phi, alpha = alpha,
                     gibbs.idx = gibbs.idx, compute.elbo = compute.elbo)
  }
  gibbs.list <- parallel::mclapply(seq_len(nrow(X)), cpu.fun, mc.cores = N_CORES)
  cat("\n")

  newJointPost(bulkID   = rownames(X),
               geneID   = colnames(X),
               cellType = rownames(phi),
               gibbs.list = gibbs.list)
}

# run.gibbs.refPhi.final: removes BayesPrism::: calls, uses mclapply
run.gibbs.refPhi.final <- function(gibbsSampler.obj, compute.elbo) {
  phi           <- gibbsSampler.obj@reference@phi
  X             <- gibbsSampler.obj@X
  gibbs.control <- gibbsSampler.obj@gibbs.control
  alpha         <- gibbs.control$alpha
  gibbs.idx     <- get.gibbs.idx(gibbs.control)
  seed          <- gibbs.control$seed

  cat("Start run... \n")
  cpu.fun <- function(n) {
    if (!is.null(seed)) set.seed(seed)
    cat(n, " ")
    sample.theta_n(X_n = X[n, ], phi = phi, alpha = alpha, gibbs.idx = gibbs.idx)
  }
  gibbs.list <- parallel::mclapply(seq_len(nrow(X)), cpu.fun, mc.cores = N_CORES)
  cat("\n")

  newThetaPost(bulkID   = rownames(X),
               cellType = rownames(phi),
               gibbs.list = gibbs.list)
}

# run.gibbs.refTumor: removes BayesPrism::: calls and always-snowfall, uses mclapply
run.gibbs.refTumor <- function(gibbsSampler.obj) {
  psi_mal       <- gibbsSampler.obj@reference@psi_mal
  psi_env       <- gibbsSampler.obj@reference@psi_env
  key           <- gibbsSampler.obj@reference@key
  X             <- gibbsSampler.obj@X
  gibbs.control <- gibbsSampler.obj@gibbs.control
  alpha         <- gibbs.control$alpha
  gibbs.idx     <- get.gibbs.idx(gibbs.control)
  seed          <- gibbs.control$seed

  cat("Start run... \n")
  gibbs.list <- parallel::mclapply(seq_len(nrow(X)), function(n) {
    if (!is.null(seed)) set.seed(seed)
    phi_n <- rbind(psi_mal[n, ], psi_env)
    nz    <- apply(phi_n, 2, max) > 0
    sample.theta_n(X_n = X[n, nz], phi = phi_n[, nz, drop = FALSE],
                   alpha = alpha, gibbs.idx = gibbs.idx)
  }, mc.cores = N_CORES)
  cat("\n")

  newThetaPost(bulkID   = rownames(X),
               cellType = c(key, rownames(psi_env)),
               gibbs.list = gibbs.list)
}
}

# ---------------------------------------------------------------------------
# Load tutorial data
# ---------------------------------------------------------------------------
cat("Loading tutorial data ...\n")
load(TUTORIAL_DAT)
# Provides: bk.dat, sc.dat, cell.type.labels, cell.state.labels
cat(sprintf("Raw sc.dat: %d cells x %d genes\n", nrow(sc.dat), ncol(sc.dat)))
cat(sprintf("Bulk data:  %d samples x %d genes\n", nrow(bk.dat), ncol(bk.dat)))

dir.create(OUTDIR, showWarnings = FALSE, recursive = TRUE)

# ---------------------------------------------------------------------------
# Export Python-native tutorial inputs.
#
# The published tutorial ships these objects inside tutorial.gbm.rdata.  The
# files below make the same data available to pure-Python notebooks without
# requiring users to install R or parse .rdata files.
# ---------------------------------------------------------------------------
cat("\nWriting Python-native tutorial input files ...\n")
cell.ids <- rownames(sc.dat)
if (is.null(cell.ids)) cell.ids <- paste0("cell_", seq_len(nrow(sc.dat)))
sample.ids <- rownames(bk.dat)
if (is.null(sample.ids)) sample.ids <- paste0("sample_", seq_len(nrow(bk.dat)))

rownames(sc.dat) <- cell.ids
rownames(bk.dat) <- sample.ids

cell.metadata <- data.frame(
  cell_id = cell.ids,
  cell_type = as.character(cell.type.labels),
  cell_state = as.character(cell.state.labels),
  stringsAsFactors = FALSE
)

write.csv(sc.dat, gzfile(file.path(OUTDIR, "gbm_raw_reference_counts.csv.gz")))
write.csv(bk.dat, gzfile(file.path(OUTDIR, "gbm_raw_bulk_counts.csv.gz")))
write.csv(cell.metadata, gzfile(file.path(OUTDIR, "gbm_cell_metadata.csv.gz")),
          row.names = FALSE)

# ---------------------------------------------------------------------------
# Gene filtering — exact tutorial pipeline
# ---------------------------------------------------------------------------
cat("\nFiltering genes (cleanup.genes) ...\n")
sc.dat.filtered <- cleanup.genes(
  sc.dat,
  input.type = "count.matrix",
  species    = "hs",
  gene.group = c("Rb", "Mrp", "other_Rb", "chrM", "MALAT1", "chrX", "chrY"),
  exp.cells  = 5
)
cat(sprintf("Genes after cleanup.genes: %d\n", ncol(sc.dat.filtered)))

cat("\nSelecting protein-coding genes (select.gene.type) ...\n")
sc.dat.filtered.pc <- select.gene.type(sc.dat.filtered, gene.type = "protein_coding")
cat(sprintf("Genes after select.gene.type: %d\n", ncol(sc.dat.filtered.pc)))
write.csv(sc.dat.filtered.pc,
          gzfile(file.path(OUTDIR, "gbm_reference_counts_filtered_pc.csv.gz")))

# ---------------------------------------------------------------------------
# Build prism object (all 169 bulk samples)
# ---------------------------------------------------------------------------
cat("\nBuilding prism object ...\n")
set.seed(42)
myPrism <- new.prism(
  reference        = sc.dat.filtered.pc,
  mixture          = bk.dat,
  input.type       = "count.matrix",
  cell.type.labels = cell.type.labels,
  cell.state.labels= cell.state.labels,
  key              = "tumor",
  outlier.cut      = 0.01,
  outlier.fraction = 0.1,
  pseudo.min       = 1e-8
)
cat(sprintf("Prism built. Genes: %d, bulk samples: %d\n",
            ncol(myPrism@mixture), nrow(myPrism@mixture)))

# ---------------------------------------------------------------------------
# Run BayesPrism
# ---------------------------------------------------------------------------
CHAIN_LENGTH <- 1000
BURN_IN      <- 500
THINNING     <- 2
SEED         <- 123
ALPHA        <- 1

gibbs.ctrl <- list(chain.length = CHAIN_LENGTH,
                   burn.in      = BURN_IN,
                   thinning     = THINNING,
                   n.cores      = N_CORES,
                   seed         = SEED,
                   alpha        = ALPHA)

opt.ctrl <- list(maxit     = 500,
                 tol       = 0,
                 maxNA     = 500,
                 n.cores   = N_CORES,
                 optimizer = "MAP",
                 sigma     = 2)
opt.ctrl   <- valid.opt.control(opt.ctrl)
gibbs.ctrl <- valid.gibbs.control(gibbs.ctrl)

cat(sprintf("\nRunning BayesPrism (n.cores=%d, chain_length=%d) ...\n", N_CORES, CHAIN_LENGTH))
bp.res <- run.prism(prism         = myPrism,
                    n.cores       = N_CORES,
                    update.gibbs  = TRUE,
                    gibbs.control = gibbs.ctrl,
                    opt.control   = opt.ctrl)
cat("Done.\n")

# ---------------------------------------------------------------------------
# Extract results and save fixtures
# ---------------------------------------------------------------------------
outdir <- OUTDIR
dir.create(outdir, showWarnings = FALSE, recursive = TRUE)

# Convenience aliases
phi.cs     <- myPrism@phi_cellState@phi
phi.ct     <- myPrism@phi_cellType@phi
mix        <- myPrism@mixture
pseudo.min <- myPrism@phi_cellState@pseudo.min

# Initial cell-type theta
theta.ini.cs <- bp.res@posterior.initial.cellState@theta
rownames(theta.ini.cs) <- rownames(mix)
colnames(theta.ini.cs) <- rownames(phi.cs)
write.csv(theta.ini.cs, gzfile(file.path(outdir, "gbm_theta_ini_cs.csv.gz")))

theta.ini.ct <- bp.res@posterior.initial.cellType@theta
rownames(theta.ini.ct) <- rownames(mix)
colnames(theta.ini.ct) <- rownames(phi.ct)
write.csv(theta.ini.ct, gzfile(file.path(outdir, "gbm_theta_ini_ct.csv.gz")))

# Initial cell-state theta CV. R mergeK does not expose cell-type theta.cv,
# so avoid generating a misleading merged fixture.
theta.cv.ini.cs <- bp.res@posterior.initial.cellState@theta.cv
if (length(theta.cv.ini.cs) > 0) {
  rownames(theta.cv.ini.cs) <- rownames(mix)
  colnames(theta.cv.ini.cs) <- rownames(phi.cs)
  write.csv(theta.cv.ini.cs, gzfile(file.path(outdir, "gbm_theta_cv_ini_cs.csv.gz")))
}

# Final theta
theta.final <- get.fraction(bp = bp.res, which.theta = "final", state.or.type = "type")
write.csv(theta.final, gzfile(file.path(outdir, "gbm_theta_final.csv.gz")))

# Final theta CV
theta.cv.final <- bp.res@posterior.theta_f@theta.cv
rownames(theta.cv.final) <- rownames(theta.final)
colnames(theta.cv.final) <- colnames(theta.final)
write.csv(theta.cv.final, gzfile(file.path(outdir, "gbm_theta_cv_final.csv.gz")))

# Updated reference
if (is(bp.res@reference.update, "refTumor")) {
  write.csv(bp.res@reference.update@psi_mal,
            gzfile(file.path(outdir, "gbm_psi_mal.csv.gz")))
  write.csv(bp.res@reference.update@psi_env,
            gzfile(file.path(outdir, "gbm_psi_env.csv.gz")))
} else if (is(bp.res@reference.update, "refPhi")) {
  write.csv(bp.res@reference.update@phi,
            gzfile(file.path(outdir, "gbm_psi.csv.gz")))
}

# Reference matrices and mixture
write.csv(phi.cs,  gzfile(file.path(outdir, "gbm_phi_cs.csv.gz")))
write.csv(phi.ct,  gzfile(file.path(outdir, "gbm_phi_ct.csv.gz")))
write.csv(mix,     gzfile(file.path(outdir, "gbm_mixture.csv.gz")))

# Map: cell_type -> cell_state (two-column CSV)
map.df <- do.call(rbind, lapply(names(myPrism@map), function(ct) {
  data.frame(cell_type  = ct,
             cell_state = myPrism@map[[ct]],
             stringsAsFactors = FALSE)
}))
write.csv(map.df, gzfile(file.path(outdir, "gbm_map.csv.gz")), row.names = FALSE)

# Key and pseudo_min (small plain-text files — no benefit from compression)
writeLines(myPrism@key,               file.path(outdir, "gbm_key.txt"))
writeLines(as.character(pseudo.min),  file.path(outdir, "gbm_pseudo_min.txt"))

# Run control parameters (for Python to use identical settings)
ctrl.df <- data.frame(
  chain_length = CHAIN_LENGTH,
  burn_in      = BURN_IN,
  thinning     = THINNING,
  seed         = SEED,
  alpha        = ALPHA,
  n_cores      = N_CORES,
  sigma        = 2,
  optimizer    = "MAP"
)
write.csv(ctrl.df, gzfile(file.path(outdir, "gbm_ctrl.csv.gz")), row.names = FALSE)

manifest <- data.frame(
  artifact = c(
    "gbm_raw_reference_counts.csv.gz",
    "gbm_raw_bulk_counts.csv.gz",
    "gbm_cell_metadata.csv.gz",
    "gbm_reference_counts_filtered_pc.csv.gz",
    "gbm_phi_cs.csv.gz",
    "gbm_phi_ct.csv.gz",
    "gbm_mixture.csv.gz",
    "gbm_map.csv.gz",
    "gbm_theta_ini_cs.csv.gz",
    "gbm_theta_ini_ct.csv.gz",
    "gbm_theta_cv_final.csv.gz",
    "gbm_theta_final.csv.gz",
    if (file.exists(file.path(outdir, "gbm_psi_mal.csv.gz"))) "gbm_psi_mal.csv.gz" else character(0),
    if (file.exists(file.path(outdir, "gbm_psi_env.csv.gz"))) "gbm_psi_env.csv.gz" else character(0),
    "gbm_key.txt",
    "gbm_pseudo_min.txt",
    "gbm_ctrl.csv.gz"
  ),
  stringsAsFactors = FALSE
)
write.csv(manifest, file.path(outdir, "manifest.csv"), row.names = FALSE)

cat("\nFixtures written to", outdir, "\n")
cat("Files:\n")
cat(paste(" ", list.files(outdir), collapse = "\n"), "\n")

if (!DECONVOLUTION_ONLY) {
  # -------------------------------------------------------------------------
  # Run published BayesPrism tumor embedding workflow
  # -------------------------------------------------------------------------
  if (USE_INSTALLED_BAYESPRISM) {
    learn_embedding_nmf <- getFromNamespace("learn.embedding.nmf", "BayesPrism")
  } else {
    embed_path <- file.path(R_SRC, "embedding_learning.R")
    if (!file.exists(embed_path)) {
      stop("Local BayesPrism embedding_learning.R is unavailable")
    }
    source(embed_path)
    if (!exists("learn.embedding.nmf", inherits = TRUE)) {
      stop("learn.embedding.nmf is unavailable")
    }
    learn_embedding_nmf <- get("learn.embedding.nmf", inherits = TRUE)
  }

  K_PROGRAMS <- 5
  EM_CYCLE <- 20
  NMF_NRUN <- 200
  NMF_SEED <- 123456

  # Empty controls inherit the validated deconvolution settings from bp.res.
  embedding_gibbs_ctrl <- list()
  embedding_opt_ctrl <- list()
  nmf.ctrl <- list(nrun = NMF_NRUN, seed = NMF_SEED)

  cat(sprintf(
    "\nRunning BayesPrism tumor embedding fixture generation with %d cores ...\n",
    N_CORES
  ))
  em.res <- learn_embedding_nmf(
    bp = bp.res,
    K = K_PROGRAMS,
    cycle = EM_CYCLE,
    gibbs.control = embedding_gibbs_ctrl,
    opt.control = embedding_opt_ctrl,
    nmf.control = nmf.ctrl,
    compute.elbo = TRUE
  )

  dir.create(EMBEDDING_OUTDIR, showWarnings = FALSE, recursive = TRUE)

  write.csv(
    em.res$eta_prior,
    gzfile(file.path(EMBEDDING_OUTDIR, "embedding_eta_prior.csv.gz"))
  )
  write.csv(
    em.res$eta_post,
    gzfile(file.path(EMBEDDING_OUTDIR, "embedding_eta_post.csv.gz"))
  )
  write.csv(
    em.res$omega,
    gzfile(file.path(EMBEDDING_OUTDIR, "embedding_omega.csv.gz"))
  )
  write.csv(
    data.frame(elbo = em.res$elbo),
    gzfile(file.path(EMBEDDING_OUTDIR, "embedding_elbo.csv.gz")),
    row.names = FALSE
  )

  embedding_ctrl.df <- data.frame(
    n_programs = K_PROGRAMS,
    cycle = EM_CYCLE,
    chain_length = CHAIN_LENGTH,
    burn_in = BURN_IN,
    thinning = THINNING,
    gibbs_seed = SEED,
    alpha = ALPHA,
    n_cores = N_CORES,
    sigma = opt.ctrl$sigma,
    optimizer = opt.ctrl$optimizer,
    nmf_nrun = NMF_NRUN,
    nmf_seed = NMF_SEED
  )
  write.csv(
    embedding_ctrl.df,
    gzfile(file.path(EMBEDDING_OUTDIR, "embedding_ctrl.csv.gz")),
    row.names = FALSE
  )

  embedding_manifest <- data.frame(
    artifact = c(
      "embedding_eta_prior.csv.gz",
      "embedding_eta_post.csv.gz",
      "embedding_omega.csv.gz",
      "embedding_elbo.csv.gz",
      "embedding_ctrl.csv.gz"
    ),
    stringsAsFactors = FALSE
  )
  write.csv(
    embedding_manifest,
    file.path(EMBEDDING_OUTDIR, "manifest.csv"),
    row.names = FALSE
  )

  cat("\nEmbedding fixtures written to", EMBEDDING_OUTDIR, "\n")
  cat("Files:\n")
  cat(paste(" ", list.files(EMBEDDING_OUTDIR), collapse = "\n"), "\n")
}
