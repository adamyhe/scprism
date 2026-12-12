#!/usr/bin/env Rscript
# B1/B4 Companion: Head-to-head R BayesPrism and R InstaPrism benchmark on
# the committed TCGA-GBM fixture (tests/data/gbm/).
#
# Usage:
#   Rscript benchmarks/paper/bench_r_gbm.R \
#     --data-dir tests/data/gbm \
#     --out-json benchmarks/paper/results/b1_r_gbm.json \
#     --n-cores 8 --repeats 3 [--run-bayesprism] [--with-embedding] [--include-default-maxit]
#
# Runs cleanly on any workstation or HPC server where R BayesPrism and/or
# R InstaPrism are installed, without requiring tutorial.gbm.rdata.

suppressPackageStartupMessages({
  library(utils)
})

parse_args <- function(args) {
  opts <- list(
    data_dir = "tests/data/gbm",
    out_json = "benchmarks/paper/results/b1_r_gbm.json",
    n_cores = max(1L, min(8L, parallel::detectCores(logical = FALSE))),
    repeats = 3L,
    n_samples = NA_integer_,
    run_bayesprism = FALSE,
    include_default_maxit = FALSE,
    with_embedding = FALSE,
    embedding_cycles = 20L,
    worker_task = NA_character_
  )
  i <- 1L
  while (i <= length(args)) {
    a <- args[[i]]
    if (a == "--data-dir") {
      i <- i + 1L; opts$data_dir <- args[[i]]
    } else if (a == "--out-json") {
      i <- i + 1L; opts$out_json <- args[[i]]
    } else if (a == "--n-cores") {
      i <- i + 1L; opts$n_cores <- as.integer(args[[i]])
    } else if (a == "--repeats") {
      i <- i + 1L; opts$repeats <- as.integer(args[[i]])
    } else if (a == "--n-samples") {
      i <- i + 1L; opts$n_samples <- as.integer(args[[i]])
    } else if (a == "--run-bayesprism") {
      opts$run_bayesprism <- TRUE
    } else if (a == "--include-default-maxit") {
      opts$include_default_maxit <- TRUE
    } else if (a == "--with-embedding") {
      opts$with_embedding <- TRUE
    } else if (a == "--embedding-cycles") {
      i <- i + 1L; opts$embedding_cycles <- as.integer(args[[i]])
    } else if (a == "--worker-task") {
      i <- i + 1L; opts$worker_task <- args[[i]]
    } else {
      stop(sprintf("Unknown argument: %s", a))
    }
    i <- i + 1L
  }
  opts
}

read_proc_mb <- function(field) {
  if (file.exists("/proc/self/status")) {
    lines <- readLines("/proc/self/status", warn = FALSE)
    hit <- grep(paste0("^", field, ":"), lines, value = TRUE)
    if (length(hit) > 0L) {
      kb <- as.numeric(gsub("[^0-9]", "", hit[[1]]))
      return(round(kb / 1024.0, 2))
    }
  }
  NA_real_
}

read_vmhwm_mb <- function() read_proc_mb("VmHWM")
read_vmrss_mb <- function() read_proc_mb("VmRSS")

memory_snapshot <- function(rss_before_mb) {
  peak_mb <- read_vmhwm_mb()
  delta_mb <- if (!is.na(peak_mb) && !is.na(rss_before_mb)) {
    round(max(0.0, peak_mb - rss_before_mb), 2)
  } else {
    NA_real_
  }
  list(
    rss_before_mb = rss_before_mb,
    peak_rss_mb = peak_mb,
    rss_delta_mb = delta_mb
  )
}

json_escape <- function(s) {
  s <- gsub("\\\\", "\\\\\\\\", s)
  s <- gsub("\"", "\\\\\"", s)
  s <- gsub("\n", "\\\\n", s)
  paste0("\"", s, "\"")
}

to_json <- function(x) {
  if (is.null(x)) return("null")
  if (is.logical(x) && length(x) == 1L) {
    if (is.na(x)) return("null")
    return(if (x) "true" else "false")
  }
  if (is.numeric(x) && length(x) == 1L) {
    if (is.na(x) || !is.finite(x)) return("null")
    return(format(x, digits = 12, scientific = FALSE, trim = TRUE))
  }
  if (is.character(x) && length(x) == 1L) {
    if (is.na(x)) return("null")
    return(json_escape(x))
  }
  if (is.list(x)) {
    nms <- names(x)
    if (!is.null(nms) && all(nzchar(nms))) {
      parts <- vapply(seq_along(x), function(i) {
        paste0(json_escape(nms[[i]]), ": ", to_json(x[[i]]))
      }, character(1))
      return(paste0("{", paste(parts, collapse = ", "), "}"))
    } else {
      parts <- vapply(x, to_json, character(1))
      return(paste0("[", paste(parts, collapse = ", "), "]"))
    }
  }
  if (length(x) > 1L) {
    parts <- vapply(as.list(x), to_json, character(1))
    return(paste0("[", paste(parts, collapse = ", "), "]"))
  }
  "null"
}

summarize_times <- function(ts) {
  list(
    median_s = as.numeric(stats::median(ts)),
    mean_s = as.numeric(mean(ts)),
    min_s = as.numeric(min(ts)),
    max_s = as.numeric(max(ts)),
    repeats = length(ts),
    raw_s = as.numeric(ts)
  )
}

read_matrix_gz <- function(path) {
  df <- read.csv(gzfile(path), row.names = 1, check.names = FALSE)
  as.matrix(df)
}

opts <- parse_args(commandArgs(trailingOnly = TRUE))

cat(sprintf("[R-bench] Loading GBM fixture from %s\n", opts$data_dir))
mixture <- read_matrix_gz(file.path(opts$data_dir, "gbm_mixture.csv.gz"))
if (!is.na(opts$n_samples)) {
  mixture <- mixture[seq_len(min(opts$n_samples, nrow(mixture))), , drop = FALSE]
}
phi_cs <- read_matrix_gz(file.path(opts$data_dir, "gbm_phi_cs.csv.gz"))
phi_ct <- read_matrix_gz(file.path(opts$data_dir, "gbm_phi_ct.csv.gz"))
map_df <- read.csv(gzfile(file.path(opts$data_dir, "gbm_map.csv.gz")), stringsAsFactors = FALSE)
key <- trimws(readLines(file.path(opts$data_dir, "gbm_key.txt"), warn = FALSE)[[1]])
pseudo_min <- as.numeric(trimws(readLines(file.path(opts$data_dir, "gbm_pseudo_min.txt"), warn = FALSE)[[1]]))
ctrl <- read.csv(gzfile(file.path(opts$data_dir, "gbm_ctrl.csv.gz")), stringsAsFactors = FALSE)

map_list <- split(map_df$cell_state, map_df$cell_type)
map_list <- map_list[rownames(phi_ct)]

has_bp <- requireNamespace("BayesPrism", quietly = TRUE)
has_ip <- requireNamespace("InstaPrism", quietly = TRUE)

cat(sprintf(
  "[R-bench] Shape N=%d G=%d K=%d C=%d | BayesPrism=%s InstaPrism=%s | n_cores=%d\n",
  nrow(mixture), ncol(mixture), nrow(phi_cs), nrow(phi_ct),
  as.character(has_bp), as.character(has_ip), opts$n_cores
))

rows <- list()

# Build a BayesPrism prism S4 object directly from the committed matrices.
build_prism_obj <- function() {
  methods::new(
    "prism",
    phi_cellState = methods::new("refPhi", phi = phi_cs, pseudo.min = pseudo_min),
    phi_cellType = methods::new("refPhi", phi = phi_ct, pseudo.min = pseudo_min),
    map = map_list,
    key = key,
    mixture = mixture
  )
}

if (has_ip && has_bp) {
  suppressPackageStartupMessages({
    library(BayesPrism)
    library(InstaPrism)
  })
  myPrism <- build_prism_obj()
  bulk_expr_gn <- t(myPrism@mixture)
  n_iter <- max(100L, 2L * nrow(phi_cs))

  for (nc in unique(c(1L, opts$n_cores))) {
    lbl_wf <- sprintf("r_instaprism_workflow_%dt", nc)
    if (!is.na(opts$worker_task) && opts$worker_task != lbl_wf) next
    cat(sprintf("[R-bench] Running %s (repeats=%d, n_iter=%d) ...\n", lbl_wf, opts$repeats, n_iter))
    gc(FALSE)
    rss_before <- read_vmrss_mb()
    ts_init <- numeric(opts$repeats)
    ts_upd <- numeric(opts$repeats)
    ts_tot <- numeric(opts$repeats)
    for (r in seq_len(opts$repeats)) {
      t0 <- proc.time()[["elapsed"]]
      res_ip <- InstaPrism::InstaPrism(
        input_type = "prism",
        prismObj = myPrism,
        n.iter = n_iter,
        n.core = nc
      )
      t1 <- proc.time()[["elapsed"]]
      res_upd <- InstaPrism::InstaPrism_update(
        InstaPrism_obj = res_ip,
        bulk_Expr = bulk_expr_gn,
        key = key,
        n.iter = 100L,
        n.core = nc
      )
      t2 <- proc.time()[["elapsed"]]
      ts_init[[r]] <- t1 - t0
      ts_upd[[r]] <- t2 - t1
      ts_tot[[r]] <- t2 - t0
      rm(res_ip, res_upd)
      gc(FALSE)
    }
    mem <- memory_snapshot(rss_before)
    rows[[length(rows) + 1L]] <- list(
      label = lbl_wf,
      tool = "R_InstaPrism",
      method = "instaprism",
      update = TRUE,
      n_cores = nc,
      n_iter = n_iter,
      update_n_iter = 100L,
      shape = list(N = nrow(mixture), G = ncol(mixture), K_state = nrow(phi_cs), C_type = nrow(phi_ct)),
      timing = list(
        total = summarize_times(ts_tot),
        initial_inference = summarize_times(ts_init),
        update_and_final = summarize_times(ts_upd)
      ),
      memory = mem
    )
    cat(sprintf(
      "[R-bench] Done %s: median=%.3fs (init=%.3fs, upd+final=%.3fs, peak_rss=%.0f MB, rss_delta=%.0f MB)\n",
      lbl_wf, stats::median(ts_tot), stats::median(ts_init), stats::median(ts_upd),
      mem$peak_rss_mb, mem$rss_delta_mb
    ))
  }
} else {
  cat("[R-bench] Skipping R InstaPrism (requires both BayesPrism and InstaPrism R packages).\n")
}

if (has_bp && opts$run_bayesprism) {
  suppressPackageStartupMessages(library(BayesPrism))
  myPrism <- build_prism_obj()
  gibbs_ctrl <- list(
    chain.length = as.integer(ctrl$chain_length[[1]]),
    burn.in = as.integer(ctrl$burn_in[[1]]),
    thinning = as.integer(ctrl$thinning[[1]]),
    n.cores = opts$n_cores,
    seed = as.integer(ctrl$seed[[1]]),
    alpha = as.numeric(ctrl$alpha[[1]])
  )
  maxits <- if (opts$include_default_maxit) c(500L, 100000L) else c(500L)
  bp_res_500 <- NULL
  for (mx in maxits) {
    lbl <- sprintf("r_bayesprism_maxit%d_%dt", mx, opts$n_cores)
    if (!is.na(opts$worker_task) && opts$worker_task != lbl) next
    cat(sprintf("[R-bench] Running %s ...\n", lbl))
    gc(FALSE)
    rss_before <- read_vmrss_mb()
    t0 <- proc.time()[["elapsed"]]
    bp_res <- BayesPrism::run.prism(
      prism = myPrism,
      n.cores = opts$n_cores,
      update.gibbs = TRUE,
      gibbs.control = gibbs_ctrl,
      opt.control = list(
        trace = 0,
        maxit = mx,
        sigma = as.numeric(ctrl$sigma[[1]]),
        optimizer = as.character(ctrl$optimizer[[1]])
      )
    )
    dt <- proc.time()[["elapsed"]] - t0
    if (mx == 500L) bp_res_500 <- bp_res
    mem <- memory_snapshot(rss_before)
    rows[[length(rows) + 1L]] <- list(
      label = lbl,
      tool = "R_BayesPrism",
      method = "bayesprism",
      opt_max_iter = mx,
      n_cores = opts$n_cores,
      shape = list(N = nrow(mixture), G = ncol(mixture), K_state = nrow(phi_cs), C_type = nrow(phi_ct)),
      timing = list(total = summarize_times(c(dt))),
      memory = mem
    )
    cat(sprintf("[R-bench] Done %s: %.3fs (peak_rss=%.0f MB, rss_delta=%.0f MB)\n", lbl, dt, mem$peak_rss_mb, mem$rss_delta_mb))
    if (mx != 500L) {
      rm(bp_res)
      gc(FALSE)
    }
  }

  if (opts$with_embedding && !is.null(bp_res_500)) {
    lbl <- sprintf("r_bayesprism_embedding_c%d_%dt", opts$embedding_cycles, opts$n_cores)
    cat(sprintf("[R-bench] Running %s ...\n", lbl))
    gc(FALSE)
    rss_before <- read_vmrss_mb()
    t0 <- proc.time()[["elapsed"]]
    emb <- BayesPrism::learn.embedding.nmf(
      bp = bp_res_500,
      K = 5L,
      cycle = opts$embedding_cycles,
      n.cores = opts$n_cores,
      gibbs.control = gibbs_ctrl,
      opt.control = list(trace = 0, maxit = 500L, sigma = as.numeric(ctrl$sigma[[1]])),
      nmf.control = list(nrun = 10L, seed = 123456L)
    )
    dt <- proc.time()[["elapsed"]] - t0
    mem <- memory_snapshot(rss_before)
    rows[[length(rows) + 1L]] <- list(
      label = lbl,
      tool = "R_BayesPrism_embedding",
      method = "bayesprism",
      cycles = opts$embedding_cycles,
      n_cores = opts$n_cores,
      shape = list(N = nrow(mixture), G = ncol(mixture), K_programs = 5L),
      timing = list(total = summarize_times(c(dt))),
      memory = mem
    )
    cat(sprintf("[R-bench] Done %s: %.3fs (peak_rss=%.0f MB, rss_delta=%.0f MB)\n", lbl, dt, mem$peak_rss_mb, mem$rss_delta_mb))
  }
}

meta <- list(
  timestamp_utc = format(Sys.time(), tz = "UTC", usetz = TRUE),
  hostname = Sys.info()[["nodename"]],
  r_version = R.version.string,
  bayesprism_version = if (has_bp) as.character(packageVersion("BayesPrism")) else NULL,
  instaprism_version = if (has_ip) as.character(packageVersion("InstaPrism")) else NULL,
  n_cores_requested = opts$n_cores
)
payload <- list(benchmark = "B1_r_gbm", metadata = meta, rows = rows)

dir.create(dirname(opts$out_json), recursive = TRUE, showWarnings = FALSE)
writeLines(to_json(payload), opts$out_json)
cat(sprintf("[R-bench] Wrote %s (%d rows)\n", opts$out_json, length(rows)))
