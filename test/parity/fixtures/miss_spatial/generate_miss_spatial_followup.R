#!/usr/bin/env Rscript
# Follow-up fixtures for scorecard row miss_spatial.
#   1. spatial_indep(..., unique = TRUE), long and wide (one row per site).
#   2. Augmented `1 + x | coords` (recorded; not a Julia pin unless the
#      fitter grows a slope likelihood).
#   3. Poisson spatial_dep. Several seeds and lattice sizes. The first
#      fit with nlminb convergence 0 is stored. Every code is written.
#
# Numeric outputs and this generator only. No gllvmTMB source is copied.
#
# Run:
#   export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
#   export R_LIBS_USER=$HOME/R/library
#   Rscript test/parity/fixtures/miss_spatial/generate_miss_spatial_followup.R

args <- commandArgs(trailingOnly = TRUE)
out_dir <- if (length(args) >= 1) args[[1]] else "test/parity/fixtures/miss_spatial"
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

Sys.setenv(OPENBLAS_NUM_THREADS = "1", OMP_NUM_THREADS = "1")
.libPaths(c(Sys.getenv("R_LIBS_USER", file.path(Sys.getenv("HOME"), "R", "library")), .libPaths()))
suppressPackageStartupMessages(library(gllvmTMB))
TMB::openmp(1)

write_matrix <- function(path, x) {
  write.table(x, file = path, sep = ",", row.names = FALSE, col.names = FALSE)
}

read_matrix <- function(path) {
  as.matrix(utils::read.csv(path, header = FALSE))
}

grid_lattice <- function(m, L = 1) {
  xs <- seq(0, L, length.out = m)
  nodes <- matrix(NA_real_, m * m, 2)
  nodeid <- function(i, j) (j - 1L) * m + i
  for (j in seq_len(m)) {
    for (i in seq_len(m)) {
      nodes[nodeid(i, j), ] <- c(xs[i], xs[j])
    }
  }
  nodes
}

num_row <- function(name, value) {
  data.frame(quantity = name, value = as.numeric(value), stringsAsFactors = FALSE)
}

collect_fit <- function(fit, p) {
  rows <- num_row("loglik", as.numeric(stats::logLik(fit)))
  rows <- rbind(rows, num_row("convergence", as.numeric(fit$opt$convergence)))
  rows <- rbind(rows, num_row("objective", as.numeric(fit$opt$objective)))
  report <- fit$report
  if (!is.null(report$kappa)) {
    rows <- rbind(rows, num_row("kappa", as.numeric(report$kappa)[1]))
  }
  if (!is.null(report$sigma_eps)) {
    sig <- as.numeric(report$sigma_eps)[1]
    rows <- rbind(rows, num_row("sigma_eps", sig))
    rows <- rbind(rows, num_row("sigma2", sig^2))
  }
  if (!is.null(report$log_tau_spde)) {
    ltau <- as.numeric(report$log_tau_spde)
    for (i in seq_along(ltau)) {
      rows <- rbind(rows, num_row(sprintf("log_tau_%d", i), ltau[i]))
      rows <- rbind(rows, num_row(sprintf("tau_%d", i), exp(ltau[i])))
    }
  }
  if (!is.null(report$Lambda_spde)) {
    L <- as.matrix(report$Lambda_spde)
    for (j in seq_len(ncol(L))) {
      for (i in seq_len(nrow(L))) {
        rows <- rbind(rows, num_row(sprintf("lambda_%d_%d", i, j), L[i, j]))
      }
    }
  }
  par <- fit$opt$par
  par_names <- names(par)
  b_idx <- which(par_names == "b_fix")
  if (length(b_idx) >= p) {
    for (k in seq_len(p)) {
      rows <- rbind(rows, num_row(sprintf("beta_%d", k), unname(par[b_idx[k]])))
    }
  }
  rows[is.finite(rows$value), , drop = FALSE]
}

stack_df <- function(Y, lat) {
  p <- nrow(Y)
  n <- ncol(Y)
  traits <- paste0("t", seq_len(p))
  sites <- paste0("s", seq_len(n))
  data.frame(
    value = as.vector(Y),
    trait = factor(rep(traits, times = n), levels = traits),
    site = factor(rep(sites, each = p), levels = sites),
    lon = rep(lat[, 1], each = p),
    lat = rep(lat[, 2], each = p),
    stringsAsFactors = FALSE
  )
}

wide_df <- function(Y, lat) {
  p <- nrow(Y)
  n <- ncol(Y)
  df <- data.frame(
    site = factor(paste0("s", seq_len(n))),
    lon = lat[, 1],
    lat = lat[, 2],
    stringsAsFactors = FALSE
  )
  for (t in seq_len(p)) df[[paste0("t", t)]] <- Y[t, ]
  df
}

ctrl <- gllvmTMB::gllvmTMBcontrol(se = FALSE)

fit_safe <- function(formula, data, mesh, family, p) {
  out <- tryCatch({
    args <- list(
      formula,
      data = data,
      unit = "site",
      family = family,
      mesh = mesh,
      control = ctrl,
      silent = TRUE
    )
    if ("trait" %in% names(data)) args$trait <- "trait"
    fit <- do.call(gllvmTMB::gllvmTMB, args)
    list(ok = TRUE, fit = fit, rows = collect_fit(fit, p),
         message = "", convergence = as.integer(fit$opt$convergence))
  }, error = function(e) {
    list(ok = FALSE, fit = NULL, rows = NULL,
         message = conditionMessage(e), convergence = NA_integer_)
  })
  out
}

log_rows <- list()
add_log <- function(tag, status, convergence, message) {
  log_rows[[length(log_rows) + 1L]] <<- data.frame(
    tag = tag,
    status = status,
    convergence = ifelse(is.na(convergence), NA_integer_, as.integer(convergence)),
    message = gsub("[\r\n]+", " ", message),
    stringsAsFactors = FALSE
  )
}

write_rows <- function(tag, rows) {
  utils::write.csv(rows, file.path(out_dir, paste0("r_estimates_", tag, ".csv")),
                   row.names = FALSE)
}

# --- shared seed-1205 Gaussian lattice, checked against the stored files ---
m <- 4L
p <- 3L
lat <- grid_lattice(m, 1)
fm <- fmesher::fm_rcdt_2d_inla(
  loc = lat, cutoff = 0, extend = list(), refine = list()
)
stopifnot(inherits(fm, "fm_mesh_2d"))
nodes_stored <- read_matrix(file.path(out_dir, "nodes.csv"))
tris_stored <- read_matrix(file.path(out_dir, "tris.csv"))
Y_stored <- read_matrix(file.path(out_dir, "Y.csv"))
nodes_built <- as.matrix(fm$loc[, 1:2, drop = FALSE])
tris_built <- as.matrix(fm$graph$tv)
stopifnot(max(abs(nodes_built - nodes_stored)) < 1e-10)
stopifnot(max(abs(tris_built - tris_stored)) == 0)

set.seed(1205)
beta <- c(0.3, -0.2, 0.5)
lambda <- c(1.1, -0.6, 0.4)
z <- sin(2 * pi * lat[, 1]) + 0.5 * cos(2 * pi * lat[, 2])
sigma <- 0.35
n <- nrow(lat)
Y <- matrix(NA_real_, p, n)
for (t in seq_len(p)) {
  Y[t, ] <- beta[t] + lambda[t] * z + rnorm(n, sd = sigma)
}
stopifnot(max(abs(Y - Y_stored)) < 1e-12)

df <- stack_df(Y, lat)
df$x <- df$lon
mesh <- gllvmTMB::make_mesh(df, c("lon", "lat"), mesh = fm)
wide <- wide_df(Y, lat)
wide$x <- wide$lon
mesh_wide <- gllvmTMB::make_mesh(wide, c("lon", "lat"), mesh = fm)

run_one <- function(tag, formula, data, mesh, family, p) {
  cat("fitting", tag, "\n")
  packed <- fit_safe(formula, data, mesh, family, p)
  if (!isTRUE(packed$ok)) {
    cat("  ERROR", packed$message, "\n")
    add_log(tag, "error", NA_integer_, packed$message)
    return(invisible(NULL))
  }
  cat("  convergence", packed$convergence, "loglik",
      packed$rows$value[packed$rows$quantity == "loglik"], "\n")
  write_rows(tag, packed$rows)
  add_log(tag, "fit", packed$convergence, "")
  invisible(packed)
}

run_one(
  "indep_unique",
  value ~ 0 + trait + spatial_indep(0 + trait | coords, unique = TRUE),
  df, mesh, stats::gaussian(), p
)
# traits() stacks to long format before the fit, so the mesh projection
# has to have one row per stacked observation (the long mesh), not one
# row per unique site. The leading `1` expands to `0 + trait`, the same
# intercept the long formula writes explicitly.
run_one(
  "indep_wide",
  traits(t1, t2, t3) ~ 1 + spatial_indep(1 | coords),
  wide, mesh, stats::gaussian(), p
)
run_one(
  "indep_wide_unique",
  traits(t1, t2, t3) ~ 1 + spatial_indep(1 | coords, unique = TRUE),
  wide, mesh, stats::gaussian(), p
)
run_one(
  "indep_augmented",
  value ~ 0 + trait + spatial_indep(1 + x | coords),
  df, mesh, stats::gaussian(), p
)
run_one(
  "latent_augmented",
  value ~ 0 + trait + spatial_latent(1 + x | coords, d = 1),
  df, mesh, stats::gaussian(), p
)
run_one(
  "latent_unique",
  value ~ 0 + trait + spatial_latent(0 + trait | coords, d = 1, unique = TRUE),
  df, mesh, stats::gaussian(), p
)

# --- Poisson spatial_dep: record every code, store the first convergence 0 ---
poisson_draw <- function(seed, m, p) {
  set.seed(seed)
  lat_p <- grid_lattice(m, 1)
  beta_p <- seq(0.2, 0.8, length.out = p)
  lambda_p <- seq(0.9, -0.4, length.out = p)
  z_p <- sin(2 * pi * lat_p[, 1]) + 0.5 * cos(2 * pi * lat_p[, 2])
  Yp <- matrix(NA_integer_, p, nrow(lat_p))
  for (t in seq_len(p)) {
    eta <- beta_p[t] + lambda_p[t] * z_p
    Yp[t, ] <- stats::rpois(length(eta), lambda = exp(eta))
  }
  list(lat = lat_p, Y = Yp, seed = seed, m = m, p = p)
}

build_mesh_fit <- function(draw) {
  fm_p <- fmesher::fm_rcdt_2d_inla(
    loc = draw$lat, cutoff = 0, extend = list(), refine = list()
  )
  df_p <- stack_df(draw$Y, draw$lat)
  mesh_p <- gllvmTMB::make_mesh(df_p, c("lon", "lat"), mesh = fm_p)
  list(fm = fm_p, df = df_p, mesh = mesh_p)
}

pois_grid <- list(
  c(m = 4L, p = 2L, seed = 7L),
  c(m = 4L, p = 2L, seed = 11L),
  c(m = 5L, p = 2L, seed = 21L),
  c(m = 4L, p = 3L, seed = 1207L),
  c(m = 6L, p = 2L, seed = 3L)
)

pois_saved <- FALSE
pois_codes <- character()
for (cell in pois_grid) {
  tag <- sprintf("pois_dep_m%d_p%d_s%d", cell[["m"]], cell[["p"]], cell[["seed"]])
  draw <- poisson_draw(cell[["seed"]], cell[["m"]], cell[["p"]])
  built <- build_mesh_fit(draw)
  packed <- fit_safe(
    value ~ 0 + trait + spatial_dep(0 + trait | coords),
    built$df, built$mesh, stats::poisson(), draw$p
  )
  if (!isTRUE(packed$ok)) {
    cat(tag, "ERROR", packed$message, "\n")
    add_log(tag, "error", NA_integer_, packed$message)
    pois_codes <- c(pois_codes, paste0(tag, "=error"))
    next
  }
  cat(tag, "convergence", packed$convergence, "\n")
  add_log(tag, "fit", packed$convergence, "")
  pois_codes <- c(pois_codes, paste0(tag, "=", packed$convergence))
  if (!pois_saved && identical(packed$convergence, 0L)) {
    write_rows("dep_pois", packed$rows)
    write_matrix(file.path(out_dir, "Y_pois.csv"), draw$Y)
    write_matrix(file.path(out_dir, "locs_pois.csv"), draw$lat)
    write_matrix(file.path(out_dir, "nodes_pois.csv"), as.matrix(built$fm$loc[, 1:2, drop = FALSE]))
    write_matrix(file.path(out_dir, "tris_pois.csv"), as.matrix(built$fm$graph$tv))
    writeLines(c(
      paste("m", cell[["m"]]),
      paste("p", cell[["p"]]),
      paste("seed", cell[["seed"]]),
      "family poisson",
      "formula value ~ 0 + trait + spatial_dep(0 + trait | coords)",
      "control gllvmTMBcontrol(se=FALSE)"
    ), file.path(out_dir, "pois_design.txt"))
    pois_saved <- TRUE
  }
}

if (!pois_saved) {
  # One higher-iteration retry of the smallest cell. Recorded separately.
  cell <- pois_grid[[1L]]
  tag <- "pois_dep_retry_iter"
  draw <- poisson_draw(cell[["seed"]], cell[["m"]], cell[["p"]])
  built <- build_mesh_fit(draw)
  ctrl_long <- gllvmTMB::gllvmTMBcontrol(
    se = FALSE,
    optArgs = list(control = list(iter.max = 500L, eval.max = 1000L))
  )
  packed <- tryCatch({
    fit <- gllvmTMB::gllvmTMB(
      value ~ 0 + trait + spatial_dep(0 + trait | coords),
      data = built$df, trait = "trait", unit = "site",
      family = stats::poisson(), mesh = built$mesh,
      control = ctrl_long, silent = TRUE
    )
    list(ok = TRUE, rows = collect_fit(fit, draw$p),
         convergence = as.integer(fit$opt$convergence), message = "")
  }, error = function(e) {
    list(ok = FALSE, rows = NULL, convergence = NA_integer_, message = conditionMessage(e))
  })
  if (isTRUE(packed$ok)) {
    add_log(tag, "fit", packed$convergence, "iter.max=500 eval.max=1000")
    pois_codes <- c(pois_codes, paste0(tag, "=", packed$convergence))
    if (identical(packed$convergence, 0L)) {
      write_rows("dep_pois", packed$rows)
      write_matrix(file.path(out_dir, "Y_pois.csv"), draw$Y)
      write_matrix(file.path(out_dir, "locs_pois.csv"), draw$lat)
      write_matrix(file.path(out_dir, "nodes_pois.csv"), as.matrix(built$fm$loc[, 1:2, drop = FALSE]))
      write_matrix(file.path(out_dir, "tris_pois.csv"), as.matrix(built$fm$graph$tv))
      writeLines(c(
        paste("m", cell[["m"]]),
        paste("p", cell[["p"]]),
        paste("seed", cell[["seed"]]),
        "family poisson",
        "formula value ~ 0 + trait + spatial_dep(0 + trait | coords)",
        "control gllvmTMBcontrol(se=FALSE, optArgs=list(control=list(iter.max=500, eval.max=1000)))"
      ), file.path(out_dir, "pois_design.txt"))
      pois_saved <- TRUE
    }
  } else {
    add_log(tag, "error", NA_integer_, packed$message)
    pois_codes <- c(pois_codes, paste0(tag, "=error"))
  }
}

log_df <- do.call(rbind, log_rows)
utils::write.csv(log_df, file.path(out_dir, "followup_log.csv"), row.names = FALSE)

desc <- utils::packageDescription("gllvmTMB")
sha <- tryCatch(
  system("git -C /tmp/gllvmTMB-src rev-parse HEAD", intern = TRUE),
  error = function(e) "unknown"
)
prov <- c(
  "PROVENANCE follow-up",
  "tool: Rscript test/parity/fixtures/miss_spatial/generate_miss_spatial_followup.R",
  paste("R:", paste(R.version$major, R.version$minor, sep = ".")),
  paste("gllvmTMB:", desc$Version),
  paste("gllvmTMB_sha:", sha),
  paste("TMB:", as.character(utils::packageVersion("TMB"))),
  paste("fmesher:", as.character(utils::packageVersion("fmesher"))),
  "gaussian lattice: seed 1205, same Y.csv as generate_miss_spatial.R",
  "wide formula: traits(t1, t2, t3) ~ 1 + spatial_indep(1 | coords), mesh built on the stacked long data",
  "spatial_indep(..., unique = TRUE) is an unused argument on gllvmTMB 0.9.1 (long and wide)",
  "augmented 1 + x | coords and spatial_latent(..., unique = TRUE) are recorded and not asserted",
  "threads: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TMB::openmp(1)",
  "control unless noted: gllvmTMBcontrol(se=FALSE)",
  paste("poisson saved:", pois_saved),
  paste("poisson codes:", paste(pois_codes, collapse = "; ")),
  "Generated values are numeric outputs only. No gllvmTMB source is copied into this fixture."
)
writeLines(prov, file.path(out_dir, "PROVENANCE_followup"))
cat(paste(prov, collapse = "\n"), "\n")
print(log_df)
