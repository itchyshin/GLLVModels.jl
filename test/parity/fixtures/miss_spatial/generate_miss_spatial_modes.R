#!/usr/bin/env Rscript
# Gaussian spatial_indep / spatial_scalar / spatial_dep fixtures on the same
# mesh as generate_miss_spatial.R. A Poisson spatial_dep trial is noted in
# PROVENANCE and is not written: it did not converge.
#
# The Gaussian response is the seed-1205 lattice already stored in Y.csv.
# This script rebuilds that mesh and checks it against nodes.csv / tris.csv /
# Y.csv before fitting. No gllvmTMB source is copied.
#
# Run:
#   export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
#   export R_LIBS_USER=$HOME/R/library
#   Rscript test/parity/fixtures/miss_spatial/generate_miss_spatial_modes.R

args <- commandArgs(trailingOnly = TRUE)
out_dir <- if (length(args) >= 1) args[[1]] else "test/parity/fixtures/miss_spatial"
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

Sys.setenv(OPENBLAS_NUM_THREADS = "1", OMP_NUM_THREADS = "1")
suppressPackageStartupMessages(library(gllvmTMB))
TMB::openmp(1)

write_matrix <- function(path, x) {
  write.table(x, file = path, sep = ",", row.names = FALSE, col.names = FALSE)
}

grid_mesh <- function(m, L = 1) {
  xs <- seq(0, L, length.out = m)
  nodes <- matrix(NA_real_, m * m, 2)
  nodeid <- function(i, j) (j - 1L) * m + i
  for (j in seq_len(m)) {
    for (i in seq_len(m)) {
      nodes[nodeid(i, j), ] <- c(xs[i], xs[j])
    }
  }
  tris <- matrix(NA_integer_, 2L * (m - 1L) * (m - 1L), 3)
  t <- 0L
  for (j in seq_len(m - 1L)) {
    for (i in seq_len(m - 1L)) {
      a <- nodeid(i, j)
      b <- nodeid(i + 1L, j)
      c <- nodeid(i, j + 1L)
      d <- nodeid(i + 1L, j + 1L)
      t <- t + 1L
      tris[t, ] <- c(a, b, d)
      t <- t + 1L
      tris[t, ] <- c(a, d, c)
    }
  }
  list(nodes = nodes, tris = tris)
}

read_matrix <- function(path) {
  as.matrix(utils::read.csv(path, header = FALSE))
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
  list(rows = rows[is.finite(rows$value), , drop = FALSE], par = par, par_names = par_names,
       report_names = names(report))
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
    lat = rep(lat[, 2], each = p)
  )
}

fit_one <- function(formula, df, mesh, family) {
  gllvmTMB::gllvmTMB(
    formula,
    data = df,
    trait = "trait",
    unit = "site",
    family = family,
    mesh = mesh,
    control = gllvmTMB::gllvmTMBcontrol(se = FALSE),
    silent = TRUE
  )
}

write_fit <- function(tag, packed) {
  utils::write.csv(packed$rows, file.path(out_dir, paste0("r_estimates_", tag, ".csv")),
                   row.names = FALSE)
  par_lines <- c(
    "# opt parameter names, in order",
    paste(packed$par_names, format(unname(packed$par), digits = 17), sep = "\t")
  )
  writeLines(par_lines, file.path(out_dir, paste0("opt_par_", tag, ".tsv")))
  writeLines(packed$report_names, file.path(out_dir, paste0("report_names_", tag, ".txt")))
}

m <- 4L
p <- 3L
lat <- grid_mesh(m, 1)
fm <- fmesher::fm_rcdt_2d_inla(
  loc = lat$nodes, cutoff = 0, extend = list(), refine = list()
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
z <- sin(2 * pi * lat$nodes[, 1]) + 0.5 * cos(2 * pi * lat$nodes[, 2])
sigma <- 0.35
n <- nrow(lat$nodes)
Y <- matrix(NA_real_, p, n)
for (t in seq_len(p)) {
  Y[t, ] <- beta[t] + lambda[t] * z + rnorm(n, sd = sigma)
}
stopifnot(max(abs(Y - Y_stored)) < 1e-12)

df <- stack_df(Y, lat$nodes)
mesh <- gllvmTMB::make_mesh(df, c("lon", "lat"), mesh = fm)

modes <- list(
  indep = value ~ 0 + trait + spatial_indep(0 + trait | coords),
  scalar = value ~ 0 + trait + spatial_scalar(0 + trait | coords),
  indep_common = value ~ 0 + trait + spatial_indep(0 + trait | coords, common = TRUE),
  dep = value ~ 0 + trait + spatial_dep(0 + trait | coords)
)

conv <- list()
for (tag in names(modes)) {
  cat("fitting gaussian", tag, "\n")
  fit <- fit_one(modes[[tag]], df, mesh, stats::gaussian())
  packed <- collect_fit(fit, p)
  write_fit(tag, packed)
  conv[[tag]] <- as.integer(fit$opt$convergence)
  cat("  convergence", conv[[tag]], "loglik", packed$rows$value[packed$rows$quantity == "loglik"], "\n")
  if (!identical(conv[[tag]], 0L)) {
    stop("gllvmTMB gaussian ", tag, " did not converge")
  }
}

# Poisson spatial_dep (seed 1206) was tried with the same control. It returned
# convergence 1, so it is not a pin and nothing is written for it.
poisson_note <- paste(
  "poisson spatial_dep seed 1206: not stored.",
  "A trial fit with gllvmTMBcontrol(se=FALSE) returned convergence 1."
)

desc <- utils::packageDescription("gllvmTMB")
sha <- tryCatch(
  system("git -C /tmp/gllvmTMB rev-parse HEAD", intern = TRUE),
  error = function(e) "unknown"
)
prov <- c(
  "PROVENANCE modes",
  "tool: Rscript test/parity/fixtures/miss_spatial/generate_miss_spatial_modes.R",
  paste("R:", paste(R.version$major, R.version$minor, sep = ".")),
  paste("gllvmTMB:", desc$Version),
  paste("gllvmTMB_sha:", sha),
  paste("TMB:", as.character(utils::packageVersion("TMB"))),
  paste("fmesher:", as.character(utils::packageVersion("fmesher"))),
  "gaussian seed: 1205 (same draw as Y.csv / generate_miss_spatial.R; checked against that file)",
  poisson_note,
  "mesh: the fmesher mesh already stored in nodes.csv and tris.csv. Rebuilt with fm_rcdt_2d_inla(loc=4x4 lattice, cutoff=0, extend=list(), refine=list()) and checked equal to those files.",
  "formulas:",
  "  indep: value ~ 0 + trait + spatial_indep(0 + trait | coords), family=gaussian()",
  "  scalar: value ~ 0 + trait + spatial_scalar(0 + trait | coords), family=gaussian()",
  "  indep_common: value ~ 0 + trait + spatial_indep(0 + trait | coords, common=TRUE), family=gaussian()",
  "  dep: value ~ 0 + trait + spatial_dep(0 + trait | coords), family=gaussian()",
  "control: gllvmTMBcontrol(se=FALSE). No standard errors are stored.",
  "threads: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TMB::openmp(1)",
  paste("convergence:", paste(names(conv), unlist(conv), sep = "=", collapse = ", ")),
  "Generated values are numeric outputs only. No gllvmTMB source is copied into this fixture."
)
writeLines(prov, file.path(out_dir, "PROVENANCE_modes"))
cat(paste(prov, collapse = "\n"), "\n")
