#!/usr/bin/env Rscript
# Shared-mesh Gaussian spatial_latent fixture for GLLVModels miss_spatial.
#
# Builds one lattice triangulation, hands that exact mesh to gllvmTMB, fits
#   value ~ 0 + trait + spatial_latent(0 + trait | coords, d = 1)
#   family = gaussian()
# and writes the mesh, the response, and the fit as CSV.
#
# Run (from anywhere):
#   export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
#   export R_LIBS_USER=$HOME/R/library
#   Rscript test/parity/fixtures/miss_spatial/generate_miss_spatial.R
#
# TMB::openmp(1) is called before the fit.

args <- commandArgs(trailingOnly = TRUE)
out_dir <- if (length(args) >= 1) args[[1]] else "test/parity/fixtures/miss_spatial"
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

Sys.setenv(OPENBLAS_NUM_THREADS = "1", OMP_NUM_THREADS = "1")
suppressPackageStartupMessages(library(gllvmTMB))
TMB::openmp(1)

write_matrix <- function(path, x) {
  write.table(x, file = path, sep = ",", row.names = FALSE, col.names = FALSE)
}

# Same node and triangle order as test/test_spde_latent.jl `_grid_mesh`.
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

m <- 4L
p <- 3L
lat <- grid_mesh(m, 1)
# fmesher adds a boundary around the lattice even with empty extend/refine.
# The fixture stores the mesh fmesher actually built (vertices and triangles),
# and both engines fit that mesh. Observation sites stay the lattice nodes.
fm <- fmesher::fm_rcdt_2d_inla(
  loc = lat$nodes, cutoff = 0, extend = list(), refine = list()
)
stopifnot(inherits(fm, "fm_mesh_2d"))
stopifnot(max(abs(fm$loc[seq_len(nrow(lat$nodes)), 1:2] - lat$nodes)) < 1e-12)

n <- nrow(lat$nodes)
set.seed(1205)
beta <- c(0.3, -0.2, 0.5)
lambda <- c(1.1, -0.6, 0.4)
z <- sin(2 * pi * lat$nodes[, 1]) + 0.5 * cos(2 * pi * lat$nodes[, 2])
sigma <- 0.35
Y <- matrix(NA_real_, p, n)
for (t in seq_len(p)) {
  Y[t, ] <- beta[t] + lambda[t] * z + rnorm(n, sd = sigma)
}

traits <- paste0("t", seq_len(p))
sites <- paste0("s", seq_len(n))
df <- data.frame(
  value = as.vector(Y),
  trait = factor(rep(traits, times = n), levels = traits),
  site = factor(rep(sites, each = p), levels = sites),
  lon = rep(lat$nodes[, 1], each = p),
  lat = rep(lat$nodes[, 2], each = p)
)

mesh <- gllvmTMB::make_mesh(df, c("lon", "lat"), mesh = fm)
ctl <- gllvmTMB::gllvmTMBcontrol(se = FALSE)

fit <- gllvmTMB::gllvmTMB(
  value ~ 0 + trait + spatial_latent(0 + trait | coords, d = 1),
  data = df,
  trait = "trait",
  unit = "site",
  family = stats::gaussian(),
  mesh = mesh,
  control = ctl,
  silent = TRUE
)

# Vertices and triangles actually stored on the fmesher mesh (1-based tv).
nodes_out <- as.matrix(fm$loc[, 1:2, drop = FALSE])
tris_out <- as.matrix(fm$graph$tv)
stopifnot(min(tris_out) >= 1L, max(tris_out) <= nrow(nodes_out))
stopifnot(ncol(nodes_out) == 2L, ncol(tris_out) == 3L)
locs <- lat$nodes

write_matrix(file.path(out_dir, "nodes.csv"), nodes_out)
write_matrix(file.path(out_dir, "tris.csv"), tris_out)
write_matrix(file.path(out_dir, "locs.csv"), locs)
write_matrix(file.path(out_dir, "Y.csv"), Y)

report <- fit$report
num_row <- function(name, value) {
  data.frame(quantity = name, value = value, stringsAsFactors = FALSE)
}
rows <- num_row("loglik", as.numeric(stats::logLik(fit)))
rows <- rbind(rows, num_row("convergence", as.numeric(fit$opt$convergence)))
rows <- rbind(rows, num_row("objective", as.numeric(fit$opt$objective)))
if (!is.null(report$kappa)) {
  rows <- rbind(rows, num_row("kappa", as.numeric(report$kappa)))
}
if (!is.null(report$Lambda_spde)) {
  L <- as.matrix(report$Lambda_spde)
  for (j in seq_len(ncol(L))) {
    for (i in seq_len(nrow(L))) {
      rows <- rbind(rows, num_row(sprintf("lambda_%d_%d", i, j), L[i, j]))
    }
  }
}
if (!is.null(report$sigma_eps)) {
  sig <- as.numeric(report$sigma_eps)[1]
  rows <- rbind(rows, num_row("sigma_eps", sig))
  rows <- rbind(rows, num_row("sigma2", sig^2))
}
par <- fit$opt$par
par_names <- names(par)
b_idx <- which(par_names == "b_fix")
if (length(b_idx) >= p) {
  for (k in seq_len(p)) {
    rows <- rbind(rows, num_row(sprintf("beta_%d", k), unname(par[b_idx[k]])))
  }
}
report_names <- names(report)

# Keep a sidecar of the parameter names next to the numeric rows.
name_lines <- c(
  "# fixed-effect / opt parameter names, in order",
  paste(par_names, format(unname(par), digits = 17), sep = "\t")
)
writeLines(name_lines, file.path(out_dir, "opt_par.tsv"))
writeLines(report_names, file.path(out_dir, "report_names.txt"))

# Drop the name-only rows (value NA) from the numeric CSV; names live in opt_par.tsv.
rows <- rows[is.finite(rows$value), , drop = FALSE]
write.csv(rows, file.path(out_dir, "r_estimates.csv"), row.names = FALSE)

desc <- utils::packageDescription("gllvmTMB")
sha <- tryCatch(
  system("git -C /tmp/gllvmTMB-full rev-parse HEAD", intern = TRUE),
  error = function(e) "unknown"
)
prov <- c(
  "PROVENANCE",
  "tool: Rscript test/parity/fixtures/miss_spatial/generate_miss_spatial.R",
  paste("R:", paste(R.version$major, R.version$minor, sep = ".")),
  paste("gllvmTMB:", desc$Version),
  paste("gllvmTMB_sha:", sha),
  paste("TMB:", as.character(utils::packageVersion("TMB"))),
  paste("fmesher:", as.character(utils::packageVersion("fmesher"))),
  "seed: 1205",
  "family: gaussian()",
  "formula: value ~ 0 + trait + spatial_latent(0 + trait | coords, d = 1)",
  "mesh: observation sites are a 4x4 lattice on [0,1]^2. The fitted mesh is fmesher::fm_rcdt_2d_inla(loc=lattice, cutoff=0, extend=list(), refine=list()). nodes.csv and tris.csv are that mesh (1-based triangles). locs.csv are the lattice sites.",
  "threads: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TMB::openmp(1)",
  paste("convergence:", fit$opt$convergence),
  paste("loglik:", format(as.numeric(stats::logLik(fit)), digits = 17)),
  "Generated values are numeric outputs and the simulated response only.",
  "No gllvmTMB source is copied into this fixture."
)
writeLines(prov, file.path(out_dir, "PROVENANCE"))
cat(paste(prov, collapse = "\n"), "\n")
if (!identical(as.integer(fit$opt$convergence), 0L)) {
  stop("gllvmTMB did not converge (convergence != 0)")
}
