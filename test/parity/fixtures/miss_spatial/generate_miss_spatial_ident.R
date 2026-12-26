#!/usr/bin/env Rscript
# Identified-draw fixtures for spatial_indep / spatial_scalar / spatial_dep.
#
# The seed-1205 4x4 draw (generate_miss_spatial_modes.R) leaves indep tau_3,
# scalar (kappa, tau), and dep lambda_3_3 on flat directions: the truth is
# rank 1 and the fitted range is below the mesh spacing. This draw is a 6x6
# lattice with three smooth fields mixed by a full-rank lower-triangular
# loading, so every trait has spatial variance and the third factor is not
# null. The seed-1205 fixtures are not touched.
#
# No gllvmTMB source is copied. Outputs are generated data and numeric
# estimates only.
#
# Run:
#   export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
#   Rscript test/parity/fixtures/miss_spatial/generate_miss_spatial_ident.R

args <- commandArgs(trailingOnly = TRUE)
out_dir <- if (length(args) >= 1) args[[1]] else "test/parity/fixtures/miss_spatial"
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

Sys.setenv(OPENBLAS_NUM_THREADS = "1", OMP_NUM_THREADS = "1")
suppressPackageStartupMessages(library(gllvmTMB))
TMB::openmp(1)

write_matrix <- function(path, x) {
  write.table(format(x, digits = 17), file = path, sep = ",", row.names = FALSE,
              col.names = FALSE, quote = FALSE)
}

lattice <- function(m, L = 1) {
  xs <- seq(0, L, length.out = m)
  as.matrix(expand.grid(x = xs, y = xs))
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
  b_idx <- which(names(par) == "b_fix")
  if (length(b_idx) >= p) {
    for (k in seq_len(p)) {
      rows <- rbind(rows, num_row(sprintf("beta_%d", k), unname(par[b_idx[k]])))
    }
  }
  obj <- if (!is.null(fit$tmb_obj)) fit$tmb_obj else fit$obj
  grad <- tryCatch(max(abs(obj$gr(fit$opt$par))), error = function(e) NA_real_)
  rows <- rbind(rows, num_row("max_abs_gradient", grad))
  rows[is.finite(rows$value), , drop = FALSE]
}

stack_df <- function(Y, loc) {
  p <- nrow(Y)
  n <- ncol(Y)
  traits <- paste0("t", seq_len(p))
  sites <- paste0("s", seq_len(n))
  data.frame(
    value = as.vector(Y),
    trait = factor(rep(traits, times = n), levels = traits),
    site = factor(rep(sites, each = p), levels = sites),
    lon = rep(loc[, 1], each = p),
    lat = rep(loc[, 2], each = p)
  )
}

fit_one <- function(formula, df, mesh) {
  gllvmTMB::gllvmTMB(
    formula,
    data = df,
    trait = "trait",
    unit = "site",
    family = stats::gaussian(),
    mesh = mesh,
    control = gllvmTMB::gllvmTMBcontrol(se = FALSE),
    silent = TRUE
  )
}

m <- 6L
p <- 3L
loc <- lattice(m, 1)
fm <- fmesher::fm_rcdt_2d_inla(loc = loc, cutoff = 0, extend = list(), refine = list())
stopifnot(inherits(fm, "fm_mesh_2d"))
nodes <- as.matrix(fm$loc[, 1:2, drop = FALSE])
tris <- as.matrix(fm$graph$tv)

set.seed(20261207)
x <- loc[, 1]
y <- loc[, 2]
Z <- rbind(
  sin(pi * x) + 0.5 * cos(pi * y),
  cos(pi * x) * sin(pi * y),
  x - y
)
Z <- Z - rowMeans(Z)
Z <- Z / apply(Z, 1, sd)
beta <- c(0.3, -0.2, 0.5)
Lambda <- matrix(c(1.0, 0.5, -0.4,
                   0.0, 0.8, 0.5,
                   0.0, 0.0, 0.7), p, p)
sigma <- 0.25
n <- nrow(loc)
Y <- beta + Lambda %*% Z + matrix(rnorm(p * n, sd = sigma), p, n)

write_matrix(file.path(out_dir, "Y_ident.csv"), Y)
write_matrix(file.path(out_dir, "locs_ident.csv"), loc)
write_matrix(file.path(out_dir, "nodes_ident.csv"), nodes)
write.table(tris, file.path(out_dir, "tris_ident.csv"), sep = ",",
            row.names = FALSE, col.names = FALSE)

df <- stack_df(Y, loc)
mesh <- gllvmTMB::make_mesh(df, c("lon", "lat"), mesh = fm)

modes <- list(
  indep = value ~ 0 + trait + spatial_indep(0 + trait | coords),
  scalar = value ~ 0 + trait + spatial_scalar(0 + trait | coords),
  dep = value ~ 0 + trait + spatial_dep(0 + trait | coords)
)

conv <- list()
for (tag in names(modes)) {
  cat("fitting gaussian", tag, "\n")
  fit <- fit_one(modes[[tag]], df, mesh)
  rows <- collect_fit(fit, p)
  utils::write.csv(rows, file.path(out_dir, paste0("r_estimates_", tag, "_ident.csv")),
                   row.names = FALSE)
  conv[[tag]] <- as.integer(fit$opt$convergence)
  print(rows)
  if (!identical(conv[[tag]], 0L)) {
    stop("gllvmTMB gaussian ", tag, " did not converge")
  }
}

desc <- utils::packageDescription("gllvmTMB")
sha <- if (!is.null(desc$RemoteSha)) desc$RemoteSha else Sys.getenv("GLLVMTMB_SHA", "unknown")
prov <- c(
  "PROVENANCE ident",
  "tool: Rscript test/parity/fixtures/miss_spatial/generate_miss_spatial_ident.R",
  paste("R:", paste(R.version$major, R.version$minor, sep = ".")),
  paste("gllvmTMB:", desc$Version),
  paste("gllvmTMB_sha:", sha),
  paste("TMB:", as.character(utils::packageVersion("TMB"))),
  paste("fmesher:", as.character(utils::packageVersion("fmesher"))),
  "draw: 6x6 lattice on [0,1]^2, p = 3, seed 20261207",
  "fields: sin(pi x) + 0.5 cos(pi y); cos(pi x) sin(pi y); x - y (each centred and scaled to sd 1)",
  "truth: beta = (0.3, -0.2, 0.5); Lambda lower-triangular rows (1, 0, 0), (0.5, 0.8, 0), (-0.4, 0.5, 0.7); sigma_eps = 0.25",
  "mesh: fm_rcdt_2d_inla(loc = lattice, cutoff = 0, extend = list(), refine = list()); locs = lattice",
  "formulas (family = gaussian()):",
  "  indep: value ~ 0 + trait + spatial_indep(0 + trait | coords)",
  "  scalar: value ~ 0 + trait + spatial_scalar(0 + trait | coords)",
  "  dep: value ~ 0 + trait + spatial_dep(0 + trait | coords)",
  "control: gllvmTMBcontrol(se = FALSE). No standard errors are stored.",
  "threads: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TMB::openmp(1)",
  paste("convergence:", paste(names(conv), unlist(conv), sep = "=", collapse = ", ")),
  "Generated values are numeric outputs only. No gllvmTMB source is copied into this fixture."
)
writeLines(prov, file.path(out_dir, "PROVENANCE_ident"))
cat(paste(prov, collapse = "\n"), "\n")
