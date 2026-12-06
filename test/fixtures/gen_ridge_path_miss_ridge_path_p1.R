#!/usr/bin/env Rscript
## PROVENANCE: gllvmTMB ridge_path oracle for scorecard row miss_ridge_path (refs #1649).
## Generate: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 Rscript test/fixtures/gen_ridge_path_miss_ridge_path_p1.R
## Requires gllvmTMB from itchyshin/gllvmTMB @ main (same commit recorded in output JSON).

.libPaths(c(Sys.getenv("R_LIBS_USER", "~/R/library"), .libPaths()))
suppressPackageStartupMessages({
  library(gllvmTMB)
  library(jsonlite)
})

args <- commandArgs(trailingOnly = FALSE)
file_arg <- sub("^--file=", "", args[grep("^--file=", args)])
fix_dir <- if (length(file_arg)) dirname(normalizePath(file_arg)) else getwd()
y <- as.matrix(read.csv(file.path(fix_dir, "ridge_path_gaussian_y_p1.csv"), header = FALSE))
p <- nrow(y)
n <- ncol(y)
K <- 2L
tau <- c(0.5, 2, 8, Inf)
trait_names <- paste0("t", seq_len(p))
df_long <- data.frame(
  site = factor(rep(seq_len(n), each = p)),
  trait = factor(rep(trait_names, times = n), levels = trait_names),
  value = as.vector(y))

path <- ridge_path(
  value ~ 0 + trait + latent(0 + trait | site, d = K, unique = FALSE),
  data = df_long,
  family = gaussian(),
  unit = "site",
  trait = "trait",
  tau = tau,
  control = gllvmTMBcontrol(n_init = 1L, se = FALSE))

out <- as.data.frame(path)
out$fit_error <- as.character(out$fit_error)
meta <- list(
  provenance = "test/fixtures/gen_ridge_path_miss_ridge_path_p1.R",
  seed = 42L,
  p = p,
  n = n,
  K = K,
  tau = tau,
  r_version = paste(R.version$major, R.version$minor, sep = "."),
  gllvmTMB_sha = system("git -C /tmp/gllvmTMB rev-parse HEAD", intern = TRUE),
  command = "ridge_path(..., tau = c(0.5, 2, 8, Inf), control = gllvmTMBcontrol(n_init = 1, se = FALSE))"
)
write_json(list(meta = meta, rows = out),
  file.path(fix_dir, "ridge_path_miss_ridge_path_oracle.json"),
  auto_unbox = TRUE, digits = NA, pretty = TRUE)
write.table(out, file.path(fix_dir, "ridge_path_miss_ridge_path_oracle.csv"),
  sep = ",", row.names = FALSE, col.names = TRUE, quote = FALSE)
cat("WROTE ridge_path_miss_ridge_path_oracle.json and .csv\n")