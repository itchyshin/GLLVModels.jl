#!/usr/bin/env Rscript
## PROVENANCE: numeric oracle for scorecard row ext_update (refs #1649).
## Fits the shared 5-trait x 8-site Gaussian latent panel, then replays update(fit)
## and update(fit, data = ...) when the installed gllvmTMB retains a public call.
## On gllvmTMB main @1763c29 ordinary ML fits refuse update(); this script records
## that refusal and still writes the baseline fit numbers for Julia comparison.
##
## Run (repo root):
##   export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
##   Rscript test/parity/fixtures/gen_scorecard_ext_update.R test/parity/fixtures

args <- commandArgs(trailingOnly = TRUE)
outdir <- if (length(args) >= 1L) args[1L] else dirname(normalizePath(sys.frame(1)$ofile, winslash = "/"))
if (!nzchar(outdir) || outdir == ".") outdir <- getwd()

rlib <- Sys.getenv("GLLVM_SCORECARD_RLIB", Sys.getenv("GLLVM_P1_RLIB", path.expand("~/R/library")))
if (nzchar(rlib)) .libPaths(c(rlib, .libPaths()))
Sys.setenv(OPENBLAS_NUM_THREADS = "1", OMP_NUM_THREADS = "1")
suppressPackageStartupMessages(library(gllvmTMB))
library(TMB)
TMB::openmp(1)

set.seed(20261206L)
p <- 5L
n <- 8L
unit <- rep(1:n, each = p)
trait <- factor(rep(paste0("t", seq_len(p)), times = n), levels = paste0("t", seq_len(p)))
value <- as.vector(t(matrix(c(
  0.12, -0.45, 0.88, 0.03, -0.21,
  0.34, 0.56, -0.11, 0.67, -0.09,
  -0.28, 0.41, 0.15, -0.52, 0.33,
  0.77, -0.36, 0.29, 0.48, -0.14,
  -0.05, 0.22, -0.63, 0.19, 0.51,
  0.44, -0.18, 0.37, -0.27, 0.62,
  -0.33, 0.08, -0.46, 0.25, -0.57,
  0.16, 0.53, -0.24, 0.39, 0.01
), nrow = p, ncol = n, byrow = TRUE)))
df <- data.frame(site = factor(unit), trait = trait, value = value)

ctl <- gllvmTMBcontrol(n_init = 1L)
f <- suppressMessages(gllvmTMB(
  value ~ 0 + trait + latent(0 + trait | site, d = 1, unique = FALSE),
  data = df, unit = "site", trait = "trait", family = gaussian(), control = ctl))

std_beta <- function(fit) {
  td <- tidy(fit)
  v <- numeric(p)
  for (i in seq_len(nrow(td))) {
    m <- regmatches(td$term[i], regexpr("^traitt[0-9]+$", td$term[i]))
    if (length(m)) v[as.integer(sub("^traitt", "", m))] <- td$estimate[i]
  }
  v
}

oracle <- list(
  provenance = list(
    generator = "test/parity/fixtures/gen_scorecard_ext_update.R",
    seed = 20261206L,
    gllvmtmb_sha = Sys.getenv("GLLVM_SCORECARD_GLLVMTMB_SHA", "1763c29"),
    gllvmtmb_version = as.character(packageVersion("gllvmTMB")),
    r_version = R.version.string
  ),
  panel = list(p = p, n = n, value = as.numeric(value)),
  baseline = list(
    loglik = as.numeric(logLik(f)),
    converged = as.numeric(f$opt$convergence == 0L),
    beta = as.numeric(std_beta(f))
  )
)

attempt_update <- function(expr) {
  tryCatch(
    list(ok = TRUE, loglik = as.numeric(logLik(expr)), beta = std_beta(expr)),
    error = function(e) list(ok = FALSE, message = conditionMessage(e))
  )
}

changed <- df
changed$value <- changed$value + 0.01 * seq_len(nrow(changed))
oracle$update_replay <- attempt_update(update(f))
oracle$update_data <- attempt_update(update(f, data = changed))

if (requireNamespace("jsonlite", quietly = TRUE)) {
  jsonlite::write_json(oracle, file.path(outdir, "scorecard_ext_update.json"),
                       pretty = TRUE, auto_unbox = TRUE, digits = 16)
}

lines <- c(
  "# scorecard ext_update oracle (generated)",
  "[provenance]",
  "generator = \"test/parity/fixtures/gen_scorecard_ext_update.R\"",
  paste0("gllvmtmb_sha = \"", oracle$provenance$gllvmtmb_sha, "\""),
  paste0("seed = ", oracle$provenance$seed),
  "",
  "[baseline]",
  paste0("loglik = ", oracle$baseline$loglik),
  paste0("converged = ", oracle$baseline$converged)
)
for (i in seq_along(oracle$baseline$beta)) {
  lines <- c(lines, paste0("beta_", i, " = ", oracle$baseline$beta[i]))
}
lines <- c(lines, "", "[update_replay]", paste0("ok = ", oracle$update_replay$ok))
if (oracle$update_replay$ok) {
  lines <- c(lines, paste0("loglik = ", oracle$update_replay$loglik))
  for (i in seq_along(oracle$update_replay$beta)) {
    lines <- c(lines, paste0("beta_", i, " = ", oracle$update_replay$beta[i]))
  }
} else {
  lines <- c(lines, paste0("message = ", shQuote(oracle$update_replay$message, type = "cmd")))
}
writeLines(lines, file.path(outdir, "scorecard_ext_update.toml"))
message("Wrote ", file.path(outdir, "scorecard_ext_update.toml"))