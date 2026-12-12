#!/usr/bin/env Rscript
# PROVENANCE generator for the miss_column_coef pin.
#
# Builds one deterministic Gaussian response (no RNG) and fits four IID
# column_coef bars with gllvmTMB. Writes the design and the numeric
# summary / extract_Sigma / logLik values that
# test/auto/test_column_coef_parity.jl reads back.
#
#   OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
#     Rscript test/fixtures/column_coef/generate_column_coef_fixture.R
#
# GLLVMTMB_RLIB, when set, is prepended to .libPaths().

extra_lib <- Sys.getenv("GLLVMTMB_RLIB", unset = "")
if (nzchar(extra_lib)) {
  .libPaths(c(extra_lib, .libPaths()))
}

suppressPackageStartupMessages(library(gllvmTMB))
TMB::openmp(1)

fmt <- function(x) sprintf("%.17g", as.numeric(x))

n <- 20L
p <- 4L
x <- qnorm((seq_len(n) - 0.5) / n)
b_slope <- c(-0.7, 0.2, 0.9, -0.4)
b_int <- c(0.3, -0.2, 0.5, -0.1)
eps <- matrix(sin(seq_len(p * n)) * 0.2, nrow = n, ncol = p)
dat <- expand.grid(unit = factor(seq_len(n)), trait = factor(paste0("sp", seq_len(p))))
dat$x <- x[dat$unit]
tid <- as.integer(dat$trait)
dat$value <- 0.25 + b_int[tid] + b_slope[tid] * dat$x +
  eps[cbind(as.integer(dat$unit), tid)]

out_dir <- Sys.getenv(
  "COLUMN_COEF_OUT",
  unset = file.path("test", "fixtures", "column_coef")
)
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

design_path <- file.path(out_dir, "design.csv")
write.table(
  data.frame(
    unit = as.integer(dat$unit),
    trait = as.character(dat$trait),
    x = fmt(dat$x),
    value = fmt(dat$value)
  ),
  design_path,
  sep = ",",
  row.names = FALSE,
  quote = TRUE
)

bars <- list(
  slope_dep = "column_coef(0 + x | trait)",
  slope_indep = "column_coef(0 + x || trait)",
  both_dep = "column_coef(1 + x | trait)",
  both_indep = "column_coef(1 + x || trait)"
)

ctrl <- gllvmTMBcontrol(se = TRUE)
rows <- list()
add <- function(model, quantity, name, value) {
  rows[[length(rows) + 1L]] <<- data.frame(
    model = model,
    quantity = quantity,
    name = name,
    value = value,
    stringsAsFactors = FALSE
  )
}

for (model in names(bars)) {
  fml <- as.formula(paste("value ~", bars[[model]]))
  fit <- gllvmTMB(
    fml,
    data = dat,
    family = gaussian(),
    unit = "unit",
    trait = "trait",
    REML = FALSE,
    estimator = "ml",
    control = ctrl,
    silent = TRUE
  )
  tab <- summary(fit)$fixef
  stopifnot(identical(colnames(tab), c("term", "Estimate", "Std.Err", "status")))
  for (i in seq_len(nrow(tab))) {
    add(model, "Estimate", tab$term[i], fmt(tab$Estimate[i]))
    add(model, "Std.Err", tab$term[i], fmt(tab$Std.Err[i]))
    add(model, "status", tab$term[i], tab$status[i])
  }
  es <- extract_Sigma(fit, level = "column_coef")
  Sigma <- es$Sigma
  for (i in seq_len(nrow(Sigma))) {
    for (j in seq_len(ncol(Sigma))) {
      add(model, "Sigma", paste(rownames(Sigma)[i], colnames(Sigma)[j], sep = ":"),
          fmt(Sigma[i, j]))
    }
  }
  add(model, "sigma_eps", "", fmt(fit$report$sigma_eps))
  ll <- logLik(fit)
  add(model, "logLik", "", fmt(as.numeric(ll)))
  add(model, "df", "", fmt(attr(ll, "df")))
  add(model, "nobs", "", fmt(attr(ll, "nobs")))
  add(model, "part", "", as.character(es$part))
  add(model, "rho_status", "", as.character(es$rho_status))
  add(model, "basis", "", paste(es$basis, collapse = "|"))
  add(model, "formula", "", bars[[model]])
}

est <- do.call(rbind, rows)
est_path <- file.path(out_dir, "estimates.csv")
write.table(est, est_path, sep = ",", row.names = FALSE, quote = TRUE)

prov_path <- file.path(out_dir, "PROVENANCE.md")
sha <- Sys.getenv("GLLVMTMB_SHA", unset = "1763c294b874ef2eb55dac73383d157d5200b7f5")
writeLines(c(
  "# PROVENANCE — column_coef fixture",
  "",
  "Generated data and numeric outputs only. No gllvmTMB source is copied.",
  "",
  paste0("- Command: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 ",
         "Rscript test/fixtures/column_coef/generate_column_coef_fixture.R`"),
  "- R: `TMB::openmp(1)` before the fits. `unit = \"unit\"`, `trait = \"trait\"`, `REML = FALSE`, `estimator = \"ml\"`, `family = gaussian()`, `gllvmTMBcontrol(se = TRUE)`.",
  "- Design: `n = 20` sites, `p = 4` traits. `x = qnorm((1:n - 0.5) / n)`. Trait intercepts `c(0.3, -0.2, 0.5, -0.1)`, slopes `c(-0.7, 0.2, 0.9, -0.4)`, residual `matrix(sin(seq_len(p * n)) * 0.2, nrow = n)`. Shared mean `0.25`. No RNG.",
  paste0("- R: ", R.version.string),
  paste0("- gllvmTMB: ", as.character(packageVersion("gllvmTMB")), " git ", sha),
  paste0("- TMB: ", as.character(packageVersion("TMB"))),
  paste0("- Written: ", format(Sys.time(), tz = "UTC", usetz = TRUE))
), prov_path)

message("wrote ", design_path)
message("wrote ", est_path)
message("wrote ", prov_path)
