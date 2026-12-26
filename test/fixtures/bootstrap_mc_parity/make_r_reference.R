# make_r_reference.R -- regenerate the R side of the bootstrap Monte Carlo parity fixture (refs #1649).
# Usage (from this directory): Rscript make_r_reference.R [from to out.csv]
#   No arguments: seeds 1..150; writes r_per_seed.csv and r_point_est.csv (about 35 min per 30 seeds on one
#   core, so about 3 hours in one process).
#   With from, to and out.csv: writes only that seed range to out.csv; r_point_est.csv is not written. The
#   committed fixture was made this way, as five 30-seed processes (1 30, 31 60, ..., 121 150) whose outputs
#   were row-bound by hand in seed order under one header. This script does not do that binding step.
# Reads gauss_y.csv (150 units x 5 traits; made by gen_gauss_y.R, see PROVENANCE.md) and writes
#   r_point_est.csv : Sigma_B at the fit, upper triangle, column-major (S1_1, S1_2, S2_2, ...)
#   r_per_seed.csv  : one row per seed; for each entry the type-7 2.5% and 97.5% percentiles (lo, hi),
#                     the standard deviation (sd) and the mean of the n_boot bootstrap draws of that seed,
#                     rounded to 7 significant digits.
# Versions: see PROVENANCE.md. The percentile columns equal bootstrap_Sigma()$ci_lower / $ci_upper to
# rounding (checked: max difference 1e-15). A rerun reproduces the fixture approximately, not bit for bit:
# seeds 1 and 2 regenerated on the same machine agreed with the original 12-digit values to 9e-8.
suppressPackageStartupMessages(library(gllvmTMB))
a <- commandArgs(TRUE); seeds <- if (length(a) >= 2) as.integer(a[1]):as.integer(a[2]) else 1:150; n_boot <- 999L; p <- 5L
W <- read.csv("gauss_y.csv")
df <- do.call(rbind, lapply(1:p, function(j) data.frame(site = factor(seq_len(nrow(W))), trait = factor(paste0("y", j), levels = paste0("y", 1:p)), value = W[[paste0("y", j)]])))
fit <- gllvmTMB(value ~ 0 + trait + latent(0 + trait | site, d = 1, unique = FALSE), data = df, unit = "site", trait = "trait", control = gllvmTMBcontrol(n_init = 1L))
ut <- which(upper.tri(diag(p), diag = TRUE), arr.ind = TRUE); nm <- sprintf("S%d_%d", ut[, 1], ut[, 2])
pe <- NULL
rows <- lapply(seeds, function(s) {
  b <- suppressWarnings(suppressMessages(bootstrap_Sigma(fit, n_boot = n_boot, level = "unit", what = "Sigma", seed = s, progress = FALSE, keep_draws = TRUE)))
  stopifnot(b$n_failed == 0)
  if (is.null(pe)) pe <<- b$point_est$Sigma_B[ut]
  D <- t(vapply(b$draws, function(d) d$Sigma_B[ut], numeric(nrow(ut))))
  lo <- apply(D, 2, quantile, probs = 0.025, type = 7, names = FALSE); hi <- apply(D, 2, quantile, probs = 0.975, type = 7, names = FALSE)
  stopifnot(max(abs(lo - b$ci_lower$Sigma_B[ut])) < 1e-12, max(abs(hi - b$ci_upper$Sigma_B[ut])) < 1e-12)
  st <- c(setNames(lo, paste0("lo_", nm)), setNames(hi, paste0("hi_", nm)), setNames(apply(D, 2, sd), paste0("sd_", nm)), setNames(colMeans(D), paste0("mean_", nm)))
  c(seed = s, signif(st, 7))
})
out <- if (length(a) >= 3) a[3] else "r_per_seed.csv"
write.csv(as.data.frame(do.call(rbind, rows)), out, row.names = FALSE, quote = FALSE)
if (length(a) < 3) write.csv(format(as.data.frame(t(setNames(pe, nm))), digits = 12), "r_point_est.csv", row.names = FALSE, quote = FALSE)
