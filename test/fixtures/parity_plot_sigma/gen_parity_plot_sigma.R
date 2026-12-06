# gen_parity_plot_sigma.R <outdir>
# Writes R's attr(plot_*(...), "gllvmTMB_data") (gllvmTMB c6a2bce) to CSV for
# test/auto/test_plot_sigma_data.jl. Run from this directory:
#   Rscript gen_parity_plot_sigma.R .
# Needs gllvmTMB (pinned c6a2bce) and ggplot2. See PROVENANCE.md.
args <- commandArgs(TRUE)
outdir <- if (length(args)) args[1] else "."
suppressPackageStartupMessages({ library(gllvmTMB); library(ggplot2) })
here <- dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1]))

save_data <- function(p, name) {
  d <- attr(p, "gllvmTMB_data")
  for (k in names(d)) if (is.factor(d[[k]])) d[[k]] <- as.character(d[[k]])
  write.csv(as.data.frame(d), file.path(outdir, paste0(name, ".csv")), row.names = FALSE, na = "NA")
  invisible(d)
}
meta <- list()

## ---- hand-built extract_Sigma_table-style rows (R's own example, plus a richer table)
sigma_rows <- data.frame(
  level = "unit", trait_i = c("length", "length", "mass"), trait_j = c("mass", "wing", "wing"),
  estimate = c(0.22, -0.08, 0.15), lower = NA_real_, upper = NA_real_,
  matrix = "Sigma", component = "total", diagonal = FALSE, triangle = "upper")
save_data(plot_Sigma_table(sigma_rows), "tbl_basic")

tr <- c("a", "b", "c", "d")
mk <- function(level, est, matrix = "Sigma") {
  idx <- which(upper.tri(diag(4), diag = TRUE), arr.ind = TRUE)
  data.frame(level = level, trait_i = tr[idx[, 1]], trait_j = tr[idx[, 2]], i = idx[, 1], j = idx[, 2],
             estimate = est, lower = est - 0.1, upper = est + 0.1, matrix = matrix, component = "total",
             diagonal = idx[, 1] == idx[, 2],
             triangle = ifelse(idx[, 1] == idx[, 2], "diagonal", "upper"), scale = "latent")
}
e1 <- c(1.10, 0.31, 0.95, -0.42, 0.18, 1.32, 0.07, -0.55, 0.26, 0.83)
e2 <- c(0.90, -0.12, 1.21, 0.44, 0.09, 1.05, -0.61, 0.23, -0.30, 0.77)
rows2 <- rbind(mk("unit", e1), mk("unit_obs", e2))
rows2$lower[c(2, 14)] <- NA_real_      # partial intervals
save_data(plot_Sigma_table(rows2, include_diagonal = TRUE, sort = "magnitude"), "tbl_mag_diag")
save_data(plot_Sigma_table(rows2, facet = "none", sort = "trait"), "tbl_nofacet_trait")
save_data(plot_Sigma_table(rows2, sort = "level"), "tbl_level")
save_data(plot_Sigma_table(rows2, show_intervals = FALSE), "tbl_nointerval")
save_data(plot_Sigma_heatmap(rows2), "hm_cov")
p <- plot_Sigma_heatmap(rows2, facet = "none", include_diagonal = FALSE, label_digits = 3)
save_data(p, "hm_cov_nofacet")
meta$hm_cov <- levels(attr(plot_Sigma_heatmap(rows2), "gllvmTMB_data")$.trait_x)

## ---- plot_correlations on a table
cr <- data.frame(tier = c("unit", "unit", "unit", "unit_obs", "unit_obs"),
                 trait_i = c("a", "a", "b", "a", "b"), trait_j = c("b", "c", "c", "b", "c"),
                 correlation = c(0.45, -0.20, 0.61, 0.12, -0.74),
                 lower = c(0.30, -0.35, 0.50, NA, -0.80), upper = c(0.58, -0.04, 0.70, NA, -0.66),
                 method = c("fisher-z", "fisher-z", "fisher-z", "none", "wald"))
save_data(plot_correlations(cr), "corr_tbl")
save_data(plot_correlations(cr, facet = "none", sort = "magnitude"), "corr_tbl_nofacet")

## ---- fitted Gaussian latent(d = 2): same data and model as the scorecard row fam_gaussian_k2
W <- read.csv(file.path(here, "gauss_k2.csv"))
yc <- grep("^y[0-9]+$", names(W), value = TRUE); p <- length(yc); n <- nrow(W)
tn <- paste0("t", seq_len(p))
df <- data.frame(site = factor(rep(W$unit, each = p)), trait = factor(rep(tn, times = n), levels = tn),
                 value = as.vector(t(as.matrix(W[, yc]))))
fit <- gllvmTMB(value ~ 0 + trait + latent(0 + trait | site, d = 2, unique = FALSE), data = df,
                unit = "site", trait = "trait", family = gaussian(), control = gllvmTMBcontrol(n_init = 1L))
stopifnot(fit$opt$convergence == 0)
save_data(plot_Sigma_table(fit), "fit_table_cov")
## Diagonal correlations are 1 only up to the last bit, so sorting them by magnitude would compare
## floating-point noise; the off-diagonal pairs (symmetric entries tie exactly) are the parity target.
save_data(plot_Sigma_table(fit, measure = "correlation", entries = "all", include_diagonal = FALSE,
                           sort = "magnitude"), "fit_table_cor_all")
save_data(plot_Sigma_table(fit, part = "shared", entries = "unique", include_diagonal = TRUE, sort = "trait"),
          "fit_table_shared")
save_data(plot_Sigma_heatmap(fit), "fit_heatmap_cor")
save_data(plot_Sigma_heatmap(fit, measure = "covariance", entries = "unique"), "fit_heatmap_cov")
save_data(plot_correlations(fit, tier = "unit"), "fit_corr")
meta$fit_heatmap_cor <- levels(attr(plot_Sigma_heatmap(fit), "gllvmTMB_data")$.trait_x)
writeLines(paste(names(meta), vapply(meta, paste, "", collapse = ";"), sep = "\t"),
           file.path(outdir, "trait_levels.tsv"))
writeLines(c(paste("gllvmTMB", as.character(packageVersion("gllvmTMB"))),
             paste("R", R.version.string)), file.path(outdir, "generated_with.txt"))
