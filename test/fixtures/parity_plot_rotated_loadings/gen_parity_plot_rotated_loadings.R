# Regenerate the R side of test/auto/test_plot_rotated_loadings_data.jl.
#
#   OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
#     Rscript test/fixtures/parity_plot_rotated_loadings/gen_parity_plot_rotated_loadings.R
#
# Writes Y.csv (the simulated response, wide: one row per site, columns t1..t6)
# and r_plot_rotated_loadings.json (attr(p, "gllvmTMB_data"), the factor levels
# and attr(p, "gllvmTMB_meta") for each call below).
suppressPackageStartupMessages(library(gllvmTMB))
invisible(TMB::openmp(1))
here <- dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))))

set.seed(20261222)
p <- 6L; n <- 120L
tn <- paste0("t", seq_len(p))
L <- cbind(c(0.9, 0.8, 0.7, 0.1, 0.0, -0.2), c(0.0, 0.2, -0.1, 0.8, 0.7, 0.6))
Z <- matrix(rnorm(n * 2L), n, 2L)
Y <- matrix(rep(seq(-0.3, 0.4, length.out = p), each = n), n, p) + Z %*% t(L) +
  matrix(rnorm(n * p, sd = 0.5), n, p)
colnames(Y) <- tn
write.csv(data.frame(site = seq_len(n), Y), file.path(here, "Y.csv"), row.names = FALSE)
Y <- as.matrix(read.csv(file.path(here, "Y.csv"))[, tn])

df <- data.frame(site = factor(rep(seq_len(n), each = p)),
                 trait = factor(rep(tn, times = n), levels = tn),
                 value = as.vector(t(Y)))
fit <- gllvmTMB(value ~ 0 + trait + latent(0 + trait | site, d = 2, unique = FALSE),
                data = df, unit = "site", trait = "trait", family = gaussian(),
                control = gllvmTMBcontrol(n_init = 1L))
stopifnot(fit$opt$convergence == 0)

grab <- function(p) {
  d <- attr(p, "gllvmTMB_data")
  m <- attr(p, "gllvmTMB_meta")
  list(data = lapply(d, function(col) if (is.factor(col)) as.character(col) else col),
       trait_levels = levels(d$.trait_label), axis_levels = levels(d$.axis_label),
       meta = m, faceted = !is.null(p$facet$params$facets))
}

rows_doc <- data.frame(
  level = "unit",
  trait = rep(c("body", "wing", "bill"), times = 2),
  axis = rep(c("LV1", "LV2"), each = 3),
  loading = c(0.72, 0.61, -0.08, 0.05, -0.18, 0.66),
  abs_loading = abs(c(0.72, 0.61, -0.08, 0.05, -0.18, 0.66)),
  axis_variance = rep(c(1.1, 0.5), each = 3),
  axis_share = rep(c(0.69, 0.31), each = 3),
  rotation = "varimax", order_axes = TRUE, sign_anchor = "auto",
  anchor_trait = rep(c("body", "bill"), each = 3),
  loading_scale = "standardized", stringsAsFactors = FALSE)
rows_two <- rbind(rows_doc, transform(rows_doc, level = "unit_obs", loading = -loading / 2,
                                      abs_loading = abs(loading / 2)))

out <- list(
  fit_default = grab(plot_rotated_loadings(fit)),
  fit_raw_abs = grab(plot_rotated_loadings(fit, loading_scale = "raw", sort = "abs_loading",
                                           digits = 3)),
  fit_promax_trait = grab(plot_rotated_loadings(fit, method = "promax", sort = "trait")),
  fit_none = grab(plot_rotated_loadings(fit, method = "none", loading_scale = "raw")),
  fit_anchor = grab(plot_rotated_loadings(fit, anchor_traits = c("t6", "t1"))),
  tbl_doc = grab(plot_rotated_loadings(rows_doc)),
  tbl_doc_limits = grab(plot_rotated_loadings(rows_doc, limits = c(-1, 1), show_values = FALSE,
                                              sort = "abs_loading")),
  tbl_two_levels = grab(plot_rotated_loadings(rows_two)),
  tbl_two_nofacet = grab(plot_rotated_loadings(rows_two, facet = "none", sort = "trait"))
)
jsonlite::write_json(out, file.path(here, "r_plot_rotated_loadings.json"), digits = I(17),
                     auto_unbox = TRUE, null = "null", na = "null", pretty = FALSE)
writeLines(c(paste("gllvmTMB", as.character(packageVersion("gllvmTMB"))),
             paste("gllvmTMB_sha", Sys.getenv("GLLVMTMB_SHA", "unknown")),
             paste("TMB", as.character(packageVersion("TMB"))),
             R.version.string,
             paste("logLik", format(as.numeric(logLik(fit)), digits = 17))),
           file.path(here, "generated_with.txt"))
