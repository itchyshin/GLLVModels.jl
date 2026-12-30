# Regenerate the R side of test/auto/test_plot_anisotropy_data.jl.
#
#   OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
#     Rscript test/fixtures/parity_plot_anisotropy/gen_parity_plot_anisotropy.R
#
# Refits the Gaussian spatial_latent(d = 1) and spatial_indep models on the
# miss_spatial fixture (test/parity/fixtures/miss_spatial: Y, lattice sites and
# the fmesher mesh) and writes plot_anisotropy(fit, return_data = TRUE) and the
# list plot_anisotropy2(fit) returns to r_plot_anisotropy.json.
suppressPackageStartupMessages(library(gllvmTMB))
invisible(TMB::openmp(1))
here <- dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))))
src <- file.path(here, "..", "..", "parity", "fixtures", "miss_spatial")
rd <- function(f) as.matrix(read.csv(file.path(src, f), header = FALSE))

Y <- rd("Y.csv"); locs <- rd("locs.csv"); nodes <- rd("nodes.csv"); tris <- rd("tris.csv")
p <- nrow(Y); n <- ncol(Y)
fm <- fmesher::fm_rcdt_2d_inla(loc = locs, cutoff = 0, extend = list(), refine = list())
stopifnot(max(abs(fm$loc[, 1:2] - nodes)) < 1e-12, all(fm$graph$tv == tris))

traits <- paste0("t", seq_len(p))
df <- data.frame(value = as.vector(Y),
                 trait = factor(rep(traits, times = n), levels = traits),
                 site = factor(rep(paste0("s", seq_len(n)), each = p)),
                 lon = rep(locs[, 1], each = p), lat = rep(locs[, 2], each = p))
mesh <- gllvmTMB::make_mesh(df, c("lon", "lat"), mesh = fm)
fit_one <- function(form) {
  fit <- gllvmTMB::gllvmTMB(form, data = df, trait = "trait", unit = "site",
                            family = stats::gaussian(), mesh = mesh,
                            control = gllvmTMB::gllvmTMBcontrol(se = FALSE), silent = TRUE)
  stopifnot(fit$opt$convergence == 0)
  fit
}
grab <- function(fit) {
  d <- plot_anisotropy(fit, return_data = TRUE)
  grDevices::pdf(NULL)
  l <- plot_anisotropy2(fit)
  grDevices::dev.off()
  stopifnot(identical(l$data, d))
  list(data = as.list(d), range = l$range, kappa = l$kappa, H = l$H,
       anisotropy_estimated = l$anisotropy_estimated,
       loglik = as.numeric(logLik(fit)))
}
out <- list(
  latent = grab(fit_one(value ~ 0 + trait + spatial_latent(0 + trait | coords, d = 1))),
  indep = grab(fit_one(value ~ 0 + trait + spatial_indep(0 + trait | coords)))
)
jsonlite::write_json(out, file.path(here, "r_plot_anisotropy.json"), digits = I(17),
                     auto_unbox = TRUE, pretty = FALSE)
writeLines(c(paste("gllvmTMB", as.character(packageVersion("gllvmTMB"))),
             paste("gllvmTMB_sha", Sys.getenv("GLLVMTMB_SHA", "unknown")),
             paste("TMB", as.character(packageVersion("TMB"))),
             paste("fmesher", as.character(packageVersion("fmesher"))),
             R.version.string),
           file.path(here, "generated_with.txt"))
