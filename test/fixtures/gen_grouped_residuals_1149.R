## Fixture generator for test/test_grouped_residuals_1149.jl (GLLVModels.jl issue 1149).
## Fits three one-factor models in gllvmTMB (Gamma log, Beta logit, NB1 log; one dispersion
## per trait) and writes the data, the estimates and gllvmTMB residuals() output:
## the conditional linear predictor, the family CDF interval [cdf_lower, cdf_upper] of every
## cell and, for the continuous families, the normal-scale residual.
## Run once:  Rscript gen_grouped_residuals_1149.R   (writes grouped_residuals_1149.toml)
suppressMessages(library(gllvmTMB))
p <- 5; n <- 60
set.seed(20261215)
lam <- c(0.8, -0.5, 0.6, 0.4, -0.7); z <- rnorm(n)
eta <- outer(lam, z)                                   # p x n
shp <- c(2, 4, 3, 6, 5)
Yg <- matrix(rgamma(p * n, shape = shp, scale = exp(eta + c(0.5, 1, 0.2, 0.8, 1.2)) / shp), p, n)
mub <- plogis(eta + c(-0.4, 0.3, 0, 0.6, -0.8)); phb <- c(8, 15, 10, 20, 12)
Yb <- matrix(rbeta(p * n, mub * phb, (1 - mub) * phb), p, n)
Yb <- pmin(pmax(Yb, 1e-4), 1 - 1e-4)
mun <- exp(eta + c(1.2, 1.6, 0.9, 1.4, 1.8)); phn <- c(0.6, 1.5, 1.0, 2.0, 0.8)
Yn <- matrix(rnbinom(p * n, size = mun / phn, mu = mun), p, n)
fitm <- function(Y, fam) {
  d <- data.frame(unit = factor(rep(seq_len(n), each = p)),
                  trait = factor(rep(paste0("t", 1:p), n)), value = as.vector(Y))
  gllvmTMB(value ~ 0 + trait + latent(0 + trait | unit, d = 1, unique = FALSE),
           data = d, unit = "unit", trait = "trait", family = fam)
}
fg <- fitm(Yg, Gamma(link = "log")); fb <- fitm(Yb, Beta()); fn <- fitm(Yn, nbinom1())
fmt <- function(x) sprintf("%.17g", x)
vec <- function(x) paste0("[", paste(vapply(as.numeric(x), fmt, ""), collapse = ", "), "]")
con <- file("grouped_residuals_1149.toml", "w")
w <- function(...) writeLines(sprintf(...), con)
w("# gllvmTMB residuals() reference for GammaGroupedFit, BetaGroupedFit and NB1GroupedFit (issue 1149).")
w("# Generated once by gen_grouped_residuals_1149.R. Do not hand-edit; regenerate from the script.")
w("# Model: value ~ 0 + trait + latent(0 + trait | unit, d = 1, unique = FALSE), one dispersion per trait.")
w("# Matrices are p x n, stored column by column (unit by unit), the row order of residuals().")
w("gllvmtmb_version = \"%s\"", as.character(packageVersion("gllvmTMB")))
w("gllvmtmb_built = \"%s\"", packageDescription("gllvmTMB")$Built)
w("r_version = \"%s\"", R.version.string)
w("p = %d", p); w("n = %d", n)
sec <- function(name, desc, Y, f, phi) {
  r <- residuals(f, type = "randomized_quantile", seed = 1)
  stopifnot(all(r$status == "ok"), nrow(r) == p * n, f$opt$convergence == 0, isTRUE(f$sd_report$pdHess))
  w(""); w("[%s]", name); w("# %s", desc)
  w("loglik = %s", fmt(as.numeric(logLik(f))))
  w("df = %d", attr(logLik(f), "df"))
  w("beta = %s", vec(f$opt$par[names(f$opt$par) == "b_fix"]))
  w("lambda = %s", vec(extract_loadings(f, rotate = "none")))
  w("phi = %s", vec(phi))
  w("y = %s", vec(Y))
  w("# conditional linear predictor at the fitted latent values")
  w("eta = %s", vec(gllvmTMB:::.aghq_conditional_training_eta(f)))
  w("cdf_lower = %s", vec(r$cdf_lower)); w("cdf_upper = %s", vec(r$cdf_upper))
  if (all(r$cdf_lower == r$cdf_upper)) w("residual = %s", vec(r$residual))
}
sec("gamma", "Gamma(link = \"log\"); phi = fit$report$phi_gamma (shape)", Yg, fg, fg$report$phi_gamma)
sec("beta", "Beta() (logit); phi = fit$report$phi_beta (precision)", Yb, fb, fb$report$phi_beta)
sec("nb1", "nbinom1() (log); phi = fit$report$phi_nbinom1, Var = mu (1 + phi)", Yn, fn, fn$report$phi_nbinom1)
close(con)
for (f in list(fg, fb, fn)) print(logLik(f))
print(fg$report$phi_gamma); print(fb$report$phi_beta); print(fn$report$phi_nbinom1)
