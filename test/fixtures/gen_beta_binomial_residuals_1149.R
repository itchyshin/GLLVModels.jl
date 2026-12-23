## Fixture generator for test/auto/test_beta_binomial_residuals_1149.jl (GLLVModels.jl issue 1149).
## Fits two one-factor beta-binomial models in gllvmTMB (one precision per trait), without and
## with a shared unit-level covariate, and writes the data, the estimates and gllvmTMB
## residuals() output: the conditional linear predictor and the CDF interval
## [cdf_lower, cdf_upper] of every cell.
## Run once:  Rscript gen_beta_binomial_residuals_1149.R   (writes beta_binomial_residuals_1149.toml)
suppressMessages(library(gllvmTMB))
p <- 5; n <- 60
set.seed(20261216)
lam <- c(0.8, -0.5, 0.6, 0.4, -0.7); z <- rnorm(n); x <- rnorm(n)
b0 <- c(-0.4, 0.3, 0, 0.6, -0.8); ph <- c(3, 6, 4, 5, 3)
N <- matrix(sample(8:20, p * n, replace = TRUE), p, n)
sim <- function(eta) {
  mu <- plogis(eta)
  pr <- matrix(rbeta(p * n, mu * ph, (1 - mu) * ph), p, n)
  matrix(rbinom(p * n, size = N, prob = pr), p, n)
}
Y0 <- sim(outer(lam, z) + b0)
Y1 <- sim(outer(lam, z) + b0 + matrix(0.5 * x, p, n, byrow = TRUE))
fitm <- function(Y, rhs) {
  d <- data.frame(unit = factor(rep(seq_len(n), each = p)),
                  trait = factor(rep(paste0("t", 1:p), n)),
                  succ = as.vector(Y), fail = as.vector(N - Y), x = rep(x, each = p))
  gllvmTMB(as.formula(paste("cbind(succ, fail) ~ 0 + trait", rhs,
                            "+ latent(0 + trait | unit, d = 1, unique = FALSE)")),
           data = d, unit = "unit", trait = "trait", family = betabinomial())
}
f0 <- fitm(Y0, ""); f1 <- fitm(Y1, "+ x")
fmt <- function(v) sprintf("%.17g", v)
vec <- function(v) paste0("[", paste(vapply(as.numeric(v), fmt, ""), collapse = ", "), "]")
con <- file("beta_binomial_residuals_1149.toml", "w")
w <- function(...) writeLines(sprintf(...), con)
w("# gllvmTMB residuals() reference for the beta-binomial fits (issue 1149).")
w("# Generated once by gen_beta_binomial_residuals_1149.R. Do not hand-edit; regenerate from the script.")
w("# Model: cbind(succ, fail) ~ 0 + trait [+ x] + latent(0 + trait | unit, d = 1, unique = FALSE),")
w("# family = betabinomial() (logit), one precision per trait (fit$report$phi_betabinom).")
w("# Matrices are p x n, stored column by column (unit by unit), the row order of residuals().")
w("gllvmtmb_version = \"%s\"", as.character(packageVersion("gllvmTMB")))
w("gllvmtmb_built = \"%s\"", packageDescription("gllvmTMB")$Built)
w("r_version = \"%s\"", R.version.string)
w("p = %d", p); w("n = %d", n)
w("trials = %s", vec(N))
w("# unit-level covariate of the [cov] model")
w("x = %s", vec(x))
sec <- function(name, desc, Y, f) {
  r <- residuals(f, type = "randomized_quantile", seed = 1)
  bf <- f$opt$par[names(f$opt$par) == "b_fix"]
  stopifnot(all(r$status == "ok"), nrow(r) == p * n, f$opt$convergence == 0, isTRUE(f$sd_report$pdHess),
            identical(colnames(f$tmb_data$X_fix)[1:p], paste0("traitt", 1:p)))
  w(""); w("[%s]", name); w("# %s", desc)
  w("loglik = %s", fmt(as.numeric(logLik(f))))
  w("df = %d", attr(logLik(f), "df"))
  w("beta = %s", vec(bf[1:p]))
  if (length(bf) > p) w("gamma = %s", vec(bf[-(1:p)]))
  w("lambda = %s", vec(extract_loadings(f, rotate = "none")))
  w("phi = %s", vec(f$report$phi_betabinom))
  w("y = %s", vec(Y))
  w("# conditional linear predictor at the fitted latent values")
  w("eta = %s", vec(gllvmTMB:::.aghq_conditional_training_eta(f)))
  w("cdf_lower = %s", vec(r$cdf_lower)); w("cdf_upper = %s", vec(r$cdf_upper))
}
sec("plain", "no covariate", Y0, f0)
sec("cov", "shared slope on the unit-level covariate x (gamma)", Y1, f1)
close(con)
print(logLik(f0)); print(logLik(f1)); print(f0$report$phi_betabinom); print(f1$report$phi_betabinom)
print(colnames(f1$tmb_data$X_fix))
