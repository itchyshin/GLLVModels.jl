## Fixture generator for test/auto/test_mixed_residuals_1149.jl (GLLVModels.jl issue 1149).
## Fits one one-factor mixed-family model in gllvmTMB, with one trait of each family
## fit_mixed_gllvm supports (gaussian, poisson, binomial 0/1, nbinom2, Gamma log, Beta), and
## writes the data, the estimates and gllvmTMB residuals() output: the conditional linear
## predictor, the family CDF interval [cdf_lower, cdf_upper] of every cell and the
## normal-scale residual (deterministic for the three continuous traits).
## Run once:  Rscript gen_mixed_residuals_1149.R   (writes mixed_residuals_1149.toml)
suppressMessages(library(gllvmTMB))
p <- 6; n <- 80
set.seed(20261217)
fams <- c("gaussian", "poisson", "binomial", "nbinom2", "Gamma", "Beta")
lam <- c(0.8, -0.5, 0.9, 0.4, -0.6, 0.5); z <- rnorm(n)
eta <- outer(lam, z) + c(0.3, 1.0, 0.2, 1.4, 0.6, -0.3)        # p x n
Y <- matrix(NA_real_, p, n)
Y[1, ] <- rnorm(n, eta[1, ], 0.7)
Y[2, ] <- rpois(n, exp(eta[2, ]))
Y[3, ] <- rbinom(n, 1, plogis(eta[3, ]))
Y[4, ] <- rnbinom(n, size = 3, mu = exp(eta[4, ]))
Y[5, ] <- rgamma(n, shape = 4, scale = exp(eta[5, ]) / 4)
Y[6, ] <- pmin(pmax(rbeta(n, plogis(eta[6, ]) * 9, (1 - plogis(eta[6, ])) * 9), 1e-4), 1 - 1e-4)
d <- data.frame(unit = factor(rep(seq_len(n), each = p)),
                trait = factor(rep(paste0("t", 1:p), n)),
                family = factor(rep(fams, n), levels = fams), value = as.vector(Y))
fl <- list(gaussian(), poisson(), binomial(), nbinom2(), Gamma(link = "log"), Beta())
names(fl) <- fams; attr(fl, "family_var") <- "family"
f <- gllvmTMB(value ~ 0 + trait + latent(0 + trait | unit, d = 1, unique = FALSE),
              data = d, unit = "unit", trait = "trait", family = fl)
r <- residuals(f, type = "randomized_quantile", seed = 1)
stopifnot(all(r$status == "ok"), nrow(r) == p * n, f$opt$convergence == 0, isTRUE(f$sd_report$pdHess))
rep <- f$report
disp <- c(rep$sigma_eps[1], 0, 0, rep$phi_nbinom2[4], rep$phi_gamma[5], rep$phi_beta[6])
fmt <- function(v) sprintf("%.17g", v)
vec <- function(v) paste0("[", paste(vapply(as.numeric(v), fmt, ""), collapse = ", "), "]")
con <- file("mixed_residuals_1149.toml", "w")
w <- function(...) writeLines(sprintf(...), con)
w("# gllvmTMB residuals() reference for MixedFamilyFit (issue 1149).")
w("# Generated once by gen_mixed_residuals_1149.R. Do not hand-edit; regenerate from the script.")
w("# Model: value ~ 0 + trait + latent(0 + trait | unit, d = 1, unique = FALSE), family = list(...)")
w("# with one trait per family, in this order.")
w("# Matrices are p x n, stored column by column (unit by unit), the row order of residuals().")
w("gllvmtmb_version = \"%s\"", as.character(packageVersion("gllvmTMB")))
w("gllvmtmb_built = \"%s\"", packageDescription("gllvmTMB")$Built)
w("r_version = \"%s\"", R.version.string)
w("p = %d", p); w("n = %d", n)
w("families = [%s]", paste0("\"", fams, "\"", collapse = ", "))
w("loglik = %s", fmt(as.numeric(logLik(f))))
w("df = %d", attr(logLik(f), "df"))
w("beta = %s", vec(f$opt$par[names(f$opt$par) == "b_fix"]))
w("lambda = %s", vec(extract_loadings(f, rotate = "none")))
w("# per trait: sigma_eps (gaussian SD), none, none, phi_nbinom2 (size), phi_gamma (shape), phi_beta (precision); 0 = none")
w("dispersion = %s", vec(disp))
w("y = %s", vec(Y))
w("# conditional linear predictor at the fitted latent values")
w("eta = %s", vec(gllvmTMB:::.aghq_conditional_training_eta(f)))
w("cdf_lower = %s", vec(r$cdf_lower)); w("cdf_upper = %s", vec(r$cdf_upper))
w("# normal-scale residual, seed 1 (random within the interval for the three discrete traits)")
w("residual = %s", vec(r$residual))
close(con)
print(logLik(f)); print(disp); print(str(rep$sigma_eps)); print(rep$phi_nbinom2); print(rep$phi_gamma); print(rep$phi_beta)
print(table(r$family, r$cdf_lower == r$cdf_upper))
