## Fixture generator for test/auto/test_row_residuals_1149.jl (GLLVModels.jl issue 1149).
## Fits two one-factor Poisson models with a community row effect in gllvmTMB, fixed
## (value ~ 0 + trait + site + latent(...)) and random (value ~ 0 + trait + (1 | unit) +
## latent(...)), and writes the data, the estimates and gllvmTMB residuals() output: the
## conditional linear predictor and the CDF interval [cdf_lower, cdf_upper] of every cell.
## Run once:  Rscript gen_row_residuals_1149.R   (writes row_residuals_1149.toml)
suppressMessages(library(gllvmTMB))
p <- 6; n <- 50
set.seed(20261218)
lam <- c(0.9, -0.6, 0.7, 0.3, -0.8, 0.5); z <- rnorm(n); rho <- rnorm(n, 0, 0.6)
eta <- outer(lam, z) + c(1.0, 1.4, 0.8, 1.2, 1.6, 0.9) + matrix(rho, p, n, byrow = TRUE)
Y <- matrix(rpois(p * n, exp(eta)), p, n)
d <- data.frame(unit = factor(rep(seq_len(n), each = p)),
                trait = factor(rep(paste0("t", 1:p), n)), value = as.vector(Y))
d$site <- d$unit
fit <- function(fml) gllvmTMB(fml, data = d, unit = "unit", trait = "trait", family = poisson())
ff <- fit(value ~ 0 + trait + site + latent(0 + trait | unit, d = 1, unique = FALSE))
fr <- fit(value ~ 0 + trait + (1 | unit) + latent(0 + trait | unit, d = 1, unique = FALSE))
fmt <- function(v) sprintf("%.17g", v)
vec <- function(v) paste0("[", paste(vapply(as.numeric(v), fmt, ""), collapse = ", "), "]")
con <- file("row_residuals_1149.toml", "w")
w <- function(...) writeLines(sprintf(...), con)
w("# gllvmTMB residuals() reference for RowEffectFit and RowRandomFit (issue 1149), Poisson.")
w("# Generated once by gen_row_residuals_1149.R. Do not hand-edit; regenerate from the script.")
w("# Matrices are p x n, stored column by column (unit by unit), the row order of residuals().")
w("gllvmtmb_version = \"%s\"", as.character(packageVersion("gllvmTMB")))
w("gllvmtmb_built = \"%s\"", packageDescription("gllvmTMB")$Built)
w("r_version = \"%s\"", R.version.string)
w("p = %d", p); w("n = %d", n)
w("y = %s", vec(Y))
sec <- function(name, desc, f, extra) {
  r <- residuals(f, type = "randomized_quantile", seed = 1)
  stopifnot(all(r$status == "ok"), nrow(r) == p * n, f$opt$convergence == 0, isTRUE(f$sd_report$pdHess),
            identical(colnames(f$tmb_data$X_fix)[1:p], paste0("traitt", 1:p)))
  bf <- f$opt$par[names(f$opt$par) == "b_fix"]
  w(""); w("[%s]", name); w("# %s", desc)
  w("loglik = %s", fmt(as.numeric(logLik(f))))
  w("df = %d", attr(logLik(f), "df"))
  w("beta = %s", vec(bf[1:p]))
  w("lambda = %s", vec(extract_loadings(f, rotate = "none")))
  extra(f, bf)
  w("# conditional linear predictor at the fitted latent values")
  w("eta = %s", vec(gllvmTMB:::.aghq_conditional_training_eta(f)))
  w("cdf_lower = %s", vec(r$cdf_lower)); w("cdf_upper = %s", vec(r$cdf_upper))
}
sec("fixed", "value ~ 0 + trait + site + latent(0 + trait | unit, d = 1, unique = FALSE); site 1 is the reference",
    ff, function(f, bf) {
      stopifnot(identical(colnames(f$tmb_data$X_fix)[-(1:p)], paste0("site", 2:n)))
      w("# row effects of sites 1..n (site 1 = 0, treatment contrasts)")
      w("rho = %s", vec(c(0, bf[-(1:p)])))
    })
sec("random", "value ~ 0 + trait + (1 | unit) + latent(0 + trait | unit, d = 1, unique = FALSE)",
    fr, function(f, bf) w("sigma_row = %s", fmt(exp(f$opt$par[["log_sigma_re_int"]]))))
close(con)
print(logLik(ff)); print(logLik(fr)); print(exp(fr$opt$par[["log_sigma_re_int"]]))
