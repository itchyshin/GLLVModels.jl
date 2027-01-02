## Regenerates gllvm_tmb_wide_gauss_args.toml. NOT run by CI or by any Julia test.
##
## Run from test/fixtures/:
##   OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 Rscript gen_gllvm_tmb_wide_gauss_args.R
##
## PURPOSE
##   Parity pins for the Gaussian arguments of gllvmTMB_wide that existing
##   Julia functions already reproduce, with standard errors:
##     * d != 2 (and the d = 2 default) latent rank, via gllvm_tmb_wide(Y; d).
##     * trait-specific slopes, gllvmTMB_wide(Y, X, formula_extra = ~ x),
##       via fit_gaussian_pervar_gllvm(Y; X = per-trait intercept+slope design).
##   SEs of the fixed effects (b_fix), of the packed loadings (theta_rr_B), and
##   of log(sd_B) (theta_diag_B) are the sdreport observed-information SEs,
##   compared to GLLVModels._gaussian_pervar_weighted_se at unit weight.
##
## PROVENANCE
##   Tool    : this script. gllvmTMB installed from main at
##             79f276a56ed3c2c48fadc38c96e6e0feb514a668 (0.9.1).
##   Threads : TMB::openmp(1) after the package load, before any fit.
##             OPENBLAS_NUM_THREADS=1, OMP_NUM_THREADS=1.
##   Data    : the committed CSVs ns_gauss_p1_data.csv (200 units x 6 traits)
##             and gllvm_tmb_wide_gauss_cov.csv (80 units x 4 traits, with a
##             unit covariate x). No new data is drawn.
##   Criterion: -opt$objective (unit weights; equals logLik() for the Gaussian
##             fixed-sigma model, recorded at the polished point for parity).
##   Q7 residual is stats::sd of the stacked responses, divisor n_obs - 1.
##   nlminb can stop at code 0 with a free gradient near 1e-4. Each fit is
##   polished with Newton steps on gllvmTMB's own objective until the free
##   gradient is below 1e-8 (the recorded coefficients, SEs and -opt$objective
##   are the polished ones), requiring a positive-definite Hessian.
##   Control: gllvmTMBcontrol(optArgs = list(control = list(
##              rel.tol = 1e-12, sing.tol = 1e-12, x.tol = 1e-12,
##              eval.max = 2000L, iter.max = 1500L))).
Sys.setenv(OPENBLAS_NUM_THREADS = "1", OMP_NUM_THREADS = "1")
suppressPackageStartupMessages(library(gllvmTMB))
TMB::openmp(1)

sha256_file <- function(f) {
  strsplit(system2("sha256sum", f, stdout = TRUE), " ", fixed = TRUE)[[1]][1]
}
fmt <- function(x) sprintf("%.17g", x)
vec <- function(x) paste0("[", paste(vapply(as.numeric(x), fmt, ""), collapse = ", "), "]")
svec <- function(x) paste0("[", paste0("\"", as.character(x), "\"", collapse = ", "), "]")
rowmajor <- function(m) vec(t(as.matrix(m)))

ctl <- gllvmTMBcontrol(optArgs = list(control = list(
  rel.tol = 1e-12, sing.tol = 1e-12, x.tol = 1e-12,
  eval.max = 2000L, iter.max = 1500L)))

read_long <- function(path, tr, withx = FALSE) {
  df <- read.csv(path)
  n <- length(unique(df$unit))
  df$unit <- factor(df$unit, levels = seq_len(n))
  df$trait <- factor(df$trait, levels = tr)
  Y <- matrix(NA_real_, n, length(tr), dimnames = list(paste0("site", seq_len(n)), tr))
  Y[cbind(as.integer(df$unit), as.integer(df$trait))] <- df$value
  stopifnot(!anyNA(Y))
  x <- NULL
  if (withx) {
    x <- as.numeric(tapply(df$x, as.integer(df$unit), function(v) v[1L]))
    stopifnot(!anyNA(x), length(x) == n)
  }
  list(Y = Y, x = x)
}

## Same polish device as gen_gllvm_tmb_wide_gauss_weights.R.
polish <- function(f, tol = 1e-8, max_steps = 12L) {
  obj <- f$tmb_obj
  par <- f$opt$par
  Hinv <- f$sd_report$cov.fixed
  g0 <- max(abs(obj$gr(par)))
  best <- par
  best_g <- g0
  for (i in seq_len(max_steps)) {
    gvec <- as.numeric(obj$gr(par))
    gn <- max(abs(gvec))
    if (gn < best_g) { best <- par; best_g <- gn }
    if (gn < tol) break
    step <- as.numeric(Hinv %*% gvec)
    trial <- par - step
    gt <- max(abs(obj$gr(trial)))
    if (gt >= gn) break
    par <- trial
  }
  par <- best
  g <- max(abs(obj$gr(par)))
  crit <- -as.numeric(obj$fn(par))
  list(par = par, grad = g, grad0 = g0, crit = crit,
       report = obj$report(),
       parlist = obj$env$parList(par),
       sd = TMB::sdreport(obj, par.fixed = par))
}

fit_one <- function(Y, d, label, X = NULL, fe = NULL) {
  message("fitting ", label)
  f <- suppressMessages(suppressWarnings(
    if (is.null(X)) gllvmTMB_wide(Y, d = d, control = ctl)
    else gllvmTMB_wide(Y, X = X, d = d, formula_extra = fe, control = ctl)))
  code <- f$opt$convergence
  pd <- isTRUE(f$sd_report$pdHess)
  gr <- max(abs(f$tmb_obj$gr(f$opt$par)))
  crit <- -as.numeric(f$opt$objective)
  message(sprintf("%s code=%s (%s) pdHess=%s grad=%.3e crit=%.10f",
                  label, code, f$opt$message, pd, gr, crit))
  if (!pd) stop(label, " Hessian is not positive definite", call. = FALSE)
  pm <- polish(f)
  message(sprintf("%s polished grad %.3e -> %.3e, crit %.10f -> %.10f",
                  label, pm$grad0, pm$grad, crit, pm$crit))
  if (pm$grad >= 1e-8) stop(label, " polished gradient is still ", pm$grad, call. = FALSE)
  s <- summary(pm$sd, "fixed")
  nm <- rownames(s)
  sig <- as.numeric(pm$report$sigma_eps)
  q7_ok <- abs(sig - max(1e-3 * stats::sd(as.numeric(Y)), 1e-6)) < 1e-12
  list(code = code, message = f$opt$message, pd = pd,
       grad = gr, polished_grad = pm$grad, crit = pm$crit,
       sigma = sig, q7_ok = q7_ok,
       beta = as.numeric(pm$parlist$b_fix), Lambda = pm$report$Lambda_B,
       sd_B = as.numeric(pm$report$sd_B),
       se_beta = s[nm == "b_fix", "Std. Error"],
       se_lambda = s[nm == "theta_rr_B", "Std. Error"],
       se_log_sd = s[nm == "theta_diag_B", "Std. Error"])
}

block <- function(w, tag, fit, call, data_file, data_sha, tr, d, n) {
  w(sprintf("[%s]", tag))
  w("call = %s", deparse(call))
  w("data_file = %s", deparse(data_file))
  w("data_sha256 = %s", deparse(data_sha))
  w("trait_names = %s", svec(tr))
  w("d = %d", d)
  w("n_units = %d", n)
  w("nlminb_code = %d", fit$code)
  w("nlminb_message = %s", deparse(fit$message))
  w("pd_hessian = %s", if (fit$pd) "true" else "false")
  w("r_gradient_max = %s", fmt(fit$grad))
  w("polished_gradient_max = %s", fmt(fit$polished_grad))
  w("loglik = %s", fmt(fit$crit))
  w("beta = %s", vec(fit$beta))
  w("Lambda = %s", rowmajor(fit$Lambda))
  w("sd_B = %s", vec(fit$sd_B))
  w("sigma_eps_fixed = %s", fmt(fit$sigma))
  w("se_beta = %s", vec(fit$se_beta))
  w("se_lambda = %s", vec(fit$se_lambda))
  w("se_log_sd = %s", vec(fit$se_log_sd))
  w("q7_matches_unweighted_sd = %s", if (fit$q7_ok) "true" else "false")
  w("")
}

tr6 <- paste0("t", 1:6)
d6 <- read_long("ns_gauss_p1_data.csv", tr6)
sha6 <- sha256_file("ns_gauss_p1_data.csv")
stopifnot(nrow(d6$Y) == 200L, ncol(d6$Y) == 6L)
gauss_d1 <- fit_one(d6$Y, 1L, "gauss_d1")
gauss_d2 <- fit_one(d6$Y, 2L, "gauss_d2")
gauss_d3 <- fit_one(d6$Y, 3L, "gauss_d3")

tr4 <- paste0("t", 1:4)
cv <- read_long("gllvm_tmb_wide_gauss_cov.csv", tr4, withx = TRUE)
shacv <- sha256_file("gllvm_tmb_wide_gauss_cov.csv")
stopifnot(nrow(cv$Y) == 80L, ncol(cv$Y) == 4L)
cov_d1 <- fit_one(cv$Y, 1L, "cov_d1", X = data.frame(x = cv$x), fe = ~ x)

out <- "gllvm_tmb_wide_gauss_args.toml"
con <- file(out, open = "wt")
w <- function(fmt, ...) writeLines(sprintf(fmt, ...), con)
w("# gllvmTMB Gaussian wide-argument parity pins for miss_gllvmTMB_wide.")
w("# Generated by gen_gllvm_tmb_wide_gauss_args.R. Do not hand-edit.")
w("# PROVENANCE: gllvmTMB %s at %s; %s; TMB::openmp(1);",
  as.character(packageVersion("gllvmTMB")),
  "79f276a56ed3c2c48fadc38c96e6e0feb514a668",
  R.version.string)
w("# OPENBLAS_NUM_THREADS=1; OMP_NUM_THREADS=1.")
w("# Data: ns_gauss_p1_data.csv (200 x 6) and gllvm_tmb_wide_gauss_cov.csv (80 x 4, +x).")
w("# Criterion is -opt$objective at the polished point (free gradient < 1e-8).")
w("# Q7 sigma_eps = max(1e-3 * sd(y), 1e-6), sd() unweighted, divisor n_obs - 1.")
w("# SEs are sdreport observed-information SEs of b_fix, theta_rr_B, theta_diag_B.")
w("gllvmtmb_commit = \"79f276a56ed3c2c48fadc38c96e6e0feb514a668\"")
w("gllvmtmb_version = \"%s\"", as.character(packageVersion("gllvmTMB")))
w("r_version = \"%s\"", R.version.string)
w("")
block(w, "gauss_d1", gauss_d1, "gllvmTMB_wide(Y, d = 1)",
      "ns_gauss_p1_data.csv", sha6, tr6, 1L, 200L)
block(w, "gauss_d2", gauss_d2, "gllvmTMB_wide(Y, d = 2)",
      "ns_gauss_p1_data.csv", sha6, tr6, 2L, 200L)
block(w, "gauss_d3", gauss_d3, "gllvmTMB_wide(Y, d = 3)",
      "ns_gauss_p1_data.csv", sha6, tr6, 3L, 200L)
block(w, "cov_d1", cov_d1, "gllvmTMB_wide(Y, X = data.frame(x = x), d = 1, formula_extra = ~ x)",
      "gllvm_tmb_wide_gauss_cov.csv", shacv, tr4, 1L, 80L)
close(con)
message("wrote ", out)
