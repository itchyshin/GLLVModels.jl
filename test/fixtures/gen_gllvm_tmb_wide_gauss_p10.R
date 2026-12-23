## Regenerates gllvm_tmb_wide_gauss_p10.{csv,toml}. NOT run by CI or any Julia test.
##
## Run from test/fixtures/:
##   OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 Rscript gen_gllvm_tmb_wide_gauss_p10.R
##
## PURPOSE
##   A d = 3 parity pin for gllvmTMB_wide on a trait count p well above the
##   Ledermann bound, reproduced by the existing gllvm_tmb_wide(Y; d) with no
##   new keyword, export, default or API change. PR #1694 (DECISIONS item 3)
##   could not assert d = 3 on the 200 x 6 series because p = 6, K = 3 is the
##   Ledermann equality boundary ((p - K)^2 = p + K = 9), where the two
##   largest packed-loading SEs sit just past the relative comparator. Here
##   p = 10, K = 3 gives (p - K)^2 = 49 >> p + K = 13, comfortably above the
##   bound, so every SE is well-conditioned. d = 2 on the same data is also
##   pinned (a second away-from-boundary rank).
##
## PROVENANCE
##   Tool    : this script. gllvmTMB installed from main at
##             79f276a56ed3c2c48fadc38c96e6e0feb514a668 (0.9.1).
##   Threads : TMB::openmp(1) after the package load, before any fit.
##             OPENBLAS_NUM_THREADS=1, OMP_NUM_THREADS=1.
##   Data    : simulated here from a fixed seed (set.seed(12103)) as a
##             p = 10, d = 3 Gaussian factor model, n = 200 units, written to
##             gllvm_tmb_wide_gauss_p10.csv (long "unit","trait","value", 17
##             significant digits). The script re-reads that CSV and fits the
##             re-read matrix, so R and Julia fit byte-identical responses.
##   Criterion: -opt$objective (unit weights; equals logLik() for the Gaussian
##             fixed-sigma model), recorded at the polished point.
##   Q7 residual is stats::sd of the stacked responses, divisor n_obs - 1.
##   nlminb can stop with a free gradient near 1e-4; each fit is polished with
##   Newton steps on gllvmTMB's own objective until the free gradient is below
##   1e-8 (the recorded coefficients, SEs and -opt$objective are the polished
##   ones), requiring a positive-definite Hessian.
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

## --- simulate a clean p = 10, d = 3 Gaussian factor model -------------------
set.seed(12103)
n <- 200L
p <- 10L
d_true <- 3L
tr <- paste0("t", seq_len(p))
Lambda_true <- matrix(rnorm(p * d_true, 0, 0.7), p, d_true)
U <- matrix(rnorm(n * d_true), n, d_true)
beta_true <- rnorm(p, 0, 0.8)
sdB_true <- runif(p, 0.4, 0.9)
mu <- matrix(beta_true, n, p, byrow = TRUE) + U %*% t(Lambda_true)
Delta <- sapply(sdB_true, function(s) rnorm(n, 0, s))
Ysim <- mu + Delta
colnames(Ysim) <- tr
rownames(Ysim) <- as.character(seq_len(n))

## --- write the long CSV at 17 sig digits, then re-read and fit the CSV -------
csv <- "gllvm_tmb_wide_gauss_p10.csv"
con <- file(csv, open = "wt")
writeLines("\"unit\",\"trait\",\"value\"", con)
for (j in seq_len(p)) {
  for (i in seq_len(n)) {
    writeLines(sprintf("\"%d\",\"%s\",%s", i, tr[j], fmt(Ysim[i, j])), con)
  }
}
close(con)
sha <- sha256_file(csv)

read_long <- function(path, tr) {
  df <- read.csv(path)
  n <- length(unique(df$unit))
  df$unit <- factor(df$unit, levels = seq_len(n))
  df$trait <- factor(df$trait, levels = tr)
  Y <- matrix(NA_real_, n, length(tr), dimnames = list(paste0("site", seq_len(n)), tr))
  Y[cbind(as.integer(df$unit), as.integer(df$trait))] <- df$value
  stopifnot(!anyNA(Y))
  Y
}
Y <- read_long(csv, tr)
stopifnot(nrow(Y) == n, ncol(Y) == p)

## Same polish device as gen_gllvm_tmb_wide_gauss_args.R.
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

fit_one <- function(Y, d, label) {
  message("fitting ", label)
  f <- suppressMessages(suppressWarnings(gllvmTMB_wide(Y, d = d, control = ctl)))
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

gauss_d2 <- fit_one(Y, 2L, "p10_d2")
gauss_d3 <- fit_one(Y, 3L, "p10_d3")

block <- function(w, tag, fit, call, d) {
  w(sprintf("[%s]", tag))
  w("call = %s", deparse(call))
  w("data_file = %s", deparse(csv))
  w("data_sha256 = %s", deparse(sha))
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

out <- "gllvm_tmb_wide_gauss_p10.toml"
conout <- file(out, open = "wt")
w <- function(fmt, ...) writeLines(sprintf(fmt, ...), conout)
w("# gllvmTMB Gaussian wide d = 3 (and d = 2) parity pins on p = 10 traits")
w("# for miss_gllvmTMB_wide. Generated by gen_gllvm_tmb_wide_gauss_p10.R.")
w("# Do not hand-edit.")
w("# PROVENANCE: gllvmTMB %s at %s; %s; TMB::openmp(1);",
  as.character(packageVersion("gllvmTMB")),
  "79f276a56ed3c2c48fadc38c96e6e0feb514a668",
  R.version.string)
w("# OPENBLAS_NUM_THREADS=1; OMP_NUM_THREADS=1.")
w("# Data: gllvm_tmb_wide_gauss_p10.csv (200 x 10), simulated set.seed(12103).")
w("# Criterion is -opt$objective at the polished point (free gradient < 1e-8).")
w("# Q7 sigma_eps = max(1e-3 * sd(y), 1e-6), sd() unweighted, divisor n_obs - 1.")
w("# SEs are sdreport observed-information SEs of b_fix, theta_rr_B, theta_diag_B.")
w("gllvmtmb_commit = \"79f276a56ed3c2c48fadc38c96e6e0feb514a668\"")
w("gllvmtmb_version = \"%s\"", as.character(packageVersion("gllvmTMB")))
w("r_version = \"%s\"", R.version.string)
w("")
block(w, "p10_d2", gauss_d2, "gllvmTMB_wide(Y, d = 2)", 2L)
block(w, "p10_d3", gauss_d3, "gllvmTMB_wide(Y, d = 3)", 3L)
close(conout)
message("wrote ", out, " and ", csv)
