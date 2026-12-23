## Regenerates gllvm_tmb_wide_gauss_weights.toml. NOT run by CI or by any Julia test.
##
## Run from test/fixtures/:
##   OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 Rscript gen_gllvm_tmb_wide_gauss_weights.R
##
## PROVENANCE
##   Tool    : this script. gllvmTMB installed from main at
##             79f276a56ed3c2c48fadc38c96e6e0feb514a668 (0.9.1).
##   Threads : TMB::openmp(1) after the package load, before any fit.
##             OPENBLAS_NUM_THREADS=1, OMP_NUM_THREADS=1.
##   Posted  : the 7 Dec 2026 comment on PR #1669. Y is ns_gauss_p1_data.csv
##             pivoted to 200 units x 6 traits. d = 2. Weights are the same
##             index formulas as gen_gllvm_tmb_wide_followup.R (the comment
##             specified the shapes, not the numbers):
##               w_row[i]   = 0.5 + ((i * 7) %% 11) / 10
##               w_cell[i,j]= 0.5 + ((i * 3 + j * 5) %% 7) / 7
##             Indices are 1-based. That 200 x 6 Laplace fit is what the
##             comment already saw stop at nlminb code 1. This script records
##             it and does not require code 0 there.
##   Corrected series (the pin): seed 1207, n = 60, p = 6, d = 2, drawn below
##             and written to gllvm_tmb_wide_gauss_weights.csv. Same weight
##             formulas, plus a scalar weight 2 (broadcast). nlminb's relative
##             convergence can leave a free gradient near 1e-4. Each fit is
##             then polished with Newton steps on gllvmTMB's objective until
##             the free gradient is below 1e-8 (the recorded coefficients,
##             SEs and -opt$objective are the polished ones). The corrected
##             series must reach that gradient with a positive-definite
##             Hessian; otherwise the script stops. The posted 200 x 6 series
##             is recorded either way.
##   Criterion: -fit$opt$objective. logLik() is undefined for non-unit weights.
##   Q7 residual is stats::sd of the stacked responses, unweighted.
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

w_row_of <- function(n) 0.5 + ((seq_len(n) * 7L) %% 11L) / 10
w_cell_of <- function(n, p) {
  m <- matrix(0, n, p)
  for (i in seq_len(n)) for (j in seq_len(p)) {
    m[i, j] <- 0.5 + ((i * 3L + j * 5L) %% 7L) / 7
  }
  m
}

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

write_long <- function(Y, path) {
  df <- data.frame(
    unit = factor(rep(seq_len(nrow(Y)), ncol(Y))),
    trait = factor(rep(colnames(Y), each = nrow(Y)), levels = colnames(Y)),
    value = as.numeric(Y))
  write.csv(df, path, row.names = FALSE)
}

## nlminb can report relative convergence while the free gradient is still
## ~1e-4. When the Hessian is positive definite, take a few Newton steps on
## gllvmTMB's own objective (inverse Hessian from sdreport) and recompute the
## report and the standard errors at that parameter. Same device as
## gen_gllvm_tmb_wide_followup.R's missing-cell series.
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
    if (gn < best_g) {
      best <- par
      best_g <- gn
    }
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
  ## report() uses the parameter last passed to fn/gr (the fixed-effect vector).
  ## report(par) wants the full vector, including random effects.
  list(par = par, grad = g, grad0 = g0, crit = crit,
       report = obj$report(),
       parlist = obj$env$parList(par),
       sd = TMB::sdreport(obj, par.fixed = par))
}

fit_one <- function(Y, d, weights, label, require_polished) {
  message("fitting ", label)
  f <- suppressMessages(suppressWarnings(
    gllvmTMB_wide(Y, d = d, weights = weights, control = ctl)))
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
  if (isTRUE(require_polished) && pm$grad >= 1e-8) {
    stop(label, " polished gradient is still ", pm$grad, call. = FALSE)
  }
  s <- summary(pm$sd, "fixed")
  nm <- rownames(s)
  list(code = code, message = f$opt$message, pd = pd,
       grad = gr, polished_grad = pm$grad, crit = pm$crit,
       sigma = as.numeric(pm$report$sigma_eps),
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
  w("q7_matches_unweighted_sd = %s",
    if (abs(fit$sigma - max(1e-3 * stats::sd(as.numeric(fit$Ysd)), 1e-6)) < 1e-12) "true" else "false")
  w("")
}

## The sigma check needs Y. Attach it without putting Y into the toml.
with_Y <- function(fit, Y) {
  fit$Ysd <- Y
  ## Q7 uses stats::sd on the stacked vector (divisor n_obs - 1).
  fit
}

## ---- posted 200 x 6 ----
tr6 <- paste0("t", 1:6)
Y6 <- read_long("ns_gauss_p1_data.csv", tr6)
sha6 <- sha256_file("ns_gauss_p1_data.csv")
stopifnot(nrow(Y6) == 200L, ncol(Y6) == 6L)
posted_row <- with_Y(fit_one(Y6, 2L, w_row_of(200L), "posted_row", FALSE), Y6)
posted_cell <- with_Y(fit_one(Y6, 2L, w_cell_of(200L, 6L), "posted_cell", FALSE), Y6)

## ---- corrected series ----
set.seed(1207)
n <- 60L
p <- 6L
d <- 2L
Z <- matrix(rnorm(n * d), n, d)
L <- matrix(c(
  1.1, 0.0,
  0.4, 0.9,
  -0.3, 0.5,
  0.2, -0.6,
  0.7, 0.3,
  -0.5, 0.4), p, d, byrow = TRUE)
sdB <- c(0.6, 0.8, 0.5, 0.9, 0.7, 0.55)
S <- sweep(matrix(rnorm(n * p), n, p), 2, sdB, `*`)
eps <- matrix(rnorm(n * p), n, p) * 0.05
beta <- c(-0.8, -0.3, 0.1, 0.4, 0.9, -0.2)
Ys <- matrix(beta, n, p, byrow = TRUE) + Z %*% t(L) + S + eps
colnames(Ys) <- tr6
rownames(Ys) <- paste0("site", seq_len(n))
csv <- "gllvm_tmb_wide_gauss_weights.csv"
write_long(Ys, csv)
sha_s <- sha256_file(csv)

sim_row <- with_Y(fit_one(Ys, d, w_row_of(n), "sim_row", TRUE), Ys)
sim_cell <- with_Y(fit_one(Ys, d, w_cell_of(n, p), "sim_cell", TRUE), Ys)
sim_scalar <- with_Y(fit_one(Ys, d, 2, "sim_scalar", TRUE), Ys)
stopifnot(min(sim_row$sd_B) > 0.05, min(sim_cell$sd_B) > 0.05, min(sim_scalar$sd_B) > 0.05)

out <- "gllvm_tmb_wide_gauss_weights.toml"
con <- file(out, open = "wt")
w <- function(fmt, ...) writeLines(sprintf(fmt, ...), con)
w("# gllvmTMB Gaussian observation-weight pins for miss_gllvmTMB_wide.")
w("# Generated by gen_gllvm_tmb_wide_gauss_weights.R. Do not hand-edit.")
w("# PROVENANCE: gllvmTMB %s at %s; %s; TMB::openmp(1);",
  as.character(packageVersion("gllvmTMB")),
  "79f276a56ed3c2c48fadc38c96e6e0feb514a668",
  R.version.string)
w("# OPENBLAS_NUM_THREADS=1; OMP_NUM_THREADS=1.")
w("# Posted series: ns_gauss_p1_data.csv, 200 x 6, d = 2, weights as in the script.")
w("# Corrected series: seed 1207, n = 60, p = 6, d = 2, file %s.", csv)
w("# Criterion is -opt$objective (logLik() is undefined for non-unit weights).")
w("# Q7 sigma_eps = max(1e-3 * sd(y), 1e-6), sd() unweighted, divisor n_obs - 1.")
w("gllvmtmb_commit = \"79f276a56ed3c2c48fadc38c96e6e0feb514a668\"")
w("gllvmtmb_version = \"%s\"", as.character(packageVersion("gllvmTMB")))
w("r_version = \"%s\"", R.version.string)
w("seed = 1207")
writeLines("weight_row = \"0.5 + ((i * 7) %% 11) / 10\"", con)
writeLines("weight_cell = \"0.5 + ((i * 3 + j * 5) %% 7) / 7\"", con)
w("weight_scalar = 2")
w("")
block(w, "posted_row", posted_row, "gllvmTMB_wide(Y, d = 2, weights = w_row)",
      "ns_gauss_p1_data.csv", sha6, tr6, 2L, 200L)
block(w, "posted_cell", posted_cell, "gllvmTMB_wide(Y, d = 2, weights = w_cell)",
      "ns_gauss_p1_data.csv", sha6, tr6, 2L, 200L)
block(w, "sim_row", sim_row, "gllvmTMB_wide(Y, d = 2, weights = w_row)",
      csv, sha_s, tr6, 2L, n)
block(w, "sim_cell", sim_cell, "gllvmTMB_wide(Y, d = 2, weights = w_cell)",
      csv, sha_s, tr6, 2L, n)
block(w, "sim_scalar", sim_scalar, "gllvmTMB_wide(Y, d = 2, weights = 2)",
      csv, sha_s, tr6, 2L, n)
close(con)
message("wrote ", out)
