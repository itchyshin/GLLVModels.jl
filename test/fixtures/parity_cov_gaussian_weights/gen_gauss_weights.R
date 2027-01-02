## Regenerates gauss_weights.toml and gauss_weights_Y.csv. NOT run by CI or by any Julia test.
##
## Run from this directory:
##   OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 Rscript gen_gauss_weights.R
##
## Row cov_gaussian_weights (refs #1649). Weighted Gaussian wide fits in
## gllvmTMB, with the optimum, the standard errors and the variance components.
## logLik() is undefined for non-unit weights, so the criterion is the negative
## of the optimised objective (-opt$objective).
##
## PROVENANCE
##   gllvmTMB 0.8.0 (installed library on Totoro), R 4.x, TMB::openmp(1),
##   OPENBLAS_NUM_THREADS=1, OMP_NUM_THREADS=1.
##   Data: set.seed(20261221); n = 60 units, p = 6 traits, d = 2.
##   Weights (1-based indices, R %% on integers):
##     row     : w[i]    = 0.2 + ((i * 13) %% 17) / 3.5
##     cell    : w[i, j] = 0.3 + ((i * 5 + j * 3) %% 9) / 2, set to 0 when (i + j) %% 11 == 0
##     scalar  : 0.5
##   The weights are also written to the toml, so no test depends on these formulas.
##   Control: rel.tol = sing.tol = x.tol = 1e-12. nlminb can stop with a free
##   gradient near 1e-4, so each fit is polished with Newton steps on gllvmTMB's own
##   objective until the free gradient is below 1e-8 (same device as the parity
##   follow-up generators). The recorded values are the polished point.
##   Free-sigma probe: gllvmTMB(value ~ 0 + trait, weights = row weights) on the same
##   data, which estimates sigma_eps. Weights as likelihood multipliers give
##   sigma^2 = sum(w r^2) / sum(w); precision weights would give sum(w r^2) / N.
Sys.setenv(OPENBLAS_NUM_THREADS = "1", OMP_NUM_THREADS = "1")
suppressPackageStartupMessages(library(gllvmTMB))
TMB::openmp(1)

fmt <- function(x) sprintf("%.17g", x)
vec <- function(x) paste0("[", paste(vapply(as.numeric(x), fmt, ""), collapse = ", "), "]")
rowmajor <- function(m) vec(t(as.matrix(m)))
svec <- function(x) paste0("[", paste0("\"", x, "\"", collapse = ", "), "]")

ctl <- gllvmTMBcontrol(optArgs = list(control = list(
  rel.tol = 1e-12, sing.tol = 1e-12, x.tol = 1e-12,
  eval.max = 2000L, iter.max = 1500L)))

n <- 60L; p <- 6L; d <- 2L
set.seed(20261221)
Z <- matrix(rnorm(n * d), n, d)
L <- matrix(c(1.0, 0.0,  0.5, 0.8,  -0.4, 0.6,  0.3, -0.7,  0.8, 0.2,  -0.6, 0.5),
            p, d, byrow = TRUE)
sdB <- c(0.7, 0.5, 0.9, 0.6, 0.8, 0.55)
S <- sweep(matrix(rnorm(n * p), n, p), 2, sdB, `*`)
eps <- matrix(rnorm(n * p), n, p) * 0.05
beta0 <- c(-1.0, -0.4, 0.2, 0.5, 1.0, 0.1)
tr <- paste0("t", seq_len(p))
Y <- matrix(beta0, n, p, byrow = TRUE) + Z %*% t(L) + S + eps
colnames(Y) <- tr
write.table(format(Y, digits = 17, trim = TRUE), "gauss_weights_Y.csv", sep = ",",
            row.names = FALSE, quote = FALSE)
sha <- strsplit(system2("sha256sum", "gauss_weights_Y.csv", stdout = TRUE), " ")[[1]][1]
Y <- as.matrix(read.csv("gauss_weights_Y.csv"))  # the exact numbers the test reads

w_row <- 0.2 + ((seq_len(n) * 13L) %% 17L) / 3.5
w_cell <- matrix(0, n, p)
for (i in seq_len(n)) for (j in seq_len(p)) {
  w_cell[i, j] <- if ((i + j) %% 11L == 0L) 0 else 0.3 + ((i * 5L + j * 3L) %% 9L) / 2
}

polish <- function(f, tol = 1e-8, max_steps = 12L) {
  obj <- f$tmb_obj; par <- f$opt$par; Hinv <- f$sd_report$cov.fixed
  best <- par; best_g <- max(abs(obj$gr(par))); g0 <- best_g
  for (i in seq_len(max_steps)) {
    gvec <- as.numeric(obj$gr(par)); gn <- max(abs(gvec))
    if (gn < best_g) { best <- par; best_g <- gn }
    if (gn < tol) break
    trial <- par - as.numeric(Hinv %*% gvec)
    if (max(abs(obj$gr(trial))) >= gn) break
    par <- trial
  }
  par <- best
  list(par = par, grad = max(abs(obj$gr(par))), grad0 = g0,
       crit = -as.numeric(obj$fn(par)), report = obj$report(),
       parlist = obj$env$parList(par), sd = TMB::sdreport(obj, par.fixed = par))
}

fit_one <- function(weights, dd, label) {
  f <- suppressMessages(suppressWarnings(
    gllvmTMB_wide(Y, d = dd, weights = weights, control = ctl)))
  pd <- isTRUE(f$sd_report$pdHess)
  message(sprintf("%s code=%s pdHess=%s", label, f$opt$convergence, pd))
  if (!pd) stop(label, ": Hessian not positive definite")
  pm <- polish(f)
  message(sprintf("%s polished grad %.2e -> %.2e crit %.10f", label, pm$grad0, pm$grad, pm$crit))
  if (pm$grad >= 1e-8) stop(label, ": polished gradient ", pm$grad)
  s <- summary(pm$sd, "fixed"); nm <- rownames(s)
  list(code = f$opt$convergence, pd = pd, grad = pm$grad, crit = pm$crit, d = dd,
       sigma = as.numeric(pm$report$sigma_eps),
       beta = as.numeric(pm$parlist$b_fix), Lambda = pm$report$Lambda_B,
       sd_B = as.numeric(pm$report$sd_B),
       se_beta = s[nm == "b_fix", "Std. Error"],
       se_lambda = s[nm == "theta_rr_B", "Std. Error"],
       se_log_sd = s[nm == "theta_diag_B", "Std. Error"])
}

cases <- list(
  row_d1    = list(w = w_row,   kind = "row",    d = 1L),
  cell_d2   = list(w = w_cell,  kind = "cell",   d = 2L),
  scalar_d1 = list(w = 0.5,     kind = "scalar", d = 1L))
res <- lapply(names(cases), function(k) fit_one(cases[[k]]$w, cases[[k]]$d, k))
names(res) <- names(cases)

## Free-sigma probe (long API, fixed effects only).
df <- data.frame(unit = factor(rep(seq_len(n), p)),
                 trait = factor(rep(tr, each = n), levels = tr),
                 value = as.numeric(Y), w = rep(w_row, p))
fA <- suppressMessages(gllvmTMB(value ~ 0 + trait, data = df, unit = "unit", weights = df$w))
sigA <- as.numeric(fA$tmb_obj$report()$sigma_eps)
stopifnot(fA$opt$convergence == 0)

con <- file("gauss_weights.toml", open = "wt")
w <- function(f, ...) writeLines(sprintf(f, ...), con)
w("# gllvmTMB weighted Gaussian wide fits for row cov_gaussian_weights (refs #1649).")
w("# Generated by gen_gauss_weights.R. Do not hand-edit.")
w("# PROVENANCE: gllvmTMB %s; %s; TMB::openmp(1); OPENBLAS_NUM_THREADS=1.",
  as.character(packageVersion("gllvmTMB")), R.version.string)
w("# Criterion is -opt$objective (logLik() is undefined for non-unit weights).")
w("gllvmtmb_version = \"%s\"", as.character(packageVersion("gllvmTMB")))
w("r_version = \"%s\"", R.version.string)
w("seed = 20261221")
w("data_file = \"gauss_weights_Y.csv\"")
w("data_sha256 = \"%s\"", sha)
w("n = %d", n); w("p = %d", p)
w("trait_names = %s", svec(tr))
w("")
w("[probe_free_sigma]")
w("# gllvmTMB(value ~ 0 + trait, weights = w_row): sigma_eps is estimated.")
w("sigma_eps = %s", fmt(sigA))
w("weights = %s", vec(w_row))
for (k in names(res)) {
  r <- res[[k]]; ca <- cases[[k]]
  w("")
  w("[%s]", k)
  w("kind = \"%s\"", ca$kind)
  w("d = %d", r$d)
  w("call = \"gllvmTMB_wide(Y, d = %d, weights = <%s>)\"", r$d, ca$kind)
  w("weights = %s", if (ca$kind == "cell") rowmajor(ca$w) else vec(ca$w))
  w("nlminb_code = %d", r$code)
  w("pd_hessian = %s", if (r$pd) "true" else "false")
  w("polished_gradient_max = %s", fmt(r$grad))
  w("loglik = %s", fmt(r$crit))
  w("sigma_eps_fixed = %s", fmt(r$sigma))
  w("beta = %s", vec(r$beta))
  w("Lambda = %s", rowmajor(r$Lambda))
  w("sd_B = %s", vec(r$sd_B))
  w("se_beta = %s", vec(r$se_beta))
  w("se_lambda = %s", vec(r$se_lambda))
  w("se_log_sd = %s", vec(r$se_log_sd))
}
close(con)
message("wrote gauss_weights.toml")
