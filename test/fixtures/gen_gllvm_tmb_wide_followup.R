## Regenerates gllvm_tmb_wide_followup.toml from gllvmTMB checked out at main.
## NOT run by CI or by any Julia test. Provenance for the numeric pins in
## test/test_gllvm_tmb_wide_followup.jl.
##
## Run from test/fixtures/:
##   OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 Rscript gen_gllvm_tmb_wide_followup.R
##
## PROVENANCE
##   Tool    : this script, gllvmTMB installed from the main checkout named below
##             (79f276a56ed3c2c48fadc38c96e6e0feb514a668, version 0.9.1).
##   Seed    : 1207 for the two random draws this script makes: the missing-cell
##             mask, and the binomial-trials series (the seed is reset before it).
##             Every other data matrix is read from a committed CSV
##             (ns_gauss_p1_data.csv and the gllvm_tmb_wide_*.csv files written by
##             gen_gllvm_tmb_wide_main.R). This script writes
##             gllvm_tmb_wide_binomial_trials.csv. Weights are deterministic
##             functions of the unit and trait index and are written into the
##             fixture.
##   Threads : TMB::openmp(1) after the package load, before any fit.
##
## What is fitted (all compared against existing Julia fitters)
##   gaussian_missing  gllvmTMB_wide(Y_with_NA, d = 2): NA cells dropped (the
##                     default response = "drop"); Q7 sigma_eps is taken over the
##                     observed cells. unique = TRUE.
##   gaussian_df       gllvmTMB_wide(as.data.frame(Y), d = 2): data-frame Y (the generator
##                     also checks it equals the matrix call to 1e-9 in logLik).
##   gaussian_reml     traits(t1..t6) ~ 1 + latent(1 | unit, d = 2, unique = FALSE),
##                     REML = TRUE. sigma_eps is estimated (unique = FALSE leaves
##                     it identified), so this is the model fit_gaussian_reml fits.
##   poisson_wrow / poisson_wcell / binomial_trials
##                     weights = per-unit vector (traits() path) / per-cell vector
##                     (long-format call, the only path with per-cell weights and
##                     unique = FALSE), unique = FALSE.
##   poisson_se / poisson_cov_se / binomial_se / binomial_cov_se
##                     the four unweighted loadings-only series of the main
##                     fixture refitted for the sdreport standard errors.
##   poisson_unique / binomial_unique / poisson_wide_default / binomial_wide_default
##                     unique = TRUE (latent()'s default) on the same data, through
##                     traits() and through gllvmTMB_wide(family = ...). No Julia
##                     fitter has the per-trait unique term at the count level. The
##                     fitted sd_B sits on the lower boundary here (about 1e-6), so
##                     the R model coincides with the loadings-only one on these
##                     two datasets; the test compares only under that guard.
##   gaussian_phylo    gllvmTMB_wide(..., phylo_vcv = V). Record only.
##
## A fit must finish at nlminb code 0 with a positive-definite Hessian, except
## the missing-cell series, where nlminb stops at "false convergence (8)" with a
## free gradient of about 1e-4 at rel.tol = 1e-12. That series is polished with
## quasi-Newton steps (inverse Hessian from TMB's sdreport) on gllvmTMB's own objective (fn/gr) until the free gradient is
## below 1e-7, and the fixture records both the nlminb code and the polished
## gradient.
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

read_wide <- function(path, tr) {
  df <- read.csv(path)
  n <- length(unique(df$unit))
  df$unit <- factor(df$unit, levels = seq_len(n))
  df$trait <- factor(df$trait, levels = tr)
  Y <- matrix(NA_real_, n, length(tr), dimnames = list(paste0("site", seq_len(n)), tr))
  Y[cbind(as.integer(df$unit), as.integer(df$trait))] <- df$value
  stopifnot(!anyNA(Y))
  list(Y = Y, x = if ("x" %in% names(df)) df$x[df$trait == tr[1]] else NULL, n = n)
}

wide_frame <- function(Y, x = NULL) {
  out <- data.frame(unit = factor(rownames(Y), levels = rownames(Y)), Y, check.names = FALSE)
  if (!is.null(x)) out$x <- x
  out
}

long_frame <- function(Y) {
  data.frame(unit = factor(rep(rownames(Y), ncol(Y)), levels = rownames(Y)),
             trait = factor(rep(colnames(Y), each = nrow(Y)), levels = colnames(Y)),
             value = as.numeric(Y))
}

fit_status <- function(f) {
  list(code = f$opt$convergence, message = f$opt$message,
       pd = isTRUE(f$sd_report$pdHess),
       grad = max(abs(f$tmb_obj$gr(f$opt$par))))
}

## logLik() is undefined for a non-unit weighted fit, so a weighted fit reports
## -fit$opt$objective (the weighted criterion the optimiser minimised).
crit <- function(f) -as.numeric(f$opt$objective)

strict_fit <- function(f, label, weighted = FALSE) {
  st <- fit_status(f)
  ll <- if (weighted) crit(f) else as.numeric(logLik(f))
  message(sprintf("%s code=%s pdHess=%s grad=%.3e ll=%.8f", label, st$code, st$pd,
                  st$grad, ll))
  if (!identical(st$code, 0L) || !st$pd) {
    stop(label, " did not converge with a positive-definite Hessian", call. = FALSE)
  }
  st
}

polish <- function(f, label, tol = 1e-7, max_steps = 8L) {
  obj <- f$tmb_obj
  par <- f$opt$par
  st0 <- fit_status(f)
  Hinv <- f$sd_report$cov.fixed
  for (i in seq_len(max_steps)) {
    g <- as.numeric(obj$gr(par))
    if (max(abs(g)) < tol) break
    par <- par - as.numeric(Hinv %*% g)
  }
  g <- as.numeric(obj$gr(par))
  stopifnot(max(abs(g)) < tol, st0$pd)
  ll <- -as.numeric(obj$fn(par))
  rep <- obj$report()
  pl <- obj$env$parList(par)
  message(sprintf("%s polished: nlminb code=%s (%s), grad %.3e -> %.3e, ll=%.10f vs %.10f",
                  label, st0$code, st0$message, st0$grad, max(abs(g)), ll,
                  as.numeric(logLik(f))))
  list(par = par, ll = ll, report = rep, pl = pl, grad = max(abs(g)), st0 = st0)
}

se_blocks <- function(f) {
  s <- summary(f$sd_report, "fixed")
  nm <- rownames(s)
  list(beta = s[nm == "b_fix", "Std. Error"], lam = s[nm == "theta_rr_B", "Std. Error"])
}

## ---- data ----
tr6 <- paste0("t", 1:6)
g6 <- read_wide("ns_gauss_p1_data.csv", tr6)
Y6 <- g6$Y
tr4 <- paste0("t", 1:4)
gc <- read_wide("gllvm_tmb_wide_gauss_cov.csv", tr4)
pp <- read_wide("gllvm_tmb_wide_poisson.csv", tr4)
ppx <- read_wide("gllvm_tmb_wide_poisson_cov.csv", tr4)
bb <- read_wide("gllvm_tmb_wide_binomial.csv", tr4)
bbx <- read_wide("gllvm_tmb_wide_binomial_cov.csv", tr4)

## ---- gaussian_missing ----
set.seed(1207)
na_cells <- sort(sample(length(Y6), 60L))
Ym <- Y6
Ym[na_cells] <- NA
message("fitting gaussian_missing")
fm <- suppressMessages(suppressWarnings(gllvmTMB_wide(Ym, d = 2, control = ctl)))
pm <- polish(fm, "gaussian_missing")
m_sigma <- as.numeric(pm$report$sigma_eps)
stopifnot(abs(m_sigma - max(1e-3 * stats::sd(Ym, na.rm = TRUE), 1e-6)) < 1e-12)
sdm <- TMB::sdreport(fm$tmb_obj, par.fixed = pm$par)
sem <- se_blocks(list(sd_report = sdm))

## ---- gaussian_df ----
Ydf <- as.data.frame(Y6)
message("fitting gaussian_df")
fdf <- suppressMessages(suppressWarnings(gllvmTMB_wide(Ydf, d = 2, control = ctl)))
sdf <- strict_fit(fdf, "gaussian_df")
fdm <- suppressMessages(suppressWarnings(gllvmTMB_wide(as.matrix(Ydf), d = 2, control = ctl)))
stopifnot(abs(as.numeric(logLik(fdf)) - as.numeric(logLik(fdm))) < 1e-9)
pldf <- fdf$tmb_obj$env$parList(fdf$opt$par)
sedf <- se_blocks(fdf)

## ---- gaussian_reml ----
message("fitting gaussian_reml")
wide6 <- wide_frame(Y6)
fr <- suppressMessages(suppressWarnings(gllvmTMB(
  traits(t1, t2, t3, t4, t5, t6) ~ 1 + latent(1 | unit, d = 2, unique = FALSE),
  data = wide6, unit = "unit", REML = TRUE, control = ctl)))
sr <- strict_fit(fr, "gaussian_reml")
plr <- fr$tmb_obj$env$parList(fr$opt$par)
stopifnot("log_sigma_eps" %in% names(fr$opt$par), !("b_fix" %in% names(fr$opt$par)))
fr_ml <- suppressMessages(suppressWarnings(gllvmTMB(
  traits(t1, t2, t3, t4, t5, t6) ~ 1 + latent(1 | unit, d = 2, unique = FALSE),
  data = wide6, unit = "unit", REML = FALSE, control = ctl)))
srm <- strict_fit(fr_ml, "gaussian_reml_mltwin")
plrm <- fr_ml$tmb_obj$env$parList(fr_ml$opt$par)

## ---- weights ----
w_row_p <- 0.5 + ((seq_len(pp$n) * 7L) %% 11L) / 10
w_cell <- function(n, p) {
  m <- matrix(0, n, p)
  for (i in seq_len(n)) for (j in seq_len(p)) m[i, j] <- 0.5 + ((i * 3L + j * 5L) %% 7L) / 7
  m
}
w_cell_p <- w_cell(pp$n, 4L)
## gllvmTMB reads `weights` on a binomial fit as the number of trials, not as a
## log-likelihood multiplier, and requires 0 <= y <= weights.
## A fresh simulated series (seed 1207 reset) so the loadings are not on the
## zero boundary: 1..5 trials per cell, d = 1.
set.seed(1207)
n_t <- 80L
zt <- rnorm(n_t)
bt <- c(0.30, -0.40, 0.20, -0.10)
Lt <- c(1.20, -0.90, 0.80, -1.00)
w_cell_b <- matrix(0, n_t, 4L)
Ybt <- matrix(0L, n_t, 4L, dimnames = list(paste0("site", seq_len(n_t)), tr4))
for (j in 1:4) {
  w_cell_b[, j] <- 1 + ((seq_len(n_t) * 3L + j * 5L) %% 5L)
  Ybt[, j] <- rbinom(n_t, as.integer(w_cell_b[, j]), stats::plogis(bt[j] + Lt[j] * zt))
}
trials_file <- "gllvm_tmb_wide_binomial_trials.csv"
con_t <- file(trials_file, "w")
writeLines("\"unit\",\"trait\",\"value\"", con_t)
for (j in 1:4) for (i in seq_len(n_t)) {
  writeLines(sprintf("\"%d\",\"%s\",%s", i, tr4[j], fmt(Ybt[i, j])), con_t)
}
close(con_t)
dfp <- wide_frame(pp$Y)
dfb <- wide_frame(bb$Y)

message("fitting poisson_wrow")
fpwr <- suppressMessages(suppressWarnings(gllvmTMB(
  traits(t1, t2, t3, t4) ~ 1 + latent(1 | unit, d = 1, unique = FALSE),
  data = dfp, unit = "unit", family = poisson(), weights = w_row_p, control = ctl)))
spwr <- strict_fit(fpwr, "poisson_wrow", TRUE)
message("fitting poisson_wcell")
fpwc <- suppressMessages(suppressWarnings(gllvmTMB(
  value ~ 0 + trait + latent(0 + trait | unit, d = 1, unique = FALSE),
  data = long_frame(pp$Y), unit = "unit", family = poisson(),
  weights = as.numeric(w_cell_p), control = ctl)))
spwc <- strict_fit(fpwc, "poisson_wcell", TRUE)
message("fitting binomial_trials")
fbwc <- suppressMessages(suppressWarnings(gllvmTMB(
  value ~ 0 + trait + latent(0 + trait | unit, d = 1, unique = FALSE),
  data = long_frame(Ybt), unit = "unit", family = binomial(),
  weights = as.numeric(w_cell_b), control = ctl)))
sbwc <- strict_fit(fbwc, "binomial_trials")

## ---- SE refits of the main-fixture count series ----
count_fit <- function(Y, x, fam, label) {
  df <- wide_frame(Y, x)
  rhs <- if (is.null(x)) "1" else "1 + x"
  f <- suppressMessages(suppressWarnings(gllvmTMB(
    stats::as.formula(sprintf("traits(t1, t2, t3, t4) ~ %s + latent(1 | unit, d = 1, unique = FALSE)", rhs)),
    data = df, unit = "unit", family = fam, control = ctl)))
  list(fit = f, st = strict_fit(f, label), se = se_blocks(f))
}
fpse <- count_fit(pp$Y, NULL, poisson(), "poisson_se")
fpxse <- count_fit(ppx$Y, ppx$x, poisson(), "poisson_cov_se")
fbse <- count_fit(bb$Y, NULL, binomial(), "binomial_se")
fbxse <- count_fit(bbx$Y, bbx$x, binomial(), "binomial_cov_se")

## ---- record-only: unique = TRUE counts ----
message("fitting poisson_unique")
fpu <- try(suppressMessages(suppressWarnings(gllvmTMB(
  traits(t1, t2, t3, t4) ~ 1 + latent(1 | unit, d = 1),
  data = dfp, unit = "unit", family = poisson(), control = ctl))), silent = TRUE)
message("fitting binomial_unique")
fbu <- try(suppressMessages(suppressWarnings(gllvmTMB(
  traits(t1, t2, t3, t4) ~ 1 + latent(1 | unit, d = 1),
  data = dfb, unit = "unit", family = binomial(), control = ctl))), silent = TRUE)

message("fitting poisson_wide_default")
fpwd <- try(suppressMessages(suppressWarnings(gllvmTMB_wide(
  pp$Y, d = 1, family = poisson(), control = ctl))), silent = TRUE)
message("fitting binomial_wide_default")
fbwd <- try(suppressMessages(suppressWarnings(gllvmTMB_wide(
  bb$Y, d = 1, family = binomial(), control = ctl))), silent = TRUE)

## ---- record-only: phylo_vcv ----
V6 <- outer(seq_len(6), seq_len(6), function(i, j) 0.5^abs(i - j))
dimnames(V6) <- list(tr6, tr6)
message("fitting gaussian_phylo")
fph <- try(suppressMessages(suppressWarnings(gllvmTMB_wide(
  Y6, d = 1, phylo_vcv = V6, control = ctl))), silent = TRUE)

## ---- write the fixture ----
commit <- "79f276a56ed3c2c48fadc38c96e6e0feb514a668"
con <- file("gllvm_tmb_wide_followup.toml", "w")
w <- function(...) writeLines(sprintf(...), con)
w("# gllvmTMB main follow-up pins for miss_gllvmTMB_wide. Generated by gen_gllvm_tmb_wide_followup.R.")
w("# PROVENANCE: gllvmTMB %s at %s; %s; seed 1207 for the missing-cell mask and the binomial-trials series;",
  as.character(packageVersion("gllvmTMB")), commit, R.version.string)
w("# TMB::openmp(1); OPENBLAS_NUM_THREADS=1; OMP_NUM_THREADS=1.")
w("# Data are read from committed CSVs; weights are index formulas, written out below. Do not hand-edit.")
w("gllvmtmb_commit = \"%s\"", commit)
w("gllvmtmb_version = \"%s\"", as.character(packageVersion("gllvmTMB")))
w("r_version = \"%s\"", R.version.string)
w("seed = 1207")
w("")

common <- function(section, call, data_file, tr, d, uniq, st, ll, extra = NULL) {
  w("[%s]", section)
  w("call = \"%s\"", call)
  w("data_file = \"%s\"", data_file)
  w("data_sha256 = \"%s\"", sha256_file(data_file))
  w("trait_names = %s", svec(tr))
  w("d = %d", d)
  w("unique = %s", if (uniq) "true" else "false")
  w("nlminb_code = %d", as.integer(st$code))
  w("nlminb_message = \"%s\"", st$message)
  w("pd_hessian = %s", if (st$pd) "true" else "false")
  w("r_gradient_max = %s", fmt(st$grad))
  w("loglik = %s", fmt(ll))
}

## gaussian_missing
common("gaussian_missing", "gllvmTMB_wide(Y_na, d = 2)", "ns_gauss_p1_data.csv", tr6, 2, TRUE,
       pm$st0, pm$ll)
w("polished_gradient_max = %s", fmt(pm$grad))
w("n_units = %d", nrow(Ym))
w("na_cells = [%s]", paste(na_cells, collapse = ", "))
w("n_observed = %d", sum(!is.na(Ym)))
w("beta = %s", vec(pm$pl$b_fix))
w("Lambda = %s", rowmajor(pm$report$Lambda_B))
w("sd_B = %s", vec(pm$report$sd_B))
w("sigma_eps_fixed = %s", fmt(m_sigma))
w("se_beta = %s", vec(sem$beta))
w("se_lambda = %s", vec(sem$lam))
w("")

## gaussian_df
common("gaussian_df", "gllvmTMB_wide(as.data.frame(Y), d = 2)", "ns_gauss_p1_data.csv", tr6, 2,
       TRUE, sdf, as.numeric(logLik(fdf)))
w("beta = %s", vec(pldf$b_fix))
w("Lambda = %s", rowmajor(fdf$report$Lambda_B))
w("sd_B = %s", vec(fdf$report$sd_B))
w("sigma_eps_fixed = %s", fmt(as.numeric(fdf$report$sigma_eps)))
w("se_beta = %s", vec(sedf$beta))
w("se_lambda = %s", vec(sedf$lam))
w("")

## gaussian_reml
common("gaussian_reml",
       "gllvmTMB(traits(t1, ..., t6) ~ 1 + latent(1 | unit, d = 2, unique = FALSE), REML = TRUE)",
       "ns_gauss_p1_data.csv", tr6, 2, FALSE, sr, as.numeric(logLik(fr)))
w("beta = %s", vec(plr$b_fix))
w("Lambda = %s", rowmajor(fr$report$Lambda_B))
w("sigma_eps = %s", fmt(as.numeric(fr$report$sigma_eps)))
w("ml_twin_loglik = %s", fmt(as.numeric(logLik(fr_ml))))
w("ml_twin_beta = %s", vec(plrm$b_fix))
w("ml_twin_Lambda = %s", rowmajor(fr_ml$report$Lambda_B))
w("ml_twin_sigma_eps = %s", fmt(as.numeric(fr_ml$report$sigma_eps)))
w("")

## weights
w_dump <- function(section, call, f, st, data_file, fam, wkind, wvec) {
  pl <- f$tmb_obj$env$parList(f$opt$par)
  common(section, call, data_file, tr4, 1, FALSE, st, if (fam == "binomial") as.numeric(logLik(f)) else crit(f))
  w("family = \"%s\"", fam)
  w("weights_kind = \"%s\"", wkind)
  w("weights_row_major = %s", vec(wvec))
  w("beta = %s", vec(pl$b_fix))
  w("Lambda = %s", rowmajor(f$report$Lambda_B))
  w("")
}
w_dump("poisson_wrow", "gllvmTMB(traits(t1..t4) ~ 1 + latent(1 | unit, d = 1, unique = FALSE), family = poisson(), weights = w_row)",
       fpwr, spwr, "gllvm_tmb_wide_poisson.csv", "poisson", "unit", w_row_p)
w_dump("poisson_wcell", "gllvmTMB(value ~ 0 + trait + latent(0 + trait | unit, d = 1, unique = FALSE), data = long, family = poisson(), weights = w_cell_long)",
       fpwc, spwc, "gllvm_tmb_wide_poisson.csv", "poisson", "cell", as.vector(t(w_cell_p)))
w_dump("binomial_trials", "gllvmTMB(value ~ 0 + trait + latent(0 + trait | unit, d = 1, unique = FALSE), data = long, family = binomial(), weights = w_cell_long)",
       fbwc, sbwc, trials_file, "binomial", "trials", as.vector(t(w_cell_b)))

## SEs
se_dump <- function(section, call, x, data_file, fam, p = 4L) {
  f <- x$fit
  pl <- f$tmb_obj$env$parList(f$opt$par)
  common(section, call, data_file, tr4, 1, FALSE, x$st, as.numeric(logLik(f)))
  w("family = \"%s\"", fam)
  b <- as.numeric(pl$b_fix)
  w("beta = %s", vec(b[seq_len(p)]))
  if (length(b) == 2L * p) {
    w("slope = %s", vec(b[(p + 1):(2 * p)]))
  }
  w("Lambda = %s", rowmajor(f$report$Lambda_B))
  w("se_b_fix = %s", vec(x$se$beta))
  w("se_theta_rr = %s", vec(x$se$lam))
  w("theta_rr = %s", vec(pl$theta_rr_B))
  w("")
}
se_dump("poisson_se", "gllvmTMB(traits(t1..t4) ~ 1 + latent(1 | unit, d = 1, unique = FALSE), family = poisson())",
        fpse, "gllvm_tmb_wide_poisson.csv", "poisson")
se_dump("poisson_cov_se", "gllvmTMB(traits(t1..t4) ~ 1 + x + latent(1 | unit, d = 1, unique = FALSE), family = poisson())",
        fpxse, "gllvm_tmb_wide_poisson_cov.csv", "poisson")
se_dump("binomial_se", "gllvmTMB(traits(t1..t4) ~ 1 + latent(1 | unit, d = 1, unique = FALSE), family = binomial())",
        fbse, "gllvm_tmb_wide_binomial.csv", "binomial")
se_dump("binomial_cov_se", "gllvmTMB(traits(t1..t4) ~ 1 + x + latent(1 | unit, d = 1, unique = FALSE), family = binomial())",
        fbxse, "gllvm_tmb_wide_binomial_cov.csv", "binomial")

## record-only
rec <- function(section, call, f, data_file) {
  w("[%s]", section)
  w("call = \"%s\"", call)
  w("data_file = \"%s\"", data_file)
  if (inherits(f, "try-error")) {
    w("fit_error = \"%s\"", gsub("[\"\n\\\\]", " ", as.character(f)))
    w("")
    return(invisible())
  }
  st <- fit_status(f)
  w("nlminb_code = %d", as.integer(st$code))
  w("nlminb_message = \"%s\"", st$message)
  w("pd_hessian = %s", if (st$pd) "true" else "false")
  w("r_gradient_max = %s", fmt(st$grad))
  w("loglik = %s", fmt(as.numeric(logLik(f))))
  w("par_names = %s", svec(sort(unique(names(f$opt$par)))))
  pl <- f$tmb_obj$env$parList(f$opt$par)
  if (!is.null(pl$b_fix)) w("beta = %s", vec(pl$b_fix))
  if (!is.null(f$report$Lambda_B)) w("Lambda = %s", rowmajor(f$report$Lambda_B))
  if (!is.null(f$report$sd_B)) w("sd_B = %s", vec(f$report$sd_B))
  w("")
}
rec("poisson_unique", "gllvmTMB(traits(t1..t4) ~ 1 + latent(1 | unit, d = 1), family = poisson())",
    fpu, "gllvm_tmb_wide_poisson.csv")
rec("binomial_unique", "gllvmTMB(traits(t1..t4) ~ 1 + latent(1 | unit, d = 1), family = binomial())",
    fbu, "gllvm_tmb_wide_binomial.csv")
rec("poisson_wide_default", "gllvmTMB_wide(Y, d = 1, family = poisson())",
    fpwd, "gllvm_tmb_wide_poisson.csv")
rec("binomial_wide_default", "gllvmTMB_wide(Y, d = 1, family = binomial())",
    fbwd, "gllvm_tmb_wide_binomial.csv")
rec("gaussian_phylo", "gllvmTMB_wide(Y, d = 1, phylo_vcv = V)  # V = 0.5^|i-j|",
    fph, "ns_gauss_p1_data.csv")
close(con)
message("wrote gllvm_tmb_wide_followup.toml")
