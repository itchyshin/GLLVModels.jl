## Regenerates gllvm_tmb_wide_main.toml from gllvmTMB checked out at main.
## NOT run by CI or by any Julia test. Provenance for the numeric pins in
## test/test_gllvm_tmb_wide_parity.jl.
##
## Run from test/fixtures/:
##   OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 Rscript gen_gllvm_tmb_wide_main.R
##
## PROVENANCE
##   Tool    : this script, gllvmTMB installed from the main checkout named below.
##   Seed    : 1206 for every series this script simulates. The Gaussian
##             intercept-only series reuses ns_gauss_p1_data.csv (not resimulated).
##   Threads : TMB::openmp(1) after the package load, before any fit.
##
## What is fitted
##   gaussian_wide / gaussian_traits
##     The committed 200 x 6 Gaussian matrix. gllvmTMB_wide(Y, d = 2) and the
##     traits() expansion traits(t1..t6) ~ 1 + latent(1 | unit, d = 2). Both
##     keep latent()'s default unique = TRUE, so Sigma = Lambda Lambda' +
##     diag(sd_B^2) + sigma_eps^2 I with sigma_eps fixed by the Q7 rule.
##   gaussian_cov_wide / gaussian_cov_traits
##     Simulated n = 80, p = 4, d = 1, one unit covariate. Wide call is
##     gllvmTMB_wide(Y, X, d = 1, formula_extra = ~ x). traits() call is
##     traits(t1..t4) ~ 1 + x + latent(1 | unit, d = 1). Fixed part is
##     trait intercepts plus trait-specific slopes.
##   poisson / poisson_cov / binomial / binomial_cov
##     Simulated series, d = 1. These are traits() fits with unique = FALSE.
##     gllvmTMB_wide itself always builds latent() at the default unique = TRUE,
##     and the Julia Poisson and Binomial fitters are loadings-only, so the
##     default wide call is not the model those fitters implement. traits() is
##     the wide-format path that can state unique = FALSE.
##
## Every fit must finish at nlminb code 0 with a positive-definite Hessian.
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

check_fit <- function(f, label) {
  conv <- f$opt$convergence
  pd <- isTRUE(f$sd_report$pdHess)
  g <- max(abs(f$tmb_obj$gr(f$opt$par)))
  message(sprintf("%s conv=%s pdHess=%s grad=%.3e ll=%.8f",
                  label, conv, pd, g, as.numeric(logLik(f))))
  if (!identical(conv, 0L) || !pd) {
    stop(label, " did not converge with a positive-definite Hessian", call. = FALSE)
  }
  g
}

write_long <- function(path, Y, x = NULL) {
  n <- nrow(Y)
  p <- ncol(Y)
  tr <- colnames(Y)
  con <- file(path, "w")
  on.exit(close(con), add = TRUE)
  if (is.null(x)) {
    writeLines("\"unit\",\"trait\",\"value\"", con)
    for (j in seq_len(p)) for (i in seq_len(n)) {
      writeLines(sprintf("\"%d\",\"%s\",%s", i, tr[j], fmt(Y[i, j])), con)
    }
  } else {
    writeLines("\"unit\",\"trait\",\"value\",\"x\"", con)
    for (j in seq_len(p)) for (i in seq_len(n)) {
      writeLines(sprintf("\"%d\",\"%s\",%s,%s", i, tr[j], fmt(Y[i, j]), fmt(x[i])), con)
    }
  }
  invisible(path)
}

## ---- gaussian intercept-only, committed data ----
p6 <- 6L
n6 <- 200L
tr6 <- paste0("t", seq_len(p6))
gauss_file <- "ns_gauss_p1_data.csv"
df6 <- read.csv(gauss_file)
df6$unit <- factor(df6$unit, levels = seq_len(n6))
df6$trait <- factor(df6$trait, levels = tr6)
stopifnot(nrow(df6) == n6 * p6, !anyNA(df6$value))
Y6 <- matrix(NA_real_, n6, p6, dimnames = list(paste0("site", seq_len(n6)), tr6))
Y6[cbind(as.integer(df6$unit), as.integer(df6$trait))] <- df6$value
stopifnot(!anyNA(Y6))
wide6 <- data.frame(unit = factor(rownames(Y6), levels = rownames(Y6)), Y6, check.names = FALSE)

message("fitting gaussian_wide")
fw <- suppressMessages(suppressWarnings(gllvmTMB_wide(Y6, d = 2, control = ctl)))
gw <- check_fit(fw, "gaussian_wide")
plw <- fw$tmb_obj$env$parList(fw$opt$par)
stopifnot(all(c("b_fix", "theta_rr_B", "theta_diag_B") %in% names(fw$opt$par)))
w_sigma <- as.numeric(fw$report$sigma_eps)
stopifnot(abs(w_sigma - max(1e-3 * stats::sd(as.numeric(Y6)), 1e-6)) < 1e-12)

message("fitting gaussian_traits")
ft <- suppressMessages(suppressWarnings(gllvmTMB(
  traits(t1, t2, t3, t4, t5, t6) ~ 1 + latent(1 | unit, d = 2),
  data = wide6, unit = "unit", control = ctl)))
gt <- check_fit(ft, "gaussian_traits")
plt <- ft$tmb_obj$env$parList(ft$opt$par)
stopifnot(all(c("b_fix", "theta_rr_B", "theta_diag_B") %in% names(ft$opt$par)))
t_sigma <- as.numeric(ft$report$sigma_eps)
stopifnot(abs(t_sigma - w_sigma) < 1e-12)

## ---- simulated gaussian + one trait-specific covariate ----
set.seed(1206)
n4 <- 80L
p4 <- 4L
tr4 <- paste0("t", seq_len(p4))
z <- rnorm(n4)
x <- as.numeric(scale(rnorm(n4)))
b0 <- c(0.30, -0.50, 0.10, 0.70)
b1 <- c(0.80, -0.40, 1.10, 0.20)
L1 <- c(0.90, -0.70, 0.40, 0.60)
psi <- c(0.35, 0.40, 0.30, 0.45)
Yg <- matrix(NA_real_, n4, p4, dimnames = list(paste0("site", seq_len(n4)), tr4))
for (j in seq_len(p4)) {
  Yg[, j] <- b0[j] + b1[j] * x + L1[j] * z + rnorm(n4, sd = psi[j])
}
write_long("gllvm_tmb_wide_gauss_cov.csv", Yg, x)
Xg <- data.frame(x = x)
wide_g <- data.frame(unit = factor(rownames(Yg), levels = rownames(Yg)),
                     Yg, x = x, check.names = FALSE)

message("fitting gaussian_cov_wide")
fcw <- suppressMessages(suppressWarnings(gllvmTMB_wide(
  Yg, X = Xg, d = 1, formula_extra = ~ x, control = ctl)))
gcw <- check_fit(fcw, "gaussian_cov_wide")
plcw <- fcw$tmb_obj$env$parList(fcw$opt$par)
stopifnot(length(plcw$b_fix) == 2L * p4)
stopifnot(all(c("b_fix", "theta_rr_B", "theta_diag_B") %in% names(fcw$opt$par)))
cw_sigma <- as.numeric(fcw$report$sigma_eps)
stopifnot(abs(cw_sigma - max(1e-3 * stats::sd(as.numeric(Yg)), 1e-6)) < 1e-12)

message("fitting gaussian_cov_traits")
fct <- suppressMessages(suppressWarnings(gllvmTMB(
  traits(t1, t2, t3, t4) ~ 1 + x + latent(1 | unit, d = 1),
  data = wide_g, unit = "unit", control = ctl)))
gct <- check_fit(fct, "gaussian_cov_traits")
plct <- fct$tmb_obj$env$parList(fct$opt$par)
stopifnot(length(plct$b_fix) == 2L * p4)

## ---- poisson and binomial, loadings only (unique = FALSE) ----
set.seed(1206)
n_p <- 60L
p_p <- 4L
trp <- paste0("t", seq_len(p_p))
zp <- rnorm(n_p)
xp <- as.numeric(scale(rnorm(n_p)))
bp <- c(-0.20, 0.30, 0.00, 0.40)
sp <- c(0.70, -0.50, 0.55, -0.30)
Lp <- c(0.70, -0.50, 0.40, 0.60)
Yp <- matrix(0L, n_p, p_p, dimnames = list(paste0("site", seq_len(n_p)), trp))
Ypx <- Yp
for (j in seq_len(p_p)) {
  Yp[, j] <- rpois(n_p, exp(bp[j] + Lp[j] * zp))
  Ypx[, j] <- rpois(n_p, exp(bp[j] + sp[j] * xp + Lp[j] * zp))
}
write_long("gllvm_tmb_wide_poisson.csv", Yp)
write_long("gllvm_tmb_wide_poisson_cov.csv", Ypx, xp)
dfp <- data.frame(unit = factor(rownames(Yp), levels = rownames(Yp)), Yp, check.names = FALSE)
dfpx <- data.frame(unit = factor(rownames(Ypx), levels = rownames(Ypx)),
                   x = xp, Ypx, check.names = FALSE)

message("fitting poisson")
fp <- suppressMessages(suppressWarnings(gllvmTMB(
  traits(t1, t2, t3, t4) ~ 1 + latent(1 | unit, d = 1, unique = FALSE),
  data = dfp, unit = "unit", family = poisson(), control = ctl)))
gp <- check_fit(fp, "poisson")
plp <- fp$tmb_obj$env$parList(fp$opt$par)
stopifnot(identical(sort(unique(names(fp$opt$par))), c("b_fix", "theta_rr_B")),
          length(plp$b_fix) == p_p, is.null(fp$report$sd_B))

message("fitting poisson_cov")
fpx <- suppressMessages(suppressWarnings(gllvmTMB(
  traits(t1, t2, t3, t4) ~ 1 + x + latent(1 | unit, d = 1, unique = FALSE),
  data = dfpx, unit = "unit", family = poisson(), control = ctl)))
gpx <- check_fit(fpx, "poisson_cov")
plx <- fpx$tmb_obj$env$parList(fpx$opt$par)
stopifnot(length(plx$b_fix) == 2L * p_p, is.null(fpx$report$sd_B))

set.seed(1206)
n_b <- 80L
zb <- rnorm(n_b)
xb <- as.numeric(scale(rnorm(n_b)))
bb <- c(0.20, -0.30, 0.10, -0.20)
sb <- c(0.80, -0.60, 0.40, 0.70)
Lb <- c(0.80, -0.50, 0.60, -0.40)
Yb <- matrix(0L, n_b, p_p, dimnames = list(paste0("site", seq_len(n_b)), trp))
Ybx <- Yb
for (j in seq_len(p_p)) {
  Yb[, j] <- rbinom(n_b, 1L, stats::plogis(bb[j] + Lb[j] * zb))
  Ybx[, j] <- rbinom(n_b, 1L, stats::plogis(bb[j] + sb[j] * xb + Lb[j] * zb))
}
write_long("gllvm_tmb_wide_binomial.csv", Yb)
write_long("gllvm_tmb_wide_binomial_cov.csv", Ybx, xb)
dfb <- data.frame(unit = factor(rownames(Yb), levels = rownames(Yb)), Yb, check.names = FALSE)
dfbx <- data.frame(unit = factor(rownames(Ybx), levels = rownames(Ybx)),
                   x = xb, Ybx, check.names = FALSE)

message("fitting binomial")
fb <- suppressMessages(suppressWarnings(gllvmTMB(
  traits(t1, t2, t3, t4) ~ 1 + latent(1 | unit, d = 1, unique = FALSE),
  data = dfb, unit = "unit", family = binomial(), control = ctl)))
gb <- check_fit(fb, "binomial")
plb <- fb$tmb_obj$env$parList(fb$opt$par)
stopifnot(length(plb$b_fix) == p_p, is.null(fb$report$sd_B),
          identical(fb$family$link, "logit"))

message("fitting binomial_cov")
fbx <- suppressMessages(suppressWarnings(gllvmTMB(
  traits(t1, t2, t3, t4) ~ 1 + x + latent(1 | unit, d = 1, unique = FALSE),
  data = dfbx, unit = "unit", family = binomial(), control = ctl)))
gbx <- check_fit(fbx, "binomial_cov")
blx <- fbx$tmb_obj$env$parList(fbx$opt$par)
stopifnot(length(blx$b_fix) == 2L * p_p, is.null(fbx$report$sd_B))

## ---- write the fixture ----
commit <- tryCatch(
  system2("git", c("-C", "/tmp/gllvmTMB", "rev-parse", "HEAD"), stdout = TRUE),
  error = function(e) NA_character_)
if (!nzchar(commit) || startsWith(commit, "fatal")) {
  commit <- "79f276a56ed3c2c48fadc38c96e6e0feb514a668"
}

con <- file("gllvm_tmb_wide_main.toml", "w")
w <- function(...) writeLines(sprintf(...), con)
w("# gllvmTMB main re-fit for miss_gllvmTMB_wide. Generated by gen_gllvm_tmb_wide_main.R.")
w("# PROVENANCE: gllvmTMB %s at %s; %s; seed 1206 for simulated series;",
  as.character(packageVersion("gllvmTMB")), commit, R.version.string)
w("# TMB::openmp(1); OPENBLAS_NUM_THREADS=1; OMP_NUM_THREADS=1.")
w("# Gaussian intercept-only reuses ns_gauss_p1_data.csv. Do not hand-edit.")
w("gllvmtmb_commit = \"%s\"", commit)
w("gllvmtmb_version = \"%s\"", as.character(packageVersion("gllvmTMB")))
w("r_version = \"%s\"", R.version.string)
w("seed = 1206")
w("")

## `formula` is the expanded stacked model for `call`. deparse(fit$formula) drops
## the latent() special, so it is not a reliable record. The parameter-block
## checks above are what tie the fit to that expansion (theta_rr_B, and
## theta_diag_B only when unique = TRUE).
dump_gauss <- function(section, call, fit, pl, grad, data_file, tr, d, formula) {
  sig <- as.numeric(fit$report$sigma_eps)
  w("[%s]", section)
  w("call = \"%s\"", call)
  w("data_file = \"%s\"", data_file)
  w("data_sha256 = \"%s\"", sha256_file(data_file))
  w("trait_names = %s", svec(tr))
  w("d = %d", d)
  w("unique = true")
  w("converged = true")
  w("pd_hessian = true")
  w("r_gradient_max = %s", fmt(grad))
  w("loglik = %s", fmt(as.numeric(logLik(fit))))
  w("beta = %s", vec(pl$b_fix))
  w("Lambda = %s", rowmajor(fit$report$Lambda_B))
  w("sd_B = %s", vec(fit$report$sd_B))
  w("sigma_eps_fixed = %s", fmt(sig))
  w("formula = \"%s\"", formula)
  w("")
}

dump_count <- function(section, call, fit, pl, grad, data_file, tr, d, family, formula) {
  p <- length(tr)
  beta <- as.numeric(pl$b_fix)
  w("[%s]", section)
  w("call = \"%s\"", call)
  w("data_file = \"%s\"", data_file)
  w("data_sha256 = \"%s\"", sha256_file(data_file))
  w("trait_names = %s", svec(tr))
  w("d = %d", d)
  w("unique = false")
  w("family = \"%s\"", family)
  w("converged = true")
  w("pd_hessian = true")
  w("r_gradient_max = %s", fmt(grad))
  w("loglik = %s", fmt(as.numeric(logLik(fit))))
  w("beta = %s", vec(beta[seq_len(p)]))
  if (length(beta) == 2L * p) {
    w("slope = %s", vec(beta[(p + 1):(2 * p)]))
  }
  w("Lambda = %s", rowmajor(fit$report$Lambda_B))
  w("formula = \"%s\"", formula)
  w("")
}

dump_gauss("gaussian_wide", "gllvmTMB_wide(Y, d = 2)", fw, plw, gw, gauss_file, tr6, 2,
           "value ~ 0 + trait + latent(0 + trait | site, d = 2)")
dump_gauss(
  "gaussian_traits",
  "gllvmTMB(traits(t1, t2, t3, t4, t5, t6) ~ 1 + latent(1 | unit, d = 2), data = wide, unit = 'unit')",
  ft, plt, gt, gauss_file, tr6, 2,
  ".y_wide_ ~ 0 + trait + latent(0 + trait | unit, d = 2)")
dump_gauss(
  "gaussian_cov_wide",
  "gllvmTMB_wide(Y, X = data.frame(x = x), d = 1, formula_extra = ~ x)",
  fcw, plcw, gcw, "gllvm_tmb_wide_gauss_cov.csv", tr4, 1,
  "value ~ 0 + trait + (0 + trait):(x) + latent(0 + trait | site, d = 1)")
dump_gauss(
  "gaussian_cov_traits",
  "gllvmTMB(traits(t1, t2, t3, t4) ~ 1 + x + latent(1 | unit, d = 1), data = wide, unit = 'unit')",
  fct, plct, gct, "gllvm_tmb_wide_gauss_cov.csv", tr4, 1,
  ".y_wide_ ~ 0 + trait + (0 + trait):x + latent(0 + trait | unit, d = 1)")
dump_count(
  "poisson",
  "gllvmTMB(traits(t1, t2, t3, t4) ~ 1 + latent(1 | unit, d = 1, unique = FALSE), data = wide, unit = 'unit', family = poisson())",
  fp, plp, gp, "gllvm_tmb_wide_poisson.csv", trp, 1, "poisson",
  ".y_wide_ ~ 0 + trait + latent(0 + trait | unit, d = 1, unique = FALSE)")
dump_count(
  "poisson_cov",
  "gllvmTMB(traits(t1, t2, t3, t4) ~ 1 + x + latent(1 | unit, d = 1, unique = FALSE), data = wide, unit = 'unit', family = poisson())",
  fpx, plx, gpx, "gllvm_tmb_wide_poisson_cov.csv", trp, 1, "poisson",
  ".y_wide_ ~ 0 + trait + (0 + trait):x + latent(0 + trait | unit, d = 1, unique = FALSE)")
dump_count(
  "binomial",
  "gllvmTMB(traits(t1, t2, t3, t4) ~ 1 + latent(1 | unit, d = 1, unique = FALSE), data = wide, unit = 'unit', family = binomial())",
  fb, plb, gb, "gllvm_tmb_wide_binomial.csv", trp, 1, "binomial",
  ".y_wide_ ~ 0 + trait + latent(0 + trait | unit, d = 1, unique = FALSE)")
dump_count(
  "binomial_cov",
  "gllvmTMB(traits(t1, t2, t3, t4) ~ 1 + x + latent(1 | unit, d = 1, unique = FALSE), data = wide, unit = 'unit', family = binomial())",
  fbx, blx, gbx, "gllvm_tmb_wide_binomial_cov.csv", trp, 1, "binomial",
  ".y_wide_ ~ 0 + trait + (0 + trait):x + latent(0 + trait | unit, d = 1, unique = FALSE)")
close(con)
message("wrote gllvm_tmb_wide_main.toml")
