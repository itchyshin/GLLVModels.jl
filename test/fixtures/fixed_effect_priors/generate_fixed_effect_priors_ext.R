# Extra miss_fixed_effect_priors fixtures: binomial K=0 (logit and probit),
# a shared binomial slope, and Gaussian intercept standard errors.
#
#   export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
#   Rscript test/fixtures/fixed_effect_priors/generate_fixed_effect_priors_ext.R
#
# Does not rewrite the original Gaussian coef / logLik / sigma files.

user_lib <- Sys.getenv("R_LIBS_USER", unset = "")
if (nzchar(user_lib)) {
  .libPaths(c(user_lib, .libPaths()))
}
# GLLVM_PARITY_R_LIBS goes in last so it wins over R_LIBS_USER. R sets
# R_LIBS_USER itself when it is unset, so a runner whose user library holds an
# old gllvmTMB would otherwise load that copy.
args_lib <- Sys.getenv("GLLVM_PARITY_R_LIBS", unset = "")
if (nzchar(args_lib)) {
  .libPaths(c(args_lib, .libPaths()))
}
suppressPackageStartupMessages(library(gllvmTMB))
# Old gllvmTMB (0.7.x) ignores the fixed_effect_priors control with only a
# warning, which would write unpenalised fits as if they were penalised.
stopifnot(utils::packageVersion("gllvmTMB") >= "0.9.0")
TMB::openmp(1)
options(digits = 17, scipen = 999)

dir <- Sys.getenv(
  "FIXED_EFFECT_PRIORS_OUT",
  unset = dirname(normalizePath(
    sub("--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1]),
    mustWork = FALSE))
)

write_csv <- function(path, df) {
  write.table(df, path, sep = ",", row.names = FALSE, col.names = TRUE, quote = FALSE)
}
write_mat <- function(path, M) {
  con <- file(path, "w")
  on.exit(close(con), add = TRUE)
  for (i in seq_len(nrow(M))) {
    cat(paste0(sprintf("%.17g", M[i, ]), collapse = ","), "\n", file = con)
  }
}
long_data <- function(Y, x = NULL) {
  p <- nrow(Y)
  n <- ncol(Y)
  dat <- data.frame(
    trait = factor(rep(c("a", "b", "c"), times = n), levels = c("a", "b", "c")),
    site = factor(rep(seq_len(n), each = p)),
    value = as.vector(Y),
    stringsAsFactors = FALSE
  )
  if (!is.null(x)) dat$x <- rep(x, each = p)
  dat
}
save_fit <- function(prefix, fit) {
  V <- stats::vcov(fit)
  write_csv(file.path(dir, paste0(prefix, "_coef.csv")), data.frame(
    name = names(stats::coef(fit)),
    value = as.numeric(stats::coef(fit)),
    se = sqrt(diag(V)),
    stringsAsFactors = FALSE
  ))
  writeLines(sprintf("%.17g", as.numeric(stats::logLik(fit))),
             file.path(dir, paste0(prefix, "_loglik.txt")))
  if (as.integer(fit$opt$convergence) != 0L) {
    stop(prefix, " did not converge (code ", fit$opt$convergence, ")")
  }
}
ctrl <- function(pri) {
  gllvmTMBcontrol(
    fixed_effect_priors = pri, se = TRUE, n_init = 1L,
    svd_start = FALSE, laplace_auto_refit = FALSE)
}

# --- binomial logit, K = 0 -------------------------------------------------
set.seed(12061)
p <- 3L
n <- 40L
beta <- c(-0.4, 0.2, 0.7)
Y <- matrix(stats::rbinom(p * n, 1, stats::plogis(as.vector(matrix(beta, p, n)))), p, n)
write_mat(file.path(dir, "bin_logit_Y.csv"), Y)
pri <- data.frame(coefficient = "traitb", mean = 1, sd = 0.45, stringsAsFactors = FALSE)
fit <- gllvmTMB(
  value ~ 0 + trait, data = long_data(Y), trait = "trait", unit = "site",
  family = stats::binomial(), REML = FALSE, control = ctrl(pri))
save_fit("bin_logit", fit)

# --- binomial probit, K = 0 ------------------------------------------------
set.seed(12064)
n <- 30L
beta <- c(-0.2, 0.3, 0.5)
Y <- matrix(stats::rbinom(p * n, 1, stats::pnorm(as.vector(matrix(beta, p, n)))), p, n)
write_mat(file.path(dir, "bin_probit_Y.csv"), Y)
pri <- data.frame(coefficient = "traitb", mean = 0.4, sd = 0.6, stringsAsFactors = FALSE)
fit <- gllvmTMB(
  value ~ 0 + trait, data = long_data(Y), trait = "trait", unit = "site",
  family = stats::binomial(link = "probit"), REML = FALSE, control = ctrl(pri))
save_fit("bin_probit", fit)

# --- shared slope on the binomial logit design -----------------------------
set.seed(12062)
n <- 36L
x <- as.numeric(scale(stats::rnorm(n))) * 0.5
beta <- c(-0.3, 0.4, 0.1)
gamma <- 0.8
eta <- sweep(matrix(beta, p, n), 2, gamma * x, "+")
Y <- matrix(stats::rbinom(p * n, 1, stats::plogis(as.vector(eta))), p, n)
write_mat(file.path(dir, "slope_Y.csv"), Y)
writeLines(sprintf("%.17g", x), file.path(dir, "slope_x.txt"))
pri <- data.frame(
  coefficient = c("traitb", "x"), mean = c(1, 0), sd = c(0.5, 0.35),
  stringsAsFactors = FALSE)
fit <- gllvmTMB(
  value ~ 0 + trait + x, data = long_data(Y, x), trait = "trait", unit = "site",
  family = stats::binomial(), REML = FALSE, control = ctrl(pri))
save_fit("slope", fit)

# --- local posterior SEs for the committed Gaussian intercept fixture ------
Yg <- as.matrix(utils::read.table(
  file.path(dir, "Y.csv"), sep = ",", header = FALSE))
pri <- data.frame(coefficient = "traitb", mean = 1, sd = 0.35, stringsAsFactors = FALSE)
fit <- gllvmTMB(
  value ~ 0 + trait, data = long_data(Yg), trait = "trait", unit = "site",
  family = stats::gaussian(), REML = FALSE, control = ctrl(pri))
Vg <- stats::vcov(fit)
write_csv(file.path(dir, "gauss_se.csv"), data.frame(
  name = names(stats::coef(fit)),
  se = sqrt(diag(Vg)),
  stringsAsFactors = FALSE))
if (as.integer(fit$opt$convergence) != 0L) {
  stop("gaussian SE refit did not converge")
}
cat("gllvmTMB", as.character(utils::packageVersion("gllvmTMB")),
    "TMB", as.character(utils::packageVersion("TMB")),
    "R", paste(R.version$major, R.version$minor, sep = "."), "\n")
