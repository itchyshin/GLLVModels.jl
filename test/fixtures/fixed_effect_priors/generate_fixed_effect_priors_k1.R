# Third miss_fixed_effect_priors fixture set: latent rank K = 1, species
# slopes (`trait:x`), the loading ridge, an AGHQ reference that Julia cannot
# fit, and the REML / variational refusals. Every latent term is
# `unique = FALSE`, the loadings-only GLLVM that Julia fits.
#
#   export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
#   R_LIBS_USER=$HOME/R/library \
#     Rscript test/fixtures/fixed_effect_priors/generate_fixed_effect_priors_k1.R
#
# Writes only files prefixed bink1_, binridge_, binsp_, gk1_, gsp_, aghq_ and
# refusal.csv. Earlier fixtures are not rewritten.

# Each path is prepended in turn, so the last one wins: GLLVM_PARITY_R_LIBS goes
# last. R sets R_LIBS_USER itself when it is unset, so an old gllvmTMB in the
# user library would otherwise be loaded.
for (lib in c(Sys.getenv("R_LIBS_USER", unset = ""),
              Sys.getenv("GLLVM_PARITY_R_LIBS", unset = ""))) {
  if (nzchar(lib)) .libPaths(c(lib, .libPaths()))
}
suppressPackageStartupMessages(library(gllvmTMB))
# gllvmTMB 0.7.x ignores the fixed_effect_priors control with only a warning.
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
write_num <- function(path, x) writeLines(sprintf("%.17g", x), path)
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
ctrl <- function(pri, ...) {
  gllvmTMBcontrol(
    fixed_effect_priors = pri, se = TRUE, n_init = 1L,
    svd_start = FALSE, laplace_auto_refit = FALSE, ...)
}
save_fit <- function(prefix, fit) {
  if (as.integer(fit$opt$convergence) != 0L) {
    stop(prefix, " did not converge (code ", fit$opt$convergence, ")")
  }
  V <- stats::vcov(fit)
  stopifnot(identical(attr(V, "inference_status"),
                      "local_approximate_posterior_curvature"))
  write_csv(file.path(dir, paste0(prefix, "_coef.csv")), data.frame(
    name = names(stats::coef(fit)),
    value = as.numeric(stats::coef(fit)),
    se = sqrt(diag(V)),
    stringsAsFactors = FALSE
  ))
  write_num(file.path(dir, paste0(prefix, "_loglik.txt")),
            as.numeric(stats::logLik(fit)))
  par <- fit$opt$par
  if (any(names(par) == "theta_rr_B")) {
    write_num(file.path(dir, paste0(prefix, "_abs_loading.txt")),
              abs(as.numeric(fit$report$Lambda_B)))
  }
  if (any(names(par) == "log_sigma_eps")) {
    write_num(file.path(dir, paste0(prefix, "_sigma.txt")),
              exp(as.numeric(par[names(par) == "log_sigma_eps"])))
  }
}
p <- 3L
lat <- "latent(0 + trait | site, d = 1, unique = FALSE)"

# --- binomial logit, K = 1, intercept prior; then the same fit plus a loading ridge
set.seed(12071)
n <- 60L
beta <- c(-0.3, 0.4, 0.8)
lambda <- c(0.9, -0.6, 0.5)
z <- stats::rnorm(n)
eta <- matrix(beta, p, n) + outer(lambda, z)
Y <- matrix(stats::rbinom(p * n, 1, stats::plogis(as.vector(eta))), p, n)
write_mat(file.path(dir, "bink1_Y.csv"), Y)
pri <- data.frame(coefficient = "traitb", mean = 1, sd = 0.45, stringsAsFactors = FALSE)
f_k1 <- stats::as.formula(paste("value ~ 0 + trait +", lat))
fit <- gllvmTMB(f_k1, data = long_data(Y), trait = "trait", unit = "site",
  family = stats::binomial(), REML = FALSE, control = ctrl(pri))
save_fit("bink1", fit)
fit <- gllvmTMB(f_k1, data = long_data(Y), trait = "trait", unit = "site",
  family = stats::binomial(), REML = FALSE, control = ctrl(pri, loading_ridge = 0.8))
save_fit("binridge", fit)
# Reported only (Julia refuses priors with AGHQ): the same intercept-prior fit
# under 9-node adaptive Gauss-Hermite quadrature.
fit <- gllvmTMB(f_k1, data = long_data(Y), trait = "trait", unit = "site",
  family = stats::binomial(), REML = FALSE,
  control = gllvmTMBcontrol(fixed_effect_priors = pri, n_init = 1L,
    svd_start = FALSE, aghq = 9L))
write_csv(file.path(dir, "aghq_coef.csv"), data.frame(
  name = names(stats::coef(fit)), value = as.numeric(stats::coef(fit)),
  stringsAsFactors = FALSE))
write_num(file.path(dir, "aghq_loglik.txt"), as.numeric(stats::logLik(fit)))

# --- binomial logit, K = 0, species-specific slopes -------------------------
set.seed(12072)
n <- 48L
x <- as.numeric(scale(stats::rnorm(n))) * 0.5
beta <- c(-0.2, 0.5, 0.1)
gamma <- c(0.6, -0.4, 1.0)
eta <- matrix(beta, p, n) + outer(gamma, x)
Y <- matrix(stats::rbinom(p * n, 1, stats::plogis(as.vector(eta))), p, n)
write_mat(file.path(dir, "binsp_Y.csv"), Y)
write_num(file.path(dir, "binsp_x.txt"), x)
pri <- data.frame(
  coefficient = c("traitb", "traita:x"), mean = c(1, 0), sd = c(0.5, 0.35),
  stringsAsFactors = FALSE)
fit <- gllvmTMB(value ~ 0 + trait + trait:x, data = long_data(Y, x),
  trait = "trait", unit = "site", family = stats::binomial(), REML = FALSE,
  control = ctrl(pri))
save_fit("binsp", fit)

# --- Gaussian, K = 1 (loadings plus a free residual SD), intercept prior ----
set.seed(12073)
n <- 40L
beta <- c(-0.2, 0.5, 0.9)
lambda <- c(0.8, 0.4, -0.5)
z <- stats::rnorm(n)
Y <- matrix(beta, p, n) + outer(lambda, z) + 0.6 * matrix(stats::rnorm(p * n), p, n)
write_mat(file.path(dir, "gk1_Y.csv"), Y)
pri <- data.frame(coefficient = "traitb", mean = 1, sd = 0.35, stringsAsFactors = FALSE)
fit <- gllvmTMB(f_k1, data = long_data(Y), trait = "trait", unit = "site",
  family = stats::gaussian(), REML = FALSE, control = ctrl(pri))
save_fit("gk1", fit)

# --- Gaussian, K = 1, species-specific slopes -------------------------------
# K = 1 because the Julia Gaussian source route needs at least one source.
set.seed(12074)
n <- 36L
x <- as.numeric(scale(stats::rnorm(n))) * 0.5
beta <- c(0.1, -0.4, 0.6)
gamma <- c(0.5, 1.2, -0.3)
lambda <- c(0.6, -0.5, 0.4)
z <- stats::rnorm(n)
Y <- matrix(beta, p, n) + outer(gamma, x) + outer(lambda, z) +
  0.5 * matrix(stats::rnorm(p * n), p, n)
write_mat(file.path(dir, "gsp_Y.csv"), Y)
write_num(file.path(dir, "gsp_x.txt"), x)
pri <- data.frame(
  coefficient = c("traitb", "traitb:x"), mean = c(0, 1), sd = c(0.3, 0.25),
  stringsAsFactors = FALSE)
f_sp <- stats::as.formula(paste("value ~ 0 + trait + trait:x +", lat))
fit <- gllvmTMB(f_sp, data = long_data(Y, x),
  trait = "trait", unit = "site", family = stats::gaussian(), REML = FALSE,
  control = ctrl(pri))
save_fit("gsp", fit)

# --- refusals: REML and variational integration with fixed_effect_priors ----
refusal <- function(case, expr) {
  out <- tryCatch({ force(expr); "fitted" },
    gllvmTMB_fixed_prior_unsupported = function(e) "gllvmTMB_fixed_prior_unsupported",
    error = function(e) paste0("other_error:", class(e)[1]))
  data.frame(case = case, outcome = out, stringsAsFactors = FALSE)
}
dat_g <- long_data(Y)
dat_b <- long_data(matrix(stats::rbinom(p * 30L, 1, 0.5), p, 30L))
pri <- data.frame(coefficient = "traitb", mean = 0, sd = 1, stringsAsFactors = FALSE)
write_csv(file.path(dir, "refusal.csv"), rbind(
  refusal("gaussian_reml", gllvmTMB(value ~ 0 + trait, data = dat_g,
    trait = "trait", unit = "site", family = stats::gaussian(), REML = TRUE,
    control = ctrl(pri))),
  refusal("binomial_va", gllvmTMB(f_k1, data = dat_b,
    trait = "trait", unit = "site", family = stats::binomial(), REML = FALSE,
    control = ctrl(pri, integration = "va")))
))

cat("gllvmTMB", as.character(utils::packageVersion("gllvmTMB")),
    "TMB", as.character(utils::packageVersion("TMB")),
    "Matrix", as.character(utils::packageVersion("Matrix")),
    "R", paste(R.version$major, R.version$minor, sep = "."), "\n")
