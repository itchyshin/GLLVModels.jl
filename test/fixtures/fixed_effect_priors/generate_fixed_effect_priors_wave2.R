# Fourth miss_fixed_effect_priors fixture set (wave 2): the remaining shapes the
# EXISTING Julia prior API already accepts but that earlier waves did not pin:
#   * latent rank K = 2 (Binomial logit and Gaussian), intercept prior;
#   * multiple fixed-effect prior SDs on the intercept block (one Normal per
#     trait intercept, each with its own SD), Binomial logit K = 0 and Gaussian
#     K = 0.
# Every latent term is `unique = FALSE`, the loadings-only GLLVM Julia fits, and
# every fit is Laplace with REML = FALSE (the same integration rule on both
# sides). Numeric outputs only; no gllvmTMB source is copied.
#
#   export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
#   R_LIBS_USER=$HOME/R/library \
#     Rscript test/fixtures/fixed_effect_priors/generate_fixed_effect_priors_wave2.R
#
# Writes only files prefixed bink2_, binmulti_, gk2_, gmulti_ and
# wave2_components.csv / wave2_prior_sds.csv. Earlier fixtures are not rewritten.

for (lib in c(Sys.getenv("GLLVM_PARITY_R_LIBS", unset = ""),
              Sys.getenv("R_LIBS_USER", unset = ""))) {
  if (nzchar(lib)) .libPaths(c(lib, .libPaths()))
}
suppressPackageStartupMessages(library(gllvmTMB))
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
long_data <- function(Y, levels = c("a", "b", "c")) {
  p <- nrow(Y)
  n <- ncol(Y)
  stopifnot(p == length(levels))
  data.frame(
    trait = factor(rep(levels, times = n), levels = levels),
    site = factor(rep(seq_len(n), each = p)),
    value = as.vector(Y),
    stringsAsFactors = FALSE
  )
}
ctrl <- function(pri, ...) {
  gllvmTMBcontrol(fixed_effect_priors = pri, se = TRUE, n_init = 1L,
                  svd_start = FALSE, laplace_auto_refit = FALSE, ...)
}
close_cmp <- function(a, b) abs(a - b) <= 1e-6 + 1e-4 * max(abs(a), abs(b))

p <- 3L
lat2 <- "latent(0 + trait | site, d = 2, unique = FALSE)"

components_rows <- list()
prior_rows <- list()

# Records the penalised-objective decomposition and the prior SDs each fit
# carried, exactly as generate_fixed_effect_priors_components.R does, plus the
# coef / logLik / SE / loadings fixtures the Julia test reads.
record_components <- function(case, fit, pri) {
  comp <- fit$objective_components
  stopifnot(is.finite(comp$optimization_nll),
            is.finite(comp$likelihood_nll),
            is.finite(comp$fixed_effect_prior_nll))
  # Laplace MAP with only fixed-effect priors: no loading ridge, no kernel Psi.
  stopifnot(isTRUE(all.equal(comp$ridge_penalty, 0, tolerance = 1e-12)))
  stopifnot(isTRUE(all.equal(comp$kernel_psi_sd_prior_nll, 0, tolerance = 1e-12)))
  stopifnot(isTRUE(all.equal(
    comp$optimization_nll,
    comp$likelihood_nll + comp$fixed_effect_prior_nll, tolerance = 1e-10)))
  cf <- stats::coef(fit)
  manual <- sum(mapply(function(nm, m, s) -stats::dnorm(cf[[nm]], m, s, log = TRUE),
                       pri$coefficient, pri$mean, pri$sd))
  stopifnot(isTRUE(all.equal(comp$fixed_effect_prior_nll, manual, tolerance = 1e-9)))
  components_rows[[case]] <<- data.frame(
    case = case,
    likelihood_nll = comp$likelihood_nll,
    ridge_penalty = comp$ridge_penalty,
    fixed_effect_prior_nll = comp$fixed_effect_prior_nll,
    kernel_psi_sd_prior_nll = comp$kernel_psi_sd_prior_nll,
    optimization_nll = comp$optimization_nll,
    stringsAsFactors = FALSE)
  prior_rows[[case]] <<- data.frame(
    case = case, coefficient = pri$coefficient, mean = pri$mean, sd = pri$sd,
    stringsAsFactors = FALSE)
  cat(sprintf("%-10s optimization_nll=%.12g prior_nll=%.12g loglik=%.12g\n",
              case, comp$optimization_nll, comp$fixed_effect_prior_nll,
              as.numeric(stats::logLik(fit))))
}
save_coef <- function(prefix, fit) {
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
    stringsAsFactors = FALSE))
  write_num(file.path(dir, paste0(prefix, "_loglik.txt")),
            as.numeric(stats::logLik(fit)))
  par <- fit$opt$par
  if (any(names(par) == "log_sigma_eps")) {
    write_num(file.path(dir, paste0(prefix, "_sigma.txt")),
              exp(as.numeric(par[names(par) == "log_sigma_eps"])))
  }
}
# Identified loading Gram G = Lambda %*% t(Lambda): invariant to the within-rank
# rotation / column-sign freedom of the K>1 loading matrix, so it is comparable
# across engines even when the raw loadings differ by a rotation.
save_gram <- function(prefix, fit, pp) {
  LB <- as.matrix(fit$report$Lambda_B)
  if (ncol(LB) == 1L && length(LB) == pp * 2L) LB <- matrix(as.numeric(LB), pp, 2L)
  stopifnot(nrow(LB) == pp)
  G <- LB %*% t(LB)
  stopifnot(isTRUE(all.equal(G, t(G), tolerance = 1e-12)))
  write_mat(file.path(dir, paste0(prefix, "_gram.csv")), G)
}

# --- binomial logit, K = 2, single intercept prior --------------------------
# p = 5 traits: with only p = 3 binary traits a rank-2 loading nearly saturates
# the 3x3 trait structure and drives one loading to a divergent boundary ridge
# that two optimizers cannot land on identically. Five traits keep the rank-2
# GLLVM well-identified, so the loading Gram stays finite and comparable.
f_k2 <- stats::as.formula(paste("value ~ 0 + trait +", lat2))
bink2_levels <- c("a", "b", "c", "d", "e")
set.seed(12081)
p5 <- 5L
n <- 120L
beta <- c(-0.3, 0.5, 0.7, -0.2, 0.4)
lambda1 <- c(0.9, -0.6, 0.5, 0.3, -0.4)
lambda2 <- c(0.2, 0.7, -0.4, 0.6, 0.1)
z1 <- stats::rnorm(n); z2 <- stats::rnorm(n)
eta <- matrix(beta, p5, n) + outer(lambda1, z1) + outer(lambda2, z2)
Y <- matrix(stats::rbinom(p5 * n, 1, stats::plogis(as.vector(eta))), p5, n)
write_mat(file.path(dir, "bink2_Y.csv"), Y)
pri <- data.frame(coefficient = "traitb", mean = 1, sd = 0.45, stringsAsFactors = FALSE)
fit <- gllvmTMB(f_k2, data = long_data(Y, bink2_levels), trait = "trait",
  unit = "site", family = stats::binomial(), REML = FALSE, control = ctrl(pri))
save_coef("bink2", fit)
save_gram("bink2", fit, p5)
record_components("bink2", fit, pri)

# --- binomial logit, K = 0, one Normal per trait intercept (multi-SD) -------
set.seed(12082)
n <- 70L
beta <- c(-0.2, 0.6, 0.1)
eta <- matrix(beta, p, n)
Y <- matrix(stats::rbinom(p * n, 1, stats::plogis(as.vector(eta))), p, n)
write_mat(file.path(dir, "binmulti_Y.csv"), Y)
pri <- data.frame(
  coefficient = c("traita", "traitb", "traitc"),
  mean = c(0.0, 1.0, -0.5), sd = c(0.5, 0.3, 0.8), stringsAsFactors = FALSE)
fit <- gllvmTMB(value ~ 0 + trait, data = long_data(Y), trait = "trait",
  unit = "site", family = stats::binomial(), REML = FALSE, control = ctrl(pri))
save_coef("binmulti", fit)
record_components("binmulti", fit, pri)

# --- Gaussian, K = 2, single intercept prior --------------------------------
set.seed(12083)
n <- 60L
beta <- c(-0.2, 0.5, 0.9)
lambda1 <- c(0.8, 0.4, -0.5)
lambda2 <- c(-0.3, 0.6, 0.2)
z1 <- stats::rnorm(n); z2 <- stats::rnorm(n)
Y <- matrix(beta, p, n) + outer(lambda1, z1) + outer(lambda2, z2) +
  0.5 * matrix(stats::rnorm(p * n), p, n)
write_mat(file.path(dir, "gk2_Y.csv"), Y)
pri <- data.frame(coefficient = "traitb", mean = 1, sd = 0.35, stringsAsFactors = FALSE)
fit <- gllvmTMB(f_k2, data = long_data(Y), trait = "trait", unit = "site",
  family = stats::gaussian(), REML = FALSE, control = ctrl(pri))
save_coef("gk2", fit)
save_gram("gk2", fit, p)
record_components("gk2", fit, pri)

# --- Gaussian, K = 0, one Normal per trait intercept (multi-SD) -------------
set.seed(12084)
n <- 50L
beta <- c(0.1, -0.4, 0.6)
Y <- matrix(beta, p, n) + 0.7 * matrix(stats::rnorm(p * n), p, n)
write_mat(file.path(dir, "gmulti_Y.csv"), Y)
pri <- data.frame(
  coefficient = c("traita", "traitb", "traitc"),
  mean = c(0.0, 1.0, -0.5), sd = c(0.4, 0.3, 0.7), stringsAsFactors = FALSE)
fit <- gllvmTMB(value ~ 0 + trait, data = long_data(Y), trait = "trait",
  unit = "site", family = stats::gaussian(), REML = FALSE, control = ctrl(pri))
save_coef("gmulti", fit)
record_components("gmulti", fit, pri)

order <- c("bink2", "binmulti", "gk2", "gmulti")
write_csv(file.path(dir, "wave2_components.csv"),
          do.call(rbind, components_rows[order]))
write_csv(file.path(dir, "wave2_prior_sds.csv"),
          do.call(rbind, prior_rows[order]))

cat("gllvmTMB", as.character(utils::packageVersion("gllvmTMB")),
    "TMB", as.character(utils::packageVersion("TMB")),
    "Matrix", as.character(utils::packageVersion("Matrix")),
    "R", paste(R.version$major, R.version$minor, sep = "."), "\n")
