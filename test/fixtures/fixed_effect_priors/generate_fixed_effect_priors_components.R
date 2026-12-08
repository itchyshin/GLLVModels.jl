# Penalised-objective decomposition for the miss_fixed_effect_priors MAP fits.
# Re-fits the frozen binomial (logit, probit), shared-slope and Gaussian
# (K = 0 and K = 1) data and records gllvmTMB's objective_components: the
# likelihood nll, the fixed-effect prior nll, the loading-ridge and kernel-Psi
# penalties, and the penalised optimization nll. These pin the penalised
# logLik and the prior nll of the Laplace prior fits, the quantities the
# scorecard row names that the coef / logLik / SE fixtures do not carry.
# No frozen file is rewritten; only components.csv and components_prior_sds.csv.
# Numeric outputs only. No gllvmTMB source is copied.
#
#   export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
#   R_LIBS_USER=$HOME/R/library \
#     Rscript test/fixtures/fixed_effect_priors/generate_fixed_effect_priors_components.R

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
read_mat <- function(f) {
  M <- as.matrix(utils::read.table(file.path(dir, f), sep = ",", header = FALSE))
  storage.mode(M) <- "double"
  M
}
read_num <- function(f) scan(file.path(dir, f), quiet = TRUE)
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
  gllvmTMBcontrol(fixed_effect_priors = pri, se = TRUE, n_init = 1L,
                  svd_start = FALSE, laplace_auto_refit = FALSE, ...)
}
lat <- "latent(0 + trait | site, d = 1, unique = FALSE)"

# A scorecard-comparator check that the re-fit lands on the frozen coefficients,
# so the recorded penalised objective belongs to the pinned point.
close_cmp <- function(a, b) abs(a - b) <= 1e-6 + 1e-4 * max(abs(a), abs(b))

components_rows <- list()
prior_rows <- list()
record <- function(case, fit, pri, frozen_coef_file) {
  if (as.integer(fit$opt$convergence) != 0L) {
    stop(case, " did not converge (code ", fit$opt$convergence, ")")
  }
  comp <- fit$objective_components
  stopifnot(is.finite(comp$optimization_nll),
            is.finite(comp$likelihood_nll),
            is.finite(comp$fixed_effect_prior_nll))
  # Laplace MAP with only a fixed-effect prior: no loading ridge, no kernel Psi.
  stopifnot(isTRUE(all.equal(comp$ridge_penalty, 0, tolerance = 1e-12)))
  stopifnot(isTRUE(all.equal(comp$kernel_psi_sd_prior_nll, 0, tolerance = 1e-12)))
  stopifnot(isTRUE(all.equal(
    comp$optimization_nll,
    comp$likelihood_nll + comp$fixed_effect_prior_nll, tolerance = 1e-10)))
  # The fixed-effect prior nll is the Normal negative log density, constant
  # included, at the fitted coefficients the prior names.
  cf <- stats::coef(fit)
  manual <- sum(mapply(function(nm, m, s) -stats::dnorm(cf[[nm]], m, s, log = TRUE),
                       pri$coefficient, pri$mean, pri$sd))
  stopifnot(isTRUE(all.equal(comp$fixed_effect_prior_nll, manual, tolerance = 1e-9)))
  # Re-fit must reproduce the frozen coefficients.
  frozen <- utils::read.csv(file.path(dir, frozen_coef_file))
  stopifnot(identical(frozen$name, names(cf)))
  stopifnot(all(mapply(close_cmp, as.numeric(cf), frozen$value)))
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
  cat(sprintf("%-10s optimization_nll=%.12g prior_nll=%.12g\n",
              case, comp$optimization_nll, comp$fixed_effect_prior_nll))
}

# --- binomial logit, K = 0 -------------------------------------------------
pri <- data.frame(coefficient = "traitb", mean = 1, sd = 0.45, stringsAsFactors = FALSE)
fit <- gllvmTMB(value ~ 0 + trait, data = long_data(read_mat("bin_logit_Y.csv")),
  trait = "trait", unit = "site", family = stats::binomial(),
  REML = FALSE, control = ctrl(pri))
record("bin_logit", fit, pri, "bin_logit_coef.csv")

# --- binomial probit, K = 0 ------------------------------------------------
pri <- data.frame(coefficient = "traitb", mean = 0.4, sd = 0.6, stringsAsFactors = FALSE)
fit <- gllvmTMB(value ~ 0 + trait, data = long_data(read_mat("bin_probit_Y.csv")),
  trait = "trait", unit = "site", family = stats::binomial(link = "probit"),
  REML = FALSE, control = ctrl(pri))
record("bin_probit", fit, pri, "bin_probit_coef.csv")

# --- binomial logit shared slope, K = 0 ------------------------------------
x <- read_num("slope_x.txt")
pri <- data.frame(coefficient = c("traitb", "x"), mean = c(1, 0), sd = c(0.5, 0.35),
  stringsAsFactors = FALSE)
fit <- gllvmTMB(value ~ 0 + trait + x, data = long_data(read_mat("slope_Y.csv"), x),
  trait = "trait", unit = "site", family = stats::binomial(),
  REML = FALSE, control = ctrl(pri))
record("slope", fit, pri, "slope_coef.csv")

# --- Gaussian intercept, K = 0 ---------------------------------------------
pri <- data.frame(coefficient = "traitb", mean = 1, sd = 0.35, stringsAsFactors = FALSE)
fit <- gllvmTMB(value ~ 0 + trait, data = long_data(read_mat("Y.csv")),
  trait = "trait", unit = "site", family = stats::gaussian(),
  REML = FALSE, control = ctrl(pri))
record("gauss", fit, pri, "coef.csv")

# --- Gaussian, K = 1 -------------------------------------------------------
pri <- data.frame(coefficient = "traitb", mean = 1, sd = 0.35, stringsAsFactors = FALSE)
f_k1 <- stats::as.formula(paste("value ~ 0 + trait +", lat))
fit <- gllvmTMB(f_k1, data = long_data(read_mat("gk1_Y.csv")),
  trait = "trait", unit = "site", family = stats::gaussian(),
  REML = FALSE, control = ctrl(pri))
record("gk1", fit, pri, "gk1_coef.csv")

write_csv(file.path(dir, "components.csv"),
          do.call(rbind, components_rows[c("bin_logit", "bin_probit", "slope", "gauss", "gk1")]))
write_csv(file.path(dir, "components_prior_sds.csv"),
          do.call(rbind, prior_rows[c("bin_logit", "bin_probit", "slope", "gauss", "gk1")]))

# --- confint refusal on prior-penalised fits -------------------------------
# gllvmTMB refuses confint() on a prior-penalised fit: vcov reports only the
# local approximate posterior curvature, not calibrated sampling uncertainty.
# Julia refuses the same confint. Record R's condition class for the pin.
confint_outcome <- function(fit) {
  tryCatch({ stats::confint(fit); "returned" },
    gllvmTMB_fixed_prior_inference_unsupported = function(e)
      "gllvmTMB_fixed_prior_inference_unsupported",
    error = function(e) paste0("other_error:", class(e)[1]))
}
pri_b <- data.frame(coefficient = "traitb", mean = 0.4, sd = 0.6, stringsAsFactors = FALSE)
fit_b <- gllvmTMB(value ~ 0 + trait, data = long_data(read_mat("bin_probit_Y.csv")),
  trait = "trait", unit = "site", family = stats::binomial(link = "probit"),
  REML = FALSE, control = ctrl(pri_b))
pri_g <- data.frame(coefficient = "traitb", mean = 1, sd = 0.35, stringsAsFactors = FALSE)
fit_g <- gllvmTMB(value ~ 0 + trait, data = long_data(read_mat("Y.csv")),
  trait = "trait", unit = "site", family = stats::gaussian(),
  REML = FALSE, control = ctrl(pri_g))
write_csv(file.path(dir, "confint_refusal.csv"), data.frame(
  case = c("bin_probit", "gauss"),
  outcome = c(confint_outcome(fit_b), confint_outcome(fit_g)),
  stringsAsFactors = FALSE))

cat("gllvmTMB", as.character(utils::packageVersion("gllvmTMB")),
    "TMB", as.character(utils::packageVersion("TMB")),
    "Matrix", as.character(utils::packageVersion("Matrix")),
    "R", paste(R.version$major, R.version$minor, sep = "."), "\n")
