# AGHQ fixed-effect prior fixture. Reads the frozen bink1_Y.csv from the
# Laplace K=1 generator and refits it under aghq = 9 with the same prior.
# aghq_ridge = Inf turns off gllvmTMB's default loading ridge (tau = 2).
# That ridge is a separate outer term. This row pins the fixed-effect prior.
# The older aghq_coef.csv / aghq_loglik.txt files keep the default ridge and
# are not read by the test. Numeric outputs only. No gllvmTMB source is copied.
#
#   export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
#   R_LIBS_USER=$HOME/R/library \
#     Rscript test/fixtures/fixed_effect_priors/generate_fixed_effect_priors_aghq.R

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
write_num <- function(path, x) writeLines(sprintf("%.17g", x), path)

Y <- as.matrix(read.csv(file.path(dir, "bink1_Y.csv"), header = FALSE))
storage.mode(Y) <- "double"
p <- nrow(Y)
n <- ncol(Y)
stopifnot(p == 3L)
dat <- data.frame(
  trait = factor(rep(c("a", "b", "c"), times = n), levels = c("a", "b", "c")),
  site = factor(rep(seq_len(n), each = p)),
  value = as.vector(Y),
  stringsAsFactors = FALSE
)
pri <- data.frame(coefficient = "traitb", mean = 1, sd = 0.45, stringsAsFactors = FALSE)
fit <- gllvmTMB(
  value ~ 0 + trait + latent(0 + trait | site, d = 1, unique = FALSE),
  data = dat, trait = "trait", unit = "site",
  family = stats::binomial(), REML = FALSE,
  control = gllvmTMBcontrol(
    fixed_effect_priors = pri, se = TRUE, n_init = 1L,
    svd_start = FALSE, aghq = 9L, aghq_ridge = Inf))

stopifnot(isTRUE(fit$aghq$used), identical(as.integer(fit$aghq$k), 9L))
stopifnot(as.integer(fit$opt$convergence) == 0L)
V <- stats::vcov(fit)
stopifnot(identical(attr(V, "inference_status"),
                    "local_approximate_posterior_curvature"))
components <- fit$objective_components
stopifnot(is.finite(components$optimization_nll),
          is.finite(components$likelihood_nll),
          is.finite(components$fixed_effect_prior_nll))
# aghq_ridge = Inf: the default tau = 2 is a separate loading penalty.
# This row pins the fixed-effect prior only. Julia refuses a finite
# loading ridge together with AGHQ, so the ridge term must be zero here.
stopifnot(isTRUE(all.equal(
  components$ridge_penalty, 0, tolerance = 1e-12)))
stopifnot(isTRUE(all.equal(
  components$optimization_nll,
  components$likelihood_nll + components$fixed_effect_prior_nll,
  tolerance = 1e-10)))

coef_names <- names(stats::coef(fit))
coef_values <- as.numeric(stats::coef(fit))
se_full <- sqrt(diag(V))
se_names <- names(se_full)
if (is.null(se_names)) se_names <- paste0("par", seq_along(se_full))
coef_se <- rep(NA_real_, length(coef_names))
for (i in seq_along(coef_names)) {
  j <- match(coef_names[[i]], se_names)
  if (!is.na(j)) coef_se[[i]] <- unname(se_full[[j]])
}
if (anyNA(coef_se) && length(se_full) >= length(coef_values)) {
  coef_se <- unname(se_full[seq_along(coef_values)])
}
write_csv(file.path(dir, "aghq9_coef.csv"), data.frame(
  name = coef_names, value = coef_values, se = coef_se,
  stringsAsFactors = FALSE))
par <- fit$opt$par
write_csv(file.path(dir, "aghq9_par.csv"), data.frame(
  name = names(par), value = as.numeric(par),
  se = unname(se_full[seq_along(par)]),
  stringsAsFactors = FALSE))
write_num(file.path(dir, "aghq9_loglik.txt"), as.numeric(stats::logLik(fit)))
write_num(file.path(dir, "aghq9_optimization_nll.txt"),
          as.numeric(components$optimization_nll))
write_num(file.path(dir, "aghq9_likelihood_nll.txt"),
          as.numeric(components$likelihood_nll))
write_num(file.path(dir, "aghq9_prior_nll.txt"),
          as.numeric(components$fixed_effect_prior_nll))
write_num(file.path(dir, "aghq9_abs_loading.txt"),
          abs(as.numeric(fit$report$Lambda_B)))
writeLines(c(
  paste0("convergence=", as.integer(fit$opt$convergence)),
  paste0("aghq_used=", isTRUE(fit$aghq$used)),
  paste0("aghq_k=", as.integer(fit$aghq$k)),
  paste0("inference_status=", attr(V, "inference_status")),
  paste0("ridge_penalty=", sprintf("%.17g", components$ridge_penalty)),
  "aghq_ridge=Inf",
  paste0("gllvmTMB=", as.character(packageVersion("gllvmTMB"))),
  paste0("git=", tryCatch(system.file("GIT", package = "gllvmTMB"),
                          error = function(e) NA_character_))
), file.path(dir, "aghq9_meta.txt"))
cat("wrote aghq9 fixtures\n")
cat("coef", paste(coef_names, sprintf("%.8g", coef_values), sep = "=", collapse = " "), "\n")
cat("loglik", sprintf("%.10g", as.numeric(stats::logLik(fit))), "\n")
cat("optimization_nll", sprintf("%.10g", components$optimization_nll), "\n")
