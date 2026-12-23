# Generate the miss_fixed_effect_priors fixture.
# Run from the repo root, or from anywhere; outputs land next to this script.
#
#   export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
#   Rscript test/fixtures/fixed_effect_priors/generate_fixed_effect_priors.R
#
# Requires gllvmTMB on the library path (see PROVENANCE.md).

args_lib <- Sys.getenv("GLLVM_PARITY_R_LIBS", unset = "")
if (nzchar(args_lib)) {
  .libPaths(c(args_lib, .libPaths()))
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
if (!dir.exists(dir)) dir.create(dir, recursive = TRUE)

write_csv <- function(path, df) {
  write.table(df, path, sep = ",", row.names = FALSE, col.names = TRUE, quote = FALSE)
}

# --- constructor (no fit) -------------------------------------------------
logit <- fixed_effect_priors(
  "logit", c("traita", "traitb"), "traita:x",
  standardized = TRUE, intercept_scale = 2, slope_scale = 0.5)
probit <- fixed_effect_priors(
  "probit", "traita", "traita:x",
  standardized = TRUE, additional_variance = 3)
constructor <- rbind(
  data.frame(case = "logit", logit[, c("coefficient", "mean", "sd")],
             stringsAsFactors = FALSE),
  data.frame(case = "probit", probit[, c("coefficient", "mean", "sd")],
             stringsAsFactors = FALSE)
)
write_csv(file.path(dir, "constructor_sds.csv"), constructor)
cal <- rbind(
  data.frame(case = "logit", as.data.frame(attributes(logit)$calibration),
             stringsAsFactors = FALSE),
  data.frame(case = "probit", as.data.frame(attributes(probit)$calibration),
             stringsAsFactors = FALSE)
)
write_csv(file.path(dir, "constructor_calibration.csv"), cal)

# --- Gaussian intercept-only penalised fit --------------------------------
set.seed(1206)
p <- 3L
n <- 30L
beta <- c(-0.2, 0.5, 0.9)
sigma <- 0.6
Y <- matrix(beta, p, n) + sigma * matrix(rnorm(p * n), p, n)
rownames(Y) <- c("traita", "traitb", "traitc")
y_path <- file.path(dir, "Y.csv")
con <- file(y_path, "w")
for (i in seq_len(nrow(Y))) {
  cat(paste0(sprintf("%.17g", Y[i, ]), collapse = ","), "\n", file = con)
}
close(con)

dat <- data.frame(
  trait = factor(rep(c("a", "b", "c"), times = n), levels = c("a", "b", "c")),
  site = factor(rep(seq_len(n), each = p)),
  value = as.vector(Y),
  stringsAsFactors = FALSE
)
pri <- data.frame(coefficient = "traitb", mean = 1, sd = 0.35,
                  stringsAsFactors = FALSE)
fit <- gllvmTMB(
  value ~ 0 + trait,
  data = dat,
  trait = "trait",
  unit = "site",
  family = gaussian(),
  REML = FALSE,
  control = gllvmTMBcontrol(
    fixed_effect_priors = pri,
    se = FALSE,
    n_init = 1L,
    svd_start = FALSE,
    laplace_auto_refit = FALSE
  )
)

coef_df <- data.frame(
  name = names(stats::coef(fit)),
  value = as.numeric(stats::coef(fit)),
  stringsAsFactors = FALSE
)
write_csv(file.path(dir, "coef.csv"), coef_df)
par <- fit$opt$par
write_csv(file.path(dir, "parameters.csv"), data.frame(
  name = names(par), value = as.numeric(par), stringsAsFactors = FALSE))
writeLines(sprintf("%.17g", as.numeric(stats::logLik(fit))),
           file.path(dir, "loglik.txt"))
writeLines(capture.output(str(fit$opt$par)), file.path(dir, "par_str.txt"))
if (!"log_sigma_eps" %in% names(par) || sum(names(par) == "log_sigma_eps") != 1L) {
  stop("expected exactly one log_sigma_eps parameter; see parameters.csv")
}
sigma_hat <- exp(unname(par[["log_sigma_eps"]]))
writeLines(sprintf("%.17g", sigma_hat), file.path(dir, "sigma.txt"))
writeLines(sprintf("%d", as.integer(fit$opt$convergence)),
           file.path(dir, "convergence.txt"))
cat("gllvmTMB", as.character(utils::packageVersion("gllvmTMB")),
    "R", paste(R.version$major, R.version$minor, sep = "."), "\n")
cat("logLik", as.numeric(stats::logLik(fit)), "\n")
cat("coef", paste(names(stats::coef(fit)), as.numeric(stats::coef(fit)), sep = "="), "\n")
cat("par", paste(names(par), sprintf("%.8g", as.numeric(par)), sep = "="), "\n")
