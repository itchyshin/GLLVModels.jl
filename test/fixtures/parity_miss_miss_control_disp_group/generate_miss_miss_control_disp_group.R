# Per-trait dispersion fixtures for fit_gllvm_mi(disp_group = :species).
# Numeric outputs only. No gllvmTMB source is copied.
#
#   OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
#     Rscript test/fixtures/parity_miss_miss_control_disp_group/generate_miss_miss_control_disp_group.R
#
# gllvmTMB estimates one log-dispersion per trait. These cells are the
# mi(x) models deferred on GLLVModels.jl#1671.

lib <- path.expand("~/R/library")
if (dir.exists(lib)) {
  .libPaths(c(lib, .libPaths()))
}
if (!requireNamespace("gllvmTMB", quietly = TRUE)) {
  stop("gllvmTMB is not installed.")
}

Sys.setenv(OPENBLAS_NUM_THREADS = "1", OMP_NUM_THREADS = "1")
options(digits = 17)
library(gllvmTMB)
TMB::openmp(1)

out_dir <- Sys.getenv(
  "DISP_GROUP_FIXTURE_DIR",
  unset = "test/fixtures/parity_miss_miss_control_disp_group"
)
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

n <- 60L
p <- 3L
trait_names <- c("t1", "t2", "t3")
miss_at <- c(4L, 11L, 18L, 27L, 36L, 45L, 52L, 58L)

long_frame <- function(Y, x) {
  data.frame(
    site = factor(
      rep(sprintf("s%02d", seq_len(n)), p),
      levels = sprintf("s%02d", seq_len(n))
    ),
    trait = factor(rep(trait_names, each = n), levels = trait_names),
    value = as.vector(Y),
    x = rep(x, p),
    check.names = FALSE
  )
}

write_data <- function(tag, Y, x) {
  dat <- data.frame(Y, x = x, check.names = FALSE)
  names(dat) <- c(trait_names, "x")
  write.csv(dat, file.path(out_dir, paste0(tag, "_data.csv")), row.names = FALSE)
}

fit_mi <- function(data, family) {
  gllvmTMB(
    value ~ 0 + trait + mi(x) + latent(0 + trait | site, d = 1, unique = FALSE),
    data = data,
    family = family,
    unit = "site",
    missing = miss_control(predictor = "model"),
    impute = list(x = impute_model(x ~ 1)),
    control = gllvmTMBcontrol(se = FALSE)
  )
}

dump_fit <- function(fit, path, log_phi, phi_report) {
  fit <- standard_errors(fit)
  stopifnot(identical(fit$opt$convergence, 0L))
  stopifnot(isTRUE(fit$sd_report$pdHess))
  sm <- summary(fit$sd_report, "fixed")
  rn <- rownames(sm)
  stopifnot(all(rn[1:4] == "b_fix"))
  stopifnot(rn[5] == "beta_mi", rn[6] == "log_sigma_mi")
  stopifnot(all(rn[7:9] == "theta_rr_B"))
  stopifnot(all(rn[10:12] == log_phi))
  b <- coef(fit)
  stopifnot(identical(names(b), c("traitt1", "traitt2", "traitt3", "x")))
  phi <- as.numeric(fit$report[[phi_report]])
  stopifnot(length(phi) == 3L)
  sr <- summary(fit$sd_report, "report")
  stopifnot("sigma_mi" %in% rownames(sr))
  sigma_hat <- as.numeric(sr["sigma_mi", "Estimate"])
  sigma_se <- as.numeric(sr["sigma_mi", "Std. Error"])
  est <- data.frame(
    component = c(
      rep("coef", 4L),
      "beta_mi",
      "log_sigma_mi",
      "sigma_mi",
      rep("loading", 3L),
      rep("log_phi", 3L),
      rep("phi", 3L),
      "logLik"
    ),
    name = c(
      names(b),
      "(Intercept)",
      "log_sigma_mi",
      "sigma_mi",
      paste0("L", 1:3),
      paste0("phi.t", 1:3),
      paste0("phi.t", 1:3),
      "logLik"
    ),
    estimate = c(
      as.numeric(b),
      sm[5, "Estimate"],
      sm[6, "Estimate"],
      sigma_hat,
      sm[7:9, "Estimate"],
      sm[10:12, "Estimate"],
      phi,
      as.numeric(logLik(fit))
    ),
    std_error = c(
      sm[1:4, "Std. Error"],
      sm[5, "Std. Error"],
      sm[6, "Std. Error"],
      sigma_se,
      sm[7:9, "Std. Error"],
      sm[10:12, "Std. Error"],
      sm[10:12, "Std. Error"] * phi,
      NA_real_
    ),
    stringsAsFactors = FALSE
  )
  write.csv(est, path, row.names = FALSE)
  est
}

one_family <- function(seed, tag, family, log_phi, phi_report, draw) {
  set.seed(seed)
  x <- rnorm(n, 0, 0.8)
  z <- rnorm(n)
  eta <- cbind(
    0.15 + 0.50 * x + 0.55 * z,
    -0.25 + 0.50 * x - 0.40 * z,
    0.35 + 0.50 * x + 0.30 * z
  )
  Y <- draw(eta)
  x[miss_at] <- NA_real_
  write_data(tag, Y, x)
  fit <- fit_mi(long_frame(Y, x), family)
  dump_fit(fit, file.path(out_dir, paste0(tag, "_r_estimates.csv")), log_phi, phi_report)
  cat(tag, "logLik", as.numeric(logLik(fit)), "phi", as.numeric(fit$report[[phi_report]]), "\n")
}

one_family(
  1701L, "nb2", nbinom2(), "log_phi_nbinom2", "phi_nbinom2",
  function(eta) {
    phi <- c(1.5, 2.4, 3.2)
    Y <- matrix(0, n, p)
    for (t in 1:p) {
      Y[, t] <- rnbinom(n, size = phi[t], mu = exp(eta[, t]))
    }
    Y
  }
)

one_family(
  1702L, "gamma", Gamma(link = "log"), "log_phi_gamma", "phi_gamma",
  function(eta) {
    phi <- c(2.0, 3.5, 5.0)
    Y <- matrix(0, n, p)
    for (t in 1:p) {
      mu <- exp(eta[, t])
      Y[, t] <- rgamma(n, shape = phi[t], scale = mu / phi[t])
    }
    Y
  }
)

one_family(
  1703L, "beta", Beta(link = "logit"), "log_phi_beta", "phi_beta",
  function(eta) {
    phi <- c(8, 12, 16)
    Y <- matrix(0, n, p)
    for (t in 1:p) {
      mu <- plogis(eta[, t])
      Y[, t] <- rbeta(n, mu * phi[t], (1 - mu) * phi[t])
    }
    Y
  }
)

cat("wrote", out_dir, "\n")
