# Per-trait NB2, Gamma and Beta missing-response fixtures for miss_miss_control.
# Numeric outputs only. No gllvmTMB source is copied.
#
#   OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
#     Rscript test/fixtures/parity_miss_miss_control/generate_miss_miss_control_disp.R
#
# Requires gllvmTMB 0.9.1 at the SHA recorded in PROVENANCE_disp.md.

lib <- path.expand("~/R/library")
if (dir.exists(lib)) {
  .libPaths(c(lib, .libPaths()))
}
if (!requireNamespace("gllvmTMB", quietly = TRUE)) {
  stop("gllvmTMB is not installed.")
}

Sys.setenv(OPENBLAS_NUM_THREADS = "1", OMP_NUM_THREADS = "1")
library(gllvmTMB)
TMB::openmp(1)

out_dir <- Sys.getenv(
  "MISS_CONTROL_FIXTURE_DIR",
  unset = "test/fixtures/parity_miss_miss_control"
)
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

trait_names <- c("t1", "t2", "t3")
n <- 40L
p <- 3L
# Partial missing cells (site, trait), 1-based, plus every trait at site 15.
partial <- rbind(
  c(4L, 1L), c(9L, 2L), c(14L, 3L), c(20L, 1L),
  c(25L, 2L), c(28L, 3L), c(33L, 1L), c(36L, 2L)
)
empty_site <- 15L

apply_missing <- function(Y) {
  Y[partial] <- NA
  Y[empty_site, ] <- NA
  Y
}

long_frame <- function(Y) {
  data.frame(
    site = factor(
      rep(sprintf("s%02d", seq_len(n)), p),
      levels = sprintf("s%02d", seq_len(n))
    ),
    trait = factor(rep(trait_names, each = n), levels = trait_names),
    value = as.vector(Y),
    check.names = FALSE
  )
}

dump_fit <- function(fit, path, phi_name) {
  par <- fit$tmb_obj$env$parList(fit$opt$par)
  stopifnot(isTRUE(fit$opt$convergence == 0))
  b <- coef(fit)
  stopifnot(identical(names(b), c("traitt1", "traitt2", "traitt3")))
  lam <- as.numeric(par$theta_rr_B)
  stopifnot(length(lam) == p)
  phi <- as.numeric(fit$report[[phi_name]])
  stopifnot(length(phi) == p, all(is.finite(phi)), all(phi > 0))
  est <- data.frame(
    component = c(
      rep("coef", length(b)),
      rep("phi", p),
      rep("loading", p),
      "logLik"
    ),
    name = c(
      names(b),
      paste0("phi.t", seq_len(p)),
      paste0("L", seq_len(p)),
      "logLik"
    ),
    value = c(as.numeric(b), phi, lam, as.numeric(logLik(fit))),
    stringsAsFactors = FALSE
  )
  write.csv(est, path, row.names = FALSE)
  est
}

fit_one <- function(data, family, response) {
  gllvmTMB(
    value ~ 0 + trait + latent(0 + trait | site, d = 1, unique = FALSE),
    data = data,
    family = family,
    unit = "site",
    missing = miss_control(response = response),
    control = gllvmTMBcontrol(se = FALSE)
  )
}

write_y <- function(Y, path) {
  out <- Y
  colnames(out) <- trait_names
  old <- getOption("digits")
  on.exit(options(digits = old), add = TRUE)
  options(digits = 17)
  write.csv(out, path, row.names = FALSE, na = "NA")
}

read_y <- function(path) {
  raw <- read.csv(path, check.names = FALSE)
  as.matrix(raw)
}

simulate_nb2 <- function() {
  set.seed(1501)
  beta <- c(0.2, -0.3, 0.5)
  lambda <- c(0.7, -0.4, 0.55)
  phi <- c(2.0, 1.5, 3.0)
  eta <- rnorm(n)
  Y <- matrix(NA_real_, n, p)
  for (s in seq_len(n)) {
    mu <- exp(beta + lambda * eta[s])
    Y[s, ] <- rnbinom(p, size = phi, mu = mu)
  }
  list(Y = apply_missing(Y), beta = beta, lambda = lambda, phi = phi)
}

simulate_gamma <- function() {
  set.seed(1502)
  beta <- c(0.1, 0.4, -0.2)
  lambda <- c(0.6, -0.45, 0.5)
  phi <- c(2.5, 1.8, 3.2)
  eta <- rnorm(n)
  Y <- matrix(NA_real_, n, p)
  for (s in seq_len(n)) {
    mu <- exp(beta + lambda * eta[s])
    Y[s, ] <- rgamma(p, shape = phi, scale = mu / phi)
  }
  list(Y = apply_missing(Y), beta = beta, lambda = lambda, phi = phi)
}

simulate_beta <- function() {
  set.seed(1503)
  beta <- c(-0.2, 0.3, 0.1)
  lambda <- c(0.5, -0.35, 0.4)
  phi <- c(8, 6, 12)
  eta <- rnorm(n)
  Y <- matrix(NA_real_, n, p)
  for (s in seq_len(n)) {
    mu <- plogis(beta + lambda * eta[s])
    Y[s, ] <- rbeta(p, shape1 = mu * phi, shape2 = (1 - mu) * phi)
  }
  if (any(Y <= 0, na.rm = TRUE) || any(Y >= 1, na.rm = TRUE)) {
    stop("Beta draw hit 0 or 1; the generator does not redraw.")
  }
  list(Y = apply_missing(Y), beta = beta, lambda = lambda, phi = phi)
}

run_family <- function(tag, sim, family, phi_name) {
  path <- file.path(out_dir, paste0(tag, "_y_sites.csv"))
  write_y(sim$Y, path)
  # Fit the stored matrix, so R and Julia see the same rounded cells.
  Y <- read_y(path)
  long <- long_frame(Y)
  cat(tag, "include\n")
  fit_in <- fit_one(long, family, "include")
  dump_fit(fit_in, file.path(out_dir, paste0(tag, "_include_r_estimates.csv")), phi_name)
  cat(tag, "drop\n")
  fit_dr <- fit_one(long, family, "drop")
  dump_fit(fit_dr, file.path(out_dir, paste0(tag, "_drop_r_estimates.csv")), phi_name)
  cat(
    tag, "logLik include", as.numeric(logLik(fit_in)),
    "drop", as.numeric(logLik(fit_dr)), "\n"
  )
}

run_family("nb2", simulate_nb2(), nbinom2(), "phi_nbinom2")
run_family("gamma", simulate_gamma(), Gamma(link = "log"), "phi_gamma")
run_family("beta", simulate_beta(), Beta(link = "logit"), "phi_beta")

cat("gllvmTMB", as.character(packageVersion("gllvmTMB")), "\n")
cat("wrote fixtures under", out_dir, "\n")
