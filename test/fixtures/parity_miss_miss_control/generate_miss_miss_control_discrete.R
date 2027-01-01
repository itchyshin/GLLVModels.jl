# Discrete-response mi() fixtures for scorecard row miss_miss_control.
# Writes data and gllvmTMB point estimates. Numeric outputs only.
#
#   OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
#     Rscript test/fixtures/parity_miss_miss_control/generate_miss_miss_control_discrete.R
#
# Requires gllvmTMB at the SHA recorded in PROVENANCE_discrete.md
# (GitHub main when this fixture was generated).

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

fit_mi <- function(formula, data, family, impute) {
  gllvmTMB(
    formula,
    data = data,
    family = family,
    unit = "site",
    missing = miss_control(predictor = "model"),
    impute = impute,
    control = gllvmTMBcontrol(se = FALSE)
  )
}

dump_fit <- function(fit, path) {
  par <- fit$tmb_obj$env$parList(fit$opt$par)
  stopifnot(identical(fit$opt$convergence, 0L))
  b <- coef(fit)
  stopifnot(identical(names(b), c("traitt1", "traitt2", "traitt3", "x")))
  beta_mi <- as.numeric(par$beta_mi)
  stopifnot(length(beta_mi) == 1L, length(par$theta_rr_B) == 3L)
  lam <- as.numeric(par$theta_rr_B)
  est <- data.frame(
    component = c(
      rep("coef", length(b)),
      "beta_mi",
      "sigma_mi",
      rep("loading", length(lam)),
      "logLik"
    ),
    name = c(
      names(b),
      "(Intercept)",
      "sigma_mi",
      paste0("L", seq_along(lam)),
      "logLik"
    ),
    value = c(
      as.numeric(b),
      beta_mi,
      as.numeric(fit$report$sigma_mi),
      lam,
      as.numeric(logLik(fit))
    ),
    stringsAsFactors = FALSE
  )
  write.csv(est, path, row.names = FALSE)
  est
}

long_frame <- function(Y, x) {
  n <- nrow(Y)
  p <- ncol(Y)
  data.frame(
    site = factor(
      rep(sprintf("s%02d", seq_len(n)), p),
      levels = sprintf("s%02d", seq_len(n))
    ),
    trait = factor(rep(trait_names, each = n), levels = trait_names),
    x = rep(x, p),
    check.names = FALSE
  )
}

## Poisson response, Gaussian intercept-only predictor model. Seed 1206.
set.seed(1206)
n <- 40L
p <- 3L
beta <- c(-0.2, 0.4, 0.1)
b_x <- 0.55
mu_x <- 0.15
sigma_x <- 0.7
lambda <- c(0.8, -0.55, 0.6)
x <- mu_x + sigma_x * rnorm(n)
eta <- rnorm(n)
lin <- matrix(NA_real_, n, p)
for (s in seq_len(n)) {
  lin[s, ] <- beta + b_x * x[s] + lambda * eta[s]
}
Y <- matrix(rpois(n * p, lambda = as.vector(exp(lin))), n, p)
colnames(Y) <- trait_names
miss_pois <- c(3L, 7L, 11L, 18L, 22L, 29L, 33L, 37L)
x[miss_pois] <- NA_real_
long_p <- long_frame(Y, x)
long_p$value <- as.vector(Y)
fit_p <- fit_mi(
  value ~ 0 + trait + mi(x) + latent(0 + trait | site, d = 1, unique = FALSE),
  long_p,
  poisson(),
  list(x = impute_model(x ~ 1))
)
est_p <- dump_fit(fit_p, file.path(out_dir, "pois_r_estimates.csv"))
write.csv(as.data.frame(Y), file.path(out_dir, "pois_y.csv"), row.names = FALSE)
write.csv(data.frame(x = x), file.path(out_dir, "pois_x.csv"), row.names = FALSE)

## Binomial response, 8 trials, Gaussian intercept-only predictor model. Seed 1207.
set.seed(1207)
n <- 40L
p <- 3L
Ntri <- 8L
beta_b <- c(0.2, -0.3, 0.15)
b_x_b <- 0.6
mu_x_b <- 0.1
sigma_x_b <- 0.55
lambda_b <- c(0.4, -0.25, 0.2)
x_b <- mu_x_b + sigma_x_b * rnorm(n)
eta_b <- rnorm(n)
lin_b <- matrix(NA_real_, n, p)
for (s in seq_len(n)) {
  lin_b[s, ] <- beta_b + b_x_b * x_b[s] + lambda_b * eta_b[s]
}
succ <- matrix(rbinom(n * p, Ntri, as.vector(plogis(lin_b))), n, p)
fail <- Ntri - succ
colnames(succ) <- trait_names
miss_bin <- c(4L, 9L, 14L, 19L, 24L, 31L, 36L)
x_b[miss_bin] <- NA_real_
long_b <- long_frame(succ, x_b)
long_b$success <- as.vector(succ)
long_b$failure <- as.vector(fail)
fit_b <- fit_mi(
  cbind(success, failure) ~ 0 + trait + mi(x) +
    latent(0 + trait | site, d = 1, unique = FALSE),
  long_b,
  binomial(),
  list(x = impute_model(x ~ 1))
)
est_b <- dump_fit(fit_b, file.path(out_dir, "binom_r_estimates.csv"))
write.csv(as.data.frame(succ), file.path(out_dir, "binom_y.csv"), row.names = FALSE)
write.csv(data.frame(x = x_b, N = Ntri), file.path(out_dir, "binom_x.csv"), row.names = FALSE)

sha <- tryCatch(
  system("git -C /tmp/gllvmTMB rev-parse HEAD", intern = TRUE),
  error = function(e) NA_character_
)
if (length(sha) != 1L || is.na(sha)) {
  sha <- "79f276a56ed3c2c48fadc38c96e6e0feb514a668"
}
prov <- c(
  "PROVENANCE",
  "",
  "Generated data and numeric outputs only. No gllvmTMB source is copied.",
  "",
  paste0("- R: ", R.version.string),
  paste0("- gllvmTMB: ", as.character(packageVersion("gllvmTMB")),
         " git ", sha),
  "- TMB: openmp(1) before either fit; OPENBLAS_NUM_THREADS=1; OMP_NUM_THREADS=1",
  "- control: gllvmTMBcontrol(se = FALSE). Point estimates only; standard errors were not requested.",
  "- Command: Rscript test/fixtures/parity_miss_miss_control/generate_miss_miss_control_discrete.R",
  "- Poisson seed 1206. n = 40 sites, p = 3 traits (t1, t2, t3), K = 1, unique = FALSE, family = poisson().",
  "- Poisson missing x sites (1-based): 3, 7, 11, 18, 22, 29, 33, 37",
  "- Poisson formula: value ~ 0 + trait + mi(x) + latent(0 + trait | site, d = 1, unique = FALSE)",
  "- Poisson impute: list(x = impute_model(x ~ 1)); missing = miss_control(predictor = \"model\"); unit = \"site\"",
  "- Poisson truth used only to simulate: beta = (-0.2, 0.4, 0.1), b_x = 0.55,",
  "  mu_x = 0.15, sigma_x = 0.7, lambda = (0.8, -0.55, 0.6).",
  "- Binomial seed 1207. n = 40, p = 3, K = 1, unique = FALSE, family = binomial(), 8 trials.",
  "- Binomial missing x sites (1-based): 4, 9, 14, 19, 24, 31, 36",
  "- Binomial formula: cbind(success, failure) ~ 0 + trait + mi(x) + latent(0 + trait | site, d = 1, unique = FALSE)",
  "- Binomial impute: list(x = impute_model(x ~ 1)); missing = miss_control(predictor = \"model\"); unit = \"site\"",
  "- Binomial truth used only to simulate: beta = (0.2, -0.3, 0.15), b_x = 0.6,",
  "  mu_x = 0.1, sigma_x = 0.55, lambda = (0.4, -0.25, 0.2), trials = 8.",
  "- The pin compares fitted values, not the simulation truth.",
  "- sigma_eps is not a parameter of these families and is not written.",
  ""
)
writeLines(prov, file.path(out_dir, "PROVENANCE_discrete.md"))

cat("poisson logLik", as.numeric(logLik(fit_p)), "\n")
print(est_p)
cat("binomial logLik", as.numeric(logLik(fit_b)), "\n")
print(est_b)
cat("FIXTURE_OK\n")
