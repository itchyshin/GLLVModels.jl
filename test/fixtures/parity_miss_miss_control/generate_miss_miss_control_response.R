# Missing-response mi() fixtures for scorecard row miss_miss_control.
# Gaussian response, Gaussian predictor model with a covariate (x ~ z), some
# response cells set to NA on top of the missing predictor values.
# Writes data and gllvmTMB point estimates. Numeric outputs only.
#
#   OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
#     Rscript test/fixtures/parity_miss_miss_control/generate_miss_miss_control_response.R
#
# MISS_CONTROL_SEED overrides the default seed (1401) for exploration only;
# the committed fixtures use the default seed.
# Requires gllvmTMB at the SHA recorded in PROVENANCE_response.md.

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
seed <- as.integer(Sys.getenv("MISS_CONTROL_SEED", unset = "1401"))

set.seed(seed)
n <- 40L
p <- 3L
trait_names <- c("t1", "t2", "t3")
a <- c(-0.4, 0.3, 0.8)
b_x <- 0.7
mu_x <- 0.2
gamma_z <- -0.5
sigma_x <- 0.8
sigma_eps <- 0.45
lambda <- c(0.9, -0.4, 0.6)
z <- rnorm(n)
x <- mu_x + gamma_z * z + sigma_x * rnorm(n)
eta <- rnorm(n)
Y <- matrix(NA_real_, n, p)
colnames(Y) <- trait_names
for (s in seq_len(n)) {
  Y[s, ] <- a + b_x * x[s] + lambda * eta[s] + rnorm(p, sd = sigma_eps)
}
## Fixed masks, so the pattern is part of the script (not a second random draw).
miss_x <- c(3L, 7L, 11L, 18L, 22L, 29L, 33L, 37L)
x[miss_x] <- NA_real_
## Response cells (site, trait). Site 7 has x and one response missing; site 15 has
## every response missing and x observed.
miss_y <- rbind(
  c(2L, 1L), c(5L, 3L), c(7L, 2L), c(9L, 1L), c(12L, 2L),
  c(15L, 1L), c(15L, 2L), c(15L, 3L),
  c(20L, 3L), c(26L, 1L), c(31L, 2L), c(36L, 3L)
)
Y[miss_y] <- NA_real_

long <- data.frame(
  site = factor(rep(sprintf("s%02d", seq_len(n)), p),
                levels = sprintf("s%02d", seq_len(n))),
  trait = factor(rep(trait_names, each = n), levels = trait_names),
  value = as.vector(Y),
  x = rep(x, p),
  z = rep(z, p)
)

fit_mi <- function(response) {
  gllvmTMB(
    value ~ 0 + trait + mi(x) + latent(0 + trait | site, d = 1, unique = FALSE),
    data = long,
    family = gaussian(),
    unit = "site",
    missing = miss_control(response = response, predictor = "model"),
    impute = list(x = impute_model(x ~ z)),
    control = gllvmTMBcontrol(se = FALSE)
  )
}

dump_fit <- function(fit, path) {
  par <- fit$tmb_obj$env$parList(fit$opt$par)
  stopifnot(identical(fit$opt$convergence, 0L))
  b <- coef(fit)
  stopifnot(identical(names(b), c("traitt1", "traitt2", "traitt3", "x")))
  beta_mi <- as.numeric(par$beta_mi)
  stopifnot(length(beta_mi) == 2L, length(par$theta_rr_B) == 3L)
  lam <- as.numeric(par$theta_rr_B)
  est <- data.frame(
    component = c(
      rep("coef", length(b)),
      "beta_mi", "beta_mi",
      "sigma_mi", "sigma_eps",
      rep("loading", length(lam)),
      "logLik"
    ),
    name = c(
      names(b),
      "(Intercept)", "z",
      "sigma_mi", "sigma_eps",
      paste0("L", seq_along(lam)),
      "logLik"
    ),
    value = c(
      as.numeric(b),
      beta_mi,
      as.numeric(fit$report$sigma_mi),
      as.numeric(fit$report$sigma_eps),
      lam,
      as.numeric(logLik(fit))
    ),
    stringsAsFactors = FALSE
  )
  write.csv(est, path, row.names = FALSE)
  est
}

fit_drop <- fit_mi("drop")
est_drop <- dump_fit(fit_drop, file.path(out_dir, "resp_drop_r_estimates.csv"))
fit_incl <- fit_mi("include")
est_incl <- dump_fit(fit_incl, file.path(out_dir, "resp_include_r_estimates.csv"))

write.csv(as.data.frame(Y), file.path(out_dir, "resp_y_sites.csv"), row.names = FALSE)
write.csv(data.frame(x = x, z = z), file.path(out_dir, "resp_xz.csv"), row.names = FALSE)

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
  "- TMB: openmp(1) before the fits; OPENBLAS_NUM_THREADS=1; OMP_NUM_THREADS=1",
  "- control: gllvmTMBcontrol(se = FALSE). Point estimates only.",
  "- Command: Rscript test/fixtures/parity_miss_miss_control/generate_miss_miss_control_response.R",
  paste0("- Seed: ", seed),
  "- n = 40 sites, p = 3 traits (t1, t2, t3), K = 1, unique = FALSE, family = gaussian()",
  "- Missing x sites (1-based): 3, 7, 11, 18, 22, 29, 33, 37",
  "- Missing response cells (site, trait): (2,1) (5,3) (7,2) (9,1) (12,2) (15,1) (15,2) (15,3)",
  "  (20,3) (26,1) (31,2) (36,3). Site 15 has no observed response and an observed x.",
  "- Formula: value ~ 0 + trait + mi(x) + latent(0 + trait | site, d = 1, unique = FALSE)",
  "- unit = \"site\"; impute = list(x = impute_model(x ~ z))",
  "- Two fits on the same data: missing = miss_control(response = \"drop\", predictor = \"model\")",
  "  (resp_drop_r_estimates.csv) and response = \"include\" (resp_include_r_estimates.csv).",
  "- Truth used only to simulate: a = (-0.4, 0.3, 0.8), b_x = 0.7,",
  "  mu_x = 0.2, gamma_z = -0.5, sigma_x = 0.8, sigma_eps = 0.45,",
  "  lambda = (0.9, -0.4, 0.6). The pin compares fitted values, not the truth.",
  ""
)
writeLines(prov, file.path(out_dir, "PROVENANCE_response.md"))

cat("drop    logLik", as.numeric(logLik(fit_drop)), "\n")
print(est_drop)
cat("include logLik", as.numeric(logLik(fit_incl)), "\n")
print(est_incl)
cat("FIXTURE_OK\n")
