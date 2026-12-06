# Gaussian mi() fixture for scorecard row miss_miss_control.
# Writes data and gllvmTMB point estimates. Numeric outputs only.
#
#   OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
#     Rscript test/fixtures/parity_miss_miss_control/generate_miss_miss_control.R
#
# Requires gllvmTMB at the SHA recorded in PROVENANCE.md (GitHub main when
# this fixture was generated).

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

set.seed(1205)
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
## Eight fixed sites, not a second random draw, so the mask is part of the script.
miss <- c(3L, 7L, 11L, 18L, 22L, 29L, 33L, 37L)
x[miss] <- NA_real_

site <- factor(rep(sprintf("s%02d", seq_len(n)), p),
               levels = sprintf("s%02d", seq_len(n)))
long <- data.frame(
  site = site,
  trait = factor(rep(trait_names, each = n), levels = trait_names),
  value = as.vector(Y),
  x = rep(x, p),
  z = rep(z, p)
)

fit <- gllvmTMB(
  value ~ 0 + trait + mi(x) + latent(0 + trait | site, d = 1, unique = FALSE),
  data = long,
  family = gaussian(),
  unit = "site",
  missing = miss_control(predictor = "model"),
  impute = list(x = impute_model(x ~ z))
)

par <- fit$tmb_obj$env$parList(fit$opt$par)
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

write.csv(est, file.path(out_dir, "r_estimates.csv"), row.names = FALSE)
write.csv(as.data.frame(Y), file.path(out_dir, "y_sites.csv"), row.names = FALSE)
write.csv(data.frame(x = x, z = z), file.path(out_dir, "xz.csv"), row.names = FALSE)

sha <- tryCatch(
  system("git -C /tmp/gllvmTMB rev-parse HEAD", intern = TRUE),
  error = function(e) "79f276a56ed3c2c48fadc38c96e6e0feb514a668"
)
prov <- c(
  "PROVENANCE",
  "",
  "Generated data and numeric outputs only. No gllvmTMB source is copied.",
  "",
  paste0("- R: ", R.version.string),
  paste0("- gllvmTMB: ", as.character(packageVersion("gllvmTMB")),
         " git ", sha),
  "- TMB: openmp(1) before the fit; OPENBLAS_NUM_THREADS=1; OMP_NUM_THREADS=1",
  "- Command: Rscript test/fixtures/parity_miss_miss_control/generate_miss_miss_control.R",
  "- Seed: 1205",
  "- n = 40 sites, p = 3 traits (t1, t2, t3), K = 1, unique = FALSE",
  "- Missing x sites (1-based): 3, 7, 11, 18, 22, 29, 33, 37",
  "- Formula: value ~ 0 + trait + mi(x) + latent(0 + trait | site, d = 1, unique = FALSE)",
  "- unit = \"site\"",
  "- missing = miss_control(predictor = \"model\")",
  "- impute = list(x = impute_model(x ~ z)), family = gaussian()",
  "- Truth used only to simulate: a = (-0.4, 0.3, 0.8), b_x = 0.7,",
  "  mu_x = 0.2, gamma_z = -0.5, sigma_x = 0.8, sigma_eps = 0.45,",
  "  lambda = (0.9, -0.4, 0.6). The pin compares fitted values, not the truth.",
  ""
)
writeLines(prov, file.path(out_dir, "PROVENANCE.md"))

cat("logLik", as.numeric(logLik(fit)), "\n")
print(est)
cat("FIXTURE_OK\n")
