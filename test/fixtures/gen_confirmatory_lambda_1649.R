## Regenerates confirmatory_lambda_1649.json and confirmatory_lambda_1649_Y.csv.
## NOT run by CI. Provenance for the numeric pin of confirmatory_lambda /
## suggest_lambda_constraint against a constrained Gaussian gllvmTMB fit.
##
## Run from the repo root, with gllvmTMB installed (this file records the
## commit it was generated against):
##   OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
##     Rscript test/fixtures/gen_confirmatory_lambda_1649.R
##
## Model: value ~ 0 + trait + latent(0 + trait | unit, d = 2, unique = FALSE),
## family = gaussian(), REML = FALSE (exact Gaussian marginal ML, the same
## objective as fit_gaussian_gllvm). Species alternate groups A and B so that
## no diagonal loading is pinned at 0:
##   A loads on axis 1 only, B on axis 2 only
##   (confirmatory_lambda, anchors left at the default NA / no +1).
## Julia fits the trait-mean-centred matrix. With one complete row per unit
## the trait-mean MLE is the sample mean, so the centred zero-mean likelihood
## matches this fit's logLik (intercepts profile out).
##
## PROVENANCE: seed 1649, n = 80 units, p = 6 traits, residual sd 0.5,
## Lambda rows (A1, B1, A2, B2, A3, B3) =
##   0.9 0 / 0 0.8 / 0.7 0 / 0 0.6 / 0.5 0 / 0 0.4,
## intercepts c(0.2, -0.1, 0.4, 0, -0.3, 0.15). Scores and noise are rnorm.
## nlminb rel.tol = x.tol = sing.tol = 1e-12. TMB::openmp(1) before the fit.

local({
  args <- commandArgs(trailingOnly = FALSE)
  file_arg <- grep("^--file=", args, value = TRUE)
  script <- if (length(file_arg)) {
    normalizePath(sub("^--file=", "", file_arg[1]))
  } else {
    normalizePath("test/fixtures/gen_confirmatory_lambda_1649.R")
  }
  root <- normalizePath(file.path(dirname(script), "..", ".."))
  setwd(root)
})

Sys.setenv(OPENBLAS_NUM_THREADS = "1", OMP_NUM_THREADS = "1")
suppressPackageStartupMessages(library(gllvmTMB))
suppressPackageStartupMessages(library(jsonlite))
TMB::openmp(1L)

sha <- tryCatch(
  system2("git", c("-C", "/tmp/gllvmTMB", "rev-parse", "HEAD"), stdout = TRUE),
  error = function(e) NA_character_
)
if (length(sha) != 1L || !nzchar(sha)) sha <- "unknown"

set.seed(1649)
n <- 80L
species <- c("A1", "B1", "A2", "B2", "A3", "B3")
group <- c("A", "B", "A", "B", "A", "B")
p <- length(species)
Lambda <- rbind(
  c(0.9, 0.0),
  c(0.0, 0.8),
  c(0.7, 0.0),
  c(0.0, 0.6),
  c(0.5, 0.0),
  c(0.0, 0.4)
)
beta <- c(0.2, -0.1, 0.4, 0.0, -0.3, 0.15)
scores <- matrix(rnorm(n * 2L), n, 2L)
eps <- matrix(rnorm(n * p, sd = 0.5), n, p)
Y <- matrix(beta, n, p, byrow = TRUE) + scores %*% t(Lambda) + eps

df <- data.frame(
  unit = factor(rep(seq_len(n), p), levels = seq_len(n)),
  trait = factor(rep(species, each = n), levels = species),
  value = as.vector(Y)
)
stopifnot(nrow(df) == n * p)

form <- value ~ 0 + trait + latent(0 + trait | unit, d = 2, unique = FALSE)
M <- confirmatory_lambda(
  species = species, group = group, d = 2L,
  loads_on = list(A = 1L, B = 2L)
)
stopifnot(identical(rownames(M), species), ncol(M) == 2L)

sug <- list(
  lower_triangular = suggest_lambda_constraint(
    form, data = df, unit = "unit", convention = "lower_triangular"),
  pin_top_one = suggest_lambda_constraint(
    form, data = df, unit = "unit", convention = "pin_top_one"),
  none = suggest_lambda_constraint(
    form, data = df, unit = "unit", convention = "none")
)

ctl <- gllvmTMBcontrol(
  n_init = 1L,
  init_jitter = 0,
  optArgs = list(control = list(
    rel.tol = 1e-12, sing.tol = 1e-12, x.tol = 1e-12,
    eval.max = 2000L, iter.max = 1500L
  ))
)
fit <- gllvmTMB(
  form, data = df, trait = "trait", unit = "unit",
  family = gaussian(), REML = FALSE,
  lambda_constraint = list(unit = M),
  control = ctl, silent = TRUE
)
stopifnot(fit$opt$convergence == 0L, isTRUE(fit$sd_report$pdHess))
grad_max <- max(abs(fit$tmb_obj$gr(fit$opt$par)))

ci <- loading_ci(fit, level = "unit", method = "wald", loading_scale = "raw")
stopifnot(nrow(ci) == p * 2L, all(ci$pd_hessian), all(ci$ci_status == "ok"))
## column-major: trait varies fastest, then axis. Matches as.numeric(Lambda).
Lam <- matrix(ci$estimate, p, 2L)
se <- matrix(ci$se, p, 2L)
pinned <- matrix(ci$pinned, p, 2L)
sigma_eps <- as.numeric(fit$report$sigma_eps)
loglik <- as.numeric(logLik(fit))
stopifnot(is.finite(loglik), is.finite(sigma_eps), sigma_eps > 0)

mat_json <- function(m) {
  ## One JSON array per row. NA -> null so free cells stay distinct from 0.
  lapply(seq_len(nrow(m)), function(i) {
    lapply(seq_len(ncol(m)), function(j) {
      z <- m[i, j]
      if (is.na(z)) NULL else as.numeric(z)
    })
  })
}

sug_json <- function(s) {
  list(
    convention = unname(s$convention),
    d = unname(s$d),
    n_pins = unname(s$n_pins),
    note = unname(s$note),
    constraint = mat_json(s$constraint)
  )
}

payload <- list(
  provenance = list(
    generator = "test/fixtures/gen_confirmatory_lambda_1649.R",
    seed = 1649L,
    n = n,
    p = p,
    residual_sd = 0.5,
    gllvmtmb_commit = unname(sha),
    gllvmtmb_version = as.character(packageVersion("gllvmTMB")),
    r_version = R.version.string,
    tmb_version = as.character(packageVersion("TMB")),
    openmp = 1L,
    formula = "value ~ 0 + trait + latent(0 + trait | unit, d = 2, unique = FALSE)",
    family = "gaussian",
    REML = FALSE,
    integration = "gaussian marginal ML (TMB Laplace of a linear Gaussian latent model)",
    nlminb = "rel.tol = x.tol = sing.tol = 1e-12, n_init = 1, init_jitter = 0",
    command = "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 Rscript test/fixtures/gen_confirmatory_lambda_1649.R"
  ),
  species = species,
  group = group,
  loads_on = list(A = 1L, B = 2L),
  converged = TRUE,
  pd_hessian = TRUE,
  gradient_max = grad_max,
  loglik = loglik,
  sigma_eps = sigma_eps,
  lambda = mat_json(Lam),
  se = mat_json(se),
  pinned = lapply(seq_len(nrow(pinned)), function(i) as.logical(pinned[i, ])),
  constraint = mat_json(M),
  suggest = lapply(sug, sug_json)
)

json_path <- "test/fixtures/confirmatory_lambda_1649.json"
writeLines(
  jsonlite::toJSON(payload, pretty = TRUE, digits = 17, auto_unbox = TRUE, null = "null"),
  json_path
)

y_path <- "test/fixtures/confirmatory_lambda_1649_Y.csv"
## Traits x sites, full precision, no header. Row order is species.
con <- file(y_path, "w")
Yt <- t(Y)
for (i in seq_len(nrow(Yt))) {
  writeLines(paste(sprintf("%.17g", Yt[i, ]), collapse = ","), con)
}
close(con)

cat(sprintf(
  "wrote %s and %s\nloglik=%.17g sigma_eps=%.17g grad_max=%.3e pdHess=%s conv=%s\n",
  json_path, y_path, loglik, sigma_eps, grad_max,
  fit$sd_report$pdHess, fit$opt$convergence
))
cat("constraint:\n")
print(M)
cat("Lambda:\n")
print(round(Lam, 6))
cat("suggest n_pins:\n")
print(vapply(sug, function(s) s$n_pins, integer(1)))
