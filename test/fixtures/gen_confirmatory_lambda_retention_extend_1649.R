## Regenerates confirmatory_lambda_retention_extend_1649.json and the
## response CSV beside it. NOT run by CI.
##
## Repeated-measures Gaussian, unique = TRUE at both tiers:
##   value ~ 0 + trait
##     + latent(0 + trait | unit, d = 1, unique = TRUE)
##     + latent(0 + trait | site_species, d = 2, unique = TRUE)
## family = gaussian(), REML = FALSE.
##
## gllvmTMB auto-suppresses sigma_eps to about sd(y)/1000 because the
## within-unit diagonal is one level per observation. extract_Sigma(part =
## "total") at each tier is Lambda Lambda' + diag(sd^2) and does not add
## that stabiliser. The CSV is traits x observations, the orientation
## fit_twolevel_gaussian reads. individual[j] is the unit of column j.
##
##   OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
##     Rscript test/fixtures/gen_confirmatory_lambda_retention_extend_1649.R
##
## PROVENANCE: gllvmTMB 0.9.1 at the SHA recorded in the JSON.
## TMB::openmp(1) before any fit. Baseline fits use nlminb
## rel.tol = x.tol = sing.tol = 1e-8, n_init = 1, init_jitter = 0.
## The 1e-12 setting used for the unique = FALSE fixture reports nlminb
## false convergence (code 8) on this unique = TRUE model at the same
## log-likelihood; 1e-8 reports relative convergence. profile_retention
## refits use gllvmTMB's default control.

local({
  args <- commandArgs(trailingOnly = FALSE)
  file_arg <- grep("^--file=", args, value = TRUE)
  script <- if (length(file_arg)) {
    normalizePath(sub("^--file=", "", file_arg[1]))
  } else {
    normalizePath("test/fixtures/gen_confirmatory_lambda_retention_extend_1649.R")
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

mat_json <- function(m) {
  m <- as.matrix(m)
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

ctl <- gllvmTMBcontrol(
  n_init = 1L,
  init_jitter = 0,
  optArgs = list(control = list(
    rel.tol = 1e-8, sing.tol = 1e-8, x.tol = 1e-8,
    eval.max = 2000L, iter.max = 1500L
  ))
)

profile_lr <- function(fit, level) {
  n_traits <- as.integer(fit$n_traits)
  K <- if (identical(level, "unit")) as.integer(fit$d_B) else as.integer(fit$d_W)
  ll_full <- as.numeric(stats::logLik(fit))
  full_formula <- gllvmTMB:::.slc_refit_formula(fit)
  LR <- matrix(NA_real_, n_traits, K)
  n_tested <- 0L
  n_skipped <- 0L
  for (i in seq_len(n_traits)) {
    for (j in seq_len(K)) {
      if (j > i) next
      M_test <- matrix(NA_real_, n_traits, K)
      M_test[i, j] <- 0
      pins <- list()
      pins[[level]] <- M_test
      fit_test <- try(
        gllvmTMB(
          formula = full_formula,
          data = fit$data,
          family = fit$family_input,
          trait = fit$trait_col,
          unit = fit$unit_col,
          unit_obs = fit$unit_obs_col,
          lambda_constraint = pins,
          silent = TRUE
        ),
        silent = TRUE
      )
      if (
        inherits(fit_test, "try-error") ||
          isTRUE(fit_test$opt$convergence != 0L) ||
          (!is.null(fit_test$sd_report) && isTRUE(fit_test$sd_report$pdHess == FALSE))
      ) {
        n_skipped <- n_skipped + 1L
        next
      }
      LR[i, j] <- 2 * (ll_full - as.numeric(stats::logLik(fit_test)))
      n_tested <- n_tested + 1L
    }
  }
  list(lr = LR, n_tested = n_tested, n_skipped = n_skipped)
}

one_level <- function(fit, level, internal, seed) {
  K <- if (identical(level, "unit")) as.integer(fit$d_B) else as.integer(fit$d_W)
  p <- as.integer(fit$n_traits)
  varimax <- suggest_lambda_constraint(
    fit, convention = "varimax_threshold", level = level, threshold = 0.30)
  wald <- suggest_lambda_constraint(
    fit, convention = "wald_retention", level = level,
    threshold = 0.30, retention_prob = 0.90)
  sig <- extract_Sigma(fit, level = level, part = "total")
  if (K > 1L) {
    rot <- rotate_loadings(fit, level = level, method = "varimax")
    rho <- sweep(rot$Lambda, 1L, sqrt(diag(sig$Sigma)), "/")
    delta <- gllvmTMB:::.loading_delta_at_mle(
      fit, internal_level = internal, loading_scale = "standardized", T_mat = rot$T)
  } else {
    Lam <- getLoadings(fit, level = level, rotate = "none")
    rho <- sweep(Lam, 1L, sqrt(diag(sig$Sigma)), "/")
    delta <- gllvmTMB:::.loading_delta_at_mle(
      fit, internal_level = internal, loading_scale = "standardized", T_mat = NULL)
  }
  salience <- matrix(
    gllvmTMB:::.salience_prob_asym(as.numeric(delta$Lambda), as.numeric(delta$se), 0.30),
    nrow = p, ncol = K)
  set.seed(seed)
  profile <- suggest_lambda_constraint(
    fit, convention = "profile_retention", level = level, retention_prob = 0.90)
  set.seed(seed)
  prof <- profile_lr(fit, level)
  list(
    d = K,
    sigma_diag = as.numeric(diag(sig$Sigma)),
    lambda = mat_json(getLoadings(fit, level = level, rotate = "none")),
    varimax_rho = mat_json(rho),
    wald_rho = mat_json(delta$Lambda),
    wald_se = mat_json(delta$se),
    salience = mat_json(salience),
    profile_lr = mat_json(prof$lr),
    profile_n_tested = prof$n_tested,
    profile_n_skipped = prof$n_skipped,
    varimax_threshold = sug_json(varimax),
    wald_retention = sug_json(wald),
    profile_retention = sug_json(profile)
  )
}

set.seed(164911)
n_unit <- 16L
n_rep <- 6L
p <- 4L
n_obs <- n_unit * n_rep
species <- paste0("t", seq_len(p))
LB <- cbind(c(1.1, 0.8, -0.6, 0.4))
LW <- cbind(c(0.9, 0.2, -0.7, 0.5), c(0.1, 0.8, 0.3, -0.6))
sd_B <- c(0.35, 0.40, 0.30, 0.45)
sd_W <- c(0.50, 0.45, 0.55, 0.40)
individual <- rep(seq_len(n_unit), each = n_rep)
z_B <- rnorm(n_unit)
z_W <- matrix(rnorm(n_obs * 2L), n_obs, 2L)
e_B <- sapply(sd_B, function(s) rnorm(n_unit, sd = s))
e_W <- sapply(sd_W, function(s) rnorm(n_obs, sd = s))
Y_obs <- matrix(0, n_obs, p)
for (t in seq_len(p)) {
  Y_obs[, t] <- LB[t, 1] * z_B[individual] +
    LW[t, 1] * z_W[, 1] + LW[t, 2] * z_W[, 2] +
    e_B[individual, t] + e_W[, t]
}
obs <- seq_len(n_obs)
df <- data.frame(
  unit = factor(rep(individual, p), levels = seq_len(n_unit)),
  site_species = factor(rep(obs, p), levels = obs),
  trait = factor(rep(species, each = n_obs), levels = species),
  value = as.vector(Y_obs)
)
form <- value ~ 0 + trait +
  latent(0 + trait | unit, d = 1, unique = TRUE) +
  latent(0 + trait | site_species, d = 2, unique = TRUE)
fit <- gllvmTMB(
  form, data = df, trait = "trait", unit = "unit", unit_obs = "site_species",
  family = gaussian(), REML = FALSE, control = ctl, silent = TRUE
)
stopifnot(fit$opt$convergence == 0L, isTRUE(fit$sd_report$pdHess))

unit <- one_level(fit, "unit", "B", 164912L)
unit_obs <- one_level(fit, "unit_obs", "W", 164913L)

## A within-unit confirmatory refit of the varimax mask, same baseline control.
M_W <- suggest_lambda_constraint(
  fit, convention = "varimax_threshold", level = "unit_obs", threshold = 0.30)$constraint
fit_pin <- gllvmTMB(
  form, data = df, trait = "trait", unit = "unit", unit_obs = "site_species",
  family = gaussian(), REML = FALSE, control = ctl, silent = TRUE,
  lambda_constraint = list(unit_obs = M_W)
)
stopifnot(fit_pin$opt$convergence == 0L)

csv_path <- "test/fixtures/confirmatory_lambda_retention_extend_1649_Y.csv"
ind_path <- "test/fixtures/confirmatory_lambda_retention_extend_1649_individual.csv"
write.table(t(Y_obs), csv_path, sep = ",", row.names = FALSE, col.names = FALSE)
write.table(individual, ind_path, sep = ",", row.names = FALSE, col.names = FALSE)

payload <- list(
  provenance = list(
    generator = "test/fixtures/gen_confirmatory_lambda_retention_extend_1649.R",
    responses = csv_path,
    individual = ind_path,
    seed = 164911L,
    n_unit = n_unit,
    n_rep = n_rep,
    gllvmtmb_commit = unname(sha),
    gllvmtmb_version = as.character(packageVersion("gllvmTMB")),
    r_version = R.version.string,
    tmb_version = as.character(packageVersion("TMB")),
    openmp = 1L,
    formula = paste(deparse(form), collapse = " "),
    family = "gaussian",
    REML = FALSE,
    threshold = 0.30,
    retention_prob = 0.90,
    sigma_eps_note = "auto-suppressed; within-unit unique = TRUE is one level per observation",
    baseline = "nlminb rel.tol = x.tol = sing.tol = 1e-8, n_init = 1, init_jitter = 0",
    profile_refits = "gllvmTMB defaults (n_init = 3); set.seed(164912) at unit and set.seed(164913) at unit_obs, before suggest and before the LR loop",
    command = "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 Rscript test/fixtures/gen_confirmatory_lambda_retention_extend_1649.R"
  ),
  species = species,
  loglik = as.numeric(stats::logLik(fit)),
  sigma_eps = as.numeric(fit$report$sigma_eps),
  sd_B = as.numeric(fit$report$sd_B),
  sd_W = as.numeric(fit$report$sd_W),
  pinned_loglik = as.numeric(stats::logLik(fit_pin)),
  pinned_lambda_W = mat_json(getLoadings(fit_pin, level = "unit_obs", rotate = "none")),
  pinned_constraint = mat_json(M_W),
  unit = unit,
  unit_obs = unit_obs
)

json_path <- "test/fixtures/confirmatory_lambda_retention_extend_1649.json"
writeLines(
  jsonlite::toJSON(payload, pretty = TRUE, digits = 17, auto_unbox = TRUE, null = "null"),
  json_path
)
cat("wrote ", json_path, "\n", sep = "")
cat("loglik ", payload$loglik, " sigma_eps ", payload$sigma_eps, "\n", sep = "")
cat("unit pins v/w/p ",
    unit$varimax_threshold$n_pins, " ", unit$wald_retention$n_pins, " ",
    unit$profile_retention$n_pins, "\n", sep = "")
cat("unit_obs pins v/w/p ",
    unit_obs$varimax_threshold$n_pins, " ", unit_obs$wald_retention$n_pins, " ",
    unit_obs$profile_retention$n_pins, "\n", sep = "")
cat("pinned loglik ", payload$pinned_loglik, "\n", sep = "")
