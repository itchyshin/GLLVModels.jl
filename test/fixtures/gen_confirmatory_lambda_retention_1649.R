## Regenerates confirmatory_lambda_retention_1649.json.
## NOT run by CI. Provenance for the varimax_threshold, wald_retention and
## profile_retention pins of suggest_lambda_constraint against gllvmTMB.
##
## The responses are the matrix already written by
## gen_confirmatory_lambda_1649.R (traits x sites). This script does not
## rewrite that CSV.
##
##   OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
##     Rscript test/fixtures/gen_confirmatory_lambda_retention_1649.R
##
## Exploratory model (the retention methods read a fitted model, not a
## formula): value ~ 0 + trait + latent(0 + trait | unit, d = 2,
## unique = FALSE), family = gaussian(), REML = FALSE. A second, smaller
## K = 1 fit (seed 164901, n = 40, p = 3) pins the single-factor fallback.
##
## PROVENANCE: gllvmTMB main. TMB::openmp(1) before any fit. The baseline
## fits use nlminb rel.tol = x.tol = sing.tol = 1e-12, n_init = 1,
## init_jitter = 0. profile_retention's own refits are gllvmTMB's defaults:
## suggest_lambda_constraint does not forward a control list.

local({
  args <- commandArgs(trailingOnly = FALSE)
  file_arg <- grep("^--file=", args, value = TRUE)
  script <- if (length(file_arg)) {
    normalizePath(sub("^--file=", "", file_arg[1]))
  } else {
    normalizePath("test/fixtures/gen_confirmatory_lambda_retention_1649.R")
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
    rel.tol = 1e-12, sing.tol = 1e-12, x.tol = 1e-12,
    eval.max = 2000L, iter.max = 1500L
  ))
)

fit_long <- function(Y, species) {
  n <- nrow(Y)
  p <- ncol(Y)
  df <- data.frame(
    unit = factor(rep(seq_len(n), p), levels = seq_len(n)),
    trait = factor(rep(species, each = n), levels = species),
    value = as.vector(Y)
  )
  d <- if (p == 3L) 1L else 2L
  form <- if (d == 1L) {
    value ~ 0 + trait + latent(0 + trait | unit, d = 1, unique = FALSE)
  } else {
    value ~ 0 + trait + latent(0 + trait | unit, d = 2, unique = FALSE)
  }
  fit <- gllvmTMB(
    form, data = df, trait = "trait", unit = "unit",
    family = gaussian(), REML = FALSE,
    control = ctl, silent = TRUE
  )
  list(fit = fit, form = form, data = df, n = n, p = p, d = d)
}

## Manual profile LRs, the same refits suggest_lambda_constraint runs
## (default gllvmTMB control, not `ctl`). NA = engine pin or a skipped refit.
profile_lr <- function(fit) {
  n_traits <- as.integer(fit$n_traits)
  K <- as.integer(fit$d_B)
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
      fit_test <- try(
        gllvmTMB(
          formula = full_formula,
          data = fit$data,
          family = fit$family_input,
          trait = fit$trait_col,
          unit = fit$unit_col,
          lambda_constraint = list(unit = M_test),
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

one_model <- function(Y, species, label) {
  built <- fit_long(Y, species)
  fit <- built$fit
  stopifnot(fit$opt$convergence == 0L, isTRUE(fit$sd_report$pdHess))
  K <- built$d
  varimax <- suggest_lambda_constraint(fit, convention = "varimax_threshold", threshold = 0.30)
  wald <- suggest_lambda_constraint(
    fit, convention = "wald_retention", threshold = 0.30, retention_prob = 0.90)
  ## Default gllvmTMBcontrol() uses n_init = 3. Seed both profile passes
  ## the same way so the recorded mask and the LR matrix are one realization.
  set.seed(164902)
  profile <- suggest_lambda_constraint(
    fit, convention = "profile_retention", retention_prob = 0.90)

  rho <- NULL
  wald_rho <- NULL
  wald_se <- NULL
  salience <- NULL
  if (K > 1L) {
    rot <- rotate_loadings(fit, level = "unit", method = "varimax")
    sig <- extract_Sigma(fit, level = "unit", part = "total")
    rho <- sweep(rot$Lambda, 1L, sqrt(diag(sig$Sigma)), "/")
    delta <- gllvmTMB:::.loading_delta_at_mle(
      fit, internal_level = "B", loading_scale = "standardized", T_mat = rot$T)
    wald_rho <- delta$Lambda
    wald_se <- delta$se
    salience <- matrix(
      gllvmTMB:::.salience_prob_asym(as.numeric(delta$Lambda), as.numeric(delta$se), 0.30),
      nrow = built$p, ncol = K)
  } else {
    sig <- extract_Sigma(fit, level = "unit", part = "total")
    Lam <- getLoadings(fit, level = "unit", rotate = "none")
    rho <- sweep(Lam, 1L, sqrt(diag(sig$Sigma)), "/")
    delta <- gllvmTMB:::.loading_delta_at_mle(
      fit, internal_level = "B", loading_scale = "standardized", T_mat = NULL)
    wald_rho <- delta$Lambda
    wald_se <- delta$se
    salience <- matrix(
      gllvmTMB:::.salience_prob_asym(as.numeric(delta$Lambda), as.numeric(delta$se), 0.30),
      nrow = built$p, ncol = K)
  }
  set.seed(164902)
  prof <- profile_lr(fit)
  list(
    label = label,
    species = species,
    n = built$n,
    p = built$p,
    d = K,
    loglik = as.numeric(stats::logLik(fit)),
    sigma_eps = as.numeric(fit$report$sigma_eps),
    lambda = mat_json(getLoadings(fit, level = "unit", rotate = "none")),
    varimax_rho = mat_json(rho),
    wald_rho = mat_json(wald_rho),
    wald_se = mat_json(wald_se),
    salience = mat_json(salience),
    profile_lr = mat_json(prof$lr),
    profile_n_tested = prof$n_tested,
    profile_n_skipped = prof$n_skipped,
    varimax_threshold = sug_json(varimax),
    wald_retention = sug_json(wald),
    profile_retention = sug_json(profile)
  )
}

Y <- as.matrix(read.csv(
  "test/fixtures/confirmatory_lambda_1649_Y.csv", header = FALSE))
species <- c("A1", "B1", "A2", "B2", "A3", "B3")
stopifnot(nrow(Y) == length(species))
## CSV is traits x sites. gllvmTMB's long data is one row per unit x trait,
## which fit_long builds from a units x traits matrix.
d2 <- one_model(t(Y), species, "d2")

set.seed(164901)
n1 <- 40L
sp1 <- c("t1", "t2", "t3")
lam1 <- c(0.8, 0.3, -0.5)
scores <- rnorm(n1)
eps <- matrix(rnorm(n1 * 3L, sd = 0.5), n1, 3L)
Y1 <- matrix(c(0.1, -0.2, 0.05), n1, 3L, byrow = TRUE) +
  scores %o% lam1 + eps
d1 <- one_model(Y1, sp1, "d1")
d1$responses <- mat_json(t(Y1))

payload <- list(
  provenance = list(
    generator = "test/fixtures/gen_confirmatory_lambda_retention_1649.R",
    responses = "test/fixtures/confirmatory_lambda_1649_Y.csv",
    seed_k1 = 164901L,
    gllvmtmb_commit = unname(sha),
    gllvmtmb_version = as.character(packageVersion("gllvmTMB")),
    r_version = R.version.string,
    tmb_version = as.character(packageVersion("TMB")),
    openmp = 1L,
    formula_d2 = "value ~ 0 + trait + latent(0 + trait | unit, d = 2, unique = FALSE)",
    formula_d1 = "value ~ 0 + trait + latent(0 + trait | unit, d = 1, unique = FALSE)",
    family = "gaussian",
    REML = FALSE,
    threshold = 0.30,
    retention_prob = 0.90,
    baseline = "nlminb rel.tol = x.tol = sing.tol = 1e-12, n_init = 1, init_jitter = 0",
    profile_refits = "gllvmTMB defaults (n_init = 3); set.seed(164902) before suggest and before the LR loop",
    command = "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 Rscript test/fixtures/gen_confirmatory_lambda_retention_1649.R"
  ),
  d2 = d2,
  d1 = d1
)

json_path <- "test/fixtures/confirmatory_lambda_retention_1649.json"
writeLines(
  jsonlite::toJSON(payload, pretty = TRUE, digits = 17, auto_unbox = TRUE, null = "null"),
  json_path
)
cat("wrote ", json_path, "\n", sep = "")
cat("d2 loglik ", d2$loglik, " pins v/w/p ",
    d2$varimax_threshold$n_pins, " ", d2$wald_retention$n_pins, " ",
    d2$profile_retention$n_pins, "\n", sep = "")
cat("d1 loglik ", d1$loglik, " pins v/w/p ",
    d1$varimax_threshold$n_pins, " ", d1$wald_retention$n_pins, " ",
    d1$profile_retention$n_pins, "\n", sep = "")
