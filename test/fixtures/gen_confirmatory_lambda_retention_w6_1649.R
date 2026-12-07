## Regenerates confirmatory_lambda_retention_w6_1649.json and the
## response CSV beside it. NOT run by CI.
##
## Well-identified repeated-measures Gaussian, p = 6, unique = TRUE at both tiers
## (within-unit d = 2: 6*2 - 1 loadings + 6 unique SDs = 17 <= 21 covariance
## entries; the p = 4 fixture was overfilled, 11 > 10):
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
##     Rscript test/fixtures/gen_confirmatory_lambda_retention_w6_1649.R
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
    normalizePath("test/fixtures/gen_confirmatory_lambda_retention_w6_1649.R")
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

profile_lr <- function(fit, level, cell_seed = NULL, retry = FALSE) {
  n_traits <- as.integer(fit$n_traits)
  K <- if (identical(level, "unit")) as.integer(fit$d_B) else as.integer(fit$d_W)
  ll_full <- as.numeric(stats::logLik(fit))
  full_formula <- gllvmTMB:::.slc_refit_formula(fit)
  LR <- matrix(NA_real_, n_traits, K)
  n_tested <- 0L
  n_skipped <- 0L
  reasons <- character(0)
  retried <- list()
  for (i in seq_len(n_traits)) {
    for (j in seq_len(K)) {
      if (j > i) next
      M_test <- matrix(NA_real_, n_traits, K)
      M_test[i, j] <- 0
      if (!is.null(cell_seed)) set.seed(cell_seed + 100L * i + j)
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
      why <- if (inherits(fit_test, "try-error")) {
        "error"
      } else if (isTRUE(fit_test$opt$convergence != 0L)) {
        paste0("convergence ", fit_test$opt$convergence)
      } else if (!is.null(fit_test$sd_report) && isTRUE(fit_test$sd_report$pdHess == FALSE)) {
        "pdHess FALSE"
      } else {
        ""
      }
      if (nzchar(why)) {
        reasons <- c(reasons, sprintf("(%d,%d) %s", i, j, why))
        if (isTRUE(retry) && startsWith(why, "convergence")) {
          ## Same refit under the baseline control (n_init = 1, no jitter, the
          ## iteration and evaluation limits above): is the skip the model or
          ## the start?
          fit_again <- try(
            gllvmTMB(
              formula = full_formula, data = fit$data, family = fit$family_input,
              trait = fit$trait_col, unit = fit$unit_col, unit_obs = fit$unit_obs_col,
              lambda_constraint = pins, control = ctl, silent = TRUE),
            silent = TRUE)
          ok <- !inherits(fit_again, "try-error") &&
            isTRUE(fit_again$opt$convergence == 0L) &&
            isTRUE(fit_again$sd_report$pdHess)
          retried[[sprintf("(%d,%d)", i, j)]] <- list(
            converged = ok,
            lr = if (ok) 2 * (ll_full - as.numeric(stats::logLik(fit_again))) else NULL)
        }
        n_skipped <- n_skipped + 1L
        next
      }
      LR[i, j] <- 2 * (ll_full - as.numeric(stats::logLik(fit_test)))
      n_tested <- n_tested + 1L
    }
  }
  list(lr = LR, n_tested = n_tested, n_skipped = n_skipped, reasons = reasons,
       retried = retried)
}

one_level <- function(fit, level, internal, seed, profile_fits = TRUE) {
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
  if (isTRUE(profile_fits)) {
    prof_cell <- profile_lr(fit, level, cell_seed = seed)
    set.seed(seed)
    profile <- suggest_lambda_constraint(
      fit, convention = "profile_retention", level = level, retention_prob = 0.90)
    set.seed(seed)
    prof <- profile_lr(fit, level, retry = TRUE)
  }
  out <- list(
    d = K,
    sigma_diag = as.numeric(diag(sig$Sigma)),
    lambda = mat_json(getLoadings(fit, level = level, rotate = "none")),
    varimax_rho = mat_json(rho),
    wald_rho = mat_json(delta$Lambda),
    wald_se = mat_json(delta$se),
    salience = mat_json(salience),
    varimax_threshold = sug_json(varimax),
    wald_retention = sug_json(wald)
  )
  if (isTRUE(profile_fits)) {
    out$profile_lr <- mat_json(prof$lr)
    out$profile_n_tested <- prof$n_tested
    out$profile_n_skipped <- prof$n_skipped
    out$profile_skip_reasons <- as.list(prof$reasons)
    out$profile_retry_baseline_control <- prof$retried
    out$profile_lr_cellseed <- mat_json(prof_cell$lr)
    out$profile_n_tested_cellseed <- prof_cell$n_tested
    out$profile_n_skipped_cellseed <- prof_cell$n_skipped
    out$profile_skip_reasons_cellseed <- as.list(prof_cell$reasons)
    out$profile_retention <- sug_json(profile)
  }
  out
}

## nlminb at rel.tol = 1e-8 stops short of the optimum on this objective. The
## Wald-derived quantities below are read at the as-fitted parameters (what
## gllvmTMB's own functions return) and again at parameters polished by Newton
## steps on the TMB gradient, so the Julia side can be compared with R at its
## optimum as well. A step is kept only when it lowers the objective.
polish <- function(f, steps = 8L) {
  obj <- f$tmb_obj
  par <- f$opt$par
  val <- as.numeric(obj$fn(par))
  for (s in seq_len(steps)) {
    g <- as.numeric(obj$gr(par))
    H <- stats::optimHess(par, obj$fn, obj$gr)
    step <- tryCatch(as.numeric(solve(H, g)), error = function(e) NULL)
    if (is.null(step)) break
    cand <- par - step
    cand_val <- as.numeric(obj$fn(cand))
    if (!is.finite(cand_val) || cand_val > val + 1e-12) break
    par <- cand
    val <- cand_val
  }
  list(par = par, objective = val, max_grad = max(abs(as.numeric(obj$gr(par)))))
}

set.seed(164921)
n_unit <- 30L
n_rep <- 6L
p <- 6L
n_obs <- n_unit * n_rep
species <- paste0("t", seq_len(p))
LB <- cbind(c(1.0, 0.7, -0.6, 0.5, 0.8, -0.4))
LW <- cbind(c(1.0, 0.1, -0.7, 0.5, 0.05, 0.6), c(0.05, 0.9, 0.2, -0.6, 0.8, 0.1))
sd_B <- c(0.50, 0.60, 0.50, 0.55, 0.45, 0.60)
sd_W <- c(0.60, 0.55, 0.65, 0.50, 0.60, 0.55)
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

gr_fitted <- max(abs(as.numeric(fit$tmb_obj$gr(fit$opt$par))))
unit <- one_level(fit, "unit", "B", 164922L)
unit_obs <- one_level(fit, "unit_obs", "W", 164923L)

pol <- polish(fit)
fit_pol <- fit
invisible(fit$tmb_obj$fn(pol$par))
fit_pol$opt$par <- pol$par
fit_pol$opt$objective <- pol$objective
fit_pol$report <- fit$tmb_obj$report(fit$tmb_obj$env$last.par.best)
fit_pol$sd_report <- TMB::sdreport(fit$tmb_obj, par.fixed = pol$par)
stopifnot(isTRUE(fit_pol$sd_report$pdHess))
polished <- list(
  loglik = -pol$objective,
  max_grad_as_fitted = gr_fitted,
  max_grad_polished = pol$max_grad,
  sd_B = as.numeric(fit_pol$report$sd_B),
  sd_W = as.numeric(fit_pol$report$sd_W),
  unit = one_level(fit_pol, "unit", "B", 164922L, profile_fits = FALSE),
  unit_obs = one_level(fit_pol, "unit_obs", "W", 164923L, profile_fits = FALSE)
)

## A within-unit confirmatory refit of the varimax mask, same baseline control.
M_W <- suggest_lambda_constraint(
  fit, convention = "varimax_threshold", level = "unit_obs", threshold = 0.30)$constraint
fit_pin <- gllvmTMB(
  form, data = df, trait = "trait", unit = "unit", unit_obs = "site_species",
  family = gaussian(), REML = FALSE, control = ctl, silent = TRUE,
  lambda_constraint = list(unit_obs = M_W)
)
stopifnot(fit_pin$opt$convergence == 0L)

csv_path <- "test/fixtures/confirmatory_lambda_retention_w6_1649_Y.csv"
ind_path <- "test/fixtures/confirmatory_lambda_retention_w6_1649_individual.csv"
write.table(t(Y_obs), csv_path, sep = ",", row.names = FALSE, col.names = FALSE)
write.table(individual, ind_path, sep = ",", row.names = FALSE, col.names = FALSE)

payload <- list(
  provenance = list(
    generator = "test/fixtures/gen_confirmatory_lambda_retention_w6_1649.R",
    responses = csv_path,
    individual = ind_path,
    seed = 164921L,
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
    profile_refits = "gllvmTMB defaults (n_init = 3); set.seed(164922) at unit and set.seed(164923) at unit_obs, before suggest and before the LR loop",
    command = "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 Rscript test/fixtures/gen_confirmatory_lambda_retention_w6_1649.R"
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
  unit_obs = unit_obs,
  polished = polished
)

json_path <- "test/fixtures/confirmatory_lambda_retention_w6_1649.json"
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
