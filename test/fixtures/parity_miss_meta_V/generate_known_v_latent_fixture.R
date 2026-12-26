# Generate latent-factor + known-V Gaussian fit fixtures from gllvmTMB.
#
# PROVENANCE: calls gllvmTMB::gllvmTMB on simulated long data. Does not
# reimplement the likelihood. The model is
#   value ~ 0 + trait [+ x] + latent(0 + trait | study, d = d, unique = u) + meta_V(V = V)
# with known_V = V, family gaussian(), REML = FALSE, estimator "ml".
# V is diag(sampling_var) or gllvmTMB::block_V; it is written as the
# nonzero lower triangle (V_i, V_j, V_x, one-based). Writes
# known_v_latent_fixture.toml next to this script.
#
# Usage (from the repo root):
#   export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
#   export R_LIBS_USER="${R_LIBS_USER:-$HOME/R/library}"
#   Rscript test/fixtures/parity_miss_meta_V/generate_known_v_latent_fixture.R

args_env <- function() {
  if (!requireNamespace("gllvmTMB", quietly = TRUE)) {
    stop("Install gllvmTMB before generating the known-V latent fixture.", call. = FALSE)
  }
  if (!requireNamespace("TMB", quietly = TRUE)) {
    stop("Install TMB before generating the known-V latent fixture.", call. = FALSE)
  }
  TMB::openmp(1)
  message("using gllvmTMB ", as.character(utils::packageVersion("gllvmTMB")))
}

toml_string <- function(x) {
  paste0('"', gsub("\\\\", "\\\\\\\\", gsub("\"", "\\\\\"", x, fixed = TRUE), fixed = TRUE), '"')
}

toml_num <- function(x) {
  if (is.na(x)) return("nan")
  sprintf("%.17g", x)
}

toml_array_num <- function(xs) {
  paste0("[", paste(vapply(as.numeric(xs), toml_num, character(1)), collapse = ", "), "]")
}

script_dir <- function() {
  file_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
  dirname(normalizePath(sub("^--file=", "", file_arg)))
}

# Caller owns set.seed.
# reps > 1 gives replicated (study, trait) cells; beta_x adds a row-level
# covariate x ~ N(0, 1).
simulate_case <- function(n_study, Lambda, psi, sigma, beta, rho_within, drop = 0L,
                          reps = 1L, beta_x = NULL) {
  n_trait <- nrow(Lambda)
  df <- expand.grid(
    trait = factor(paste0("t", seq_len(n_trait))),
    rep = seq_len(reps),
    study = factor(paste0("s", seq_len(n_study))),
    KEEP.OUT.ATTRS = FALSE,
    stringsAsFactors = TRUE
  )
  df$rep <- NULL
  if (drop > 0L) df <- df[-sort(sample.int(nrow(df), drop)), , drop = FALSE]
  rownames(df) <- NULL
  df$x <- if (is.null(beta_x)) 0 else rnorm(nrow(df))
  df$sampling_var <- runif(nrow(df), min = 0.05, max = 0.20)
  V <- if (is.null(rho_within)) {
    diag(df$sampling_var)
  } else {
    gllvmTMB::block_V(df$study, df$sampling_var, rho_within = rho_within)
  }
  ti <- as.integer(df$trait)
  si <- as.integer(df$study)
  z <- matrix(rnorm(n_study * ncol(Lambda)), n_study, ncol(Lambda))
  latent <- rowSums(Lambda[ti, , drop = FALSE] * z[si, , drop = FALSE])
  e_psi <- rnorm(nrow(df), 0, sqrt(psi[ti]))
  e_v <- as.numeric(crossprod(chol(V), rnorm(nrow(df))))
  df$value <- beta[ti] + latent + e_psi + e_v + rnorm(nrow(df), 0, sigma)
  if (!is.null(beta_x)) df$value <- df$value + beta_x * df$x
  list(df = df, V = V, covariate = !is.null(beta_x))
}

fit_one <- function(sim, d, unique) {
  df <- sim$df
  V <- sim$V
  formula <- stats::as.formula(paste0(
    "value ~ 0 + trait", if (sim$covariate) " + x" else "",
    " + latent(0 + trait | study, d = ", d, "L", if (unique) "" else ", unique = FALSE",
    ") + meta_V(V = V)"))
  environment(formula) <- list2env(list(V = V), parent = globalenv())
  control <- gllvmTMB::gllvmTMBcontrol(
    n_init = 1L,
    init_jitter = 0,
    optimizer = "nlminb",
    integration = "laplace",
    aghq = FALSE,
    se = TRUE
  )
  fit <- gllvmTMB::gllvmTMB(
    formula,
    data = df,
    trait = "trait",
    unit = "study",
    known_V = V,
    family = gaussian(),
    REML = FALSE,
    estimator = "ml",
    control = control,
    silent = TRUE
  )
  if (!identical(as.integer(fit$opt$convergence), 0L)) {
    stop("gllvmTMB did not converge: ", fit$opt$message, call. = FALSE)
  }
  pd <- !is.null(fit$sd_report) && isTRUE(fit$sd_report$pdHess)
  sm <- summary(fit$sd_report, "fixed")
  rn <- rownames(sm)
  b_rows <- which(rn == "b_fix")
  X <- stats::model.matrix(if (sim$covariate) ~ 0 + trait + x else ~ 0 + trait, df)
  if (ncol(X) != length(b_rows)) stop("b_fix length mismatch", call. = FALSE)
  rep <- fit$report
  Lambda <- as.matrix(rep$Lambda_B)
  if (ncol(Lambda) != d) stop("Lambda_B has ", ncol(Lambda), " columns, expected ", d, call. = FALSE)
  psi <- if (unique) as.numeric(rep$sd_B)^2 else rep(0, nrow(Lambda))
  sigma_estimated <- "log_sigma_eps" %in% rn
  list(
    formula = paste(deparse(formula), collapse = " "),
    n = nrow(df),
    n_trait = nlevels(df$trait),
    n_study = nlevels(df$study),
    d = d,
    unique = unique,
    trait = as.integer(df$trait),
    study = as.integer(df$study),
    y = as.numeric(df$value),
    x = as.numeric(df$x),
    covariate = sim$covariate,
    V_lower = V_lower(V),
    beta = unname(sm[b_rows, "Estimate"]),
    se_beta = if (pd) unname(sm[b_rows, "Std. Error"]) else rep(NA_real_, length(b_rows)),
    LLt = as.vector(Lambda %*% t(Lambda)),
    psi = psi,
    sigma2 = as.numeric(rep$sigma_eps)[1]^2,
    sigma_estimated = sigma_estimated,
    loglik = unname(as.numeric(stats::logLik(fit))),
    pdHess = pd,
    convergence = as.integer(fit$opt$convergence)
  )
}

V_lower <- function(V) {
  nz <- which(lower.tri(V, diag = TRUE) & V != 0, arr.ind = TRUE)
  nz <- nz[order(nz[, 2], nz[, 1]), , drop = FALSE]
  list(i = nz[, 1], j = nz[, 2], x = V[nz])
}

write_case <- function(con, id, case) {
  b <- function(x) if (isTRUE(x)) "true" else "false"
  cat("\n[[case]]\n", file = con)
  cat("id = ", toml_string(id), "\n", sep = "", file = con)
  cat("formula = ", toml_string(case$formula), "\n", sep = "", file = con)
  cat("n = ", case$n, "\n", sep = "", file = con)
  cat("n_trait = ", case$n_trait, "\n", sep = "", file = con)
  cat("n_study = ", case$n_study, "\n", sep = "", file = con)
  cat("d = ", case$d, "\n", sep = "", file = con)
  cat("unique = ", b(case$unique), "\n", sep = "", file = con)
  cat("covariate = ", b(case$covariate), "\n", sep = "", file = con)
  cat("sigma_estimated = ", b(case$sigma_estimated), "\n", sep = "", file = con)
  cat("loglik = ", toml_num(case$loglik), "\n", sep = "", file = con)
  cat("beta = ", toml_array_num(case$beta), "\n", sep = "", file = con)
  cat("se_beta = ", toml_array_num(case$se_beta), "\n", sep = "", file = con)
  cat("LLt = ", toml_array_num(case$LLt), "\n", sep = "", file = con)
  cat("psi = ", toml_array_num(case$psi), "\n", sep = "", file = con)
  cat("sigma2 = ", toml_num(case$sigma2), "\n", sep = "", file = con)
  cat("pdHess = ", b(case$pdHess), "\n", sep = "", file = con)
  cat("convergence = ", case$convergence, "\n", sep = "", file = con)
  cat("trait = ", toml_array_num(case$trait), "\n", sep = "", file = con)
  cat("study = ", toml_array_num(case$study), "\n", sep = "", file = con)
  cat("y = ", toml_array_num(case$y), "\n", sep = "", file = con)
  cat("x = ", toml_array_num(case$x), "\n", sep = "", file = con)
  cat("V_i = ", toml_array_num(case$V_lower$i), "\n", sep = "", file = con)
  cat("V_j = ", toml_array_num(case$V_lower$j), "\n", sep = "", file = con)
  cat("V_x = ", toml_array_num(case$V_lower$x), "\n", sep = "", file = con)
}

args_env()
out_path <- file.path(script_dir(), "known_v_latent_fixture.toml")

set.seed(141)
sim_a <- simulate_case(30L, matrix(c(0.9, 0.6, -0.5), 3, 1), psi = c(0.10, 0.08, 0.12),
  sigma = 0, beta = c(1, 0, -1), rho_within = NULL)
set.seed(142)
sim_b <- simulate_case(30L, matrix(c(0.8, -0.6, 0.5), 3, 1), psi = c(0, 0, 0),
  sigma = 0.35, beta = c(0.5, -0.25, 0.8), rho_within = 0.35)
set.seed(143)
L2 <- cbind(c(0.9, 0.5, -0.4, 0.7, 0.3), c(0, 0.6, 0.5, -0.3, 0.8))
sim_c <- simulate_case(40L, L2, psi = c(0.10, 0.12, 0.08, 0.15, 0.10),
  sigma = 0, beta = c(0.2, -0.3, 0.5, 0, 1), rho_within = 0.3)
set.seed(144)
sim_d <- simulate_case(30L, matrix(c(0.7, 0.5, -0.6), 3, 1), psi = c(0, 0, 0),
  sigma = 0.40, beta = c(0, 1, -0.5), rho_within = NULL, drop = 10L)
set.seed(145)
sim_e <- simulate_case(30L, matrix(c(0.8, 0.5, -0.4), 3, 1), psi = c(0.12, 0.10, 0.08),
  sigma = 0, beta = c(0.3, -0.2, 0.6), rho_within = 0.35, beta_x = 0)
set.seed(146)
sim_f <- simulate_case(20L, matrix(c(0.7, -0.5, 0.6), 3, 1), psi = c(0.15, 0.10, 0.12),
  sigma = 0.30, beta = c(1, 0.2, -0.4), rho_within = NULL, reps = 2L)

cases <- list(
  unique_d1_diag = fit_one(sim_a, 1L, TRUE),
  loadings_d1_block = fit_one(sim_b, 1L, FALSE),
  unique_d2_block = fit_one(sim_c, 2L, TRUE),
  loadings_d1_missing = fit_one(sim_d, 1L, FALSE),
  unique_d1_cov_block = fit_one(sim_e, 1L, TRUE),
  unique_d1_replicated = fit_one(sim_f, 1L, TRUE)
)

con <- file(out_path, open = "wt")
cat(
  "comparator = ", toml_string("abs(a-b) <= 1e-6 + 1e-4*max(abs(a), abs(b))"), "\n",
  "ridge = 1e-8\n",
  "gllvmTMB_version = ", toml_string(as.character(utils::packageVersion("gllvmTMB"))), "\n",
  "TMB_version = ", toml_string(as.character(utils::packageVersion("TMB"))), "\n",
  "R_version = ", toml_string(R.version.string), "\n",
  "integration = ", toml_string("laplace"), "\n",
  "estimator = ", toml_string("ml"), "\n",
  sep = "", file = con
)
for (id in names(cases)) {
  message("case ", id, " logLik ", cases[[id]]$loglik, " sigma2 ", cases[[id]]$sigma2,
    " sigma_estimated ", cases[[id]]$sigma_estimated, " pdHess ", cases[[id]]$pdHess)
  write_case(con, id, cases[[id]])
}
close(con)
message("wrote ", out_path)
