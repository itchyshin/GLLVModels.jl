# gen_unit_latent_unique_r.R
#
# Fixture generator for test/auto/test_unit_latent_unique_r_parity.jl (refs #1649).
# It simulates replicated unit-tier Gaussian data with an interior optimum,
# fits gllvmTMB, and writes the data and the R reference numbers.
#
# Usage: Rscript gen_unit_latent_unique_r.R <outdir>
# Writes <outdir>/<case>_data.csv and <outdir>/r_reference.toml.
#
# Model fitted by gllvmTMB (long format, one row per observation and trait):
#   value ~ 0 + trait [+ (0 + trait):x1] + latent(0 + trait | unitf, d = K, unique = TRUE)
# with unit = "unitf", trait = "trait", gaussian(), default control.
#
# Generator, for unit g = 1..G with m_g replicate rows, trait t = 1..p:
#   y[i, t] = b[t] + beta[t] * x1[i] + (Lambda z_g)[t] + psi_sd[t] * s[g, t] + sigma_eps * e[i, t]
#   z_g, s, e, x1 iid N(0, 1)
# Draw order after set.seed(seed): m (sample), z (G x K, column-major), s (G x p),
# x1 (N), e (N x p). RNG: Mersenne-Twister, Inversion, Rejection.

suppressPackageStartupMessages(library(gllvmTMB))
RNGkind("Mersenne-Twister", "Inversion", "Rejection")

args <- commandArgs(TRUE)
outdir <- if (length(args)) args[1] else "."
dir.create(outdir, showWarnings = FALSE, recursive = TRUE)

CASES <- list(
  k1 = list(seed = 20261222L, G = 90L, m = 2:5, K = 1L,
            Lambda = matrix(c(0.9, 0.6, -0.5, 0.4, 0.7), 5, 1),
            psi_sd = c(0.60, 0.50, 0.70, 0.55, 0.45), sigma_eps = 0.5,
            b = c(0.3, -0.2, 0.5, 0.0, -0.4), beta = NULL),
  k1x = list(seed = 20261223L, G = 80L, m = 2:4, K = 1L,
             Lambda = matrix(c(0.8, -0.6, 0.5, 0.7), 4, 1),
             psi_sd = c(0.50, 0.65, 0.55, 0.60), sigma_eps = 0.6,
             b = c(-0.1, 0.4, 0.2, -0.3), beta = c(0.5, -0.3, 0.2, 0.4)),
  k2 = list(seed = 20261224L, G = 150L, m = 2:5, K = 2L,
            Lambda = cbind(c(0.9, 0.7, 0.5, -0.4, 0.3, 0.6), c(0, 0.6, -0.5, 0.5, 0.7, -0.3)),
            psi_sd = c(0.60, 0.50, 0.65, 0.55, 0.60, 0.50), sigma_eps = 0.5,
            b = c(0.2, -0.1, 0.4, 0.0, -0.3, 0.1), beta = NULL),
  # Unbalanced with single-row units mixed in (m = 1 has no within-unit contrast).
  k1s = list(seed = 20261225L, G = 110L, m = 1:4, K = 1L,
             Lambda = matrix(c(0.7, 0.8, -0.6, 0.5), 4, 1),
             psi_sd = c(0.55, 0.60, 0.50, 0.65), sigma_eps = 0.45,
             b = c(0.1, 0.3, -0.2, -0.5), beta = NULL)
)

simulate_case <- function(s) {
  set.seed(s$seed)
  p <- nrow(s$Lambda)
  m <- sample(s$m, s$G, replace = TRUE)
  unit <- rep(seq_len(s$G), times = m)
  N <- length(unit)
  z <- matrix(rnorm(s$G * s$K), s$G, s$K)
  sm <- matrix(rnorm(s$G * p), s$G, p)
  x1 <- rnorm(N)
  e <- matrix(rnorm(N * p), N, p)
  U <- z %*% t(s$Lambda) + sweep(sm, 2, s$psi_sd, "*")
  Y <- matrix(s$b, N, p, byrow = TRUE) + U[unit, , drop = FALSE] + s$sigma_eps * e
  if (!is.null(s$beta)) Y <- Y + outer(x1, s$beta)
  df <- data.frame(unit = unit)
  if (!is.null(s$beta)) df$x1 <- x1
  for (t in seq_len(p)) df[[paste0("y", t)]] <- Y[, t]
  df
}

write_data <- function(df, path) {
  out <- df
  for (nm in setdiff(names(out), "unit")) out[[nm]] <- sprintf("%.17g", out[[nm]])
  write.csv(out, path, row.names = FALSE, quote = FALSE)
}

longify <- function(W) {
  yc <- grep("^y[0-9]+$", names(W), value = TRUE)
  p <- length(yc); N <- nrow(W)
  tn <- paste0("t", seq_len(p))
  d <- data.frame(unitf = factor(rep(W$unit, each = p)),
                  trait = factor(rep(tn, times = N), levels = tn),
                  value = as.vector(t(as.matrix(W[, yc, drop = FALSE]))))
  if ("x1" %in% names(W)) d$x1 <- rep(W$x1, each = p)
  d
}

num <- function(x) {
  x <- as.numeric(x)
  ifelse(is.nan(x), "nan", ifelse(is.infinite(x), ifelse(x > 0, "inf", "-inf"),
                                  sub("^(-?[0-9]+)$", "\\1.0", sprintf("%.17g", x))))
}
arr <- function(x) paste0("[", paste(num(x), collapse = ", "), "]")
mat <- function(M) paste0("[", paste(apply(M, 1, arr), collapse = ", "), "]")
emit <- function(con, key, val) writeLines(paste0(key, " = ", val), con)

# Full Newton polish on the TMB objective. The package optimum is left untouched;
# this only records how far it sits from a stationary point.
polish <- function(obj, par) {
  for (it in 1:12) {
    g <- as.numeric(obj$gr(par))
    if (max(abs(g)) < 1e-9) break
    H <- stats::optimHess(par, obj$fn, obj$gr)
    par <- par - solve(H, g)
  }
  par
}

state_at <- function(obj, par) {
  nll <- as.numeric(obj$fn(par))
  g <- as.numeric(obj$gr(par))
  rep <- obj$report(obj$env$last.par)
  H <- stats::optimHess(par, obj$fn, obj$gr)
  H <- (H + t(H)) / 2
  list(nll = nll, g = g, rep = rep, H = H, se = sqrt(diag(solve(H))),
       min_eig = min(eigen(H, symmetric = TRUE, only.values = TRUE)$values))
}

emit_state <- function(con, prefix, par, st, p) {
  nm <- names(par)
  emit(con, paste0(prefix, "loglik"), num(-st$nll))
  emit(con, paste0(prefix, "max_abs_gradient"), num(max(abs(st$g))))
  emit(con, paste0(prefix, "hessian_min_eigenvalue"), num(st$min_eig))
  emit(con, paste0(prefix, "b_fix"), arr(par[nm == "b_fix"]))
  emit(con, paste0(prefix, "theta_rr_B"), arr(par[nm == "theta_rr_B"]))
  emit(con, paste0(prefix, "theta_diag_B"), arr(par[nm == "theta_diag_B"]))
  emit(con, paste0(prefix, "log_sigma_eps"), num(par[nm == "log_sigma_eps"]))
  emit(con, paste0(prefix, "se_b_fix"), arr(st$se[nm == "b_fix"]))
  emit(con, paste0(prefix, "se_theta_rr_B"), arr(st$se[nm == "theta_rr_B"]))
  emit(con, paste0(prefix, "se_theta_diag_B"), arr(st$se[nm == "theta_diag_B"]))
  emit(con, paste0(prefix, "se_log_sigma_eps"), num(st$se[nm == "log_sigma_eps"]))
}

con <- file(file.path(outdir, "r_reference.toml"), "w")
writeLines(c(
  "# Written by gen_unit_latent_unique_r.R. Do not edit by hand.",
  paste0("gllvmTMB_version = \"", as.character(packageVersion("gllvmTMB")), "\""),
  paste0("TMB_version = \"", as.character(packageVersion("TMB")), "\""),
  paste0("R_version = \"", R.version.string, "\""),
  "scorecard_rule = \"abs(a - b) <= 1e-6 + 1e-4 * max(abs(a), abs(b))\"", ""), con)

for (id in names(CASES)) {
  s <- CASES[[id]]
  csv <- file.path(outdir, paste0(id, "_data.csv"))
  write_data(simulate_case(s), csv)
  W <- read.csv(csv)                      # fit the stored values, not the in-memory ones
  d <- longify(W)
  p <- nrow(s$Lambda); K <- s$K
  rhs <- if (is.null(s$beta)) "0 + trait" else "0 + trait + (0 + trait):x1"
  f <- as.formula(paste0("value ~ ", rhs, " + latent(0 + trait | unitf, d = ", K, ", unique = TRUE)"))
  fit <- gllvmTMB(f, data = d, unit = "unitf", trait = "trait")
  obj <- fit$tmb_obj
  par <- fit$opt$par
  td <- as.data.frame(tidy(fit))
  stopifnot(isTRUE(all.equal(as.numeric(td$estimate), as.numeric(par[names(par) == "b_fix"]),
                             tolerance = 1e-12)))
  S_total <- extract_Sigma(fit, level = "unit", part = "total")$Sigma
  S_shared <- extract_Sigma(fit, level = "unit", part = "shared")$Sigma
  sdr <- summary(fit$sd_report, "fixed")

  writeLines(paste0("[", id, "]"), con)
  emit(con, "seed", s$seed); emit(con, "p", p); emit(con, "K", K)
  emit(con, "n_units", s$G); emit(con, "n_obs", nrow(W))
  emit(con, "unit_sizes", paste0("[", paste(sort(unique(as.integer(table(W$unit)))), collapse = ", "), "]"))
  emit(con, "n_single_row_units", sum(table(W$unit) == 1L))
  emit(con, "data", paste0("\"", basename(csv), "\""))
  emit(con, "formula", paste0("\"", paste(deparse(f, width.cutoff = 500L), collapse = ""), "\""))
  emit(con, "has_x1", if (is.null(s$beta)) "false" else "true")
  emit(con, "truth_Lambda", mat(s$Lambda)); emit(con, "truth_psi_sd", arr(s$psi_sd))
  emit(con, "truth_sigma_eps", num(s$sigma_eps)); emit(con, "truth_b", arr(s$b))
  if (!is.null(s$beta)) emit(con, "truth_beta", arr(s$beta))
  # --- what the package reports with default control (the scorecard quantities)
  emit(con, "loglik", num(as.numeric(logLik(fit))))
  emit(con, "df", num(attr(logLik(fit), "df")))
  emit(con, "opt_convergence", fit$opt$convergence)
  emit(con, "fixed_terms", paste0("[", paste0("\"", td$term, "\"", collapse = ", "), "]"))
  emit(con, "fixed_estimate", arr(td$estimate)); emit(con, "fixed_se", arr(td$std.error))
  emit(con, "Sigma_B_total", mat(S_total)); emit(con, "Sigma_B_shared", mat(S_shared))
  emit(con, "psi_B", arr(diag(S_total) - diag(S_shared)))
  emit(con, "sd_B_report", arr(fit$report$sd_B))
  emit(con, "sigma_eps", num(fit$report$sigma_eps))
  emit(con, "par_names", paste0("[", paste0("\"", names(par), "\"", collapse = ", "), "]"))
  emit(con, "sdreport_estimate", arr(sdr[, 1])); emit(con, "sdreport_se", arr(sdr[, 2]))
  st0 <- state_at(obj, par)
  emit_state(con, "default_", par, st0, p)
  # --- the same objective after a Newton polish (true stationary point)
  par1 <- polish(obj, par)
  st1 <- state_at(obj, par1)
  emit_state(con, "polished_", par1, st1, p)
  emit(con, "polished_sigma_eps", num(st1$rep$sigma_eps))
  emit(con, "polished_sd_B", arr(st1$rep$sd_B))
  # --- objective values away from the optimum (model and constants check)
  set.seed(s$seed + 1000L)
  for (k in 1:3) {
    pk <- par1 + rnorm(length(par1), 0, 0.3)
    emit_state(con, paste0("probe", k, "_"), pk, state_at(obj, pk), p)
  }
  # --- start-value sensitivity: refit from three jittered starts via nlminb on the same objective
  set.seed(s$seed + 2000L)
  lls <- numeric(3)
  for (k in 1:3) {
    o <- stats::nlminb(par1 + rnorm(length(par1), 0, 0.5), obj$fn, obj$gr,
                       control = list(eval.max = 4000, iter.max = 4000, rel.tol = 1e-14))
    lls[k] <- -o$objective
  }
  emit(con, "restart_loglik", arr(lls))
  writeLines("", con)

  if (id == "k1") {
    # dep and indep unit-tier fits on the same data (scorecard rows
    # str_dep_unit_gaussian and str_indep_unit_gaussian). Julia has no fitter for
    # them; the test evaluates the Julia marginal log-likelihood at these estimates.
    for (st in c("dep", "indep")) {
      f2 <- as.formula(paste0("value ~ 0 + trait + ", st, "(0 + trait | unitf)"))
      fit2 <- gllvmTMB(f2, data = d, unit = "unitf", trait = "trait")
      td2 <- as.data.frame(tidy(fit2))
      S2 <- extract_Sigma(fit2, level = "unit", part = "total")$Sigma
      writeLines(paste0("[", id, "_", st, "]"), con)
      emit(con, "formula", paste0("\"", paste(deparse(f2, width.cutoff = 500L), collapse = ""), "\""))
      emit(con, "loglik", num(as.numeric(logLik(fit2))))
      emit(con, "df", num(attr(logLik(fit2), "df")))
      emit(con, "opt_convergence", fit2$opt$convergence)
      emit(con, "max_abs_gradient", num(max(abs(fit2$tmb_obj$gr(fit2$opt$par)))))
      emit(con, "fixed_estimate", arr(td2$estimate)); emit(con, "fixed_se", arr(td2$std.error))
      emit(con, "Sigma_B_total", mat(S2))
      emit(con, "sigma_eps", num(fit2$report$sigma_eps))
      writeLines("", con)
    }
  }
}
close(con)
cat("done\n")
