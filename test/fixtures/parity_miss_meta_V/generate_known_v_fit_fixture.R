# Generate known-V Gaussian fit fixtures from gllvmTMB.
#
# PROVENANCE: calls gllvmTMB::gllvmTMB on simulated long data. Does not
# reimplement the likelihood. The matrix V is either diag(sampling_var) or
# gllvmTMB::block_V. Writes known_v_fit_fixture.toml next to this script.
#
# Usage (from the repo root):
#   export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
#   export R_LIBS_USER="${R_LIBS_USER:-$HOME/R/library}"
#   Rscript test/fixtures/parity_miss_meta_V/generate_known_v_fit_fixture.R

args_env <- function() {
  if (!requireNamespace("gllvmTMB", quietly = TRUE)) {
    stop("Install gllvmTMB before generating the known-V fit fixture.", call. = FALSE)
  }
  if (!requireNamespace("TMB", quietly = TRUE)) {
    stop("Install TMB before generating the known-V fit fixture.", call. = FALSE)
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

toml_array_string <- function(xs) {
  paste0("[", paste(vapply(xs, toml_string, character(1)), collapse = ", "), "]")
}

toml_array_num <- function(xs) {
  paste0("[", paste(vapply(as.numeric(xs), toml_num, character(1)), collapse = ", "), "]")
}

script_dir <- function() {
  file_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
  dirname(normalizePath(sub("^--file=", "", file_arg)))
}

simulate_gaussian <- function(X, V, beta, sigma) {
  # Caller owns set.seed. Do not reset here: a reset reuses the uniforms
  # that just built a covariate and the residual collapses onto that column.
  n <- nrow(X)
  Sigma <- sigma^2 * diag(n) + V
  chol_sigma <- chol(Sigma)
  as.numeric(X %*% beta + crossprod(chol_sigma, rnorm(n)))
}

fit_one <- function(formula, fixed_formula, df, V, marker) {
  # The marker argument is not evaluated, but bind V anyway so a parser
  # that looks it up in the formula environment still sees the matrix.
  environment(formula) <- list2env(list(V = V), parent = environment(formula))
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
    unit = "site",
    known_V = V,
    family = gaussian(),
    REML = FALSE,
    estimator = "ml",
    control = control,
    silent = TRUE
  )
  if (!identical(as.integer(fit$opt$convergence), 0L)) {
    stop("gllvmTMB did not converge for marker ", marker, call. = FALSE)
  }
  if (is.null(fit$sd_report) || !isTRUE(fit$sd_report$pdHess)) {
    stop("gllvmTMB Hessian is not positive definite for marker ", marker, call. = FALSE)
  }
  sm <- summary(fit$sd_report, "fixed")
  rn <- rownames(sm)
  b_rows <- which(rn == "b_fix")
  s_rows <- which(rn == "log_sigma_eps")
  if (length(s_rows) != 1L) {
    stop("expected one log_sigma_eps row, got ", length(s_rows), call. = FALSE)
  }
  X <- stats::model.matrix(fixed_formula, df)
  if (ncol(X) != length(b_rows)) {
    stop(
      "X has ", ncol(X), " columns but sdreport has ", length(b_rows), " b_fix rows",
      call. = FALSE
    )
  }
  log_sigma <- unname(sm[s_rows, "Estimate"])
  se_log_sigma <- unname(sm[s_rows, "Std. Error"])
  sigma2 <- exp(2 * log_sigma)
  list(
    marker = marker,
    formula = paste(deparse(formula), collapse = " "),
    coef_names = colnames(X),
    y = as.numeric(df$value),
    X = as.vector(X),
    V = as.vector(V),
    n = nrow(X),
    q = ncol(X),
    beta = unname(sm[b_rows, "Estimate"]),
    se_beta = unname(sm[b_rows, "Std. Error"]),
    sigma2 = sigma2,
    se_log_sigma = se_log_sigma,
    se_sigma2 = abs(2 * sigma2 * se_log_sigma),
    loglik = unname(as.numeric(stats::logLik(fit))),
    pdHess = TRUE,
    convergence = as.integer(fit$opt$convergence)
  )
}

write_case <- function(con, id, case) {
  cat("[[case]]\n", file = con)
  cat("id = ", toml_string(id), "\n", sep = "", file = con)
  cat("marker = ", toml_string(case$marker), "\n", sep = "", file = con)
  cat("formula = ", toml_string(case$formula), "\n", sep = "", file = con)
  cat("coef_names = ", toml_array_string(case$coef_names), "\n", sep = "", file = con)
  cat("n = ", case$n, "\n", sep = "", file = con)
  cat("q = ", case$q, "\n", sep = "", file = con)
  cat("beta = ", toml_array_num(case$beta), "\n", sep = "", file = con)
  cat("se_beta = ", toml_array_num(case$se_beta), "\n", sep = "", file = con)
  cat("sigma2 = ", toml_num(case$sigma2), "\n", sep = "", file = con)
  cat("se_log_sigma = ", toml_num(case$se_log_sigma), "\n", sep = "", file = con)
  cat("se_sigma2 = ", toml_num(case$se_sigma2), "\n", sep = "", file = con)
  cat("loglik = ", toml_num(case$loglik), "\n", sep = "", file = con)
  cat("pdHess = true\n", file = con)
  cat("convergence = ", case$convergence, "\n", sep = "", file = con)
  cat("y = ", toml_array_num(case$y), "\n", sep = "", file = con)
  cat("X = ", toml_array_num(case$X), "\n", sep = "", file = con)
  cat("V = ", toml_array_num(case$V), "\n\n", sep = "", file = con)
}

args_env()

out_path <- file.path(script_dir(), "known_v_fit_fixture.toml")
sha <- tryCatch(
  system("git -C /tmp/gllvmTMB rev-parse HEAD", intern = TRUE),
  error = function(e) NA_character_
)
if (!length(sha) || anyNA(sha)) sha <- "unknown"

# --- shared diagonal-V data (meta_V and meta_known_V) ---
set.seed(131)
n_site <- 8L
n_trait <- 3L
df_diag <- expand.grid(
  site = factor(paste0("s", seq_len(n_site))),
  trait = factor(paste0("t", seq_len(n_trait))),
  KEEP.OUT.ATTRS = FALSE,
  stringsAsFactors = TRUE
)
df_diag$sampling_var <- runif(nrow(df_diag), min = 0.04, max = 0.20)
V_diag <- diag(df_diag$sampling_var)
X_diag <- model.matrix(~ 0 + trait, df_diag)
beta_diag <- c(0.5, -0.25, 0.8)
df_diag$value <- simulate_gaussian(X_diag, V_diag, beta_diag, sigma = 0.30)

# --- block_V data ---
set.seed(132)
df_block <- df_diag
df_block$study <- factor(rep(paste0("g", 1:4), each = 6))
df_block$sampling_var <- 0.05 + 0.15 * (seq_len(nrow(df_block)) - 1) / (nrow(df_block) - 1)
V_block <- gllvmTMB::block_V(df_block$study, df_block$sampling_var, rho_within = 0.35)
X_block <- model.matrix(~ 0 + trait, df_block)
df_block$value <- simulate_gaussian(X_block, V_block, beta_diag, sigma = 0.45)

# --- shared covariate ---
set.seed(133)
df_x <- df_diag
df_x$x <- rnorm(nrow(df_x))
# Keep the residual large relative to the known sampling variances so
# sigma^2 stays off the zero boundary (a boundary fit has an unusable
# log_sigma_eps standard error).
df_x$sampling_var <- runif(nrow(df_x), min = 0.02, max = 0.08)
V_x <- diag(df_x$sampling_var)
X_x <- model.matrix(~ 0 + trait + x, df_x)
beta_x <- c(0.2, -0.1, 0.4, 0.55)
df_x$value <- simulate_gaussian(X_x, V_x, beta_x, sigma = 1.0)

cases <- list(
  diag_meta_V = fit_one(
    value ~ 0 + trait + meta_V(V = V),
    ~ 0 + trait,
    df_diag, V_diag, "meta_V"
  ),
  diag_meta_known_V = fit_one(
    value ~ 0 + trait + meta_known_V(V = V),
    ~ 0 + trait,
    df_diag, V_diag, "meta_known_V"
  ),
  block_meta_V = fit_one(
    value ~ 0 + trait + meta_V(V = V),
    ~ 0 + trait,
    df_block, V_block, "meta_V"
  ),
  covariate_meta_V = fit_one(
    value ~ 0 + trait + x + meta_V(V = V),
    ~ 0 + trait + x,
    df_x, V_x, "meta_V"
  )
)

con <- file(out_path, open = "wt")
on.exit(close(con), add = TRUE)
cat(
  "comparator = ", toml_string("abs(a-b) <= 1e-6 + 1e-4*max(abs(a), abs(b))"), "\n",
  "ridge = 1e-8\n",
  "gllvmTMB_sha = ", toml_string(sha), "\n",
  "gllvmTMB_version = ", toml_string(as.character(utils::packageVersion("gllvmTMB"))), "\n",
  "integration = ", toml_string("laplace"), "\n",
  "estimator = ", toml_string("ml"), "\n\n",
  sep = "", file = con
)
for (id in names(cases)) {
  message("wrote case ", id, " logLik ", cases[[id]]$loglik, " sigma2 ", cases[[id]]$sigma2)
  write_case(con, id, cases[[id]])
}
message("wrote ", out_path)
