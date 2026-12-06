# Generate Poisson known-V Laplace fixtures from gllvmTMB.
#
# PROVENANCE: calls gllvmTMB::gllvmTMB. Does not reimplement the likelihood.
# V is the covariance of the Gaussian random effect on the log-mean scale
# (gllvmTMB equalto / e_eq). The Laplace path adds 1e-8 to diag(V).
#
# Usage (from the repo root):
#   export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
#   export R_LIBS_USER="${R_LIBS_USER:-$HOME/R/library}"
#   Rscript test/fixtures/parity_miss_meta_V/generate_poisson_known_v_fixture.R

args_env <- function() {
  if (!requireNamespace("gllvmTMB", quietly = TRUE)) {
    stop("Install gllvmTMB before generating the Poisson known-V fixture.", call. = FALSE)
  }
  if (!requireNamespace("TMB", quietly = TRUE)) {
    stop("Install TMB before generating the Poisson known-V fixture.", call. = FALSE)
  }
  TMB::openmp(1)
  message("using gllvmTMB ", as.character(utils::packageVersion("gllvmTMB")))
  message("using TMB ", as.character(utils::packageVersion("TMB")))
}

toml_string <- function(x) {
  x <- gsub("\\", "\\\\", x, fixed = TRUE)
  x <- gsub("\"", "\\\"", x, fixed = TRUE)
  paste0('"', x, '"')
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

simulate_poisson <- function(X, V, beta) {
  n <- nrow(X)
  # Same ridge the Laplace equalto path adds before drawing is unnecessary:
  # the fit, not the draw, is what the pin compares. Draw e ~ N(0, V).
  chol_v <- chol(V)
  e <- as.numeric(crossprod(chol_v, rnorm(n)))
  mu <- exp(as.numeric(X %*% beta + e))
  stats::rpois(n, mu)
}

fit_one <- function(formula, fixed_formula, df, V, marker) {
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
    family = poisson(),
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
  if (any(rn == "log_sigma_eps")) {
    stop("Poisson known-V fit should not estimate log_sigma_eps", call. = FALSE)
  }
  y_tmb <- as.numeric(fit$tmb_data$y)
  if (!isTRUE(all.equal(y_tmb, as.numeric(df$value)))) {
    stop("tmb_data$y is not the data-frame response in the same order", call. = FALSE)
  }
  X <- fit$tmb_data$X_fix
  X_ref <- stats::model.matrix(fixed_formula, df)
  if (!isTRUE(all.equal(unname(X), unname(X_ref), tolerance = 0))) {
    stop("tmb_data$X_fix does not match the fixed-effect model matrix", call. = FALSE)
  }
  list(
    marker = marker,
    formula = paste(deparse(formula), collapse = " "),
    coef_names = colnames(X_ref),
    y = y_tmb,
    X = as.vector(X),
    V = as.vector(V),
    n = nrow(X),
    q = ncol(X),
    beta = unname(sm[b_rows, "Estimate"]),
    se_beta = unname(sm[b_rows, "Std. Error"]),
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
  cat("family = ", toml_string("poisson"), "\n", sep = "", file = con)
  cat("link = ", toml_string("log"), "\n", sep = "", file = con)
  cat("coef_names = ", toml_array_string(case$coef_names), "\n", sep = "", file = con)
  cat("n = ", case$n, "\n", sep = "", file = con)
  cat("q = ", case$q, "\n", sep = "", file = con)
  cat("beta = ", toml_array_num(case$beta), "\n", sep = "", file = con)
  cat("se_beta = ", toml_array_num(case$se_beta), "\n", sep = "", file = con)
  cat("loglik = ", toml_num(case$loglik), "\n", sep = "", file = con)
  cat("pdHess = true\n", file = con)
  cat("convergence = ", case$convergence, "\n", sep = "", file = con)
  cat("y = ", toml_array_num(case$y), "\n", sep = "", file = con)
  cat("X = ", toml_array_num(case$X), "\n", sep = "", file = con)
  cat("V = ", toml_array_num(case$V), "\n\n", sep = "", file = con)
}

args_env()

out_path <- file.path(script_dir(), "poisson_known_v_fixture.toml")
sha <- tryCatch(
  system("git -C /tmp/gllvmTMB rev-parse HEAD", intern = TRUE),
  error = function(e) NA_character_
)
if (!length(sha) || anyNA(sha)) sha <- "unknown"

set.seed(141)
n_site <- 6L
n_trait <- 2L
df_diag <- expand.grid(
  site = factor(paste0("s", seq_len(n_site))),
  trait = factor(paste0("t", seq_len(n_trait))),
  KEEP.OUT.ATTRS = FALSE,
  stringsAsFactors = TRUE
)
df_diag$sampling_var <- runif(nrow(df_diag), min = 0.05, max = 0.20)
V_diag <- diag(df_diag$sampling_var)
X_diag <- model.matrix(~ 0 + trait, df_diag)
beta_diag <- c(0.4, -0.2)
df_diag$value <- simulate_poisson(X_diag, V_diag, beta_diag)

set.seed(142)
df_block <- df_diag
df_block$study <- factor(rep(paste0("g", 1:3), each = 4))
df_block$sampling_var <- 0.06 + 0.12 * (seq_len(nrow(df_block)) - 1) / (nrow(df_block) - 1)
V_block <- gllvmTMB::block_V(df_block$study, df_block$sampling_var, rho_within = 0.25)
df_block$value <- simulate_poisson(model.matrix(~ 0 + trait, df_block), V_block, beta_diag)

set.seed(143)
df_x <- df_diag
df_x$x <- rnorm(nrow(df_x), sd = 0.5)
df_x$sampling_var <- runif(nrow(df_x), min = 0.04, max = 0.12)
V_x <- diag(df_x$sampling_var)
beta_x <- c(0.3, -0.15, 0.4)
df_x$value <- simulate_poisson(model.matrix(~ 0 + trait + x, df_x), V_x, beta_x)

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
  "tmb_version = ", toml_string(as.character(utils::packageVersion("TMB"))), "\n",
  "family = ", toml_string("poisson"), "\n",
  "link = ", toml_string("log"), "\n",
  "integration = ", toml_string("laplace"), "\n",
  "estimator = ", toml_string("ml"), "\n\n",
  sep = "", file = con
)
for (id in names(cases)) {
  message("wrote case ", id, " logLik ", cases[[id]]$loglik)
  write_case(con, id, cases[[id]])
}
message("wrote ", out_path)
