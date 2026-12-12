# Generate known_sigma_eps == 0 exact paired-kernel fixtures from gllvmTMB.
#
# PROVENANCE: calls gllvmTMB::gllvmTMB. Does not reimplement the likelihood.
# The route is two rank-1 kernel_latent tiers (unique = TRUE) plus optional
# meta_V. known_sigma_eps = 0. V is added on the observed cells with no
# 1e-8 ridge. gllvmTMB rejects known_sigma_eps = 0 without both kernels.
#
# Usage (from the repo root):
#   export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
#   export R_LIBS_USER="${R_LIBS_USER:-$HOME/R/library}"
#   Rscript test/fixtures/parity_miss_meta_V/generate_exact_pair_fixture.R

args_env <- function() {
  if (!requireNamespace("gllvmTMB", quietly = TRUE)) {
    stop("Install gllvmTMB before generating the exact-pair fixture.", call. = FALSE)
  }
  if (!requireNamespace("TMB", quietly = TRUE)) {
    stop("Install TMB before generating the exact-pair fixture.", call. = FALSE)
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

marginal_sigma <- function(unit_id, trait_id, K_phy, K_tip, lambda_phy, lambda_tip,
                           psi_phy, psi_tip, V) {
  S1 <- tcrossprod(lambda_phy) + diag(psi_phy)
  S2 <- tcrossprod(lambda_tip) + diag(psi_tip)
  n <- length(unit_id)
  Sigma <- matrix(0, n, n)
  for (j in seq_len(n)) {
    for (i in seq_len(n)) {
      Sigma[i, j] <- S1[trait_id[i], trait_id[j]] * K_phy[unit_id[i], unit_id[j]] +
        S2[trait_id[i], trait_id[j]] * K_tip[unit_id[i], unit_id[j]]
      if (!is.null(V)) Sigma[i, j] <- Sigma[i, j] + V[i, j]
    }
  }
  Sigma
}

simulate_gaussian <- function(X, Sigma, beta) {
  chol_s <- chol(Sigma)
  as.numeric(X %*% beta + crossprod(chol_s, rnorm(nrow(X))))
}

fit_one <- function(formula, df, V, marker, K_phy, K_tip) {
  environment(formula) <- list2env(
    list(V = V, K_phy = K_phy, K_tip = K_tip),
    parent = environment(formula)
  )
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
    unit = "species",
    cluster = "species",
    known_V = V,
    known_sigma_eps = 0,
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
  td <- fit$tmb_data
  if (!identical(as.integer(td$use_exact_pair_marginal), 1L)) {
    stop("fit did not select the exact paired-kernel marginal", call. = FALSE)
  }
  if (!identical(as.integer(td$exact_has_known_V), 1L)) {
    stop("fit did not pass known_V into the exact marginal", call. = FALSE)
  }
  sigma_eps <- as.numeric(fit$report$sigma_eps)[1]
  if (!isTRUE(all.equal(sigma_eps, 0))) {
    stop("sigma_eps is not 0", call. = FALSE)
  }
  rows <- td$exact_eta_index + 1L
  sm <- summary(fit$sd_report, "fixed")
  rn <- rownames(sm)
  b_rows <- which(rn == "b_fix")
  th_rows <- which(rn == "theta_rr_kernel")
  ps_rows <- which(rn == "psi_kernel_variance")
  list(
    marker = marker,
    formula = paste(deparse(formula), collapse = " "),
    coef_names = fit$X_fix_names,
    y = as.numeric(td$exact_y),
    X = as.vector(td$X_fix[rows, , drop = FALSE]),
    V = as.vector(td$V_known_marginal),
    unit_id = as.integer(td$exact_unit_id + 1L),
    trait_id = as.integer(td$exact_trait_id + 1L),
    K_phy = as.vector(td$K_kernel_raw[1, , ]),
    K_tip = as.vector(td$K_kernel_raw[2, , ]),
    n = length(td$exact_y),
    q = length(b_rows),
    n_trait = length(ps_rows) / 2,
    n_unit = nrow(td$K_kernel_raw[1, , ]),
    beta = unname(sm[b_rows, "Estimate"]),
    se_beta = unname(sm[b_rows, "Std. Error"]),
    theta = unname(sm[th_rows, "Estimate"]),
    se_theta = unname(sm[th_rows, "Std. Error"]),
    psi = unname(sm[ps_rows, "Estimate"]),
    se_psi = unname(sm[ps_rows, "Std. Error"]),
    sigma_eps = sigma_eps,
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
  cat("known_sigma_eps = 0\n", file = con)
  cat("coef_names = ", toml_array_string(case$coef_names), "\n", sep = "", file = con)
  cat("n = ", case$n, "\n", sep = "", file = con)
  cat("q = ", case$q, "\n", sep = "", file = con)
  cat("n_trait = ", case$n_trait, "\n", sep = "", file = con)
  cat("n_unit = ", case$n_unit, "\n", sep = "", file = con)
  cat("beta = ", toml_array_num(case$beta), "\n", sep = "", file = con)
  cat("se_beta = ", toml_array_num(case$se_beta), "\n", sep = "", file = con)
  cat("theta = ", toml_array_num(case$theta), "\n", sep = "", file = con)
  cat("se_theta = ", toml_array_num(case$se_theta), "\n", sep = "", file = con)
  cat("psi = ", toml_array_num(case$psi), "\n", sep = "", file = con)
  cat("se_psi = ", toml_array_num(case$se_psi), "\n", sep = "", file = con)
  cat("sigma_eps = ", toml_num(case$sigma_eps), "\n", sep = "", file = con)
  cat("loglik = ", toml_num(case$loglik), "\n", sep = "", file = con)
  cat("pdHess = true\n", file = con)
  cat("convergence = ", case$convergence, "\n", sep = "", file = con)
  cat("y = ", toml_array_num(case$y), "\n", sep = "", file = con)
  cat("X = ", toml_array_num(case$X), "\n", sep = "", file = con)
  cat("V = ", toml_array_num(case$V), "\n", sep = "", file = con)
  cat("unit_id = ", toml_array_num(case$unit_id), "\n", sep = "", file = con)
  cat("trait_id = ", toml_array_num(case$trait_id), "\n", sep = "", file = con)
  cat("K_phy = ", toml_array_num(case$K_phy), "\n", sep = "", file = con)
  cat("K_tip = ", toml_array_num(case$K_tip), "\n\n", sep = "", file = con)
}

args_env()

out_path <- file.path(script_dir(), "exact_pair_fixture.toml")
sha <- tryCatch(
  system("git -C /tmp/gllvmTMB rev-parse HEAD", intern = TRUE),
  error = function(e) NA_character_
)
if (!length(sha) || anyNA(sha)) sha <- "unknown"

build_design <- function(seed) {
  # Three traits, two kernels with different AR decays. A two-trait design
  # put psi on the boundary and the Hessian was not positive definite.
  # Seed 221 with n_species = 24 is an interior-enough draw: convergence 0
  # and pdHess. Some psi can still sit at 0; the fixture records that.
  set.seed(seed)
  n_species <- 24L
  species <- paste0("sp", seq_len(n_species))
  idx <- seq_len(n_species)
  K_phy <- 0.65 ^ abs(outer(idx, idx, `-`))
  K_tip <- 0.20 ^ abs(outer(idx, idx, `-`))
  dimnames(K_phy) <- dimnames(K_tip) <- list(species, species)
  traits <- c("t1", "t2", "t3")
  df <- expand.grid(
    species = factor(species, levels = species),
    trait = factor(traits, levels = traits),
    KEEP.OUT.ATTRS = FALSE,
    stringsAsFactors = TRUE
  )
  df <- df[order(df$trait, df$species), , drop = FALSE]
  rownames(df) <- NULL
  unit_id <- as.integer(df$species)
  trait_id <- as.integer(df$trait)
  V <- diag(runif(nrow(df), min = 0.02, max = 0.05))
  lambda_phy <- c(1.1, 0.4, -0.3)
  lambda_tip <- c(0.2, 0.9, 0.55)
  psi_phy <- c(0.50, 0.45, 0.60)
  psi_tip <- c(0.35, 0.40, 0.50)
  beta <- c(0.4, -0.2, 0.1)
  X <- model.matrix(~ 0 + trait, df)
  Sigma <- marginal_sigma(
    unit_id, trait_id, K_phy, K_tip,
    lambda_phy, lambda_tip, psi_phy, psi_tip, V
  )
  df$value <- simulate_gaussian(X, Sigma, beta)
  list(df = df, V = V, K_phy = K_phy, K_tip = K_tip)
}

design_v <- build_design(221)
design_alias <- design_v

cases <- list(
  known_V_meta_V = fit_one(
    value ~ 0 + trait +
      kernel_latent(species, K = K_phy, d = 1, name = "phy", unique = TRUE) +
      kernel_latent(species, K = K_tip, d = 1, name = "tip", unique = TRUE) +
      meta_V(V = V, type = "exact"),
    design_v$df, design_v$V, "meta_V", design_v$K_phy, design_v$K_tip
  ),
  known_V_meta_known_V = fit_one(
    value ~ 0 + trait +
      kernel_latent(species, K = K_phy, d = 1, name = "phy", unique = TRUE) +
      kernel_latent(species, K = K_tip, d = 1, name = "tip", unique = TRUE) +
      meta_known_V(V = V, type = "exact"),
    design_alias$df, design_alias$V, "meta_known_V", design_alias$K_phy, design_alias$K_tip
  )
)

con <- file(out_path, open = "wt")
on.exit(close(con), add = TRUE)
cat(
  "comparator = ", toml_string("abs(a-b) <= 1e-6 + 1e-4*max(abs(a), abs(b))"), "\n",
  "ridge = 0\n",
  "known_sigma_eps = 0\n",
  "gllvmTMB_sha = ", toml_string(sha), "\n",
  "gllvmTMB_version = ", toml_string(as.character(utils::packageVersion("gllvmTMB"))), "\n",
  "tmb_version = ", toml_string(as.character(utils::packageVersion("TMB"))), "\n",
  "integration = ", toml_string("laplace"), "\n",
  "estimator = ", toml_string("ml"), "\n\n",
  sep = "", file = con
)
for (id in names(cases)) {
  message(
    "wrote case ", id,
    " logLik ", cases[[id]]$loglik,
    " sigma_eps ", cases[[id]]$sigma_eps
  )
  write_case(con, id, cases[[id]])
}
message("wrote ", out_path)
