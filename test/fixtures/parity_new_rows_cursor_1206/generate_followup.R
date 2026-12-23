# Follow-up fixtures for proposed parity rows (cursor 1206).
# Numeric outputs only. Does not copy gllvmTMB source and does not rewrite
# the seed-1206 kernel CSVs from generate.R.
#
# Environment: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1, TMB::openmp(1).
# Run from this directory:
#   Rscript generate_followup.R

Sys.setenv(OPENBLAS_NUM_THREADS = "1", OMP_NUM_THREADS = "1")
if (nzchar(Sys.getenv("R_LIBS_USER"))) {
  .libPaths(c(Sys.getenv("R_LIBS_USER"), .libPaths()))
}
suppressPackageStartupMessages(library(gllvmTMB))
TMB::openmp(1)
options(lifecycle_verbosity = "quiet")

if (!file.exists("generate.R")) {
  stop("run Rscript from test/fixtures/parity_new_rows_cursor_1206")
}

write_named <- function(path, values) {
  con <- file(path, "w")
  on.exit(close(con), add = TRUE)
  for (nm in names(values)) {
    writeLines(sprintf("%s,%.16g", nm, values[[nm]]), con)
  }
}

vech_names <- function(prefix, S) {
  out <- numeric()
  nms <- character()
  k <- 0L
  for (j in seq_len(ncol(S))) {
    for (i in seq_len(j)) {
      k <- k + 1L
      nms[k] <- sprintf("%s_%d_%d", prefix, i, j)
      out[k] <- S[i, j]
    }
  }
  stats::setNames(out, nms)
}

sigma_eps_of <- function(fit) {
  p <- fit$opt$par
  exp(unname(p[names(p) == "log_sigma_eps"][[1]]))
}

betas_of <- function(fit) {
  p <- fit$opt$par
  unname(p[names(p) == "b_fix"])
}

# ---- extract_Sigma_B / extract_Sigma_W on the saved two-level Y ------------
Y2 <- as.matrix(utils::read.table("Y_twolevel.csv", sep = ",", header = FALSE))
groups2 <- scan("groups_twolevel.csv", sep = ",", quiet = TRUE)
storage.mode(Y2) <- "double"
p2 <- nrow(Y2)
n2 <- ncol(Y2)
stopifnot(length(groups2) == n2)
unit_levels2 <- paste0("u", seq_len(max(groups2)))
obs_levels2 <- paste0("o", seq_len(n2))
long2 <- data.frame(
  unit = factor(unit_levels2[rep(groups2, each = p2)], levels = unit_levels2),
  obs = factor(rep(obs_levels2, each = p2), levels = obs_levels2),
  trait = factor(rep(paste0("t", seq_len(p2)), times = n2), levels = paste0("t", seq_len(p2))),
  value = as.vector(Y2),
  stringsAsFactors = FALSE
)
f_two <- gllvmTMB(
  value ~ 0 + trait +
    latent(0 + trait | unit, d = 1, unique = TRUE) +
    latent(0 + trait | obs, d = 1, unique = TRUE),
  data = long2, trait = "trait", unit = "unit", unit_obs = "obs",
  family = gaussian(), control = gllvmTMBcontrol(se = FALSE)
)
sb <- extract_Sigma_B(f_two)
sw <- extract_Sigma_W(f_two)
write_named("extract_Sigma_B.csv", c(
  loglik = as.numeric(stats::logLik(f_two)),
  vech_names("Sigma", sb$Sigma_B),
  vech_names("R", sb$R_B)
))
write_named("extract_Sigma_W.csv", c(
  loglik = as.numeric(stats::logLik(f_two)),
  vech_names("Sigma", sw$Sigma_W),
  vech_names("R", sw$R_W)
))

# ---- link_residual_per_trait on a one-row minimal fit ----------------------
# The function is the package implementation (not exported). The object only
# supplies the fields that implementation reads. No coefficients are invented.
one_trait <- function(fid, lid = 0L, eta = 0, report_extra = list()) {
  report <- c(
    list(eta = eta, sigma_eps = 1),
    report_extra
  )
  list(
    data = data.frame(trait = factor("t1", levels = "t1")),
    trait_col = "trait",
    tmb_data = list(
      family_id_vec = as.integer(fid),
      link_id_vec = as.integer(lid),
      trait_id = 0L
    ),
    aghq = list(used = FALSE),
    report = report
  )
}
lr <- function(fit) {
  unname(gllvmTMB:::link_residual_per_trait(fit))
}
link_cases <- c(
  gaussian_identity = lr(one_trait(0L)),
  binomial_logit = lr(one_trait(1L, 0L)),
  binomial_probit = lr(one_trait(1L, 1L)),
  binomial_cloglog = lr(one_trait(1L, 2L)),
  poisson_log = lr(one_trait(2L, eta = log(2.5))),
  gamma_log = lr(one_trait(4L, report_extra = list(phi_gamma = 1.7))),
  nbinom2_log = lr(one_trait(5L, report_extra = list(phi_nbinom2 = 0.8))),
  beta_logit = lr(one_trait(7L, eta = stats::qlogis(0.3), report_extra = list(phi_beta = 4))),
  ordinal_probit = lr(one_trait(14L)),
  ordinal_logit = lr(one_trait(20L)),
  student_identity = lr(one_trait(9L, report_extra = list(sigma_student = 1.2, df_student = 5)))
)
write_named("link_residual.csv", link_cases)

# ---- Gaussian REML (seed 12061): trait intercepts + rank-1 latent ----------
set.seed(12061)
p <- 3L
n <- 12L
beta <- c(-0.2, 0.1, 0.3)
lambda <- c(0.8, 0.4, -0.3)
z <- stats::rnorm(n)
Y <- matrix(beta, p, n) + lambda %*% t(z) + matrix(stats::rnorm(p * n, sd = 0.5), p, n)
obs_levels <- paste0("o", seq_len(n))
long <- data.frame(
  obs = factor(rep(obs_levels, each = p), levels = obs_levels),
  trait = factor(rep(paste0("t", seq_len(p)), times = n), levels = paste0("t", seq_len(p))),
  value = as.vector(Y),
  stringsAsFactors = FALSE
)
utils::write.table(Y, "Y_reml.csv", sep = ",", row.names = FALSE, col.names = FALSE)
f_reml <- gllvmTMB(
  value ~ 0 + trait + latent(0 + trait | obs, d = 1, unique = FALSE),
  data = long, trait = "trait", unit = "obs",
  family = gaussian(), REML = TRUE,
  control = gllvmTMBcontrol(se = FALSE)
)
L <- extract_loadings(f_reml, level = "unit", rotate = "none")
if (is.null(dim(L))) L <- matrix(L, ncol = 1)
Sigma_lat <- tcrossprod(L)
ll <- stats::logLik(f_reml)
# REML integrates the fixed effects, so they are coef() rather than b_fix in opt$par.
beta <- unname(stats::coef(f_reml))
write_named("reml.csv", c(
  loglik = as.numeric(ll),
  loglik_df = as.numeric(attr(ll, "df")),
  objective = as.numeric(f_reml$opt$objective),
  convergence = as.numeric(f_reml$opt$convergence),
  sigma_eps = as.numeric(f_reml$report$sigma_eps),
  stats::setNames(beta, paste0("beta_", seq_along(beta))),
  vech_names("LL", Sigma_lat)
))
utils::write.table(
  data.frame(name = names(f_reml$opt$par), value = unname(f_reml$opt$par)),
  "reml_par.csv", sep = ",", row.names = FALSE, col.names = TRUE
)

prov <- c(
  "PROVENANCE follow-up",
  "tool: Rscript generate_followup.R",
  paste("R:", R.version.string),
  paste("gllvmTMB:", as.character(utils::packageVersion("gllvmTMB"))),
  paste("TMB:", as.character(utils::packageVersion("TMB"))),
  "gllvmTMB git: 79f276a56ed3c2c48fadc38c96e6e0feb514a668",
  "threads: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TMB::openmp(1)",
  "extract_Sigma_B/W: refit of Y_twolevel.csv (seed 7 data from generate.R)",
  "link_residual: gllvmTMB:::link_residual_per_trait on one-row family/link objects",
  "REML: seed 12061, latent(0+trait|obs, d=1, unique=FALSE), REML=TRUE",
  paste("twolevel conv:", f_two$opt$convergence),
  paste("reml conv:", f_reml$opt$convergence),
  "data: simulated or reread in this script; no gllvmTMB source copied",
  paste("generated_utc:", format(Sys.time(), tz = "UTC", usetz = TRUE))
)
writeLines(prov, "PROVENANCE_followup.txt")
cat(paste(prov, collapse = "\n"), "\n")
cat("wrote follow-up fixtures\n")
