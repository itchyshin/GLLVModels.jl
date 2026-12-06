# Generate R reference values for proposed parity rows (cursor 1206).
# Outputs are numeric fixtures only. Does not copy gllvmTMB source.
#
# Environment: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1, TMB::openmp(1).
# Run from this directory:
#   Rscript generate.R

Sys.setenv(OPENBLAS_NUM_THREADS = "1", OMP_NUM_THREADS = "1")
if (nzchar(Sys.getenv("R_LIBS_USER"))) {
  .libPaths(c(Sys.getenv("R_LIBS_USER"), .libPaths()))
}
suppressPackageStartupMessages(library(gllvmTMB))
TMB::openmp(1)

out_dir <- "."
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

sigma_eps_of <- function(fit) {
  p <- fit$opt$par
  exp(unname(p[names(p) == "log_sigma_eps"][[1]]))
}

betas_of <- function(fit) {
  p <- fit$opt$par
  unname(p[names(p) == "b_fix"])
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

pack_sigma <- function(fit, level) {
  S <- extract_Sigma(fit, level = level, part = "total")$Sigma
  storage.mode(S) <- "double"
  c(
    loglik = as.numeric(stats::logLik(fit)),
    stats::setNames(betas_of(fit), paste0("beta_", seq_along(betas_of(fit)))),
    sigma_eps = sigma_eps_of(fit),
    vech_names("S", S)
  )
}

fit_long <- function(formula, data, extra = list()) {
  args <- c(
    list(
      formula = formula, data = data, trait = "trait", unit = "obs",
      family = gaussian(), control = gllvmTMBcontrol(se = FALSE)
    ),
    extra
  )
  do.call(gllvmTMB, args)
}

# ---- shared kernel data (seed 1206) ---------------------------------------
set.seed(1206)
n_unit <- 6L
n_rep <- 3L
p <- 3L
unit_levels <- paste0("u", seq_len(n_unit))
K <- 0.55 ^ abs(outer(seq_len(n_unit), seq_len(n_unit), "-"))
rownames(K) <- colnames(K) <- unit_levels
groups <- rep(seq_len(n_unit), each = n_rep)
n <- length(groups)
LK <- t(chol(K))
B <- LK %*% matrix(stats::rnorm(n_unit * p), n_unit, p)
Y <- matrix(NA_real_, p, n)
for (j in seq_len(n)) {
  Y[, j] <- B[groups[j], ] + stats::rnorm(p, sd = 0.35)
}
long <- data.frame(
  unit = factor(unit_levels[rep(groups, each = p)], levels = unit_levels),
  obs = factor(rep(paste0("o", seq_len(n)), each = p), levels = paste0("o", seq_len(n))),
  trait = factor(rep(paste0("t", seq_len(p)), times = n), levels = paste0("t", seq_len(p))),
  value = as.vector(Y),
  stringsAsFactors = FALSE
)
utils::write.table(Y, "Y_kernel.csv", sep = ",", row.names = FALSE, col.names = FALSE)
utils::write.table(K, "K.csv", sep = ",", row.names = FALSE, col.names = FALSE)
utils::write.table(groups, "groups_kernel.csv", sep = ",", row.names = FALSE, col.names = FALSE)

f_indep <- fit_long(value ~ 0 + trait + kernel_indep(unit, K = K, name = "known"), long)
f_scalar <- fit_long(
  value ~ 0 + trait + kernel_indep(unit, K = K, name = "known", common = TRUE), long)
f_scalar_alias <- suppressWarnings(fit_long(
  value ~ 0 + trait + kernel_scalar(unit, K = K, name = "known"), long))
f_dep <- fit_long(value ~ 0 + trait + kernel_dep(unit, K = K, name = "known"), long)
f_animal_indep <- fit_long(
  value ~ 0 + trait + animal_indep(0 + trait | unit, A = K), long,
  list(cluster = "unit"))
f_animal_dep <- fit_long(
  value ~ 0 + trait + animal_dep(0 + trait | unit, A = K), long,
  list(cluster = "unit"))
f_phylo <- fit_long(
  value ~ 0 + trait + phylo_indep(0 + trait | unit, vcv = K, common = TRUE), long,
  list(cluster = "unit"))
f_phylo_alias <- suppressWarnings(fit_long(
  value ~ 0 + trait + phylo_scalar(unit, vcv = K), long,
  list(cluster = "unit")))
f_animal_scalar <- suppressWarnings(fit_long(
  value ~ 0 + trait + animal_scalar(unit, A = K), long,
  list(cluster = "unit")))

# scalar() / indep(common=TRUE) on the cluster slot (decision record, not a pin).
f_scalar_cluster <- suppressWarnings(fit_long(
  value ~ 0 + trait + scalar(0 + trait | unit), long, list(cluster = "unit")))
f_indep_common_cluster <- fit_long(
  value ~ 0 + trait + indep(0 + trait | unit, common = TRUE), long,
  list(cluster = "unit"))

write_named("kernel_indep.csv", pack_sigma(f_indep, "known"))
write_named("kernel_scalar.csv", pack_sigma(f_scalar, "known"))
write_named("kernel_scalar_alias.csv", pack_sigma(f_scalar_alias, "known"))
write_named("kernel_dep.csv", pack_sigma(f_dep, "known"))
write_named("animal_indep.csv", pack_sigma(f_animal_indep, "phy"))
write_named("animal_dep.csv", pack_sigma(f_animal_dep, "phy"))

phylo_var <- function(fit) {
  p <- fit$opt$par
  lam <- unname(p[names(p) == "loglambda_phy"])
  if (length(lam) != 1L) stop("expected one loglambda_phy")
  exp(lam)
}
pack_phylo <- function(fit) {
  v <- phylo_var(fit)
  S <- diag(v, 3)
  c(
    loglik = as.numeric(stats::logLik(fit)),
    stats::setNames(betas_of(fit), paste0("beta_", seq_along(betas_of(fit)))),
    sigma_eps = sigma_eps_of(fit),
    vech_names("S", S)
  )
}
write_named("phylo_scalar.csv", pack_phylo(f_phylo))
write_named("phylo_scalar_alias.csv", pack_phylo(f_phylo_alias))
write_named("animal_scalar.csv", pack_phylo(f_animal_scalar))

S_cluster <- extract_Sigma(f_scalar_cluster, level = "cluster", part = "total")$Sigma
write_named("scalar_cluster_decision.csv", c(
  loglik = as.numeric(stats::logLik(f_scalar_cluster)),
  loglik_indep_common = as.numeric(stats::logLik(f_indep_common_cluster)),
  n_theta_diag = sum(names(f_scalar_cluster$opt$par) == "theta_diag_species"),
  vech_names("S", S_cluster)
))

# ---- two-level residual split (seed 7) ------------------------------------
set.seed(7)
n_unit2 <- 8L
n_rep2 <- 4L
p2 <- 3L
n2 <- n_unit2 * n_rep2
Y2 <- matrix(stats::rnorm(p2 * n2), p2, n2)
groups2 <- rep(seq_len(n_unit2), each = n_rep2)
unit_levels2 <- paste0("u", seq_len(n_unit2))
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
rs <- extract_residual_split(f_two)
SB <- extract_Sigma(f_two, level = "unit", part = "total")$Sigma
SW <- extract_Sigma(f_two, level = "unit_obs", part = "total")$Sigma
utils::write.table(Y2, "Y_twolevel.csv", sep = ",", row.names = FALSE, col.names = FALSE)
utils::write.table(groups2, "groups_twolevel.csv", sep = ",", row.names = FALSE, col.names = FALSE)
write_named("residual_split.csv", c(
  loglik = as.numeric(stats::logLik(f_two)),
  stats::setNames(rs$sigma2_d, paste0("sigma2_d_", seq_along(rs$sigma2_d))),
  stats::setNames(rs$sigma2_e, paste0("sigma2_e_", seq_along(rs$sigma2_e))),
  vech_names("SB", SB),
  vech_names("SW", SW)
))

prov <- c(
  "PROVENANCE",
  "tool: Rscript generate.R",
  paste("R:", R.version.string),
  paste("gllvmTMB:", as.character(utils::packageVersion("gllvmTMB"))),
  paste("TMB:", as.character(utils::packageVersion("TMB"))),
  "gllvmTMB git: 79f276a56ed3c2c48fadc38c96e6e0feb514a668 (main)",
  "seeds: 1206 (kernel/animal/phylo), 7 (two-level)",
  "threads: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TMB::openmp(1)",
  "data: simulated in this script; no gllvmTMB source copied",
  paste("kernel_indep conv:", f_indep$opt$convergence),
  paste("kernel_scalar conv:", f_scalar$opt$convergence),
  paste("kernel_dep conv:", f_dep$opt$convergence),
  paste("animal_dep conv:", f_animal_dep$opt$convergence),
  paste("phylo_scalar conv:", f_phylo$opt$convergence),
  paste("twolevel conv:", f_two$opt$convergence),
  paste("generated_utc:", format(Sys.time(), tz = "UTC", usetz = TRUE))
)
writeLines(prov, "PROVENANCE.txt")
cat(paste(prov, collapse = "\n"), "\n")
cat("wrote fixtures\n")
