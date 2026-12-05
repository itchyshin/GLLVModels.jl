# Generating script for the ext_slope_sd_ci and ext_profile_phylo_signal fixtures.
# The committed CSVs were produced by this script:
#   export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
#   Rscript generate.R
# TMB::openmp(1) runs after library(gllvmTMB) and before any fit.
# Pass an output directory to write somewhere other than this script's directory.
.libPaths(c(path.expand("~/R/library"), .libPaths()))
Sys.setenv(OPENBLAS_NUM_THREADS = "1", OMP_NUM_THREADS = "1")
library(gllvmTMB)
library(ape)
options(digits = 17)
TMB::openmp(1)

args_all <- commandArgs(trailingOnly = FALSE)
file_arg <- grep("^--file=", args_all, value = TRUE)
script_dir <- if (length(file_arg)) dirname(normalizePath(sub("^--file=", "", file_arg[[1]]))) else getwd()
args <- commandArgs(trailingOnly = TRUE)
out_dir <- if (length(args) >= 1) args[[1]] else script_dir
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

# ---------------------------------------------------------------------------
# ext_slope_sd_ci
# Two traits, rank-1 augmented random slope, unique = FALSE.
# slope_sd_ci reports the total marginal slope SD per trait (log-SD Wald).
# ---------------------------------------------------------------------------
set.seed(12051)
n_ind <- 16L
n_traits <- 2L
n_rep <- 4L
trait_levels <- paste0("t", seq_len(n_traits))
individuals <- paste0("id", seq_len(n_ind))
sdf <- expand.grid(
  individual = factor(individuals, levels = individuals),
  rep = seq_len(n_rep),
  trait = factor(trait_levels, levels = trait_levels),
  KEEP.OUT.ATTRS = FALSE
)
sdf$session_id <- factor(paste(sdf$individual, sdf$rep, sep = "_"))
sessions <- unique(sdf[c("individual", "rep", "session_id")])
sessions$x <- rnorm(nrow(sessions))
sdf <- merge(sdf, sessions, by = c("individual", "rep", "session_id"), sort = FALSE)
alpha_s <- c(0.1, -0.2)
beta_s <- c(0.4, -0.3)
Lambda <- matrix(c(0.5, 0.0, 0.3, 0.0, 0.0, 0.6, 0.0, 0.4), nrow = 4, ncol = 2)
z <- matrix(rnorm(2 * n_ind), nrow = 2)
psi <- matrix(rnorm(4 * n_ind, sd = 0.15), nrow = 4)
eta <- numeric(nrow(sdf))
for (o in seq_len(nrow(sdf))) {
  tt <- as.integer(sdf$trait[o])
  ii <- as.integer(sdf$individual[o])
  base <- 2L * (tt - 1L)
  coeff <- Lambda %*% z[, ii] + psi[, ii]
  eta[o] <- alpha_s[tt] + beta_s[tt] * sdf$x[o] + coeff[base + 1L] + coeff[base + 2L] * sdf$x[o]
}
sdf$value <- eta + rnorm(nrow(sdf), sd = 0.25)

fit_s <- gllvmTMB(
  value ~ 0 + trait + (0 + trait):x +
    latent(0 + trait + (0 + trait):x | individual, d = 1, unique = FALSE),
  data = sdf, trait = "trait", unit = "individual", unit_obs = "session_id",
  control = gllvmTMBcontrol(se = TRUE, n_init = 1L)
)
stopifnot(fit_s$opt$convergence == 0, isTRUE(fit_s$sd_report$pdHess))
ci_s <- slope_sd_ci(fit_s)
cat("SLOPE names:", paste(names(ci_s), collapse = ","), "\n")
print(ci_s)

slope_out <- data.frame(
  individual = as.character(sdf$individual),
  rep = as.integer(sdf$rep),
  session_id = as.character(sdf$session_id),
  trait = as.character(sdf$trait),
  x = sdf$x,
  value = sdf$value,
  stringsAsFactors = FALSE
)
write.table(slope_out, file.path(out_dir, "slope_data.csv"),
            sep = ",", quote = FALSE, row.names = FALSE)

slope_ci <- data.frame(
  trait = as.character(ci_s$trait),
  component = as.character(ci_s$component),
  estimate = ci_s$estimate,
  lower = ci_s$lower,
  upper = ci_s$upper,
  method = as.character(ci_s$method),
  stringsAsFactors = FALSE
)
if ("se" %in% names(ci_s)) slope_ci$se <- ci_s$se
write.table(slope_ci, file.path(out_dir, "slope_ci.csv"),
            sep = ",", quote = FALSE, row.names = FALSE)

# ---------------------------------------------------------------------------
# ext_profile_phylo_signal
# Fixed 8-tip ultrametric tree. Two formulas:
#   wald: phylo_indep + indep  -> profile_ci falls back to wald(numeric)
#   profile: phylo_latent(d=1, unique=TRUE) + indep -> method "profile"
#         (profiles log_sd_phy_diag vs species-white; latent loadings ignored)
# ---------------------------------------------------------------------------
nwk <- paste0(
  "(((sp1:0.20,sp2:0.20):0.10,(sp3:0.15,sp4:0.15):0.15):0.10,",
  "((sp5:0.10,sp6:0.10):0.20,(sp7:0.25,sp8:0.25):0.05):0.10);"
)
tree <- ape::read.tree(text = nwk)
stopifnot(ape::is.ultrametric(tree, tolerance = 1e-6))
C <- ape::vcv(tree, corr = TRUE)
Lc <- t(chol(C + 1e-10 * diag(8)))
set.seed(1205)
n_sp <- 8L
n_site <- 4L
n_trait <- 2L
sd_phy <- c(0.70, 0.45)
sd_non <- c(0.35, 0.55)
sigma_eps <- 0.30
alpha <- c(0.2, -0.1)
rows <- vector("list", n_site * n_sp * n_trait)
k <- 0L
for (t in seq_len(n_trait)) {
  phy <- sd_phy[t] * as.numeric(Lc %*% rnorm(n_sp))
  non <- rnorm(n_sp, sd = sd_non[t])
  for (s in seq_len(n_site)) for (i in seq_len(n_sp)) {
    k <- k + 1L
    rows[[k]] <- data.frame(
      site = s,
      species = paste0("sp", i),
      trait = paste0("t", t),
      value = alpha[t] + phy[i] + non[i] + rnorm(1, sd = sigma_eps),
      stringsAsFactors = FALSE
    )
  }
}
df <- do.call(rbind, rows)
df$site <- factor(df$site)
df$species <- factor(df$species, levels = paste0("sp", seq_len(n_sp)))
df$trait <- factor(df$trait, levels = paste0("t", seq_len(n_trait)))
write.table(data.frame(
  site = as.integer(df$site),
  species = as.character(df$species),
  trait = as.character(df$trait),
  value = df$value,
  stringsAsFactors = FALSE
), file.path(out_dir, "phylo_data.csv"), sep = ",", quote = FALSE, row.names = FALSE)
writeLines(nwk, file.path(out_dir, "phylo_tree.nwk"))
write.table(C, file.path(out_dir, "phylo_corr.csv"),
            sep = ",", quote = FALSE, row.names = FALSE, col.names = FALSE)

one_fit <- function(tag, formula) {
  fit <- gllvmTMB(
    formula, data = df, unit = "site", cluster = "species",
    control = gllvmTMBcontrol(se = TRUE, n_init = 1L)
  )
  cat("\n==", tag, "conv", fit$opt$convergence, "pd", isTRUE(fit$sd_report$pdHess),
      "ll", sprintf("%.17g", as.numeric(logLik(fit))), "\n")
  cat("flags phylo_diag", isTRUE(fit$use$phylo_diag),
      "phylo_rr", isTRUE(fit$use$phylo_rr),
      "diag_species", isTRUE(fit$use$diag_species), "\n")
  ex <- extract_phylo_signal(fit)
  ci <- profile_ci_phylo_signal(fit)
  curve <- tryCatch(
    profile_phylo_signal(fit, trait_idx = 1L, n_grid = 5L),
    error = function(e) conditionMessage(e)
  )
  tv <- tryCatch(
    profile_ci_total_variance(fit, tier = "phy"),
    error = function(e) conditionMessage(e)
  )
  list(fit = fit, ex = ex, ci = ci, curve = curve, tv = tv)
}

wald_fit <- one_fit(
  "wald",
  value ~ 0 + trait +
    phylo_indep(0 + trait | species, tree = tree) +
    indep(0 + trait | species)
)
prof_fit <- one_fit(
  "profile",
  value ~ 0 + trait +
    phylo_latent(species, d = 1, tree = tree, unique = TRUE) +
    indep(0 + trait | species)
)

bind_ci <- function(tag, ci) {
  data.frame(
    formula = tag,
    trait = as.character(ci$trait),
    H2 = ci$H2,
    lower = ci$lower,
    upper = ci$upper,
    method = as.character(ci$method),
    stringsAsFactors = FALSE
  )
}
phylo_ci <- rbind(bind_ci("wald_indep", wald_fit$ci), bind_ci("profile_latent_unique", prof_fit$ci))
write.table(phylo_ci, file.path(out_dir, "phylo_profile_ci.csv"),
            sep = ",", quote = FALSE, row.names = FALSE)
print(phylo_ci)

squash <- function(x) {
  if (is.character(x) && length(x) == 1L) {
    gsub("[\r\n]+", " | ", x)
  } else {
    "OK_DATA_FRAME"
  }
}
save_frame <- function(tag, obj, path) {
  if (is.data.frame(obj)) {
    obj$formula <- tag
    write.table(obj, path, sep = ",", quote = FALSE, row.names = FALSE, append = file.exists(path),
                col.names = !file.exists(path))
  }
}
unlink(file.path(out_dir, "phylo_curve.csv"))
unlink(file.path(out_dir, "phylo_total_variance.csv"))
save_frame("wald_indep", wald_fit$curve, file.path(out_dir, "phylo_curve.csv"))
save_frame("profile_latent_unique", prof_fit$curve, file.path(out_dir, "phylo_curve.csv"))
save_frame("wald_indep", wald_fit$tv, file.path(out_dir, "phylo_total_variance.csv"))
save_frame("profile_latent_unique", prof_fit$tv, file.path(out_dir, "phylo_total_variance.csv"))
cat("CURVE class", class(prof_fit$curve), "\n")
if (is.data.frame(prof_fit$curve)) print(utils::head(prof_fit$curve, 20))
cat("TV class", class(prof_fit$tv), "\n")
if (is.data.frame(prof_fit$tv)) print(prof_fit$tv)
status <- data.frame(
  formula = c("wald_indep", "profile_latent_unique"),
  curve = c(squash(wald_fit$curve), squash(prof_fit$curve)),
  total_variance_phy = c(squash(wald_fit$tv), squash(prof_fit$tv)),
  stringsAsFactors = FALSE
)
write.table(status, file.path(out_dir, "phylo_call_status.csv"),
            sep = ",", quote = TRUE, row.names = FALSE)

prov <- c(
  "PROVENANCE",
  paste("generated", format(Sys.time(), tz = "UTC", usetz = TRUE)),
  paste("R", R.version.string),
  paste("gllvmTMB", as.character(packageVersion("gllvmTMB"))),
  "gllvmTMB_git c6a2bced70daa1b8cdf2e1fa7679a5ec3fe4d4d9",
  paste("ape", as.character(packageVersion("ape"))),
  paste("TMB", as.character(packageVersion("TMB"))),
  "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1",
  "TMB::openmp(1) after library(gllvmTMB), before any fit",
  "slope seed 12051; n_ind=16 n_traits=2 n_rep=4; d=1 unique=FALSE",
  "slope formula: value ~ 0 + trait + (0 + trait):x + latent(0 + trait + (0 + trait):x | individual, d = 1, unique = FALSE)",
  "slope unit=individual unit_obs=session_id trait=trait n_init=1 se=TRUE",
  paste("slope logLik", sprintf("%.17g", as.numeric(logLik(fit_s)))),
  paste("slope convergence", fit_s$opt$convergence, "pdHess", isTRUE(fit_s$sd_report$pdHess)),
  "phylo seed 1205; n_sp=8 n_site=4 n_trait=2",
  "phylo sd_phy=0.70,0.45 sd_non=0.35,0.55 sigma_eps=0.30 alpha=0.2,-0.1",
  "phylo unit=site cluster=species n_init=1 se=TRUE",
  paste("wald logLik", sprintf("%.17g", as.numeric(logLik(wald_fit$fit))),
        "pdHess", isTRUE(wald_fit$fit$sd_report$pdHess)),
  paste("profile logLik", sprintf("%.17g", as.numeric(logLik(prof_fit$fit))),
        "pdHess", isTRUE(prof_fit$fit$sd_report$pdHess)),
  "Fixtures are generated numeric outputs and the data that produced them.",
  "No gllvmTMB source is copied into this directory."
)
writeLines(prov, file.path(out_dir, "PROVENANCE.txt"))
cat("WROTE", out_dir, "\n")
