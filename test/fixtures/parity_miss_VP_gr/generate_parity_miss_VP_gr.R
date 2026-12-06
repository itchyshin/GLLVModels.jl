#!/usr/bin/env Rscript
# Generate numeric pins for parity row miss_VP_gr (VP / gr / phylo_rr / spde aliases).
#
# Usage (repo root):
#   export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
#   export R_LIBS_USER="${R_LIBS_USER:-$HOME/R/library}"
#   export GLLVM_TMB_ROOT="${GLLVM_TMB_ROOT:-/path/to/gllvmTMB}"
#   Rscript test/fixtures/parity_miss_VP_gr/generate_parity_miss_VP_gr.R

openmp_ok <- requireNamespace("TMB", quietly = TRUE)
if (openmp_ok) TMB::openmp(1)

.libPaths(c(Sys.getenv("R_LIBS_USER", unset = ""), .libPaths()))
if (!requireNamespace("gllvmTMB", quietly = TRUE)) {
  root <- Sys.getenv("GLLVM_TMB_ROOT", unset = "")
  if (!nzchar(root)) {
    stop("Install gllvmTMB or set GLLVM_TMB_ROOT to a checkout.", call. = FALSE)
  }
  devtools::load_all(root, quiet = TRUE)
}
if (!requireNamespace("jsonlite", quietly = TRUE)) {
  install.packages("jsonlite", repos = "https://cloud.r-project.org",
                   lib = Sys.getenv("R_LIBS_USER", unset = .libPaths()[1]))
}
suppressPackageStartupMessages({
  library(gllvmTMB)
  library(jsonlite)
})

sha_gllvm <- tryCatch(
  system(sprintf("git -C %s rev-parse HEAD",
                 shQuote(Sys.getenv("GLLVM_TMB_ROOT", unset = getwd()))),
         intern = TRUE),
  error = function(e) NA_character_
)

set.seed(20261206L)

## --- phylo_rr vs phylo_latent (dense vcv, 8 tips) ---
if (!requireNamespace("ape", quietly = TRUE)) {
  install.packages("ape", repos = "https://cloud.r-project.org",
                   lib = Sys.getenv("R_LIBS_USER", unset = .libPaths()[1]))
}
tree <- ape::rcoal(8)
tree$tip.label <- paste0("sp", seq_len(8))
Cphy <- ape::vcv(tree, corr = TRUE)
n_traits <- 3L
m <- 8L
beta <- c(-0.2, 0.1, 0.3)
Lambda <- matrix(c(0.5, 0.2, -0.1, 0.0, 0.4, 0.3), nrow = n_traits, ncol = 2)
g <- MASS::mvrnorm(2L, mu = rep(0, m), Sigma = Cphy)
Ymat <- beta + Lambda %*% t(g) + matrix(rnorm(n_traits * m, sd = 0.25), n_traits, m)
df <- data.frame(
  trait = factor(rep(paste0("t", 1:n_traits), each = m), levels = paste0("t", 1:n_traits)),
  value = as.vector(Ymat),
  species = factor(rep(tree$tip.label, times = n_traits), levels = tree$tip.label)
)

suppressWarnings({
  fit_latent <- gllvmTMB(
    value ~ 0 + trait + phylo_latent(species, d = 2),
    data = df, trait = "trait", unit = "species", cluster = "species",
    phylo_vcv = Cphy, family = gaussian(), control = gllvmTMBcontrol(
      map = list(theta_diag_B = factor(rep(NA, n_traits))),
      start = list(theta_rr_phy = gllvmTMB:::start_theta_rr(n_traits, 2L)))
  )
  fit_rr <- gllvmTMB(
    value ~ 0 + trait + phylo_rr(species, d = 2),
    data = df, trait = "trait", unit = "species", cluster = "species",
    phylo_vcv = Cphy, family = gaussian(), control = gllvmTMBcontrol(
      map = list(theta_diag_B = factor(rep(NA, n_traits))),
      start = list(theta_rr_phy = gllvmTMB:::start_theta_rr(n_traits, 2L)))
  )
})

phylo_case <- list(
  loglik_latent = as.numeric(logLik(fit_latent)),
  loglik_rr = as.numeric(logLik(fit_rr)),
  coef_latent = as.numeric(coef(fit_latent))
)

## --- gr vs phylo_indep(common) on proportional phylogenetic term ---
df2 <- df
suppressWarnings({
  fit_gr <- gllvmTMB(
    value ~ 0 + trait + gr(species),
    data = df2, trait = "trait", unit = "species", cluster = "species",
    phylo_vcv = Cphy, family = gaussian(),
    control = gllvmTMBcontrol(map = list(theta_rr_B = factor(rep(NA, n_traits))))
  )
  fit_indep <- gllvmTMB(
    value ~ 0 + trait + phylo_indep(0 + trait | species, common = TRUE),
    data = df2, trait = "trait", unit = "species", cluster = "species",
    phylo_vcv = Cphy, family = gaussian(),
    control = gllvmTMBcontrol(map = list(theta_rr_B = factor(rep(NA, n_traits))))
  )
})

gr_case <- list(
  loglik_gr = as.numeric(logLik(fit_gr)),
  loglik_phylo_indep = as.numeric(logLik(fit_indep))
)

## --- VP() on a minimal rr+diag two-level wide simulation ---
sim <- gllvmTMB::simulate_site_trait(
  n_sites = 4, n_species = 1, n_traits = n_traits,
  mean_species_per_site = 4, sigma2_eps = 0.2,
  sigma2_B = rep(0.3, n_traits), sigma2_W = rep(0.15, n_traits),
  rank_B = 1, rank_W = 1, seed = 20261206L)
dfw <- sim$data
fit_tl <- gllvmTMB(
  value ~ 0 + trait + latent(0 + trait | unit, d = 1, unique = FALSE) +
    indep(0 + trait | unit_obs),
  data = dfw, trait = "trait", unit = "unit", family = gaussian())
Mvp <- VP(fit_tl)

vp_case <- list(
  colnames = colnames(Mvp),
  shares = as.vector(Mvp)
)

out <- list(
  provenance = list(
    seed = 20261206L,
    gllvmTMB_sha = sha_gllvm,
    r_version = paste(R.version$major, R.version$minor, sep = ".")
  ),
  phylo_latent_twin = phylo_case,
  gr_twin = gr_case,
  vp_twolevel = vp_case
)

out_path <- file.path(
  dirname(normalizePath(
    sub("--file=", "", grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE), fixed = TRUE))),
  "parity_miss_VP_gr.json")
write(toJSON(out, auto_unbox = TRUE, pretty = TRUE), file = out_path)
message("Wrote ", out_path)