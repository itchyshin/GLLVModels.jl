#!/usr/bin/env Rscript
# Generate numeric pins for parity row miss_VP_gr (VP / gr / phylo_rr / spde aliases).
#
# Usage (repo root):
#   export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
#   export GLLVM_TMB_ROOT=/path/to/gllvmTMB
#   export GLLVMTMB_RLIB=/path/to/isolated-rlib   # optional, prepended
#   Rscript test/fixtures/parity_miss_VP_gr/generate_parity_miss_VP_gr.R

extra_lib <- Sys.getenv("GLLVMTMB_RLIB", unset = "")
if (!nzchar(extra_lib)) extra_lib <- Sys.getenv("R_LIBS", unset = "")
r_user <- Sys.getenv("R_LIBS_USER", unset = "")
pref <- unique(c(extra_lib, r_user))
pref <- pref[nzchar(pref)]
if (length(pref)) .libPaths(c(pref, .libPaths()))

if (!requireNamespace("gllvmTMB", quietly = TRUE)) {
  root <- Sys.getenv("GLLVM_TMB_ROOT", unset = "")
  if (!nzchar(root)) {
    stop("Install gllvmTMB or set GLLVM_TMB_ROOT to a checkout.", call. = FALSE)
  }
  devtools::load_all(root, quiet = TRUE)
}
if (!requireNamespace("jsonlite", quietly = TRUE)) {
  stop("The jsonlite package is required.", call. = FALSE)
}
suppressPackageStartupMessages({
  library(gllvmTMB)
  library(jsonlite)
})
TMB::openmp(1)

sha_gllvm <- tryCatch(
  system(sprintf("git -C %s rev-parse HEAD",
                 shQuote(Sys.getenv("GLLVM_TMB_ROOT", unset = getwd()))),
         intern = TRUE),
  error = function(e) NA_character_
)

set.seed(20261206L)

## --- phylo_rr vs phylo_latent (dense vcv, 8 tips) ---
if (!requireNamespace("ape", quietly = TRUE)) {
  stop("The ape package is required.", call. = FALSE)
}
tree <- ape::rcoal(8)
tree$tip.label <- paste0("sp", seq_len(8))
Cphy <- ape::vcv(tree, corr = TRUE)
n_traits <- 3L
m <- 8L
beta <- c(-0.2, 0.1, 0.3)
Lambda <- matrix(c(0.5, 0.2, -0.1, 0.0, 0.4, 0.3), nrow = n_traits, ncol = 2)
g <- MASS::mvrnorm(2L, mu = rep(0, m), Sigma = Cphy)
Ymat <- beta + Lambda %*% g + matrix(rnorm(n_traits * m, sd = 0.25), n_traits, m)
df <- data.frame(
  trait = factor(rep(paste0("t", 1:n_traits), each = m), levels = paste0("t", 1:n_traits)),
  value = as.vector(Ymat),
  species = factor(rep(tree$tip.label, times = n_traits), levels = tree$tip.label)
)

suppressWarnings({
  fit_latent <- gllvmTMB(
    value ~ 0 + trait + phylo_latent(species, d = 2),
    data = df, trait = "trait", unit = "species", cluster = "species",
    phylo_vcv = Cphy, family = gaussian(),
    control = gllvmTMBcontrol(n_init = 1L)
  )
  fit_rr <- gllvmTMB(
    value ~ 0 + trait + phylo_rr(species, d = 2),
    data = df, trait = "trait", unit = "species", cluster = "species",
    phylo_vcv = Cphy, family = gaussian(),
    control = gllvmTMBcontrol(n_init = 1L)
  )
})

phylo_case <- list(
  loglik_latent = as.numeric(logLik(fit_latent)),
  loglik_rr = as.numeric(logLik(fit_rr)),
  coef_latent = as.numeric(coef(fit_latent)),
  coef_names = names(coef(fit_latent)),
  value = df$value,
  trait = as.character(df$trait),
  species = as.character(df$species),
  tip_label = tree$tip.label,
  Cphy = Cphy,
  Lambda_latent = as.matrix(fit_latent$report$Lambda_phy),
  Lambda_rr = as.matrix(fit_rr$report$Lambda_phy),
  sigma_eps_latent = as.numeric(fit_latent$report$sigma_eps),
  sigma_eps_rr = as.numeric(fit_rr$report$sigma_eps),
  sigma2_eps_latent = as.numeric(fit_latent$report$sigma_eps)^2,
  sigma2_eps_rr = as.numeric(fit_rr$report$sigma_eps)^2
)

## --- gr vs phylo_indep(common) on proportional phylogenetic term ---
df2 <- df
suppressWarnings({
  fit_gr <- gllvmTMB(
    value ~ 0 + trait + gr(species),
    data = df2, trait = "trait", unit = "species", cluster = "species",
    phylo_vcv = Cphy, family = gaussian(),
    control = gllvmTMBcontrol(n_init = 1L)
  )
  fit_indep <- gllvmTMB(
    value ~ 0 + trait + phylo_indep(0 + trait | species, common = TRUE),
    data = df2, trait = "trait", unit = "species", cluster = "species",
    phylo_vcv = Cphy, family = gaussian(),
    control = gllvmTMBcontrol(n_init = 1L)
  )
})

gr_case <- list(
  loglik_gr = as.numeric(logLik(fit_gr)),
  loglik_phylo_indep = as.numeric(logLik(fit_indep))
)

## --- VP() on a minimal rr+diag two-level wide simulation ---
sim <- gllvmTMB::simulate_unit_trait(
  n_units = 4L, n_obs_per_unit = 4L, n_traits = n_traits,
  Lambda_B = matrix(sqrt(0.3), n_traits, 1L),
  Lambda_W = matrix(sqrt(0.15), n_traits, 1L),
  sigma2_eps = 0.2, seed = 20261206L)
dfw <- sim$data
fit_tl <- gllvmTMB(
  value ~ 0 + trait + latent(0 + trait | unit, d = 1, unique = FALSE) +
    indep(0 + trait | unit_observation),
  data = dfw, trait = "trait", unit = "unit",
  unit_obs = "unit_observation", family = gaussian(),
  control = gllvmTMBcontrol(n_init = 1L))
Mvp <- VP(fit_tl)

vp_case <- list(
  colnames = colnames(Mvp),
  rownames = rownames(Mvp),
  shares = as.vector(Mvp),
  loglik = as.numeric(logLik(fit_tl)),
  value = dfw$value,
  trait = as.character(dfw$trait),
  unit = as.character(dfw$unit),
  unit_observation = as.character(dfw$unit_observation)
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

## --- optional: spde(coords, trait) vs spatial_indep(0 + trait | coords) ---
spde_note <- NULL
spde_pair <- tryCatch({
  set.seed(20261206L)
  p <- n_traits
  n_sites <- 16L
  grid <- expand.grid(
    lon = seq(0, 1, length.out = 4L),
    lat = seq(0, 1, length.out = 4L)
  )
  beta_s <- c(0.3, -0.2, 0.5)
  z <- sin(2 * pi * grid$lon) + 0.5 * cos(2 * pi * grid$lat)
  lambda_s <- c(1.1, -0.6, 0.4)
  Ys <- matrix(NA_real_, p, n_sites)
  for (t in seq_len(p)) {
    Ys[t, ] <- beta_s[t] + lambda_s[t] * z + rnorm(n_sites, sd = 0.35)
  }
  traits <- paste0("t", seq_len(p))
  sites <- paste0("s", seq_len(n_sites))
  dfs <- data.frame(
    value = as.vector(Ys),
    trait = factor(rep(traits, times = n_sites), levels = traits),
    site = factor(rep(sites, each = p), levels = sites),
    lon = rep(grid$lon, each = p),
    lat = rep(grid$lat, each = p)
  )
  # fmesher mesh on the lattice, same pattern as the miss_spatial pin
  fm <- fmesher::fm_rcdt_2d_inla(
    loc = as.matrix(grid), cutoff = 0, extend = list(), refine = list()
  )
  mesh <- gllvmTMB::make_mesh(dfs, c("lon", "lat"), mesh = fm)
  ctl <- gllvmTMBcontrol(se = FALSE, n_init = 1L)
  fit_spde <- gllvmTMB(
    # spde(coords, trait) is rejected ('must be of the form lhs | group');
    # use the documented alias form spde(coords | trait).
    value ~ 0 + trait + spde(coords | trait),
    data = dfs, trait = "trait", unit = "site",
    family = gaussian(), mesh = mesh, control = ctl, silent = TRUE
  )
  fit_si <- gllvmTMB(
    value ~ 0 + trait + spatial_indep(0 + trait | coords),
    data = dfs, trait = "trait", unit = "site",
    family = gaussian(), mesh = mesh, control = ctl, silent = TRUE
  )
  # Dense copies of the TMB precision pieces. Julia can rebuild
  # Q = kappa^4 * M0 + 2 * kappa^2 * M1 + M2 (gllvmTMB simulate path).
  # M0=c0, M1=g1, M2=g2 from fmesher / make_mesh; A is the 48 x 44 projector.
  nodes <- as.matrix(fm$loc[, 1:2, drop = FALSE])
  tris <- as.matrix(fm$graph$tv)
  td <- fit_spde$tmb_data
  kappa <- as.numeric(fit_spde$report$kappa)
  log_tau <- as.numeric(fit_spde$report$log_tau_spde)
  tau <- exp(log_tau)
  range <- sqrt(8) / kappa
  # extract_Sigma spatial-indep scale: exp(-2 * log_tau_spde) = 1/tau^2
  tau_scale_variance <- exp(-2 * log_tau)
  list(
    loglik_spde = as.numeric(logLik(fit_spde)),
    loglik_spatial_indep = as.numeric(logLik(fit_si)),
    value = dfs$value,
    trait = as.character(dfs$trait),
    unit = as.character(dfs$site),
    lon = as.numeric(dfs$lon),
    lat = as.numeric(dfs$lat),
    nodes = nodes,
    tris = tris,
    kappa = kappa,
    log_kappa_spde = as.numeric(fit_spde$opt$par[["log_kappa_spde"]]),
    range = range,
    log_tau_spde = log_tau,
    tau = tau,
    tau_scale_variance = tau_scale_variance,
    sigma_eps = as.numeric(fit_spde$report$sigma_eps),
    b_fix = unname(fit_spde$opt$par[names(fit_spde$opt$par) == "b_fix"]),
    Q_formula = "kappa^4 * M0 + 2 * kappa^2 * M1 + M2",
    M0 = as.matrix(td$spde_M0),
    M1 = as.matrix(td$spde_M1),
    M2 = as.matrix(td$spde_M2),
    A = as.matrix(td$A_proj)
  )
}, error = function(e) {
  spde_note <<- paste0("skipped: ", conditionMessage(e))
  NULL
})
if (!is.null(spde_pair)) {
  out$spde_pair <- spde_pair
} else {
  message("optional spde pair ", spde_note)
}

toml_string <- function(x) {
  paste0('"', gsub("\\\\", "\\\\\\\\", gsub("\"", "\\\\\"", as.character(x), fixed = TRUE), fixed = TRUE), '"')
}
toml_num <- function(x) {
  if (length(x) != 1L) stop("toml_num expects a scalar")
  if (is.na(x) && !is.nan(x)) return("nan")
  if (is.nan(x)) return("nan")
  sprintf("%.16g", as.numeric(x))
}
toml_array_num <- function(xs) {
  paste0("[", paste(vapply(as.numeric(xs), toml_num, character(1)), collapse = ", "), "]")
}
toml_array_string <- function(xs) {
  paste0("[", paste(vapply(as.character(xs), toml_string, character(1)), collapse = ", "), "]")
}
toml_matrix <- function(M) {
  rows <- vapply(seq_len(nrow(M)), function(i) toml_array_num(M[i, ]), character(1))
  paste0("[\n  ", paste(rows, collapse = ",\n  "), "\n]")
}

write_toml <- function(obj, path) {
  con <- file(path, open = "wt")
  on.exit(close(con), add = TRUE)
  cat("# Generated from generate_parity_miss_VP_gr.R (same numbers as parity_miss_VP_gr.json)\n\n",
      file = con)
  write_section <- function(name, lst) {
    cat("[", name, "]\n", sep = "", file = con)
    for (key in names(lst)) {
      val <- lst[[key]]
      if (is.null(val)) next
      if (is.matrix(val)) {
        cat(key, " = ", toml_matrix(val), "\n", sep = "", file = con)
      } else if (is.character(val) && length(val) != 1L) {
        cat(key, " = ", toml_array_string(val), "\n", sep = "", file = con)
      } else if (is.character(val) && length(val) == 1L) {
        cat(key, " = ", toml_string(val), "\n", sep = "", file = con)
      } else if (is.numeric(val) && length(val) != 1L) {
        cat(key, " = ", toml_array_num(val), "\n", sep = "", file = con)
      } else if (is.numeric(val) || is.integer(val)) {
        cat(key, " = ", toml_num(val), "\n", sep = "", file = con)
      } else if (is.logical(val) && length(val) == 1L) {
        cat(key, " = ", if (isTRUE(val)) "true" else "false", "\n", sep = "", file = con)
      } else {
        stop("unhandled toml field ", name, "$", key)
      }
    }
    cat("\n", file = con)
  }
  write_section("provenance", obj$provenance)
  write_section("phylo_latent_twin", obj$phylo_latent_twin)
  write_section("gr_twin", obj$gr_twin)
  write_section("vp_twolevel", obj$vp_twolevel)
  if (!is.null(obj$spde_pair)) write_section("spde_pair", obj$spde_pair)
}

script_dir <- dirname(normalizePath(
  sub("--file=", "", grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE),
      fixed = TRUE)))
out_json <- file.path(script_dir, "parity_miss_VP_gr.json")
out_toml <- file.path(script_dir, "parity_miss_VP_gr.toml")
write(toJSON(out, auto_unbox = TRUE, pretty = TRUE, digits = 16), file = out_json)
write_toml(out, out_toml)
message("Wrote ", out_json)
message("Wrote ", out_toml)
if (!is.null(spde_note)) message("spde_pair ", spde_note)
