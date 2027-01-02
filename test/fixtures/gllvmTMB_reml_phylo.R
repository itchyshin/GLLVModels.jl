## gllvmTMB Gaussian REML reference values for models with a tree or pedigree between the
## columns of Y, for GLLVModels.jl tests (test/auto/test_gaussian_reml_phylo.jl).
## The pedigree and joint data are made here; the latent data (latent_*, made in Julia) are read
## from reml_phylo_2172/ beside this script. Run:
##   OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 Rscript gllvmTMB_reml_phylo.R <output directory>
## It writes <output directory>/gllvmTMB_reml_phylo.json and <output directory>/reml_phylo_2172/.
suppressPackageStartupMessages({library(gllvmTMB); library(ape); library(jsonlite)})
TMB::openmp(1)
here <- dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)))
dat <- file.path(here, "reml_phylo_2172")
out <- commandArgs(TRUE)[1]
new <- file.path(out, "reml_phylo_2172")
dir.create(new, showWarnings = FALSE, recursive = TRUE)
put <- function(x, f, sep) write.table(x, file.path(new, f), sep = sep, quote = FALSE, row.names = FALSE,
  col.names = FALSE)
long <- function(Y, sp, lev, ...) {
  p <- nrow(Y); m <- ncol(Y); traits <- paste0("t", 1:p)
  d <- data.frame(species = factor(rep(sp, each = p), levels = lev), trait = factor(rep(traits, m), levels = traits),
    obs = factor(rep(seq_len(m), each = p)), value = as.numeric(Y))
  more <- list(...)
  for (k in names(more)) d[[k]] <- rep(more[[k]], each = p)
  d
}

## Latent data: 22 of the 26 tips observed, unbalanced, 4 traits, one covariate.
tree <- read.tree(file.path(dat, "latent_tree.nwk"))
Y <- as.matrix(read.csv(file.path(dat, "latent_Y.csv"), header = FALSE))
obs <- read.csv(file.path(dat, "latent_obs.csv"), header = FALSE)
raw <- read.csv(file.path(dat, "latent_A.csv"), header = FALSE)
A <- as.matrix(raw[, -1]); dimnames(A) <- list(raw[[1]], raw[[1]])
df <- long(Y, obs[[1]], sort(unique(obs[[1]])), x = obs[[2]])
dmiss <- df; dmiss$value[c(2, 7, 11, 40)] <- NA
dlev <- df; dlev$species <- factor(dlev$species, levels = tree$tip.label)

## Pedigree: 10 founders, 30 offspring, parents drawn from earlier animals. The founders have
## no records.
set.seed(7)
ids <- sprintf("a%02d", 1:40); sire <- dam <- rep(NA_character_, 40)
for (i in 11:40) { pr <- sample(ids[1:(i - 1)], 2); sire[i] <- pr[1]; dam[i] <- pr[2] }
ped <- data.frame(id = ids, sire = sire, dam = dam)
write.csv(ped, file.path(new, "ped.csv"), row.names = FALSE, na = "")
Ap <- pedigree_to_A(ped)
osp <- c(rep(ids[9:28], each = 2), ids[29:40]); mm <- length(osp)
g <- t(chol(Ap)) %*% rnorm(40)
Yp <- c(.9, .6, -.6, .4) %o% as.numeric(g[match(osp, ids)]) + matrix(rnorm(4 * mm, sd = .5), 4, mm)
put(format(Yp, digits = 17), "ped_Y.csv", ",")
writeLines(osp, file.path(new, "ped_obs.txt"))
dp <- long(Yp, osp, ids[9:40])

## Joint data: 20 species with 4 columns each and a grouping with 6 levels that crosses them.
set.seed(42)
n <- 20; reps <- 4
tr <- rcoal(n); tr$tip.label <- paste0("s", 1:n); Aj <- vcv(tr, corr = TRUE)
u <- as.vector(t(chol(Aj)) %*% rnorm(n)); grp <- factor(sample(1:6, n * reps, TRUE))
sp <- factor(rep(rownames(Aj), each = reps), levels = rownames(Aj))
Yj <- sapply(1:(n * reps), function(j) c(1, -0.7, 0.5) * u[as.integer(sp[j])] + rnorm(3, 0, 0.6))
Yj <- Yj + matrix(rnorm(3 * 6, 0, 0.7), 3, 6)[, as.integer(grp)]
put(t(Yj), "joint_Y.tsv", "\t")
put(Aj, "joint_A.tsv", "\t")
put(cbind(rep(1:n, each = reps), as.integer(grp)), "joint_idx.tsv", "\t")
dj <- long(Yj, as.character(sp), rownames(Aj), grp = as.character(grp))

## Newton polish on gllvmTMB's own REML objective.
polish <- function(obj, par, maxit = 30L) {
  val <- obj$fn(par); g <- obj$gr(par)
  for (i in seq_len(maxit)) {
    if (max(abs(g)) < 1e-8) break
    H <- stats::optimHess(par, obj$fn, obj$gr)
    e <- eigen((H + t(H)) / 2, symmetric = TRUE)
    lam <- pmax(abs(e$values), 1e-6)
    step <- drop(e$vectors %*% (crossprod(e$vectors, drop(g)) / lam))
    ok <- FALSE
    for (a in 0.5^(0:12)) {
      cand <- par - a * step
      v <- obj$fn(cand)
      if (is.finite(v) && v <= val + 1e-10) {
        gc <- obj$gr(cand)
        if (v < val - 1e-12 || max(abs(gc)) < max(abs(g))) { ok <- TRUE; break }
      }
    }
    if (!ok) break
    par <- cand; val <- v; g <- gc
  }
  list(par = par, value = val, grad = max(abs(g)))
}

ctl <- gllvmTMBcontrol(n_init = 6L, init_jitter = 0.3, se = FALSE,
  optArgs = list(control = list(rel.tol = 1e-14, x.tol = 1e-12, sing.tol = 1e-14, eval.max = 5000L, iter.max = 3000L)))
fit1 <- function(formula, data, unit = "species", ...) {
  set.seed(20261231)
  fit <- suppressMessages(suppressWarnings(gllvmTMB(formula, data = data, trait = "trait", unit = unit,
    cluster = "species", family = gaussian(), REML = TRUE, control = ctl, silent = TRUE, ...)))
  obj <- fit$tmb_obj
  pl <- polish(obj, fit$opt$par)
  ## The tree covariance, and the residual variance of each trait (the shared one, plus the
  ## per-trait diagonal at the level of the column where the model has it).
  parts <- function(par) {
    obj$fn(par)
    r <- obj$report(obj$env$last.par)
    S <- tcrossprod(as.matrix(r$Lambda_phy))
    if ("log_sd_phy_diag" %in% names(par)) S <- S + diag(as.numeric(r$sd_phy_diag)^2, nrow(S))
    list(S = S, r = r)
  }
  at <- parts(pl$par)
  full <- obj$env$last.par
  ## Covariance of the means at the estimated variances: the b_fix block of the inverse Hessian of
  ## the random effects.
  Vr <- solve(as.matrix(obj$env$spHess(full, random = TRUE)))
  b <- which(names(full)[obj$env$random] == "b_fix")
  ## Standard errors of the tree covariance: observed information of the restricted likelihood
  ## (inverse Hessian in the variance parameters) and the delta method. Not at a boundary.
  H <- stats::optimHess(pl$par, obj$fn, obj$gr)
  H <- (H + t(H)) / 2
  low <- min(eigen(H, symmetric = TRUE, only.values = TRUE)$values)
  se <- NULL
  if (low > 1e-3) {
    J <- sapply(seq_along(pl$par), function(i) {
      h <- replace(numeric(length(pl$par)), i, 1e-5)
      as.vector(parts(pl$par + h)$S - parts(pl$par - h)$S) / 2e-5
    })
    se <- sqrt(rowSums((J %*% solve(H)) * J))
  }
  res <- list(logLik = -pl$value, max_gradient = pl$grad, hessian_min_eigen = low,
    beta_names = colnames(fit$X_fix), beta = unname(full[names(full) == "b_fix"]),
    beta_se = unname(sqrt(diag(Vr)[b])), Sigma_phy = as.vector(at$S), Sigma_phy_se = se,
    sigma_eps = at$r$sigma_eps[1], sd_B = as.numeric(at$r$sd_B), sd_W = as.numeric(at$r$sd_W))
  cat(sprintf("%.9f grad=%.1e min_eig=%.1e se=%s  %s\n", res$logLik, pl$grad, low, !is.null(se),
    paste(deparse(formula[[3]]), collapse = " ")))
  res
}

res <- list(
  latent_d1 = fit1(value ~ 0 + trait + phylo_latent(species, d = 1, tree = tree), df),
  latent_d2 = fit1(value ~ 0 + trait + phylo_latent(species, d = 2, tree = tree), df),
  latent_unique = fit1(value ~ 0 + trait + phylo_latent(species, d = 1, tree = tree, unique = TRUE), df),
  latent_x = fit1(value ~ 0 + trait + x + phylo_latent(species, d = 1, tree = tree), df),
  latent_vcv = fit1(value ~ 0 + trait + phylo_latent(species, d = 1, vcv = A), df),
  latent_missing = fit1(value ~ 0 + trait + phylo_latent(species, d = 1, tree = tree), dmiss),
  latent_unused = fit1(value ~ 0 + trait + phylo_latent(species, d = 1, tree = tree), dlev),
  latent_per_trait = fit1(value ~ 0 + trait + phylo_latent(species, d = 1, tree = tree) +
    indep(0 + trait | obs), df, unit = "obs"),
  ped = fit1(value ~ 0 + trait + animal_latent(species, d = 1, pedigree = ped), dp),
  joint = fit1(value ~ 0 + trait + phylo_latent(species, d = 1, vcv = Aj), dj, unit = "obs"),
  joint_grouped = fit1(value ~ 0 + trait + phylo_latent(species, d = 1, vcv = Aj) +
    indep(0 + trait | grp), dj, unit = "obs", unit_obs = "grp"),
  joint_per_trait = fit1(value ~ 0 + trait + phylo_latent(species, d = 1, vcv = Aj) +
    indep(0 + trait | obs) + indep(0 + trait | grp), dj, unit = "obs", unit_obs = "grp"))
write_json(list(provenance = list(R = R.version.string, gllvmTMB = as.character(packageVersion("gllvmTMB")),
    TMB = as.character(packageVersion("TMB")), generated = format(Sys.time(), tz = "UTC", usetz = TRUE)),
  fits = res), file.path(out, "gllvmTMB_reml_phylo.json"), digits = I(17), auto_unbox = TRUE, na = "null",
  null = "null", pretty = TRUE)
