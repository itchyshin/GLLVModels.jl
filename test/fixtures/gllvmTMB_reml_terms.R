## gllvmTMB Gaussian REML reference values for models with named random terms, for GLLVModels.jl tests.
## Run:
##   OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 Rscript gllvmTMB_reml_terms.R <output directory>
suppressPackageStartupMessages({library(gllvmTMB); library(jsonlite)})
TMB::openmp(1)
out <- file.path(commandArgs(TRUE)[1], "gllvmTMB_reml_terms.json")
p <- 4L
traits <- paste0("t", 1:p)

## 24 units of 4 observations; 2 observations share a sampling occasion; crossed clusters.
set.seed(5101)
n <- 96L
unit <- rep(1:24, each = 4); occ <- rep(1:48, each = 2)
cl <- sample(rep(1:12, 8)); cl2 <- sample(rep(1:8, 12))
x <- round(rnorm(n), 3)
re <- function(L, sd) matrix(rnorm(p * L), p) * sd
base <- matrix(rnorm(p * n), p) * 0.5 + c(0.5, -0.3, 0.2, 0.8)
Y_group <- base + (c(0.9, 0.6, -0.5, 0.4) %*% t(rnorm(24)) + re(24, 0.5))[, unit] +
  re(48, 0.45)[, occ] + re(12, 0.6)[, cl] + re(8, 0.4)[, cl2]
Y_slope <- base + re(24, 0.7)[, unit] + sweep(re(24, 0.5)[, unit], 2, x, `*`)
b <- matrix(c(0.8, 0.5, 0, 0.6), 2) %*% matrix(rnorm(2 * 9), 2)
Y_coef <- matrix(rnorm(9 * 30), 9) * 0.5 + t(cbind(1, x[1:30]) %*% b) + 0.3
long <- function(Y, extra) {
  m <- ncol(Y)
  d <- data.frame(obs = rep(seq_len(m), each = nrow(Y)), trait = rep(seq_len(nrow(Y)), m), value = as.vector(Y))
  for (nm in names(extra)) d[[nm]] <- extra[[nm]][d$obs]
  d
}
ids <- list(unit = unit, occ = occ, cl = cl, cl2 = cl2, x = x)
punch <- function(d, seed) { set.seed(seed); d$value[sample(nrow(d), round(0.08 * nrow(d)))] <- NA; d }
data <- list(group = long(Y_group, ids), slope = long(Y_slope, ids), coef = long(Y_coef, list(unit = 1:30, x = x[1:30])))
data$group_missing <- punch(data$group, 5102)
data$slope_missing <- punch(data$slope, 5103)
data$coef_missing <- punch(data$coef, 5104)

T0 <- "value ~ 0 + trait"
models <- list(
  latent_unique_cluster = list(f = paste(T0, "+ latent(0 + trait | unit, d = 1, unique = TRUE) + indep(0 + trait | cl)"), data = c("group", "group_missing")),
  dep_occasion_cluster2 = list(f = paste(T0, "+ dep(0 + trait | unit) + indep(0 + trait | occ) + indep(0 + trait | cl2)"), data = c("group", "group_missing")),
  indep_common = list(f = paste(T0, "+ indep(0 + trait | unit, common = TRUE) + indep(0 + trait | cl)"), data = "group"),
  slope = list(f = paste(T0, "+ unique(0 + trait + (0 + trait):x | unit)"), data = c("slope", "slope_missing")),
  slope_fixed_x = list(f = paste(T0, "+ (0 + trait):x + unique(0 + trait + (0 + trait):x | unit)"), data = "slope"),
  coef_full = list(f = "value ~ 1 + x + column_coef(1 + x | trait)", data = c("coef", "coef_missing")),
  coef_diagonal = list(f = "value ~ 1 + x + column_coef(1 + x || trait)", data = "coef"),
  coef_slope = list(f = "value ~ 1 + x + column_coef(0 + x | trait)", data = "coef"))
ctl <- gllvmTMBcontrol(n_init = 6L, init_jitter = 0.3, se = FALSE,
  optArgs = list(control = list(rel.tol = 1e-14, x.tol = 1e-12, sing.tol = 1e-14, eval.max = 5000L, iter.max = 3000L)))

## Newton polish on gllvmTMB's own REML objective.
polish <- function(obj, par, maxit = 15L) {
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
  H <- stats::optimHess(par, obj$fn, obj$gr)
  e <- eigen((H + t(H)) / 2, symmetric = TRUE)
  gain <- 0.5 * sum(drop(crossprod(e$vectors, drop(g)))^2 / pmax(abs(e$values), 1e-6))
  list(par = par, value = val, grad = max(abs(g)), gain = gain,
       grad_at = names(par)[which.max(abs(g))], min_eigen = min(e$values))
}


res <- list()
for (mn in names(models)) for (dn in models[[mn]]$data) {
  dd <- data[[dn]]
  for (nm in intersect(c("unit", "occ", "cl", "cl2", "obs", "trait"), names(dd))) dd[[nm]] <- factor(dd[[nm]])
  set.seed(20261231)
  args <- list(as.formula(models[[mn]]$f), data = dd, trait = "trait", unit = "unit", family = gaussian(),
               REML = TRUE, control = ctl, silent = TRUE)
  if (grepl("occ", models[[mn]]$f)) args$unit_obs <- "occ"
  if (grepl("| cl)", models[[mn]]$f, fixed = TRUE)) args$cluster <- "cl"
  if (grepl("| cl2)", models[[mn]]$f, fixed = TRUE)) args$cluster2 <- "cl2"
  key <- paste(mn, dn, sep = "__")
  fit <- tryCatch(suppressMessages(suppressWarnings(do.call(gllvmTMB, args))), error = function(e) e)
  if (inherits(fit, "error")) { cat(key, "ERROR:", conditionMessage(fit), "\n"); next }
  obj <- fit$tmb_obj
  pl <- polish(obj, fit$opt$par)
  obj$fn(pl$par)
  full <- obj$env$last.par
  rp <- obj$report(full)
  keep <- grep("^(Sigma|sd|Lambda|sigma)", names(rp), value = TRUE)
  res[[key]] <- list(formula = models[[mn]]$f, N_observed = sum(!is.na(dd$value)), logLik = -pl$value,
    beta_names = colnames(fit$X_fix), beta = unname(full[names(full) == "b_fix"]),
    max_gradient = pl$grad, hessian_min_eigen = pl$min_eigen, par = as.list(split(unname(pl$par), names(pl$par))),
    report = lapply(rp[keep], function(z) unname(as.vector(z))))
  cat(sprintf("%-40s ll=%.8f grad=%.1e min_eig=%.1e df=%d\n", key, -pl$value, pl$grad, pl$min_eigen, length(pl$par)))
  cat("   ", paste(sapply(keep, function(k) paste0(k, "[", length(rp[[k]]), "]")), collapse = " "), "\n")
}
write_json(list(provenance = list(R = R.version.string, gllvmTMB = as.character(packageVersion("gllvmTMB")),
    TMB = as.character(packageVersion("TMB")), generated = format(Sys.time(), tz = "UTC", usetz = TRUE)),
  data = data, fits = res), out, digits = I(17), auto_unbox = TRUE, na = "null", null = "null", dataframe = "columns")
