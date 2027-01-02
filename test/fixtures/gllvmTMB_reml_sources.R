## gllvmTMB Gaussian REML reference values for models with a known relatedness matrix among
## levels (kernel terms), for GLLVModels.jl tests. gllvmTMB adds 1e-8 to the diagonal of K.
## Run:
##   OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 Rscript gllvmTMB_reml_sources.R <output directory>
suppressPackageStartupMessages({library(gllvmTMB); library(jsonlite)})
TMB::openmp(1)
out <- file.path(commandArgs(TRUE)[1], "gllvmTMB_reml_sources.json")
p <- 3L
m <- 12L
ids <- sprintf("s%02d", 1:m)

## 12 related levels with 3 observations each, and one covariate.
set.seed(6101)
kernel <- function() {
  A <- matrix(rnorm(m * m), m)
  s <- seq(0.6, 1.8, length.out = m)
  K <- round(diag(s) %*% cov2cor(tcrossprod(A) / m + diag(0.5, m)) %*% diag(s), 6)
  K <- (K + t(K)) / 2
  dimnames(K) <- list(ids, ids)
  K
}
K <- kernel()
K2 <- kernel()
g <- rep(1:m, each = 3)
n <- length(g)
x <- round(rnorm(n), 3)
effect <- function(K, sd) (matrix(rnorm(p * m), p) %*% chol(K)) * sd
Y <- round(outer(c(0.9, -0.6, 0.5), drop(t(chol(K)) %*% rnorm(m)))[, g] + effect(K, c(0.5, 0.4, 0.4))[, g] +
  effect(K2, c(0.6, 0.5, 0.3))[, g] + effect(diag(m), c(0.3, 0.5, 0.4))[, g] +
  matrix(rnorm(p * n, sd = 0.5), p) + c(1, -1, 0.5) + outer(c(0.3, 0.3, 0.3), x), 6)
data <- data.frame(y = as.vector(Y), trait = factor(rep(paste0("t", 1:p), n)), x = rep(x, each = p),
  obs = factor(rep(1:n, each = p)), id = factor(rep(ids[g], each = p), levels = ids))

T0 <- "y ~ 0 + trait"
models <- list(
  dep = paste(T0, "+ kernel_dep(id, K = K, name = 'k')"),
  latent = paste(T0, "+ kernel_latent(id, K = K, d = 1, name = 'k')"),
  latent_unique = paste(T0, "+ kernel_latent(id, K = K, d = 1, unique = TRUE, name = 'k')"),
  indep = paste(T0, "+ kernel_indep(id, K = K, name = 'k')"),
  scalar = paste(T0, "+ kernel_indep(id, K = K, common = TRUE, name = 'k')"),
  latent_iid = paste(T0, "+ kernel_latent(id, K = K, d = 1, name = 'k') + indep(0 + trait | id)"),
  two_kernels = paste(T0, "+ kernel_latent(id, K = K, d = 1, name = 'k') + kernel_latent(id, K = K2, d = 1, name = 'e')"),
  covariate = paste(T0, "+ x + kernel_dep(id, K = K, name = 'k')"),
  empty_levels = paste(T0, "+ kernel_dep(id, K = K, name = 'k')"))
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
for (mn in names(models)) {
  dd <- data
  if (mn == "empty_levels") dd <- dd[!dd$id %in% c("s11", "s12"), ]
  set.seed(20261231)
  fit <- suppressMessages(suppressWarnings(gllvmTMB(as.formula(models[[mn]]), data = dd, trait = "trait",
    unit = "obs", cluster = "id", family = gaussian(), REML = TRUE, control = ctl, silent = TRUE)))
  obj <- fit$tmb_obj
  pl <- polish(obj, fit$opt$par)
  obj$fn(pl$par)
  full <- obj$env$last.par
  rp <- obj$report(full)
  ## Covariance of the means at the estimated variances: the b_fix block of the inverse Hessian of
  ## the random effects (sdreport would add the uncertainty of the variances).
  Vr <- solve(as.matrix(obj$env$spHess(full, random = TRUE)))
  b <- which(names(full)[obj$env$random] == "b_fix")
  keep <- grep("^(Sigma|sd|Lambda|sigma)", names(rp), value = TRUE)
  res[[mn]] <- list(formula = models[[mn]], N_observed = nrow(dd), logLik = -pl$value,
    beta_names = colnames(fit$X_fix), beta = unname(full[names(full) == "b_fix"]),
    beta_se = unname(sqrt(diag(Vr)[b])), max_gradient = pl$grad, hessian_min_eigen = pl$min_eigen,
    par = as.list(split(unname(pl$par), names(pl$par))), report = lapply(rp[keep], function(z) unname(as.vector(z))))
  cat(sprintf("%-16s ll=%.8f grad=%.1e min_eig=%.1e df=%d\n", mn, -pl$value, pl$grad, pl$min_eigen, length(pl$par)))
  cat("   ", paste(sapply(keep, function(k) paste0(k, "[", length(rp[[k]]), "]")), collapse = " "), "\n")
}
write_json(list(provenance = list(R = R.version.string, gllvmTMB = as.character(packageVersion("gllvmTMB")),
    TMB = as.character(packageVersion("TMB")), generated = format(Sys.time(), tz = "UTC", usetz = TRUE)),
  p = p, x = x, group = g, Y = as.vector(Y), K = as.vector(K), K2 = as.vector(K2), fits = res),
  out, digits = I(17), auto_unbox = TRUE, na = "null", null = "null")
