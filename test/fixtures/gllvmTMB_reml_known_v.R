## gllvmTMB Gaussian REML reference values for models with a known sampling covariance (meta_V),
## for GLLVModels.jl tests.
## Run:
##   OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 Rscript gllvmTMB_reml_known_v.R <output directory>
suppressPackageStartupMessages({library(gllvmTMB); library(jsonlite)})
TMB::openmp(1)
out <- file.path(commandArgs(TRUE)[1], "gllvmTMB_reml_known_v.json")

## One row per study and trait; traits run fastest. `rho` correlates the errors within a study.
sim <- function(seed, p, U, rho, d, unique, sigma, covariate) {
  set.seed(seed)
  n <- p * U
  study <- rep(1:U, each = p); trait <- rep(1:p, U)
  x <- round(rnorm(n), 3)
  v <- round(0.05 + 0.2 * runif(n), 4)
  V <- diag(v)
  if (rho != 0) for (s in 1:U) {
    i <- which(study == s)
    V[i, i] <- rho * sqrt(outer(v[i], v[i])); diag(V)[i] <- v[i]
  }
  u <- numeric(n)
  if (d > 0) {
    Lambda <- matrix(rnorm(p * d) * 0.7, p)
    z <- matrix(rnorm(U * d), d)
    u <- as.vector(Lambda %*% z)
    if (unique) u <- u + as.vector(matrix(rnorm(p * U), p) * sqrt(0.05 + 0.3 * runif(p)))
  }
  mean_ <- seq(-0.5, 0.8, length.out = p)[trait] + if (covariate) 0.4 * x else 0
  y <- mean_ + u + rnorm(n, 0, sigma) + as.vector(t(chol(V)) %*% rnorm(n))
  list(value = y, trait = trait, study = study, x = x, V = V, covariate = covariate, d = d, unique = unique)
}

models <- list(
  diag        = sim(6101, 3, 20, 0,    0, FALSE, 0.4, FALSE),
  block       = sim(6102, 3, 20, 0.5,  0, FALSE, 0.4, FALSE),
  covariate   = sim(6103, 3, 20, 0.5,  0, FALSE, 0.4, TRUE),
  latent1     = sim(6104, 3, 40, 0.5,  1, TRUE,  0.3, FALSE),
  latent1_x   = sim(6105, 3, 40, 0.35, 1, TRUE,  0.3, TRUE),
  latent1_only = sim(6106, 3, 40, 0.35, 1, FALSE, 0.3, FALSE),
  latent2     = sim(6107, 5, 60, 0.25, 2, TRUE,  0.0, FALSE))

ctl <- gllvmTMBcontrol(n_init = 6L, init_jitter = 0.3, se = TRUE,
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
  list(par = par, value = val, grad = max(abs(g)), H = (H + t(H)) / 2, min_eigen = min(e$values))
}

res <- list()
for (mn in names(models)) {
  m <- models[[mn]]
  p <- max(m$trait)
  V <- m$V
  dd <- data.frame(value = m$value, x = m$x, trait = factor(m$trait), study = factor(m$study))
  f <- "value ~ 0 + trait"
  if (m$covariate) f <- paste(f, "+ x")
  if (m$d > 0) f <- paste0(f, " + latent(0 + trait | study, d = ", m$d, "L",
                           if (m$unique) ")" else ", unique = FALSE)")
  f <- paste(f, "+ meta_V(V = V)")
  form <- as.formula(f)
  environment(form) <- list2env(list(V = V), parent = globalenv())
  set.seed(20261231)
  fit <- suppressMessages(suppressWarnings(gllvmTMB(form, data = dd, trait = "trait", unit = "study",
    known_V = V, family = gaussian(), REML = TRUE, control = ctl, silent = TRUE)))
  obj <- fit$tmb_obj
  pl <- polish(obj, fit$opt$par)
  ## The covariance between traits and the residual variance as functions of the parameters.
  total <- function(par) {
    obj$fn(par)
    r <- obj$report(obj$env$last.par)
    S <- if (m$d > 0) tcrossprod(as.matrix(r$Lambda_B)) else matrix(0, p, p)
    if (m$d > 0 && m$unique) S <- S + diag(as.numeric(r$sd_B)^2, p)
    c(as.vector(S), as.numeric(r$sigma_eps)[1]^2)
  }
  cov_par <- solve(pl$H)
  J <- sapply(seq_along(pl$par), function(i) {
    h <- 1e-5 * max(1, abs(pl$par[i])); e <- replace(numeric(length(pl$par)), i, h)
    (8 * (total(pl$par + e) - total(pl$par - e)) - (total(pl$par + 2 * e) - total(pl$par - 2 * e))) / (12 * h)
  })
  J <- matrix(J, p * p + 1)
  se <- sqrt(pmax(rowSums((J %*% cov_par) * J), 0))
  est <- total(pl$par)
  obj$fn(pl$par)
  full <- obj$env$last.par
  rp <- obj$report(full)
  sdr <- TMB::sdreport(obj, par.fixed = pl$par)
  sr <- summary(sdr, "random")
  LLt <- if (m$d > 0) tcrossprod(as.matrix(rp$Lambda_B)) else matrix(0, p, p)
  res[[mn]] <- list(formula = f, d = m$d, unique = m$unique, covariate = m$covariate,
    value = m$value, trait = m$trait, study = m$study, x = m$x, V = as.vector(V),
    logLik = -pl$value, beta_names = colnames(fit$X_fix),
    beta = unname(full[names(full) == "b_fix"]), se_beta = unname(sr[rownames(sr) == "b_fix", 2]),
    LLt = as.vector(LLt), psi = if (m$d > 0 && m$unique) I(as.numeric(rp$sd_B)^2) else I(numeric(0)),
    sigma_eps = as.numeric(rp$sigma_eps)[1], sigma_estimated = "log_sigma_eps" %in% names(pl$par),
    se_total = se[1:(p * p)], se_sigma2 = se[p * p + 1], max_gradient = pl$grad,
    hessian_min_eigen = pl$min_eigen)
  cat(sprintf("%-14s ll=%.8f grad=%.1e min_eig=%.1e sigma=%.6g est=%s sd(y)=%.6g\n", mn, -pl$value,
    pl$grad, pl$min_eigen, res[[mn]]$sigma_eps, res[[mn]]$sigma_estimated, sd(m$value)))
}
write_json(list(provenance = list(R = R.version.string, gllvmTMB = as.character(packageVersion("gllvmTMB")),
    TMB = as.character(packageVersion("TMB")), generated = format(Sys.time(), tz = "UTC", usetz = TRUE)),
  fits = res), out, digits = I(17), auto_unbox = TRUE, na = "null", null = "null")
