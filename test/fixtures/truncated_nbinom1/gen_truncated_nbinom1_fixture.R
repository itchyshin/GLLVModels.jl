# Generator for the zero-truncated NB1 fixture (refs #1649, row fam_truncated_nbinom1).
#
# Run:  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 Rscript gen_truncated_nbinom1_fixture.R
# Base R only (stats). Writes, next to this script:
#   density_grid.csv  per-cell log density, P(Y=0) and truncated mean on a (mu, phi, y) grid
#   data_Y.csv        p x n zero-truncated NB1 counts (long format: trait, site, y)
#   mle.csv           independent-trait shared-phi maximum likelihood (R optim), the
#                     R side of the Laplace-at-Lambda=0 marginal check
#   PROVENANCE.txt    versions, seed, command
#
# Why base R and not gllvmTMB: the gllvmTMB constructor `truncated_nbinom1()` exists
# (R/families.R) but the multivariate fitter rejects it ("Unsupported family"), and
# src/gllvmTMB.cpp has no family id for it. The reference here is therefore the
# distribution itself, written the way the gllvmTMB source writes its pieces:
#   NB1 size           = mu / phi                    (C++ fid 15: log_size = log_mu - log_phi)
#   log P(Y = 0)       = -(mu / phi) * log1p(phi)    (R/families.R truncated_nbinom1()$linkinv)
#   truncated mean     = mu / (-expm1(log P(Y = 0))) (same linkinv)
#   truncated log pmf  = log NB1(y) - log(1 - P(Y = 0))   (C++ fid 11 pattern, size = mu/phi)
# NB1 pmf itself comes from stats::dnbinom(y, size = mu/phi, mu = mu, log = TRUE).

options(digits = 17)
args <- commandArgs(trailingOnly = FALSE)
here <- dirname(sub("^--file=", "", args[grep("^--file=", args)]))
if (length(here) == 0 || !nzchar(here)) here <- "."

trunc_nb1_logpmf <- function(y, mu, phi) {
  size <- mu / phi
  log_p0 <- -(mu / phi) * log1p(phi)
  dnbinom(y, size = size, mu = mu, log = TRUE) - log(-expm1(log_p0))
}
trunc_nb1_mean <- function(mu, phi) mu / (-expm1(-(mu / phi) * log1p(phi)))

# --- 1. density grid -------------------------------------------------------
grid <- expand.grid(mu = c(0.05, 0.3, 1, 2.5, 8, 30),
                    phi = c(0.01, 0.2, 1, 4),
                    y = c(1L, 2L, 3L, 5L, 10L, 40L))
grid$logpmf <- trunc_nb1_logpmf(grid$y, grid$mu, grid$phi)
grid$log_p0 <- -(grid$mu / grid$phi) * log1p(grid$phi)
grid$mean_trunc <- trunc_nb1_mean(grid$mu, grid$phi)
write.csv(grid, file.path(here, "density_grid.csv"), row.names = FALSE)

# the pmf sums to one and its mean equals the R linkinv
chk <- sapply(c(0.3, 2.5, 8), function(mu) {
  y <- 1:5000
  w <- exp(trunc_nb1_logpmf(y, mu, 0.5))
  c(sum = sum(w), mean = sum(w * y), linkinv = trunc_nb1_mean(mu, 0.5))
})
stopifnot(all(abs(chk["sum", ] - 1) < 1e-10),
          all(abs(chk["mean", ] - chk["linkinv", ]) < 1e-9))

# --- 2. data: p traits, n sites, latent factor, zero-truncated NB1 ----------
set.seed(1205)
p <- 5L; n <- 80L
beta <- c(0.4, 0.9, 1.3, 0.6, 1.1)
lam <- c(0.5, -0.4, 0.3, 0.6, -0.2)
phi_true <- 0.6
z <- rnorm(n)
Y <- matrix(0L, p, n)
for (t in 1:p) for (i in 1:n) {
  mu <- exp(beta[t] + lam[t] * z[i])
  repeat {
    y <- rnbinom(1, size = mu / phi_true, mu = mu)
    if (y >= 1L) break
  }
  Y[t, i] <- y
}
long <- data.frame(trait = rep(1:p, times = n), site = rep(1:n, each = p),
                   y = as.vector(Y))
write.csv(long, file.path(here, "data_Y.csv"), row.names = FALSE)

# --- 3. R maximum likelihood: intercept per trait, one shared phi -----------
nll <- function(th) {
  b <- th[1:p]; phi <- exp(th[p + 1])
  -sum(vapply(1:p, function(t) sum(trunc_nb1_logpmf(Y[t, ], exp(b[t]), phi)), 0))
}
th0 <- c(log(rowMeans(Y)), 0)
fit <- optim(th0, nll, method = "BFGS", control = list(reltol = 1e-15, maxit = 5000))
for (k in 1:3) fit <- optim(fit$par, nll, method = "BFGS",
                            control = list(reltol = 1e-15, maxit = 5000))
cdgrad <- function(f, x, h = 1e-6) vapply(seq_along(x), function(j) {
  e <- replace(numeric(length(x)), j, h); (f(x + e) - f(x - e)) / (2 * h) }, 0)
H <- optimHess(fit$par, nll)
se <- sqrt(diag(solve(H)))
mle <- data.frame(name = c(paste0("beta", 1:p), "log_phi"), estimate = fit$par,
                  se_log_scale = se)
write.csv(mle, file.path(here, "mle.csv"), row.names = FALSE)
write.csv(data.frame(loglik = -fit$value, grad_max = max(abs(cdgrad(nll, fit$par))),
                     convergence = fit$convergence),
          file.path(here, "mle_summary.csv"), row.names = FALSE)

writeLines(c(
  "tool: R base stats (dnbinom, optim, optimHess)",
  paste("R:", R.version.string),
  "seed: set.seed(1205)",
  "command: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 Rscript gen_truncated_nbinom1_fixture.R",
  "gllvmTMB: not used; truncated_nbinom1() is refused by the fitter (see header)",
  "reference source: itchyshin/gllvmTMB main 1763c294 (R/families.R, src/gllvmTMB.cpp)"),
  file.path(here, "PROVENANCE.txt"))
cat("loglik", -fit$value, "grad_max", max(abs(cdgrad(nll, fit$par))), "\n")
