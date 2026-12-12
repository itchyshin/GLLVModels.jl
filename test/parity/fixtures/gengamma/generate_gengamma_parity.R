# Numeric reference for the Prentice (1974) generalised gamma in the mean
# parameterisation documented by gllvmTMB::gengamma().
#
# gllvmTMB's constructor is exported and the multivariate fitter rejects the
# family (FAM-19, constructor-only), so this script does not call gllvmTMB().
# It evaluates the published density and an independent-trait fit, and it
# checks the two closed forms that the parameterisation claims:
#   Q == sigma  ->  stats::dgamma(shape = 1/sigma^2, scale = mean * sigma^2)
#   Q -> 0      ->  stats::dlnorm(meanlog = log(mean) - sigma^2/2, sdlog = sigma)
#
# The cutoff abs(Q) < 1e-8 is the lognormal branch. It matches
# GLLVModels._GENGAMMA_Q0.
#
# Environment: OPENBLAS_NUM_THREADS=1, OMP_NUM_THREADS=1.
# Usage (from the repo root):
#   Rscript test/parity/fixtures/gengamma/generate_gengamma_parity.R

args_ok <- TRUE
if (!is.null(Sys.getenv("OPENBLAS_NUM_THREADS")) &&
    nzchar(Sys.getenv("OPENBLAS_NUM_THREADS")) &&
    Sys.getenv("OPENBLAS_NUM_THREADS") != "1") {
  args_ok <- FALSE
}

Q0 <- 1e-8

gengamma_logpdf <- function(y, mean, sigma, Q) {
  n <- max(length(y), length(mean), length(sigma), length(Q))
  y <- rep(y, length.out = n)
  mean <- rep(mean, length.out = n)
  sigma <- rep(sigma, length.out = n)
  Q <- rep(Q, length.out = n)
  out <- rep(NA_real_, n)
  for (i in seq_len(n)) {
    yi <- y[i]
    m <- mean[i]
    s <- sigma[i]
    q <- Q[i]
    if (!(is.finite(yi) && is.finite(m) && is.finite(s) && is.finite(q))) {
      out[i] <- NaN
      next
    }
    if (!(yi > 0 && m > 0 && s > 0)) {
      out[i] <- NaN
      next
    }
    if (!(1 + s * q > 0)) {
      out[i] <- NaN
      next
    }
    if (abs(q) < Q0) {
      out[i] <- stats::dlnorm(yi, meanlog = log(m) - 0.5 * s * s,
                              sdlog = s, log = TRUE)
      next
    }
    k <- q^-2
    log_theta <- log(m) - lgamma(k + s / q) + lgamma(k)
    location <- log_theta + log(k) * s / q
    qw <- q * (log(yi) - location) / s
    out[i] <- -log(s * yi) + log(abs(q)) * (1 - 2 * k) +
      k * (qw - exp(qw)) - lgamma(k)
  }
  out
}

oracle_logpdf <- function(y, mean, sigma, Q) {
  if (!(is.finite(y) && is.finite(mean) && is.finite(sigma) && is.finite(Q))) {
    return(list(value = NA_real_, name = "none"))
  }
  if (!(y > 0 && mean > 0 && sigma > 0 && (1 + sigma * Q > 0))) {
    return(list(value = NA_real_, name = "none"))
  }
  if (abs(Q) < Q0) {
    return(list(
      value = stats::dlnorm(y, meanlog = log(mean) - 0.5 * sigma^2,
                            sdlog = sigma, log = TRUE),
      name = "dlnorm"))
  }
  if (abs(Q - sigma) <= 1e-12 * max(1, abs(sigma))) {
    return(list(
      value = stats::dgamma(y, shape = 1 / sigma^2, scale = mean * sigma^2,
                            log = TRUE),
      name = "dgamma"))
  }
  list(value = NA_real_, name = "none")
}

fmt <- function(x) {
  if (length(x) != 1L) stop("fmt expects a scalar")
  if (is.na(x) && !is.nan(x)) return("NA")
  if (is.nan(x)) return("NaN")
  sprintf("%.17g", x)
}

root <- "test/parity/fixtures/gengamma"
if (!dir.exists(root)) dir.create(root, recursive = TRUE)

# --- density grid -----------------------------------------------------------
means <- c(0.5, 2, 10)
sigmas <- c(0.4, 0.8, 1.2)
Qs <- c(-0.3, 0, 1e-9, 0.4, 0.8, 1.2)
ys <- c(0.25, 1, 4)
grid <- list()
add <- function(y, mean, sigma, Q) {
  lp <- gengamma_logpdf(y, mean, sigma, Q)
  ora <- oracle_logpdf(y, mean, sigma, Q)
  grid[[length(grid) + 1L]] <<- data.frame(
    y = y, mean = mean, sigma = sigma, Q = Q,
    logpdf = lp, oracle = ora$value, oracle_name = ora$name,
    stringsAsFactors = FALSE)
}
for (m in means) for (s in sigmas) for (q in Qs) for (y in ys) add(y, m, s, q)
# Explicit invalid cells. The density is NaN; there is no oracle.
add(0, 2, 0.5, 0.5)
add(-1, 2, 0.5, 0.5)
add(1, -2, 0.5, 0.5)
add(1, 2, -0.5, 0.5)
add(1, 2, 0.5, -3) # 1 + 0.5*(-3) = -0.5, mean does not exist

grid_df <- do.call(rbind, grid)
grid_path <- file.path(root, "gengamma_logpdf_grid.csv")
hdr <- c("y", "mean", "sigma", "Q", "logpdf", "oracle", "oracle_name")
lines <- vapply(seq_len(nrow(grid_df)), function(i) {
  paste(c(fmt(grid_df$y[i]), fmt(grid_df$mean[i]), fmt(grid_df$sigma[i]),
          fmt(grid_df$Q[i]), fmt(grid_df$logpdf[i]), fmt(grid_df$oracle[i]),
          grid_df$oracle_name[i]), collapse = ",")
}, character(1))
writeLines(c(paste(hdr, collapse = ","), lines), grid_path)

oracle_rows <- grid_df$oracle_name != "none"
oracle_diff <- abs(grid_df$logpdf[oracle_rows] - grid_df$oracle[oracle_rows])
cat(sprintf("grid rows: %d; oracle rows: %d; max |formula - oracle| = %.3e\n",
            nrow(grid_df), sum(oracle_rows), max(oracle_diff)))

# --- independent traits -----------------------------------------------------
# Same simulator the Julia recovery test uses: u ~ Gamma(k, scale = 1/k),
# y = exp(location) * u^(sigma/Q).
rgengamma <- function(n, mean, sigma, Q) {
  if (abs(Q) < Q0) {
    return(stats::rlnorm(n, meanlog = log(mean) - 0.5 * sigma^2, sdlog = sigma))
  }
  k <- Q^-2
  location <- log(mean) - lgamma(k + sigma / Q) + lgamma(k) + log(k) * sigma / Q
  u <- stats::rgamma(n, shape = k, scale = 1 / k)
  exp(location) * u^(sigma / Q)
}

set.seed(20261206)
mu <- c(1.5, 3.0, 0.8)
sigma <- c(0.45, 0.60, 0.35)
Q <- c(0.70, 1.10, -0.25)
p <- length(mu)
n <- 80L
Y <- matrix(NA_real_, p, n)
for (t in seq_len(p)) Y[t, ] <- rgengamma(n, mu[t], sigma[t], Q[t])

y_path <- file.path(root, "gengamma_independent_Y.csv")
y_lines <- apply(Y, 1, function(row) paste(sprintf("%.17g", row), collapse = ","))
writeLines(y_lines, y_path)

eta <- log(mu) # log link
ll_true <- sum(gengamma_logpdf(as.vector(Y),
                               as.vector(matrix(mu, p, n)),
                               as.vector(matrix(sigma, p, n)),
                               as.vector(matrix(Q, p, n))))

fit_one <- function(y) {
  nll <- function(theta) {
    m <- exp(theta[1])
    s <- exp(theta[2])
    q <- theta[3]
    lp <- gengamma_logpdf(y, m, s, q)
    if (any(!is.finite(lp))) return(1e12)
    -sum(lp)
  }
  start <- c(log(mean(y)), log(0.5), 0.5)
  opt <- stats::optim(start, nll, method = "BFGS",
                      control = list(maxit = 200, reltol = 1e-12))
  list(mu = exp(opt$par[1]), sigma = exp(opt$par[2]), Q = opt$par[3],
       eta = log(exp(opt$par[1])), # log link: eta = log(mu)
       loglik = -opt$value, converged = isTRUE(opt$convergence == 0L),
       iterations = if (is.null(opt$counts)) NA_integer_ else unname(opt$counts[["function"]]))
}

fits <- lapply(seq_len(p), function(t) fit_one(Y[t, ]))
ll_hat <- sum(vapply(fits, function(f) f$loglik, 0))

fit_path <- file.path(root, "gengamma_independent_fit.csv")
fit_hdr <- paste(c("trait", "mu_true", "sigma_true", "Q_true", "eta_true",
                   "mu_hat", "sigma_hat", "Q_hat", "eta_hat",
                   "loglik_hat", "loglik_true_total", "converged", "fn_evals"),
                 collapse = ",")
fit_lines <- vapply(seq_len(p), function(t) {
  f <- fits[[t]]
  paste(c(as.character(t),
          fmt(mu[t]), fmt(sigma[t]), fmt(Q[t]), fmt(eta[t]),
          fmt(f$mu), fmt(f$sigma), fmt(f$Q), fmt(f$eta),
          fmt(f$loglik), fmt(ll_true), if (f$converged) "1" else "0",
          fmt(f$iterations)), collapse = ",")
}, character(1))
writeLines(c(fit_hdr, fit_lines), fit_path)

cat(sprintf("true-parameter loglik = %.17g\n", ll_true))
cat(sprintf("fitted loglik         = %.17g\n", ll_hat))
for (t in seq_len(p)) {
  f <- fits[[t]]
  cat(sprintf("trait %d conv=%s mu %.6f->%.6f sigma %.6f->%.6f Q %.6f->%.6f ll %.8f\n",
              t, f$converged, mu[t], f$mu, sigma[t], f$sigma, Q[t], f$Q, f$loglik))
}

prov <- c(
  "PROVENANCE",
  "generator: test/parity/fixtures/gengamma/generate_gengamma_parity.R",
  paste0("R: ", R.version.string),
  paste0("BLAS: ", sessionInfo()$BLAS),
  paste0("LAPACK: ", sessionInfo()$LAPACK),
  "seed: 20261206",
  "threads: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1",
  "gllvmTMB: constructor gengamma() at main 79f276a56ed3c2c48fadc38c96e6e0feb514a668 (R/families.R). No density is evaluated there; FAM-19 is constructor-only.",
  "parameterisation: Prentice 1974, mean E[y], scale sigma, shape Q. |Q| < 1e-8 is the lognormal limit.",
  "oracles: stats::dgamma when Q == sigma; stats::dlnorm when |Q| < 1e-8.",
  "fit: per-trait stats::optim BFGS, start (log(mean(y)), log(0.5), 0.5), reltol 1e-12, maxit 200, log link.",
  "command: Rscript test/parity/fixtures/gengamma/generate_gengamma_parity.R",
  paste0("grid max |formula - oracle|: ", sprintf("%.3e", max(oracle_diff))),
  paste0("independent loglik at truth: ", sprintf("%.17g", ll_true)),
  paste0("independent fitted loglik: ", sprintf("%.17g", ll_hat))
)
writeLines(prov, file.path(root, "PROVENANCE"))
cat("wrote", grid_path, "\n")
cat("wrote", y_path, "\n")
cat("wrote", fit_path, "\n")
if (!args_ok) warning("OPENBLAS_NUM_THREADS was not 1")
