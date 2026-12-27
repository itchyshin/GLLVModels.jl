# REFERENCE-FORMULA fixtures for the gengamma extensions.
#
# gllvmTMB main 79f276a has no template case for gengamma, delta_gengamma,
# gamma_mix, lognormal_mix, or nbinom2_mix (constructor-only). This script
# does not call gllvmTMB(). It writes base-R oracles and independent
# optim() fits of the formulas in test/helpers/gengamma_extensions.jl.
#
# Environment: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1.
#   Rscript test/parity/fixtures/gengamma/generate_gengamma_extensions.R

if (nzchar(Sys.getenv("OPENBLAS_NUM_THREADS")) &&
    Sys.getenv("OPENBLAS_NUM_THREADS") != "1") {
  warning("OPENBLAS_NUM_THREADS was not 1")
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
    yi <- y[i]; m <- mean[i]; s <- sigma[i]; q <- Q[i]
    if (!(is.finite(yi) && is.finite(m) && is.finite(s) && is.finite(q) &&
          yi > 0 && m > 0 && s > 0 && (1 + s * q > 0))) {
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

rgengamma <- function(n, mean, sigma, Q) {
  if (abs(Q) < Q0) {
    return(stats::rlnorm(n, meanlog = log(mean) - 0.5 * sigma^2, sdlog = sigma))
  }
  k <- Q^-2
  location <- log(mean) - lgamma(k + sigma / Q) + lgamma(k) + log(k) * sigma / Q
  u <- stats::rgamma(n, shape = k, scale = 1 / k)
  exp(location) * u^(sigma / Q)
}

fmt <- function(x) {
  if (length(x) != 1L) stop("fmt expects a scalar")
  if (is.na(x) && !is.nan(x)) return("NA")
  if (is.nan(x)) return("NaN")
  sprintf("%.17g", x)
}

fmt_row <- function(xs) paste(vapply(xs, fmt, character(1)), collapse = ",")

root <- "test/parity/fixtures/gengamma"
if (!dir.exists(root)) dir.create(root, recursive = TRUE)

# --- Gauss-Hermite, probabilists, Normal(0, 1) nodes ----------------------
gh_normal_rule <- function(n) {
  J <- matrix(0, n, n)
  if (n > 1L) {
    off <- sqrt(seq_len(n - 1L))
    J[cbind(seq_len(n - 1L), seq_len(n - 1L) + 1L)] <- off
    J[cbind(seq_len(n - 1L) + 1L, seq_len(n - 1L))] <- off
  }
  ev <- eigen(J, symmetric = TRUE)
  z <- ev$values
  logw <- log(ev$vectors[1, ]^2)
  ord <- order(z)
  list(z = z[ord], logw = logw[ord])
}

gh_check <- function(rule) {
  w <- exp(rule$logw)
  c(sum_w = sum(w),
    ez2 = sum(w * rule$z^2),
    mgf = sum(w * exp(rule$z)))
}

NQUAD <- 21L
rule <- gh_normal_rule(NQUAD)
chk <- gh_check(rule)
cat(sprintf("GH sum(w)=%.3e E[Z^2]=%.3e E[exp(Z)]=%.3e (target exp(0.5)=%.3e)\n",
            chk["sum_w"], chk["ez2"], chk["mgf"], exp(0.5)))
if (max(abs(c(chk["sum_w"] - 1, chk["ez2"] - 1, chk["mgf"] - exp(0.5)))) > 1e-8) {
  stop("Gauss-Hermite moment check failed")
}
node_lines <- vapply(seq_along(rule$z), function(i) {
  paste(fmt(rule$z[i]), fmt(rule$logw[i]), sep = ",")
}, character(1))
writeLines(c("z,logw", node_lines), file.path(root, "gengamma_ext_gh_nodes.csv"))

logsumexp <- function(v) {
  m <- max(v)
  if (!is.finite(m)) return(m)
  m + log(sum(exp(v - m)))
}

# --- delta grid -------------------------------------------------------------
delta_logpdf <- function(y, prob, mean, sigma, Q) {
  n <- max(length(y), length(prob), length(mean), length(sigma), length(Q))
  y <- rep(y, length.out = n)
  prob <- rep(prob, length.out = n)
  mean <- rep(mean, length.out = n)
  sigma <- rep(sigma, length.out = n)
  Q <- rep(Q, length.out = n)
  out <- rep(NA_real_, n)
  ora <- rep(NA_real_, n)
  name <- rep("none", n)
  for (i in seq_len(n)) {
    if (!(is.finite(prob[i]) && prob[i] > 0 && prob[i] < 1)) {
      out[i] <- NaN
      next
    }
    if (y[i] == 0) {
      out[i] <- log1p(-prob[i])
      ora[i] <- log(1 - prob[i])
      name[i] <- "log1m"
      next
    }
    if (!(y[i] > 0)) {
      out[i] <- NaN
      next
    }
    lp <- gengamma_logpdf(y[i], mean[i], sigma[i], Q[i])
    out[i] <- if (is.finite(lp)) log(prob[i]) + lp else lp
    if (is.finite(lp) && abs(Q[i] - sigma[i]) <= 1e-12 * max(1, abs(sigma[i]))) {
      ora[i] <- log(prob[i]) + stats::dgamma(y[i], shape = 1 / sigma[i]^2,
                                             scale = mean[i] * sigma[i]^2, log = TRUE)
      name[i] <- "dgamma"
    } else if (is.finite(lp) && abs(Q[i]) < Q0) {
      ora[i] <- log(prob[i]) + stats::dlnorm(y[i],
                                             meanlog = log(mean[i]) - 0.5 * sigma[i]^2,
                                             sdlog = sigma[i], log = TRUE)
      name[i] <- "dlnorm"
    }
  }
  list(logpdf = out, oracle = ora, oracle_name = name)
}

delta_cases <- list(
  c(y = 0, prob = 0.3, mean = 1.5, sigma = 0.45, Q = 0.7),
  c(y = 0, prob = 0.8, mean = 2, sigma = 0.5, Q = 0.5),
  c(y = 1.2, prob = 0.7, mean = 1.5, sigma = 0.45, Q = 0.45),
  c(y = 0.4, prob = 0.6, mean = 0.8, sigma = 0.3, Q = 0.3),
  c(y = 2.5, prob = 0.4, mean = 2, sigma = 0.5, Q = 0),
  c(y = 1.1, prob = 0.55, mean = 1.7, sigma = 0.4, Q = 1e-10),
  c(y = 0.9, prob = 0.65, mean = 1.4, sigma = 0.55, Q = 0.9),
  c(y = 3, prob = 0.5, mean = 2.2, sigma = 0.6, Q = -0.2),
  c(y = -1, prob = 0.5, mean = 1, sigma = 0.4, Q = 0.4),
  c(y = 1, prob = 0, mean = 1, sigma = 0.4, Q = 0.4),
  c(y = 1, prob = 1, mean = 1, sigma = 0.4, Q = 0.4)
)
dgrid <- lapply(delta_cases, function(cs) {
  ev <- delta_logpdf(cs["y"], cs["prob"], cs["mean"], cs["sigma"], cs["Q"])
  c(cs["y"], cs["prob"], cs["mean"], cs["sigma"], cs["Q"],
    ev$logpdf, ev$oracle, ev$oracle_name)
})
d_hdr <- "y,pi,mean,sigma,Q,logpdf,oracle,oracle_name"
d_lines <- vapply(dgrid, function(r) {
  paste(c(fmt(as.numeric(r[1])), fmt(as.numeric(r[2])), fmt(as.numeric(r[3])),
          fmt(as.numeric(r[4])), fmt(as.numeric(r[5])), fmt(as.numeric(r[6])),
          fmt(as.numeric(r[7])), r[8]), collapse = ",")
}, character(1))
writeLines(c(d_hdr, d_lines), file.path(root, "gengamma_ext_delta_grid.csv"))

# --- delta independent fit --------------------------------------------------
set.seed(20261206)
d_pi <- c(0.70, 0.55)
d_mu <- c(1.5, 2.2)
d_sigma <- c(0.45, 0.50)
d_Q <- c(0.70, 0.90)
d_n <- 50L
d_p <- 2L
dY <- matrix(0, d_p, d_n)
for (t in seq_len(d_p)) {
  pos <- stats::runif(d_n) < d_pi[t]
  dY[t, pos] <- rgengamma(sum(pos), d_mu[t], d_sigma[t], d_Q[t])
}
writeLines(apply(dY, 1, function(row) paste(sprintf("%.17g", row), collapse = ",")),
           file.path(root, "gengamma_ext_delta_Y.csv"))

delta_ll <- function(y, etaz, etac, sigma, Q) {
  prob <- plogis(etaz)
  mean <- exp(etac)
  s <- 0
  for (yi in y) {
    lp <- delta_logpdf(yi, prob, mean, sigma, Q)$logpdf
    if (!is.finite(lp)) return(NA_real_)
    s <- s + lp
  }
  s
}

fit_delta <- function(y) {
  nll <- function(theta) {
    lp <- delta_ll(y, theta[1], theta[2], exp(theta[3]), theta[4])
    if (!is.finite(lp)) return(1e12)
    -lp
  }
  phat <- mean(y > 0)
  start <- c(log(phat / (1 - phat)), log(mean(y[y > 0])), log(0.5), 0.5)
  opt <- stats::optim(start, nll, method = "BFGS",
                      control = list(maxit = 300, reltol = 1e-12))
  list(etaz = opt$par[1], etac = opt$par[2], sigma = exp(opt$par[3]),
       Q = opt$par[4], pi = plogis(opt$par[1]), mu = exp(opt$par[2]),
       loglik = -opt$value, converged = isTRUE(opt$convergence == 0L))
}
d_true <- sum(vapply(seq_len(d_p), function(t) {
  delta_ll(dY[t, ], qlogis(d_pi[t]), log(d_mu[t]), d_sigma[t], d_Q[t])
}, 0))
d_fits <- lapply(seq_len(d_p), function(t) fit_delta(dY[t, ]))
d_fit_hdr <- paste(c("trait", "pi_true", "mu_true", "sigma_true", "Q_true",
                     "etaz_true", "etac_true", "pi_hat", "mu_hat", "sigma_hat",
                     "Q_hat", "etaz_hat", "etac_hat", "loglik_hat",
                     "loglik_true_total", "converged"), collapse = ",")
d_fit_lines <- vapply(seq_len(d_p), function(t) {
  f <- d_fits[[t]]
  paste(c(as.character(t),
          fmt(d_pi[t]), fmt(d_mu[t]), fmt(d_sigma[t]), fmt(d_Q[t]),
          fmt(qlogis(d_pi[t])), fmt(log(d_mu[t])),
          fmt(f$pi), fmt(f$mu), fmt(f$sigma), fmt(f$Q),
          fmt(f$etaz), fmt(f$etac), fmt(f$loglik), fmt(d_true),
          if (f$converged) "1" else "0"), collapse = ",")
}, character(1))
writeLines(c(d_fit_hdr, d_fit_lines), file.path(root, "gengamma_ext_delta_fit.csv"))
cat(sprintf("delta true ll %.17g fitted %.17g\n", d_true,
            sum(vapply(d_fits, function(f) f$loglik, 0))))

# --- mixture grid and fits --------------------------------------------------
mix_logpdf <- function(family, y, mu, phi, prob, log_ratio) {
  ratio <- exp(log_ratio) + 1
  one <- function(yy, mean) {
    if (family == "gamma") {
      if (!(yy > 0 && mean > 0 && phi > 0)) return(NaN)
      stats::dgamma(yy, shape = phi, scale = mean / phi, log = TRUE)
    } else if (family == "lognormal") {
      if (!(yy > 0 && mean > 0 && phi > 0)) return(NaN)
      stats::dlnorm(yy, meanlog = log(mean) - 0.5 * phi^2, sdlog = phi, log = TRUE)
    } else if (family == "nbinom2") {
      if (!(yy >= 0 && yy == round(yy) && mean > 0 && phi > 0)) return(NaN)
      stats::dnbinom(yy, size = phi, mu = mean, log = TRUE)
    } else {
      stop("unknown family")
    }
  }
  if (!(is.finite(prob) && prob > 0 && prob < 1)) return(NaN)
  a <- one(y, mu)
  b <- one(y, mu * ratio)
  if (is.nan(a) || is.nan(b)) return(NaN)
  logsumexp(c(log1p(-prob) + a, log(prob) + b))
}

mix_cases <- list(
  list(family = "gamma", y = 1.2, mu = 1.2, phi = 2.5, p = 0.3, log_ratio = log(1.5)),
  list(family = "gamma", y = 4, mu = 1.2, phi = 2.5, p = 0.3, log_ratio = log(1.5)),
  list(family = "gamma", y = 0, mu = 1.2, phi = 2.5, p = 0.3, log_ratio = log(1.5)),
  list(family = "lognormal", y = 1.5, mu = 1.5, phi = 0.35, p = 0.2, log_ratio = 0),
  list(family = "lognormal", y = 6, mu = 1.5, phi = 0.35, p = 0.2, log_ratio = 0),
  list(family = "nbinom2", y = 0, mu = 2, phi = 1.5, p = 0.25, log_ratio = log(2)),
  list(family = "nbinom2", y = 3, mu = 2, phi = 1.5, p = 0.25, log_ratio = log(2)),
  list(family = "nbinom2", y = 9, mu = 2, phi = 1.5, p = 0.25, log_ratio = log(2)),
  list(family = "gamma", y = 1, mu = 1, phi = 2, p = 0, log_ratio = 0),
  list(family = "gamma", y = 1, mu = 1, phi = 2, p = 1, log_ratio = 0)
)
m_hdr <- "family,y,mu,phi,p,log_ratio,logpdf"
m_lines <- vapply(mix_cases, function(cs) {
  lp <- mix_logpdf(cs$family, cs$y, cs$mu, cs$phi, cs$p, cs$log_ratio)
  paste(c(cs$family, fmt(cs$y), fmt(cs$mu), fmt(cs$phi), fmt(cs$p),
          fmt(cs$log_ratio), fmt(lp)), collapse = ",")
}, character(1))
writeLines(c(m_hdr, m_lines), file.path(root, "gengamma_ext_mix_grid.csv"))

sim_mix <- function(family, n, mu, phi, prob, log_ratio) {
  ratio <- exp(log_ratio) + 1
  extreme <- stats::rbinom(n, 1, prob) == 1
  mean <- ifelse(extreme, mu * ratio, mu)
  if (family == "gamma") {
    stats::rgamma(n, shape = phi, scale = mean / phi)
  } else if (family == "lognormal") {
    stats::rlnorm(n, meanlog = log(mean) - 0.5 * phi^2, sdlog = phi)
  } else {
    stats::rnbinom(n, size = phi, mu = mean)
  }
}

mix_ll <- function(family, y, mu, phi, prob, log_ratio) {
  s <- 0
  for (yi in y) {
    lp <- mix_logpdf(family, yi, mu, phi, prob, log_ratio)
    if (!is.finite(lp)) return(NA_real_)
    s <- s + lp
  }
  s
}

fit_mix <- function(family, y) {
  nll <- function(theta) {
    lp <- mix_ll(family, y, exp(theta[1]), exp(theta[2]), plogis(theta[3]), theta[4])
    if (!is.finite(lp)) return(1e12)
    -lp
  }
  logphi <- if (family == "lognormal") log(0.4) else log(2)
  start <- c(log(mean(y) / 1.25), logphi, log(0.25 / 0.75), 0)
  opt <- stats::optim(start, nll, method = "BFGS",
                      control = list(maxit = 300, reltol = 1e-12))
  list(mu = exp(opt$par[1]), phi = exp(opt$par[2]), p = plogis(opt$par[3]),
       log_ratio = opt$par[4], loglik = -opt$value,
       converged = isTRUE(opt$convergence == 0L))
}

set.seed(20261207)
mix_truth <- list(
  gamma = list(mu = 1.2, phi = 2.5, p = 0.30, log_ratio = log(1.5), n = 60L),
  lognormal = list(mu = 1.5, phi = 0.35, p = 0.20, log_ratio = 0, n = 60L),
  nbinom2 = list(mu = 2.0, phi = 1.5, p = 0.25, log_ratio = log(2), n = 80L)
)
mix_fit_hdr <- paste(c("family", "mu_true", "phi_true", "p_true", "log_ratio_true",
                       "mu_hat", "phi_hat", "p_hat", "log_ratio_hat",
                       "loglik_hat", "loglik_true", "converged"), collapse = ",")
mix_fit_lines <- character(0)
for (fam in names(mix_truth)) {
  tr <- mix_truth[[fam]]
  y <- sim_mix(fam, tr$n, tr$mu, tr$phi, tr$p, tr$log_ratio)
  writeLines(paste(sprintf("%.17g", y), collapse = ","),
             file.path(root, paste0("gengamma_ext_mix_", fam, "_Y.csv")))
  ll_true <- mix_ll(fam, y, tr$mu, tr$phi, tr$p, tr$log_ratio)
  f <- fit_mix(fam, y)
  cat(sprintf("mix %s true ll %.17g fitted %.17g conv=%s\n",
              fam, ll_true, f$loglik, f$converged))
  mix_fit_lines <- c(mix_fit_lines, paste(c(
    fam, fmt(tr$mu), fmt(tr$phi), fmt(tr$p), fmt(tr$log_ratio),
    fmt(f$mu), fmt(f$phi), fmt(f$p), fmt(f$log_ratio),
    fmt(f$loglik), fmt(ll_true), if (f$converged) "1" else "0"), collapse = ","))
}
writeLines(c(mix_fit_hdr, mix_fit_lines), file.path(root, "gengamma_ext_mix_fit.csv"))

# --- latent K = 1, Gauss-Hermite -------------------------------------------
site_ll <- function(y, lambda, beta, sigma, Q, rule) {
  acc <- rule$logw
  for (i in seq_along(rule$z)) {
    for (t in seq_along(y)) {
      mu <- exp(beta[t] + lambda[t] * rule$z[i])
      lp <- gengamma_logpdf(y[t], mu, sigma[t], Q[t])
      if (!is.finite(lp)) return(NA_real_)
      acc[i] <- acc[i] + lp
    }
  }
  logsumexp(acc)
}

marginal_ll <- function(Y, lambda, beta, sigma, Q, rule) {
  s <- 0
  for (i in seq_len(ncol(Y))) {
    lp <- site_ll(Y[, i], lambda, beta, sigma, Q, rule)
    if (!is.finite(lp)) return(NA_real_)
    s <- s + lp
  }
  s
}

gamma_site_ll <- function(y, lambda, beta, sigma, rule) {
  acc <- rule$logw
  for (i in seq_along(rule$z)) {
    for (t in seq_along(y)) {
      mu <- exp(beta[t] + lambda[t] * rule$z[i])
      sh <- 1 / sigma[t]^2
      lp <- stats::dgamma(y[t], shape = sh, scale = mu * sigma[t]^2, log = TRUE)
      if (!is.finite(lp)) return(NA_real_)
      acc[i] <- acc[i] + lp
    }
  }
  logsumexp(acc)
}

set.seed(20261208)
lv_beta <- log(c(1.4, 2.5))
lv_lambda <- c(0.6, -0.4)
lv_sigma <- c(0.40, 0.55)
lv_Q <- c(0.80, 1.10)
lv_n <- 30L
lv_p <- 2L
Z <- stats::rnorm(lv_n)
lvY <- matrix(NA_real_, lv_p, lv_n)
for (t in seq_len(lv_p)) {
  mu <- exp(lv_beta[t] + lv_lambda[t] * Z)
  for (i in seq_len(lv_n)) {
    lvY[t, i] <- rgengamma(1L, mu[i], lv_sigma[t], lv_Q[t])
  }
}
writeLines(apply(lvY, 1, function(row) paste(sprintf("%.17g", row), collapse = ",")),
           file.path(root, "gengamma_ext_lv_Y.csv"))

ll_true <- marginal_ll(lvY, lv_lambda, lv_beta, lv_sigma, lv_Q, rule)
ll_red_gg <- marginal_ll(lvY, lv_lambda, lv_beta, lv_sigma, lv_sigma, rule)
ll_red_ga <- 0
for (i in seq_len(lv_n)) {
  ll_red_ga <- ll_red_ga + gamma_site_ll(lvY[, i], lv_lambda, lv_beta, lv_sigma, rule)
}
cat(sprintf("LV true ll %.17g reduction gengamma %.17g dgamma %.17g abs %.3e\n",
            ll_true, ll_red_gg, ll_red_ga, abs(ll_red_gg - ll_red_ga)))

fit_lv <- function(Y, rule) {
  p <- nrow(Y)
  nll <- function(theta) {
    beta <- theta[seq_len(p)]
    lambda <- theta[p + seq_len(p)]
    sigma <- exp(theta[2 * p + seq_len(p)])
    Q <- theta[3 * p + seq_len(p)]
    lp <- marginal_ll(Y, lambda, beta, sigma, Q, rule)
    if (!is.finite(lp)) return(1e12)
    -lp
  }
  start <- c(log(rowMeans(Y)), rep(0.4, p), rep(log(0.5), p), rep(0.5, p))
  opt <- stats::optim(start, nll, method = "BFGS",
                      control = list(maxit = 300, reltol = 1e-12))
  beta <- opt$par[seq_len(p)]
  lambda <- opt$par[p + seq_len(p)]
  if (lambda[1] < 0) lambda <- -lambda
  list(beta = beta, lambda = lambda,
       sigma = exp(opt$par[2 * p + seq_len(p)]),
       Q = opt$par[3 * p + seq_len(p)],
       loglik = -opt$value, converged = isTRUE(opt$convergence == 0L))
}
lv_fit <- fit_lv(lvY, rule)
cat(sprintf("LV fitted ll %.17g conv=%s\n", lv_fit$loglik, lv_fit$converged))

coef_names <- c("beta_true", "lambda_true", "sigma_true", "Q_true",
                "beta_hat", "lambda_hat", "sigma_hat", "Q_hat")
coef_vals <- list(lv_beta, lv_lambda, lv_sigma, lv_Q,
                  lv_fit$beta, lv_fit$lambda, lv_fit$sigma, lv_fit$Q)
coef_lines <- vapply(seq_along(coef_names), function(i) {
  paste(c(coef_names[i], vapply(coef_vals[[i]], fmt, character(1))), collapse = ",")
}, character(1))
writeLines(c("name,v1,v2", coef_lines), file.path(root, "gengamma_ext_lv_coef.csv"))
scal <- c(
  paste0("nquad,", NQUAD),
  paste0("loglik_true,", fmt(ll_true)),
  paste0("loglik_hat,", fmt(lv_fit$loglik)),
  paste0("loglik_reduction_gengamma,", fmt(ll_red_gg)),
  paste0("loglik_reduction_dgamma,", fmt(ll_red_ga)),
  paste0("converged,", if (lv_fit$converged) "1" else "0")
)
writeLines(c("name,value", scal), file.path(root, "gengamma_ext_lv_scalars.csv"))

prov <- c(
  "PROVENANCE extensions",
  "generator: test/parity/fixtures/gengamma/generate_gengamma_extensions.R",
  paste0("R: ", R.version.string),
  paste0("BLAS: ", sessionInfo()$BLAS),
  paste0("LAPACK: ", sessionInfo()$LAPACK),
  "seeds: 20261206 delta, 20261207 mixtures, 20261208 latent",
  "threads: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1",
  "label: REFERENCE-FORMULA",
  "gllvmTMB: not called. main 79f276a56ed3c2c48fadc38c96e6e0feb514a668 has no template case (src/gllvmTMB.cpp has no gengamma/mix symbol).",
  "delta: standard hurdle, logit occurrence, log positive mean, Prentice positive density. Oracles: log(1-pi); log(pi)+dgamma when Q==sigma; log(pi)+dlnorm when |Q|<1e-8.",
  "mixture: shared scale, p_extreme on the larger mean, ratio = exp(log_ratio)+1. Oracles: stats::dgamma, stats::dlnorm, stats::dnbinom.",
  "latent: K=1, 21-node probabilists Gauss-Hermite, z~N(0,1). Not Laplace. Reduction sets Q=sigma and compares with stats::dgamma.",
  "fits: stats::optim BFGS, maxit 300, reltol 1e-12. Latent loadings flipped so the first loading is >= 0.",
  paste0("GH moments sum(w), E[Z^2], E[exp(Z)]: ",
         paste(sprintf("%.3e", chk), collapse = " ")),
  paste0("delta loglik truth/fitted: ", sprintf("%.17g", d_true), " / ",
         sprintf("%.17g", sum(vapply(d_fits, function(f) f$loglik, 0)))),
  paste0("LV loglik truth/fitted: ", sprintf("%.17g", ll_true), " / ",
         sprintf("%.17g", lv_fit$loglik)),
  paste0("LV reduction |gengamma - dgamma|: ", sprintf("%.3e", abs(ll_red_gg - ll_red_ga)))
)
writeLines(prov, file.path(root, "PROVENANCE-extensions"))
cat("wrote extension fixtures\n")
