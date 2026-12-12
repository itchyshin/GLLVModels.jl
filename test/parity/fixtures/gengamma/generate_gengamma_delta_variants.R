# REFERENCE-FORMULA fixtures for the remaining miss_family_gengamma names.
#
# gllvmTMB main 79f276a56ed3c2c48fadc38c96e6e0feb514a668 exports
# delta_gengamma(type = "poisson-link"), delta_gamma_mix(),
# delta_lognormal_mix(type = "standard" | "poisson-link"),
# delta_truncated_nbinom1(), and delta_truncated_nbinom2(). The multivariate
# template has no density for them. This script does not call gllvmTMB().
#
# Poisson-link (Thorson 2018, area swept = 1):
#   n = exp(eta1), w = exp(eta2), p = 1 - exp(-n), mu = n * w / p.
#   y == 0 contributes -n. y > 0 contributes log(p) + positive log-density.
# Standard delta mixtures and delta-truncated NB are hurdles:
#   y == 0 contributes log(1 - pi). y > 0 contributes log(pi) + positive density.
# NB2 size = phi. NB1 size = mu / phi. The truncated density divides by
# 1 - P(Y = 0). The count mean is the untruncated mean.
#
# Environment: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1.
#   Rscript test/parity/fixtures/gengamma/generate_gengamma_delta_variants.R

if (nzchar(Sys.getenv("OPENBLAS_NUM_THREADS")) &&
    Sys.getenv("OPENBLAS_NUM_THREADS") != "1") {
  warning("OPENBLAS_NUM_THREADS was not 1")
}

Q0 <- 1e-8

gengamma_logpdf <- function(y, mean, sigma, Q) {
  if (!(is.finite(y) && is.finite(mean) && is.finite(sigma) && is.finite(Q) &&
        y > 0 && mean > 0 && sigma > 0 && (1 + sigma * Q > 0))) {
    return(NaN)
  }
  if (abs(Q) < Q0) {
    return(stats::dlnorm(y, meanlog = log(mean) - 0.5 * sigma * sigma,
                         sdlog = sigma, log = TRUE))
  }
  k <- Q^-2
  log_theta <- log(mean) - lgamma(k + sigma / Q) + lgamma(k)
  location <- log_theta + log(k) * sigma / Q
  qw <- Q * (log(y) - location) / sigma
  -log(sigma * y) + log(abs(Q)) * (1 - 2 * k) + k * (qw - exp(qw)) - lgamma(k)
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

logsumexp <- function(v) {
  m <- max(v)
  if (!is.finite(m)) return(m)
  m + log(sum(exp(v - m)))
}

poisson_parts <- function(n) {
  if (!(is.finite(n) && n > 0)) return(list(p = NaN, logp = NaN))
  p <- -expm1(-n)
  if (!(p > 0 && p < 1)) return(list(p = NaN, logp = NaN))
  list(p = p, logp = log(p))
}

# Identity: log(1 - p) = -n and p * mu = n * w.
for (n in c(1e-8, 1e-3, 0.2, 1, 4)) {
  enc <- poisson_parts(n)
  if (abs(log1p(-enc$p) + n) > 1e-12) stop("poisson-link zero identity failed")
  w <- 1.7
  mu <- n * w / enc$p
  if (abs(enc$p * mu - n * w) > 1e-10 * max(1, n * w)) stop("poisson-link mean identity failed")
}

# --- poisson-link delta gengamma --------------------------------------------
plink_gg_one <- function(y, n, w, sigma, Q) {
  enc <- poisson_parts(n)
  if (!(is.finite(enc$p) && is.finite(w) && w > 0)) {
    return(list(logpdf = NaN, oracle = NaN, name = "none"))
  }
  if (y == 0) {
    return(list(logpdf = -n, oracle = log1p(-enc$p), name = "log1mp"))
  }
  if (!(y > 0)) return(list(logpdf = NaN, oracle = NaN, name = "none"))
  mu <- n * w / enc$p
  lp <- gengamma_logpdf(y, mu, sigma, Q)
  out <- if (is.finite(lp)) enc$logp + lp else lp
  ora <- NaN
  name <- "none"
  if (is.finite(lp) && abs(Q - sigma) <= 1e-12 * max(1, abs(sigma))) {
    ora <- enc$logp + stats::dgamma(y, shape = 1 / sigma^2,
                                    scale = mu * sigma^2, log = TRUE)
    name <- "dgamma"
  } else if (is.finite(lp) && abs(Q) < Q0) {
    ora <- enc$logp + stats::dlnorm(y, meanlog = log(mu) - 0.5 * sigma^2,
                                    sdlog = sigma, log = TRUE)
    name <- "dlnorm"
  }
  list(logpdf = out, oracle = ora, name = name)
}

plink_cases <- list(
  c(y = 0, n = 0.8, w = 1.2, sigma = 0.4, Q = 0.75),
  c(y = 0, n = 1.3, w = 2.0, sigma = 0.5, Q = 0.5),
  c(y = 1.4, n = 0.8, w = 1.2, sigma = 0.4, Q = 0.4),
  c(y = 0.6, n = 1.1, w = 1.5, sigma = 0.35, Q = 0.35),
  c(y = 2.2, n = 1.3, w = 2.0, sigma = 0.5, Q = 0),
  c(y = 1.1, n = 0.9, w = 1.4, sigma = 0.45, Q = 1e-10),
  c(y = 3.0, n = 1.5, w = 0.8, sigma = 0.55, Q = 1.1),
  c(y = 0.7, n = 0.6, w = 2.5, sigma = 0.3, Q = -0.2),
  c(y = -1, n = 1, w = 1, sigma = 0.4, Q = 0.4),
  c(y = 1, n = 0, w = 1, sigma = 0.4, Q = 0.4),
  c(y = 0, n = 1, w = -1, sigma = 0.4, Q = 0.4)
)
pg_lines <- vapply(plink_cases, function(cs) {
  ev <- plink_gg_one(cs["y"], cs["n"], cs["w"], cs["sigma"], cs["Q"])
  paste(c(fmt(cs["y"]), fmt(cs["n"]), fmt(cs["w"]), fmt(cs["sigma"]), fmt(cs["Q"]),
          fmt(ev$logpdf), fmt(ev$oracle), ev$name), collapse = ",")
}, character(1))
writeLines(c("y,n,w,sigma,Q,logpdf,oracle,oracle_name", pg_lines),
           file.path(root, "gengamma_var_plink_grid.csv"))

ora_gap <- function(cases, evfun) {
  gaps <- vapply(cases, function(cs) {
    ev <- evfun(cs)
    if (!is.finite(ev$oracle)) return(0)
    abs(ev$logpdf - ev$oracle)
  }, 0)
  max(gaps)
}
cat(sprintf("plink gengamma formula vs oracle max abs %.3e\n",
            ora_gap(plink_cases, function(cs) plink_gg_one(cs["y"], cs["n"], cs["w"], cs["sigma"], cs["Q"]))))

set.seed(20261209)
pg_n <- c(0.8, 1.3)
pg_w <- c(1.2, 2.0)
pg_sigma <- c(0.40, 0.50)
pg_Q <- c(0.75, 1.05)
pg_N <- 80L
pg_p <- 2L
pgY <- matrix(0, pg_p, pg_N)
for (t in seq_len(pg_p)) {
  enc <- poisson_parts(pg_n[t])
  mu <- pg_n[t] * pg_w[t] / enc$p
  pos <- stats::runif(pg_N) < enc$p
  if (!(any(pos) && any(!pos))) stop("poisson-link gengamma draw has no contrast")
  pgY[t, pos] <- rgengamma(sum(pos), mu, pg_sigma[t], pg_Q[t])
}
writeLines(apply(pgY, 1, function(row) paste(sprintf("%.17g", row), collapse = ",")),
           file.path(root, "gengamma_var_plink_Y.csv"))

plink_ll <- function(y, eta1, eta2, sigma, Q) {
  s <- 0
  n <- exp(eta1)
  w <- exp(eta2)
  for (yi in y) {
    lp <- plink_gg_one(yi, n, w, sigma, Q)$logpdf
    if (!is.finite(lp)) return(NA_real_)
    s <- s + lp
  }
  s
}

fit_plink <- function(y) {
  nll <- function(theta) {
    lp <- plink_ll(y, theta[1], theta[2], exp(theta[3]), theta[4])
    if (!is.finite(lp)) return(1e12)
    -lp
  }
  phat <- mean(y > 0)
  n0 <- -log(1 - phat)
  mpos <- mean(y[y > 0])
  w0 <- mpos * (-expm1(-n0)) / n0
  start <- c(log(n0), log(w0), log(0.5), 0.5)
  opt <- stats::optim(start, nll, method = "BFGS",
                      control = list(maxit = 300, reltol = 1e-12))
  list(eta1 = opt$par[1], eta2 = opt$par[2], sigma = exp(opt$par[3]),
       Q = opt$par[4], n = exp(opt$par[1]), w = exp(opt$par[2]),
       loglik = -opt$value, converged = isTRUE(opt$convergence == 0L))
}
pg_true <- sum(vapply(seq_len(pg_p), function(t) {
  plink_ll(pgY[t, ], log(pg_n[t]), log(pg_w[t]), pg_sigma[t], pg_Q[t])
}, 0))
pg_fits <- lapply(seq_len(pg_p), function(t) fit_plink(pgY[t, ]))
pg_hdr <- paste(c("trait", "n_true", "w_true", "sigma_true", "Q_true",
                  "eta1_true", "eta2_true", "n_hat", "w_hat", "sigma_hat",
                  "Q_hat", "eta1_hat", "eta2_hat", "loglik_hat",
                  "loglik_true_total", "converged"), collapse = ",")
pg_fit_lines <- vapply(seq_len(pg_p), function(t) {
  f <- pg_fits[[t]]
  paste(c(as.character(t),
          fmt(pg_n[t]), fmt(pg_w[t]), fmt(pg_sigma[t]), fmt(pg_Q[t]),
          fmt(log(pg_n[t])), fmt(log(pg_w[t])),
          fmt(f$n), fmt(f$w), fmt(f$sigma), fmt(f$Q),
          fmt(f$eta1), fmt(f$eta2), fmt(f$loglik), fmt(pg_true),
          if (f$converged) "1" else "0"), collapse = ",")
}, character(1))
writeLines(c(pg_hdr, pg_fit_lines), file.path(root, "gengamma_var_plink_fit.csv"))
cat(sprintf("plink gengamma true ll %.17g fitted %.17g\n", pg_true,
            sum(vapply(pg_fits, function(f) f$loglik, 0))))

# --- standard delta mixtures -------------------------------------------------
mix_component <- function(family, y, mean, phi) {
  if (!(is.finite(y) && is.finite(mean) && is.finite(phi) && y > 0 && mean > 0 && phi > 0)) {
    return(NaN)
  }
  if (family == "gamma") {
    stats::dgamma(y, shape = phi, scale = mean / phi, log = TRUE)
  } else if (family == "lognormal") {
    stats::dlnorm(y, meanlog = log(mean) - 0.5 * phi^2, sdlog = phi, log = TRUE)
  } else {
    stop("unknown mixture family")
  }
}

mix_density <- function(family, y, mu, phi, p_ext, log_ratio) {
  if (!(is.finite(p_ext) && p_ext > 0 && p_ext < 1 && is.finite(log_ratio))) return(NaN)
  ratio <- exp(log_ratio) + 1
  a <- mix_component(family, y, mu, phi)
  b <- mix_component(family, y, mu * ratio, phi)
  if (is.nan(a) || is.nan(b)) return(NaN)
  logsumexp(c(log1p(-p_ext) + a, log(p_ext) + b))
}

delta_mix_one <- function(family, y, prob, mu, phi, p_ext, log_ratio) {
  if (!(is.finite(prob) && prob > 0 && prob < 1)) {
    return(list(logpdf = NaN, oracle = NaN, name = "none"))
  }
  if (y == 0) {
    return(list(logpdf = log1p(-prob), oracle = log(1 - prob), name = "log1mp"))
  }
  if (!(y > 0)) return(list(logpdf = NaN, oracle = NaN, name = "none"))
  lp <- mix_density(family, y, mu, phi, p_ext, log_ratio)
  out <- if (is.finite(lp)) log(prob) + lp else lp
  list(logpdf = out, oracle = out, name = if (is.finite(out)) family else "none")
}

dmix_cases <- list(
  list(family = "gamma", y = 0, pi = 0.65, mu = 1.1, phi = 3, p = 0.3, log_ratio = log(2)),
  list(family = "gamma", y = 1.2, pi = 0.65, mu = 1.1, phi = 3, p = 0.3, log_ratio = log(2)),
  list(family = "gamma", y = 4.5, pi = 0.65, mu = 1.1, phi = 3, p = 0.3, log_ratio = log(2)),
  list(family = "lognormal", y = 0, pi = 0.6, mu = 1.4, phi = 0.3, p = 0.25, log_ratio = log(1.5)),
  list(family = "lognormal", y = 1.5, pi = 0.6, mu = 1.4, phi = 0.3, p = 0.25, log_ratio = log(1.5)),
  list(family = "lognormal", y = 6, pi = 0.6, mu = 1.4, phi = 0.3, p = 0.25, log_ratio = log(1.5)),
  list(family = "gamma", y = -1, pi = 0.5, mu = 1, phi = 2, p = 0.2, log_ratio = 0),
  list(family = "gamma", y = 1, pi = 0, mu = 1, phi = 2, p = 0.2, log_ratio = 0),
  list(family = "lognormal", y = 1, pi = 0.5, mu = 1, phi = 0.3, p = 0, log_ratio = 0)
)
dm_lines <- vapply(dmix_cases, function(cs) {
  ev <- delta_mix_one(cs$family, cs$y, cs$pi, cs$mu, cs$phi, cs$p, cs$log_ratio)
  paste(c(cs$family, fmt(cs$y), fmt(cs$pi), fmt(cs$mu), fmt(cs$phi), fmt(cs$p),
          fmt(cs$log_ratio), fmt(ev$logpdf), fmt(ev$oracle), ev$name), collapse = ",")
}, character(1))
writeLines(c("family,y,pi,mu,phi,p,log_ratio,logpdf,oracle,oracle_name", dm_lines),
           file.path(root, "gengamma_var_dmix_grid.csv"))

sim_delta_mix <- function(family, n, prob, mu, phi, p_ext, log_ratio) {
  y <- numeric(n)
  pos <- stats::runif(n) < prob
  if (!(any(pos) && any(!pos))) stop("delta mixture draw has no contrast")
  ratio <- exp(log_ratio) + 1
  extreme <- stats::rbinom(sum(pos), 1, p_ext) == 1
  mean <- ifelse(extreme, mu * ratio, mu)
  if (family == "gamma") {
    y[pos] <- stats::rgamma(sum(pos), shape = phi, scale = mean / phi)
  } else {
    y[pos] <- stats::rlnorm(sum(pos), meanlog = log(mean) - 0.5 * phi^2, sdlog = phi)
  }
  y
}

delta_mix_ll <- function(family, y, prob, mu, phi, p_ext, log_ratio) {
  s <- 0
  for (yi in y) {
    lp <- delta_mix_one(family, yi, prob, mu, phi, p_ext, log_ratio)$logpdf
    if (!is.finite(lp)) return(NA_real_)
    s <- s + lp
  }
  s
}

fit_delta_mix <- function(family, y) {
  nll <- function(theta) {
    lp <- delta_mix_ll(family, y, plogis(theta[1]), exp(theta[2]), exp(theta[3]),
                       plogis(theta[4]), theta[5])
    if (!is.finite(lp)) return(1e12)
    -lp
  }
  phat <- mean(y > 0)
  mpos <- mean(y[y > 0])
  logphi <- if (family == "lognormal") log(0.4) else log(2)
  start <- c(log(phat / (1 - phat)), log(mpos / 1.25), logphi, log(0.25 / 0.75), 0)
  opt <- stats::optim(start, nll, method = "BFGS",
                      control = list(maxit = 300, reltol = 1e-12))
  list(etaz = opt$par[1], mu = exp(opt$par[2]), phi = exp(opt$par[3]),
       p = plogis(opt$par[4]), log_ratio = opt$par[5],
       loglik = -opt$value, converged = isTRUE(opt$convergence == 0L))
}

set.seed(20261210)
dmix_truth <- list(
  gamma = list(pi = 0.65, mu = 1.1, phi = 3.0, p = 0.30, log_ratio = log(2), n = 100L),
  lognormal = list(pi = 0.60, mu = 1.4, phi = 0.30, p = 0.25, log_ratio = log(1.5), n = 100L)
)
dm_fit_hdr <- paste(c("family", "pi_true", "mu_true", "phi_true", "p_true", "log_ratio_true",
                      "etaz_true", "mu_hat", "phi_hat", "p_hat", "log_ratio_hat",
                      "etaz_hat", "loglik_hat", "loglik_true", "converged"), collapse = ",")
dm_fit_lines <- character(0)
for (fam in names(dmix_truth)) {
  tr <- dmix_truth[[fam]]
  y <- sim_delta_mix(fam, tr$n, tr$pi, tr$mu, tr$phi, tr$p, tr$log_ratio)
  writeLines(paste(sprintf("%.17g", y), collapse = ","),
             file.path(root, paste0("gengamma_var_dmix_", fam, "_Y.csv")))
  ll_true <- delta_mix_ll(fam, y, tr$pi, tr$mu, tr$phi, tr$p, tr$log_ratio)
  f <- fit_delta_mix(fam, y)
  cat(sprintf("delta mix %s true ll %.17g fitted %.17g conv=%s\n",
              fam, ll_true, f$loglik, f$converged))
  dm_fit_lines <- c(dm_fit_lines, paste(c(
    fam, fmt(tr$pi), fmt(tr$mu), fmt(tr$phi), fmt(tr$p), fmt(tr$log_ratio),
    fmt(qlogis(tr$pi)), fmt(f$mu), fmt(f$phi), fmt(f$p), fmt(f$log_ratio),
    fmt(f$etaz), fmt(f$loglik), fmt(ll_true), if (f$converged) "1" else "0"),
    collapse = ","))
}
writeLines(c(dm_fit_hdr, dm_fit_lines), file.path(root, "gengamma_var_dmix_fit.csv"))

# --- poisson-link delta_lognormal_mix ---------------------------------------
# The mixture mean, not the smaller component, is n * w / p.
plink_mix_one <- function(y, n, w, phi, p_ext, log_ratio) {
  enc <- poisson_parts(n)
  if (!(is.finite(enc$p) && is.finite(w) && w > 0)) {
    return(list(logpdf = NaN, oracle = NaN, name = "none"))
  }
  if (y == 0) return(list(logpdf = -n, oracle = log1p(-enc$p), name = "log1mp"))
  if (!(y > 0)) return(list(logpdf = NaN, oracle = NaN, name = "none"))
  mix_mean <- n * w / enc$p
  denom <- 1 + p_ext * exp(log_ratio)
  if (!(is.finite(p_ext) && p_ext > 0 && p_ext < 1 && is.finite(denom) && denom > 0)) {
    return(list(logpdf = NaN, oracle = NaN, name = "none"))
  }
  mu <- mix_mean / denom
  lp <- mix_density("lognormal", y, mu, phi, p_ext, log_ratio)
  out <- if (is.finite(lp)) enc$logp + lp else lp
  list(logpdf = out, oracle = out, name = if (is.finite(out)) "lognormal" else "none")
}

pm_cases <- list(
  c(y = 0, n = 0.9, w = 1.6, phi = 0.28, p = 0.22, log_ratio = log(1.8)),
  c(y = 1.3, n = 0.9, w = 1.6, phi = 0.28, p = 0.22, log_ratio = log(1.8)),
  c(y = 5, n = 0.9, w = 1.6, phi = 0.28, p = 0.22, log_ratio = log(1.8)),
  c(y = 1, n = 0.5, w = 1, phi = 0.3, p = 0, log_ratio = 0),
  c(y = -1, n = 1, w = 1, phi = 0.3, p = 0.2, log_ratio = 0)
)
pm_lines <- vapply(pm_cases, function(cs) {
  ev <- plink_mix_one(cs["y"], cs["n"], cs["w"], cs["phi"], cs["p"], cs["log_ratio"])
  paste(c(fmt(cs["y"]), fmt(cs["n"]), fmt(cs["w"]), fmt(cs["phi"]), fmt(cs["p"]),
          fmt(cs["log_ratio"]), fmt(ev$logpdf), fmt(ev$oracle), ev$name), collapse = ",")
}, character(1))
writeLines(c("y,n,w,phi,p,log_ratio,logpdf,oracle,oracle_name", pm_lines),
           file.path(root, "gengamma_var_dmix_plink_grid.csv"))

set.seed(20261211)
pm_n <- 0.9
pm_w <- 1.6
pm_phi <- 0.28
pm_p <- 0.22
pm_lr <- log(1.8)
pm_N <- 100L
pm_enc <- poisson_parts(pm_n)
pm_mix_mean <- pm_n * pm_w / pm_enc$p
pm_mu <- pm_mix_mean / (1 + pm_p * exp(pm_lr))
pm_y <- numeric(pm_N)
pm_pos <- stats::runif(pm_N) < pm_enc$p
if (!(any(pm_pos) && any(!pm_pos))) stop("poisson-link mixture draw has no contrast")
pm_ratio <- exp(pm_lr) + 1
pm_ext <- stats::rbinom(sum(pm_pos), 1, pm_p) == 1
pm_mean <- ifelse(pm_ext, pm_mu * pm_ratio, pm_mu)
pm_y[pm_pos] <- stats::rlnorm(sum(pm_pos), meanlog = log(pm_mean) - 0.5 * pm_phi^2, sdlog = pm_phi)
writeLines(paste(sprintf("%.17g", pm_y), collapse = ","),
           file.path(root, "gengamma_var_dmix_plink_Y.csv"))

plink_mix_ll <- function(y, eta1, eta2, phi, p_ext, log_ratio) {
  s <- 0
  n <- exp(eta1)
  w <- exp(eta2)
  for (yi in y) {
    lp <- plink_mix_one(yi, n, w, phi, p_ext, log_ratio)$logpdf
    if (!is.finite(lp)) return(NA_real_)
    s <- s + lp
  }
  s
}

fit_plink_mix <- function(y) {
  nll <- function(theta) {
    lp <- plink_mix_ll(y, theta[1], theta[2], exp(theta[3]), plogis(theta[4]), theta[5])
    if (!is.finite(lp)) return(1e12)
    -lp
  }
  phat <- mean(y > 0)
  n0 <- -log(1 - phat)
  mpos <- mean(y[y > 0])
  w0 <- mpos * (-expm1(-n0)) / n0
  start <- c(log(n0), log(w0), log(0.4), log(0.25 / 0.75), 0)
  opt <- stats::optim(start, nll, method = "BFGS",
                      control = list(maxit = 300, reltol = 1e-12))
  list(eta1 = opt$par[1], eta2 = opt$par[2], phi = exp(opt$par[3]),
       p = plogis(opt$par[4]), log_ratio = opt$par[5],
       n = exp(opt$par[1]), w = exp(opt$par[2]),
       loglik = -opt$value, converged = isTRUE(opt$convergence == 0L))
}
pm_ll_true <- plink_mix_ll(pm_y, log(pm_n), log(pm_w), pm_phi, pm_p, pm_lr)
pm_fit <- fit_plink_mix(pm_y)
cat(sprintf("plink lognormal mix true ll %.17g fitted %.17g conv=%s\n",
            pm_ll_true, pm_fit$loglik, pm_fit$converged))
pm_fit_line <- paste(c(
  fmt(pm_n), fmt(pm_w), fmt(pm_phi), fmt(pm_p), fmt(pm_lr),
  fmt(log(pm_n)), fmt(log(pm_w)),
  fmt(pm_fit$n), fmt(pm_fit$w), fmt(pm_fit$phi), fmt(pm_fit$p), fmt(pm_fit$log_ratio),
  fmt(pm_fit$eta1), fmt(pm_fit$eta2), fmt(pm_fit$loglik), fmt(pm_ll_true),
  if (pm_fit$converged) "1" else "0"), collapse = ",")
writeLines(c(paste(c("n_true", "w_true", "phi_true", "p_true", "log_ratio_true",
                     "eta1_true", "eta2_true", "n_hat", "w_hat", "phi_hat", "p_hat",
                     "log_ratio_hat", "eta1_hat", "eta2_hat", "loglik_hat",
                     "loglik_true", "converged"), collapse = ","), pm_fit_line),
           file.path(root, "gengamma_var_dmix_plink_fit.csv"))

# --- delta truncated NB1 / NB2 ----------------------------------------------
nb_size <- function(kind, mu, phi) if (kind == "nbinom2") phi else mu / phi

trunc_nb_logpdf <- function(kind, y, mu, phi) {
  if (!(is.finite(y) && is.finite(mu) && is.finite(phi) && y >= 1 &&
        y == round(y) && mu > 0 && phi > 0)) {
    return(NaN)
  }
  size <- nb_size(kind, mu, phi)
  lp <- stats::dnbinom(y, size = size, mu = mu, log = TRUE)
  p0 <- stats::dnbinom(0, size = size, mu = mu)
  if (!(is.finite(lp) && is.finite(p0) && p0 < 1)) return(NaN)
  lp - log(1 - p0)
}

delta_trunc_one <- function(kind, y, prob, mu, phi) {
  if (!(is.finite(prob) && prob > 0 && prob < 1)) {
    return(list(logpdf = NaN, oracle = NaN, name = "none"))
  }
  if (y == 0) return(list(logpdf = log1p(-prob), oracle = log(1 - prob), name = "log1mp"))
  lp <- trunc_nb_logpdf(kind, y, mu, phi)
  out <- if (is.finite(lp)) log(prob) + lp else lp
  list(logpdf = out, oracle = out, name = if (is.finite(out)) kind else "none")
}

# Closed check: the log-P0 formula matches dnbinom(0).
for (kind in c("nbinom2", "nbinom1")) {
  mu <- 2.5
  phi <- if (kind == "nbinom2") 1.8 else 0.8
  size <- nb_size(kind, mu, phi)
  p0 <- stats::dnbinom(0, size = size, mu = mu, log = TRUE)
  formula <- if (kind == "nbinom2") -phi * log1p(mu / phi) else -(mu / phi) * log1p(phi)
  if (abs(p0 - formula) > 1e-12) stop(paste("P0 formula mismatch", kind))
}

tr_cases <- list(
  list(family = "nbinom2", y = 0, pi = 0.7, mu = 2.5, phi = 1.8),
  list(family = "nbinom2", y = 1, pi = 0.7, mu = 2.5, phi = 1.8),
  list(family = "nbinom2", y = 4, pi = 0.7, mu = 2.5, phi = 1.8),
  list(family = "nbinom2", y = 9, pi = 0.7, mu = 2.5, phi = 1.8),
  list(family = "nbinom1", y = 0, pi = 0.62, mu = 3.0, phi = 0.8),
  list(family = "nbinom1", y = 1, pi = 0.62, mu = 3.0, phi = 0.8),
  list(family = "nbinom1", y = 5, pi = 0.62, mu = 3.0, phi = 0.8),
  list(family = "nbinom1", y = 12, pi = 0.62, mu = 3.0, phi = 0.8),
  list(family = "nbinom2", y = 1.5, pi = 0.7, mu = 2.5, phi = 1.8),
  list(family = "nbinom2", y = -1, pi = 0.7, mu = 2.5, phi = 1.8),
  list(family = "nbinom1", y = 2, pi = 0, mu = 3, phi = 0.8),
  list(family = "nbinom2", y = 2, pi = 0.5, mu = 2, phi = 0)
)
tr_lines <- vapply(tr_cases, function(cs) {
  ev <- delta_trunc_one(cs$family, cs$y, cs$pi, cs$mu, cs$phi)
  paste(c(cs$family, fmt(cs$y), fmt(cs$pi), fmt(cs$mu), fmt(cs$phi),
          fmt(ev$logpdf), fmt(ev$oracle), ev$name), collapse = ",")
}, character(1))
writeLines(c("family,y,pi,mu,phi,logpdf,oracle,oracle_name", tr_lines),
           file.path(root, "gengamma_var_trunc_grid.csv"))

rtrunc_nb <- function(n, kind, mu, phi) {
  size <- nb_size(kind, mu, phi)
  out <- numeric(n)
  filled <- 0L
  guard <- 0L
  while (filled < n) {
    guard <- guard + 1L
    if (guard > 1000L) stop("truncated NB draw failed")
    draw <- stats::rnbinom(n, size = size, mu = mu)
    keep <- draw[draw >= 1]
    take <- min(length(keep), n - filled)
    if (take > 0L) {
      out[(filled + 1L):(filled + take)] <- keep[seq_len(take)]
      filled <- filled + take
    }
  }
  out
}

sim_delta_trunc <- function(kind, n, prob, mu, phi) {
  y <- numeric(n)
  pos <- stats::runif(n) < prob
  if (!(any(pos) && any(!pos))) stop("delta truncated draw has no contrast")
  y[pos] <- rtrunc_nb(sum(pos), kind, mu, phi)
  y
}

delta_trunc_ll <- function(kind, y, prob, mu, phi) {
  s <- 0
  for (yi in y) {
    lp <- delta_trunc_one(kind, yi, prob, mu, phi)$logpdf
    if (!is.finite(lp)) return(NA_real_)
    s <- s + lp
  }
  s
}

fit_delta_trunc <- function(kind, y) {
  nll <- function(theta) {
    lp <- delta_trunc_ll(kind, y, plogis(theta[1]), exp(theta[2]), exp(theta[3]))
    if (!is.finite(lp)) return(1e12)
    -lp
  }
  phat <- mean(y > 0)
  mpos <- mean(y[y > 0])
  start <- c(log(phat / (1 - phat)), log(mpos * 0.7), log(1.5))
  opt <- stats::optim(start, nll, method = "BFGS",
                      control = list(maxit = 300, reltol = 1e-12))
  list(etaz = opt$par[1], mu = exp(opt$par[2]), phi = exp(opt$par[3]),
       loglik = -opt$value, converged = isTRUE(opt$convergence == 0L))
}

set.seed(20261212)
trunc_truth <- list(
  nbinom2 = list(pi = 0.70, mu = 2.5, phi = 1.8, n = 120L),
  nbinom1 = list(pi = 0.62, mu = 3.0, phi = 0.8, n = 120L)
)
tr_fit_hdr <- paste(c("family", "pi_true", "mu_true", "phi_true", "etaz_true",
                      "mu_hat", "phi_hat", "etaz_hat", "loglik_hat", "loglik_true",
                      "converged"), collapse = ",")
tr_fit_lines <- character(0)
for (kind in names(trunc_truth)) {
  tr <- trunc_truth[[kind]]
  y <- sim_delta_trunc(kind, tr$n, tr$pi, tr$mu, tr$phi)
  writeLines(paste(sprintf("%.17g", y), collapse = ","),
             file.path(root, paste0("gengamma_var_trunc_", kind, "_Y.csv")))
  ll_true <- delta_trunc_ll(kind, y, tr$pi, tr$mu, tr$phi)
  f <- fit_delta_trunc(kind, y)
  cat(sprintf("delta trunc %s true ll %.17g fitted %.17g conv=%s\n",
              kind, ll_true, f$loglik, f$converged))
  tr_fit_lines <- c(tr_fit_lines, paste(c(
    kind, fmt(tr$pi), fmt(tr$mu), fmt(tr$phi), fmt(qlogis(tr$pi)),
    fmt(f$mu), fmt(f$phi), fmt(f$etaz), fmt(f$loglik), fmt(ll_true),
    if (f$converged) "1" else "0"), collapse = ","))
}
writeLines(c(tr_fit_hdr, tr_fit_lines), file.path(root, "gengamma_var_trunc_fit.csv"))

prov <- c(
  "PROVENANCE delta variants",
  "generator: test/parity/fixtures/gengamma/generate_gengamma_delta_variants.R",
  paste0("R: ", R.version.string),
  paste0("BLAS: ", sessionInfo()$BLAS),
  paste0("LAPACK: ", sessionInfo()$LAPACK),
  "seeds: 20261209 poisson-link gengamma, 20261210 delta mixtures, 20261211 poisson-link lognormal mix, 20261212 delta truncated NB",
  "threads: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1",
  "label: REFERENCE-FORMULA",
  "gllvmTMB: not called. main 79f276a56ed3c2c48fadc38c96e6e0feb514a668. src/gllvmTMB.cpp has no gengamma, gamma_mix, lognormal_mix, or delta_truncated case. truncated_nbinom2 there is the one-part family (fid 11), not the delta hurdle.",
  "poisson-link: Thorson 2018, area swept = 1. n = exp(eta1), w = exp(eta2), p = 1-exp(-n), positive mean = n*w/p. Zero contribution -n. Oracle log1p(-p), and dgamma/dlnorm when the positive law reduces.",
  "delta_gamma_mix and delta_lognormal_mix: standard hurdle. Positive part is the two-component mixture (p on the larger mean, ratio = exp(log_ratio)+1). Oracles: stats::dgamma and stats::dlnorm.",
  "delta_lognormal_mix type poisson-link: the mixture mean equals n*w/p. Smaller mean = mixture mean / (1 + p_extreme*exp(log_ratio)).",
  "delta_truncated_nbinom1/2: standard hurdle. Positive density is dnbinom minus log(1-P0). NB2 size = phi. NB1 size = mu/phi. mu is the untruncated mean, matching truncated_nbinom* linkinv.",
  "fits: stats::optim BFGS, maxit 300, reltol 1e-12. No TMB::openmp call because gllvmTMB is not loaded.",
  paste0("plink gengamma loglik truth/fitted: ", sprintf("%.17g", pg_true), " / ",
         sprintf("%.17g", sum(vapply(pg_fits, function(f) f$loglik, 0)))),
  paste0("plink lognormal mix loglik truth/fitted: ", sprintf("%.17g", pm_ll_true),
         " / ", sprintf("%.17g", pm_fit$loglik))
)
writeLines(prov, file.path(root, "PROVENANCE-delta-variants"))
cat("wrote delta-variant fixtures\n")
