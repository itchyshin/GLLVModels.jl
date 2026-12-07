# REFERENCE-FORMULA fixtures for latent gengamma (K = 1, K = 2), the Laplace
# marginal, Wald standard errors, and a well-separated NB2 mixture.
#
# gllvmTMB main 79f276a has no template case for gengamma or the mixture
# constructors (constructor-only), so this script does not call gllvmTMB().
# It evaluates the formulas in src/families/gengamma_latent.jl with base R
# and fits them with stats::optim.
#
# Environment: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1.
#   Rscript test/parity/fixtures/gengamma/generate_gengamma_latent.R

if (nzchar(Sys.getenv("OPENBLAS_NUM_THREADS")) &&
    Sys.getenv("OPENBLAS_NUM_THREADS") != "1") {
  warning("OPENBLAS_NUM_THREADS was not 1")
}

Q0 <- 1e-8
root <- "test/parity/fixtures/gengamma"
if (!dir.exists(root)) dir.create(root, recursive = TRUE)

fmt <- function(x) {
  if (length(x) != 1L) stop("fmt expects a scalar")
  if (is.na(x) && !is.nan(x)) return("NA")
  if (is.nan(x)) return("NaN")
  sprintf("%.17g", x)
}

# Prentice log-density and its first two derivatives in eta = log(mean), for
# one trait (vectors over sites). NaN outside the domain.
gg_eta <- function(y, eta, sigma, Q) {
  n <- length(y)
  bad <- !(is.finite(y) & y > 0 & is.finite(eta) & sigma > 0 & (1 + sigma * Q > 0))
  if (abs(Q) < Q0) {
    z <- (log(y) - eta + sigma^2 / 2) / sigma
    lp <- -log(y) - log(sigma) - log(sqrt(2 * pi)) - z^2 / 2
    d1 <- z / sigma
    d2 <- rep(-1 / sigma^2, n)
  } else {
    k <- Q^-2
    cc <- -lgamma(k + sigma / Q) + lgamma(k) + log(k) * sigma / Q
    qw <- Q * (log(y) - eta - cc) / sigma
    ew <- exp(qw)
    lp <- -log(sigma * y) + log(abs(Q)) * (1 - 2 * k) + k * (qw - ew) - lgamma(k)
    d1 <- -(1 - ew) / (Q * sigma)
    d2 <- -ew / sigma^2
  }
  lp[bad] <- NaN; d1[bad] <- NaN; d2[bad] <- NaN
  list(lp = lp, d1 = d1, d2 = d2)
}

# Y is p x n. Lambda is p x K. Returns the Laplace marginal log-likelihood.
laplace_ll <- function(Y, Lambda, beta, sigma, Q, maxit = 100L, tol = 1e-12) {
  p <- nrow(Y); n <- ncol(Y); K <- ncol(Lambda)
  Yt <- t(Y)
  evalz <- function(Z) {
    eta <- matrix(beta, n, p, byrow = TRUE) + Z %*% t(Lambda)
    lp <- d1 <- d2 <- matrix(NA_real_, n, p)
    for (t in seq_len(p)) {
      d <- gg_eta(Yt[, t], eta[, t], sigma[t], Q[t])
      lp[, t] <- d$lp; d1[, t] <- d$d1; d2[, t] <- d$d2
    }
    h <- rowSums(lp) - 0.5 * rowSums(Z^2)
    G <- d1 %*% Lambda - Z
    A <- vector("list", K * K)
    for (a in seq_len(K)) for (b in seq_len(K)) {
      A[[(a - 1L) * K + b]] <- (a == b) - as.vector(d2 %*% (Lambda[, a] * Lambda[, b]))
    }
    bad <- !is.finite(h) | rowSums(!is.finite(G)) > 0
    for (m in A) bad <- bad | !is.finite(m)
    h[bad] <- NaN
    list(h = h, G = G, A = A)
  }
  solveA <- function(A, G) {
    if (K == 1L) return(matrix(G[, 1] / A[[1]], n, 1))
    if (K == 2L) {
      det <- A[[1]] * A[[4]] - A[[2]] * A[[3]]
      return(cbind((A[[4]] * G[, 1] - A[[2]] * G[, 2]) / det,
                   (-A[[3]] * G[, 1] + A[[1]] * G[, 2]) / det))
    }
    stop("K must be 1 or 2")
  }
  logdetA <- function(A) {
    if (K == 1L) return(log(A[[1]]))
    log(A[[1]] * A[[4]] - A[[2]] * A[[3]])
  }
  Z <- matrix(0, n, K)
  st <- evalz(Z)
  if (any(!is.finite(st$h))) return(NA_real_)
  for (it in seq_len(maxit)) {
    step <- solveA(st$A, st$G)
    tt <- rep(1, n)
    done <- rep(FALSE, n)
    cand <- st
    Znew <- Z
    for (ls in seq_len(60L)) {
      Zc <- Z + tt * step
      sc <- evalz(Zc)
      ok <- !done & is.finite(sc$h) & sc$h >= st$h - 1e-14 * abs(st$h)
      if (any(ok)) {
        Znew[ok, ] <- Zc[ok, ]
        done[ok] <- TRUE
        cand$h[ok] <- sc$h[ok]
        cand$G[ok, ] <- sc$G[ok, ]
        for (m in seq_along(cand$A)) cand$A[[m]][ok] <- sc$A[[m]][ok]
      }
      if (all(done)) break
      tt[!done] <- tt[!done] / 2
    }
    if (!all(done)) {
      # a site could not improve: keep it where it is (converged)
      Znew[!done, ] <- Z[!done, ]
    }
    move <- max(abs(Znew - Z))
    Z <- Znew
    st <- cand
    if (move <= tol * (1 + max(abs(Z)))) break
  }
  site <- st$h - 0.5 * logdetA(st$A)
  if (any(!is.finite(site))) return(NA_real_)
  sum(site)
}

logsumexp <- function(v) {
  m <- max(v)
  if (!is.finite(m)) return(m)
  m + log(sum(exp(v - m)))
}

gh_normal_rule <- function(n) {
  J <- matrix(0, n, n)
  off <- sqrt(seq_len(n - 1L))
  J[cbind(seq_len(n - 1L), seq_len(n - 1L) + 1L)] <- off
  J[cbind(seq_len(n - 1L) + 1L, seq_len(n - 1L))] <- off
  ev <- eigen(J, symmetric = TRUE)
  ord <- order(ev$values)
  list(z = ev$values[ord], logw = log(ev$vectors[1, ]^2)[ord])
}

# Tensor Gauss-Hermite over K dimensions.
gh_ll_k <- function(Y, Lambda, beta, sigma, Q, nquad) {
  p <- nrow(Y); n <- ncol(Y); K <- ncol(Lambda)
  r <- gh_normal_rule(nquad)
  grid <- as.matrix(expand.grid(rep(list(seq_len(nquad)), K)))
  nodes <- matrix(r$z[grid], nrow(grid), K)
  logw <- rowSums(matrix(r$logw[grid], nrow(grid), K))
  eta_node <- matrix(beta, nrow(grid), p, byrow = TRUE) + nodes %*% t(Lambda)
  Yt <- t(Y)
  s <- 0
  for (i in seq_len(n)) {
    acc <- logw
    for (t in seq_len(p)) {
      d <- gg_eta(rep(Yt[i, t], nrow(grid)), eta_node[, t], sigma[t], Q[t])
      acc <- acc + d$lp
    }
    if (any(!is.finite(acc))) return(NA_real_)
    s <- s + logsumexp(acc)
  }
  s
}

rgengamma <- function(n, mean, sigma, Q) {
  k <- Q^-2
  location <- log(mean) - lgamma(k + sigma / Q) + lgamma(k) + log(k) * sigma / Q
  u <- stats::rgamma(n, shape = k, scale = 1 / k)
  exp(location) * u^(sigma / Q)
}

pack_lambda <- function(Lambda) {
  p <- nrow(Lambda); K <- ncol(Lambda)
  out <- numeric(0)
  for (k in seq_len(K)) for (t in k:p) out <- c(out, Lambda[t, k])
  out
}
nfree_lambda <- function(p, K) p * K - K * (K - 1L) / 2L
unpack <- function(theta, p, K, fixed_Q) {
  beta <- theta[seq_len(p)]
  nl <- nfree_lambda(p, K)
  Lambda <- matrix(0, p, K)
  pos <- p
  for (k in seq_len(K)) for (t in k:p) { pos <- pos + 1L; Lambda[t, k] <- theta[pos] }
  pos <- p + nl
  sigma <- exp(theta[pos + seq_len(p)])
  pos <- pos + p
  Q <- if (is.null(fixed_Q)) theta[pos + seq_len(p)] else fixed_Q
  list(beta = beta, Lambda = Lambda, sigma = sigma, Q = Q)
}
start_theta <- function(Y, K, fixed_Q) {
  p <- nrow(Y)
  lam0 <- numeric(0)
  for (k in seq_len(K)) for (t in k:p) lam0 <- c(lam0, if (t == k) 0.4 else 0.1)
  th <- c(log(rowMeans(Y)), lam0, rep(log(0.5), p))
  if (is.null(fixed_Q)) th <- c(th, rep(0.5, p))
  th
}
nll_latent <- function(theta, Y, K, fixed_Q) {
  u <- unpack(theta, nrow(Y), K, fixed_Q)
  ll <- laplace_ll(Y, u$Lambda, u$beta, u$sigma, u$Q)
  if (!is.finite(ll)) return(1e12)
  -ll
}
fit_latent <- function(Y, K, fixed_Q) {
  th0 <- start_theta(Y, K, fixed_Q)
  opt <- stats::optim(th0, nll_latent, Y = Y, K = K, fixed_Q = fixed_Q,
                      method = "BFGS",
                      control = list(maxit = 500, reltol = 1e-14,
                                     ndeps = rep(1e-6, length(th0))))
  th <- opt$par
  u <- unpack(th, nrow(Y), K, fixed_Q)
  for (k in seq_len(K)) {
    if (u$Lambda[k, k] < 0) u$Lambda[, k] <- -u$Lambda[, k]
  }
  list(theta = th, u = u, loglik = -opt$value,
       converged = isTRUE(opt$convergence == 0L), counts = opt$counts[1])
}

# Richardson-extrapolated central-difference Hessian (matches Julia).
fd_hessian <- function(f, theta, h = 1e-3) {
  m <- length(theta)
  stencil <- function(hh) {
    H <- matrix(0, m, m)
    f0 <- f(theta)
    for (a in seq_len(m)) {
      ea <- numeric(m); ea[a] <- hh
      H[a, a] <- (f(theta + ea) - 2 * f0 + f(theta - ea)) / hh^2
      if (a < m) for (b in (a + 1L):m) {
        eb <- numeric(m); eb[b] <- hh
        v <- (f(theta + ea + eb) - f(theta + ea - eb) -
              f(theta - ea + eb) + f(theta - ea - eb)) / (4 * hh^2)
        H[a, b] <- v; H[b, a] <- v
      }
    }
    H
  }
  (4 * stencil(h / 2) - stencil(h)) / 3
}
wald_se <- function(H) sqrt(diag(solve(H)))

long_rows <- function(dataset, name, v) {
  vapply(seq_along(v), function(i) paste(dataset, name, i, fmt(v[i]), sep = ","),
         character(1))
}

# --- simulate -------------------------------------------------------------
sim_latent <- function(seed, p, n, beta, Lambda, sigma, Q) {
  set.seed(seed)
  K <- ncol(Lambda)
  Z <- matrix(stats::rnorm(n * K), n, K)
  Y <- matrix(NA_real_, p, n)
  for (t in seq_len(p)) {
    mu <- exp(beta[t] + as.vector(Z %*% Lambda[t, ]))
    for (i in seq_len(n)) Y[t, i] <- rgengamma(1L, mu[i], sigma[t], Q[t])
  }
  Y
}
write_Y <- function(Y, file) {
  writeLines(apply(Y, 1, function(r) paste(sprintf("%.17g", r), collapse = ",")),
             file.path(root, file))
}

p <- 6L
sigma_true <- c(0.40, 0.50, 0.35, 0.45, 0.30, 0.50)
Q_true <- c(0.80, 1.10, 0.50, 0.90, 0.40, 0.70)
beta_true <- log(c(1.2, 2.0, 3.0, 0.9, 1.6, 2.4))

lam1 <- matrix(c(0.6, -0.5, 0.4, 0.7, -0.3, 0.5), p, 1)
lam2 <- matrix(c(0.6, -0.4, 0.5, 0.3, -0.5, 0.4,
                 0.0, 0.5, 0.3, -0.4, 0.2, 0.4), p, 2)
YA <- sim_latent(20261213, p, 80L, beta_true, lam1, sigma_true, Q_true)
YB <- sim_latent(20261214, p, 100L, beta_true, lam2, sigma_true, Q_true)
write_Y(YA, "gengamma_lat_A_Y.csv")
write_Y(YB, "gengamma_lat_B_Y.csv")

scal <- character(0)
add_scalar <- function(name, v) scal <<- c(scal, paste(name, fmt(v), sep = ","))
coef_lines <- character(0)
add_coef <- function(dataset, name, v) coef_lines <<- c(coef_lines, long_rows(dataset, name, v))

# --- shared-parameter marginals -------------------------------------------
add_scalar("A_laplace_true", laplace_ll(YA, lam1, beta_true, sigma_true, Q_true))
add_scalar("A_gh21_true", gh_ll_k(YA, lam1, beta_true, sigma_true, Q_true, 21L))
add_scalar("B_laplace_true", laplace_ll(YB, lam2, beta_true, sigma_true, Q_true))
add_scalar("B_gh15_true", gh_ll_k(YB, lam2, beta_true, sigma_true, Q_true, 15L))
add_coef("A", "beta_true", beta_true); add_coef("A", "lambda_true", lam1[, 1])
add_coef("B", "beta_true", beta_true)
add_coef("B", "lambda1_true", lam2[, 1]); add_coef("B", "lambda2_true", lam2[, 2])
add_coef("both", "sigma_true", sigma_true); add_coef("both", "Q_true", Q_true)

# --- fixed-Q Laplace fits -------------------------------------------------
for (spec in list(list(id = "A", Y = YA, K = 1L), list(id = "B", Y = YB, K = 2L))) {
  f <- fit_latent(spec$Y, spec$K, Q_true)
  u <- f$u
  cat(sprintf("%s K=%d fixed-Q Laplace ll %.10f conv=%s evals=%d\n", spec$id, spec$K,
              f$loglik, f$converged, f$counts))
  add_scalar(paste0(spec$id, "_fixQ_loglik"), f$loglik)
  add_scalar(paste0(spec$id, "_fixQ_converged"), as.numeric(f$converged))
  add_coef(spec$id, "fixQ_theta", f$theta)
  add_coef(spec$id, "fixQ_beta", u$beta)
  for (k in seq_len(spec$K)) add_coef(spec$id, paste0("fixQ_lambda", k), u$Lambda[, k])
  add_coef(spec$id, "fixQ_sigma", u$sigma)
  # the GH rule at R's own fitted vector, for the shared-parameter pin
  nq <- if (spec$K == 1L) 21L else 15L
  add_scalar(paste0(spec$id, "_gh_at_fixQ"),
             gh_ll_k(spec$Y, u$Lambda, u$beta, u$sigma, u$Q, nq))
  if (spec$id == "A") {
    H <- fd_hessian(function(th) nll_latent(th, spec$Y, spec$K, Q_true), f$theta)
    add_coef("A", "fixQ_se_theta", wald_se(H))
    # SEs at the shared theta used by the Julia test
  }
}

# --- free-Q Laplace fit, K = 1 -------------------------------------------
ff <- fit_latent(YA, 1L, NULL)
cat(sprintf("A K=1 free-Q Laplace ll %.10f conv=%s evals=%d\n", ff$loglik,
            ff$converged, ff$counts))
add_scalar("A_freeQ_loglik", ff$loglik)
add_scalar("A_freeQ_converged", as.numeric(ff$converged))
add_coef("A", "freeQ_beta", ff$u$beta); add_coef("A", "freeQ_lambda1", ff$u$Lambda[, 1])
add_coef("A", "freeQ_sigma", ff$u$sigma); add_coef("A", "freeQ_Q", ff$u$Q)

writeLines(c("name,value", scal), file.path(root, "gengamma_lat_scalars.csv"))
writeLines(c("dataset,name,index,value", coef_lines), file.path(root, "gengamma_lat_coef.csv"))

# --- K = 0 Wald SEs on the first-slice independent-trait data --------------
Y0 <- as.matrix(read.csv(file.path(root, "gengamma_independent_Y.csv"),
                         header = FALSE))
fit0 <- read.csv(file.path(root, "gengamma_independent_fit.csv"))
se_lines <- character(0)
for (t in seq_len(nrow(fit0))) {
  y <- Y0[t, ]
  th <- c(fit0$eta_hat[t], log(fit0$sigma_hat[t]), fit0$Q_hat[t])
  nll <- function(th) {
    d <- gg_eta(y, th[1], exp(th[2]), th[3])
    # Prentice density in eta = log(mean); same quantity as gengamma_logpdf
    -sum(d$lp)
  }
  H <- fd_hessian(nll, th)
  se <- wald_se(H)
  se_lines <- c(se_lines, paste(c(t, vapply(th, fmt, ""), vapply(se, fmt, "")),
                                collapse = ","))
}
writeLines(c("trait,eta,logsigma,Q,se_eta,se_logsigma,se_Q", se_lines),
           file.path(root, "gengamma_lat_se0.csv"))

# --- NB2 mixture, well-separated sample -----------------------------------
mix_nb2_logpdf <- function(y, mu, phi, prob, log_ratio) {
  ratio <- exp(log_ratio) + 1
  a <- stats::dnbinom(y, size = phi, mu = mu, log = TRUE) + log1p(-prob)
  b <- stats::dnbinom(y, size = phi, mu = mu * ratio, log = TRUE) + log(prob)
  m <- pmax(a, b)
  m + log(exp(a - m) + exp(b - m))
}
set.seed(20261215)
nb_n <- 400L
nb_true <- list(mu = 1.0, phi = 4.0, p = 0.35, log_ratio = log(5))
extreme <- stats::rbinom(nb_n, 1, nb_true$p) == 1
ynb <- stats::rnbinom(nb_n, size = nb_true$phi,
                      mu = ifelse(extreme, nb_true$mu * (exp(nb_true$log_ratio) + 1), nb_true$mu))
writeLines(paste(sprintf("%.17g", ynb), collapse = ","),
           file.path(root, "gengamma_lat_nb2sep_Y.csv"))
nll_nb <- function(th) {
  v <- mix_nb2_logpdf(ynb, exp(th[1]), exp(th[2]), plogis(th[3]), th[4])
  if (any(!is.finite(v))) return(1e12)
  -sum(v)
}
start_nb <- c(log(mean(ynb) / 1.25), log(2), log(0.25 / 0.75), 0)
opt_nb <- stats::optim(start_nb, nll_nb, method = "BFGS",
                       control = list(maxit = 300, reltol = 1e-12))
ll_nb_true <- -nll_nb(c(log(nb_true$mu), log(nb_true$phi), qlogis(nb_true$p),
                        nb_true$log_ratio))
cat(sprintf("nb2sep fit ll %.10f true ll %.10f conv=%s mu=%.4f phi=%.4f p=%.4f lr=%.4f\n",
            -opt_nb$value, ll_nb_true, opt_nb$convergence == 0, exp(opt_nb$par[1]),
            exp(opt_nb$par[2]), plogis(opt_nb$par[3]), opt_nb$par[4]))
nb_hdr <- "mu_true,phi_true,p_true,log_ratio_true,mu_hat,phi_hat,p_hat,log_ratio_hat,loglik_hat,loglik_true,converged"
nb_line <- paste(c(fmt(nb_true$mu), fmt(nb_true$phi), fmt(nb_true$p), fmt(nb_true$log_ratio),
                   fmt(exp(opt_nb$par[1])), fmt(exp(opt_nb$par[2])), fmt(plogis(opt_nb$par[3])),
                   fmt(opt_nb$par[4]), fmt(-opt_nb$value), fmt(ll_nb_true),
                   if (opt_nb$convergence == 0) "1" else "0"), collapse = ",")
writeLines(c(nb_hdr, nb_line), file.path(root, "gengamma_lat_nb2sep_fit.csv"))

cat(sprintf("R %s; seeds 20261213 20261214 20261215\n", R.version.string))
