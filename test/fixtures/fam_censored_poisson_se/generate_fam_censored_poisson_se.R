# generate_fam_censored_poisson_se.R
#
# Scorecard row fam_censored_poisson (docs/dev-log/parity-scorecard on
# 572b85b1b / fea0d42d1). Same dataset as sim_data.R id "cenpois":
#   family cens_poisson, p = 5, n = 200, K = 1, seed = 164, b0 = 1,
#   right-censor counts above 4 at the limit 4.
# Same fit as rows_r.R:
#   cbind(value, cens) ~ 0 + trait + latent(0 + trait | site, d = 1, unique = FALSE)
#   family = censored_poisson(), gllvmTMBcontrol(n_init = 1), Laplace.
#
# Writes, next to this script:
#   cenpois.csv          wide data (one row per site)
#   se.csv               trait-intercept Wald estimates, SEs, 95% endpoints
#   PROVENANCE.txt       tool versions, seed, command
#
# Usage (from the repo root, after installing the pinned gllvmTMB):
#   export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
#   Rscript test/fixtures/fam_censored_poisson_se/generate_fam_censored_poisson_se.R

args <- commandArgs(trailingOnly = FALSE)
file_arg <- grep("^--file=", args, value = TRUE)
here <- if (length(file_arg)) dirname(normalizePath(sub("^--file=", "", file_arg[1]))) else getwd()

suppressPackageStartupMessages(library(gllvmTMB))
TMB::openmp(1)

`%||%` <- function(a, b) if (is.null(a)) b else a
rtrunc <- function(r, lo = 1) { y <- r(); bad <- y < lo; while (any(bad)) { y[bad] <- r()[bad]; bad <- y < lo }; y }

# Verbatim gen() from the scorecard sim_data.R (572b85b1b). Do not simplify the
# intercept line: the cenpois spec stores b0 and not b, and R's `$` partial-matches
# spec$b to b0, so is.null(spec$b) is FALSE and every trait intercept is the scalar 1.
gen <- function(spec) {
  set.seed(spec$seed)
  p <- spec$p; n <- spec$n; K <- spec$K; fam <- spec$fam
  rep_ <- if (is.null(spec$rep)) 1L else spec$rep
  L <- matrix(0, p, K)
  for (k in seq_len(K)) { L[, k] <- seq(0.8, 0.3, length.out = p) * (if (k == 1) 1 else rep(c(-1, 1), length.out = p)) }
  if (K >= 2) L[1, 2] <- 0
  scale_l <- if (is.null(spec$lscale)) 1 else spec$lscale
  L <- L * scale_l
  b <- if (is.null(spec$b)) seq(-0.3, 0.4, length.out = p) + (spec$b0 %||% 0) else spec$b
  Zu <- matrix(rnorm(n * K), n, K)
  unit <- rep(seq_len(n), each = rep_)
  x1 <- rnorm(n)[unit]; x2 <- rnorm(n)[unit]
  g <- ((unit - 1) %% 6) + 1
  N <- length(unit)
  eta <- matrix(rep(b, each = N), N, p) + Zu[unit, , drop = FALSE] %*% t(L)
  if (!is.null(spec$gamma)) eta <- eta + spec$gamma * x1
  Y <- matrix(NA_real_, N, p); extra <- list()
  nn <- spec$nsize %||% 10
  for (j in seq_len(p)) {
    e <- eta[, j]
    Y[, j] <- switch(fam,
      gaussian = e + rnorm(N, 0, 0.5 + 0.05 * j),
      poisson = rpois(N, exp(e)),
      binomial = if (nn == 1) rbinom(N, 1, plogis(e)) else rbinom(N, nn, plogis(e)),
      bin_probit = rbinom(N, 1, pnorm(e)),
      bin_cloglog = rbinom(N, 1, 1 - exp(-exp(e))),
      nbinom2 = rnbinom(N, size = 2 + j, mu = exp(e)),
      nbinom1 = { mu <- exp(e); ph <- 1 + 0.5 * j; rnbinom(N, size = mu / ph, mu = mu) },
      beta = { mu <- plogis(e); ph <- 8 + j; pmin(pmax(rbeta(N, mu * ph, (1 - mu) * ph), 1e-4), 1 - 1e-4) },
      gamma = rgamma(N, shape = 2 + 0.5 * j, rate = (2 + 0.5 * j) / exp(e)),
      lognormal = exp(e + rnorm(N, 0, 0.4 + 0.05 * j)),
      student = e + 0.5 * rt(N, df = 5),
      tweedie = { mu <- exp(e); pw <- 1.5; ph <- 1.2; lam <- mu^(2 - pw) / (ph * (2 - pw)); al <- (2 - pw) / (pw - 1); ga <- ph * (pw - 1) * mu^(pw - 1)
        cnt <- rpois(N, lam); vapply(seq_len(N), function(i) if (cnt[i] == 0) 0 else sum(rgamma(cnt[i], shape = al, scale = ga[i])), 0) },
      ordinal_probit = { z <- e + rnorm(N); cut(z, c(-Inf, -0.5, 0.4, 1.2, Inf), labels = FALSE) },
      ordinal_logit = { z <- e + rlogis(N); cut(z, c(-Inf, -0.8, 0.5, 1.6, Inf), labels = FALSE) },
      betabinomial = { mu <- plogis(e); ph <- 6 + j; pr <- rbeta(N, mu * ph, (1 - mu) * ph); rbinom(N, nn, pr) },
      trunc_poisson = rtrunc(function() rpois(N, exp(e + 0.5)), 1),
      trunc_nbinom2 = rtrunc(function() rnbinom(N, size = 2 + j, mu = exp(e + 0.7)), 1),
      trunc_nbinom1 = rtrunc(function() { mu <- exp(e + 0.7); ph <- 1 + 0.5 * j; rnbinom(N, size = mu / ph, mu = mu) }, 1),
      cens_poisson = rpois(N, exp(e)),
      delta_gamma = { pz <- plogis(0.3 + 0.2 * j - 0.5); present <- rbinom(N, 1, pz); present * rgamma(N, shape = 3, rate = 3 / exp(e)) },
      delta_lognormal = { present <- rbinom(N, 1, plogis(0.5)); present * exp(e + rnorm(N, 0, 0.5)) },
      delta_beta = { present <- rbinom(N, 1, plogis(0.4)); mu <- plogis(e); present * pmin(pmax(rbeta(N, mu * 10, (1 - mu) * 10), 1e-4), 1 - 1e-4) },
      zip = { z <- rbinom(N, 1, 0.25); (1 - z) * rpois(N, exp(e + 0.5)) },
      zinb = { z <- rbinom(N, 1, 0.25); (1 - z) * rnbinom(N, size = 3, mu = exp(e + 0.5)) },
      zib = { z <- rbinom(N, 1, 0.25); (1 - z) * rbinom(N, nn, plogis(e)) },
      mixed = switch(((j - 1) %% 3) + 1, e + rnorm(N, 0, 0.6), rpois(N, exp(e)), rbinom(N, 1, plogis(e))),
      stop("unknown family ", fam))
  }
  if (fam == "cens_poisson") { cens <- matrix(0, N, p); thr <- 4; cens[Y > thr] <- 1; Y[Y > thr] <- thr; colnames(cens) <- paste0("c", 1:p); extra$cens <- cens }
  if (!is.null(spec$na)) { m <- matrix(runif(N * p) < spec$na, N, p); Y[m] <- NA }
  df <- data.frame(unit = unit, rep = rep(seq_len(rep_), n), x1 = x1, x2 = x2, g = g, N = nn)
  for (j in seq_len(p)) df[[paste0("y", j)]] <- Y[, j]
  if (!is.null(extra$cens)) df <- cbind(df, extra$cens)
  df
}

W <- gen(list(fam = "cens_poisson", p = 5, n = 200, K = 1, seed = 164, b0 = 1.0))
write.csv(W, file.path(here, "cenpois.csv"), row.names = FALSE)

yc <- grep("^y[0-9]+$", names(W), value = TRUE)
p <- length(yc)
tn <- paste0("t", seq_len(p))
n <- nrow(W)
df <- data.frame(
  site = factor(rep(W$unit, each = p)),
  trait = factor(rep(tn, times = n), levels = tn),
  value = as.vector(t(as.matrix(W[, yc, drop = FALSE])))
)
cc <- grep("^c[0-9]+$", names(W), value = TRUE)
df$cens <- as.vector(t(as.matrix(W[, cc, drop = FALSE])))
df <- df[!is.na(df$value), , drop = FALSE]

fit <- gllvmTMB(
  cbind(value, cens) ~ 0 + trait + latent(0 + trait | site, d = 1, unique = FALSE),
  data = df, unit = "site", trait = "trait", family = censored_poisson(),
  control = gllvmTMBcontrol(n_init = 1L)
)

td <- tidy(fit, "fixed", conf.int = TRUE, conf.level = 0.95)
td <- td[grepl("^traitt[0-9]+$", td$term), , drop = FALSE]
td$julia_term <- sub("^traitt", "beta[", td$term)
td$julia_term <- paste0(td$julia_term, "]")
out <- data.frame(
  term = td$term,
  julia_term = td$julia_term,
  estimate = td$estimate,
  se = td$std.error,
  lower = td$conf.low,
  upper = td$conf.high,
  stringsAsFactors = FALSE
)
write.csv(out, file.path(here, "se.csv"), row.names = FALSE)

ll <- as.numeric(logLik(fit))
prov <- c(
  "row_id: fam_censored_poisson",
  "quantity: trait-intercept Wald SEs and 95% CI endpoints (Laplace)",
  paste0("seed: 164"),
  "design: p=5 n=200 K=1 b0=1 right-censor at 4 (scorecard sim_data.R cenpois)",
  "formula: cbind(value, cens) ~ 0 + trait + latent(0 + trait | site, d = 1, unique = FALSE)",
  "family: censored_poisson()",
  "control: gllvmTMBcontrol(n_init = 1)",
  "threads: TMB::openmp(1); OPENBLAS_NUM_THREADS=1; OMP_NUM_THREADS=1",
  paste0("R: ", R.version.string),
  paste0("gllvmTMB: ", as.character(packageVersion("gllvmTMB"))),
  paste0("gllvmTMB_sha: ", {
    provf <- file.path(find.package("gllvmTMB"), "build-provenance.dcf")
    if (file.exists(provf)) read.dcf(provf, "GitSHA")[1, 1] else "unrecorded"
  }),
  paste0("TMB: ", as.character(packageVersion("TMB"))),
  paste0("logLik: ", format(ll, digits = 17)),
  paste0("convergence: ", fit$opt$convergence),
  "comparator: |a-b| <= 1e-6 + 1e-4*max(|a|,|b|)",
  "command: Rscript test/fixtures/fam_censored_poisson_se/generate_fam_censored_poisson_se.R"
)
writeLines(prov, file.path(here, "PROVENANCE.txt"))
cat(paste(prov, collapse = "\n"), "\n")
print(out)
