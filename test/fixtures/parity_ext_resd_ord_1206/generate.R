# Generate the scorecard gauss (seed 101) and pois (seed 111) datasets and the R
# oracle for ext_getREsd / ext_ordination_uncertainty. The simulator is the
# scorecard sim_data.R generator, restricted to those two ids.
# Usage: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 Rscript generate.R <outdir>
# R must have gllvmTMB; TMB::openmp(1) runs before either fit.
args <- commandArgs(TRUE); outdir <- if (length(args)) args[1] else "data"
dir.create(outdir, showWarnings = FALSE, recursive = TRUE)
rtrunc <- function(r, lo = 1) { y <- r(); bad <- y < lo; while (any(bad)) { y[bad] <- r()[bad]; bad <- y < lo }; y }

# generic: eta = b_j + gamma*x + Lambda z ; then family-specific response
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
`%||%` <- function(a, b) if (is.null(a)) b else a

SPEC <- list(
  gauss      = list(fam = "gaussian", p = 5, n = 150, K = 1, seed = 101),
  gauss_k2   = list(fam = "gaussian", p = 6, n = 200, K = 2, seed = 102),
  gauss_x    = list(fam = "gaussian", p = 5, n = 150, K = 1, seed = 103, gamma = 0.6),
  gauss_na   = list(fam = "gaussian", p = 5, n = 150, K = 1, seed = 104, na = 0.08),
  gauss_rep  = list(fam = "gaussian", p = 4, n = 60, K = 1, seed = 105, rep = 4),
  pois       = list(fam = "poisson", p = 5, n = 150, K = 1, seed = 111, b0 = 1.0),
  pois_k2    = list(fam = "poisson", p = 6, n = 200, K = 2, seed = 112, b0 = 1.0),
  pois_x     = list(fam = "poisson", p = 5, n = 150, K = 1, seed = 113, b0 = 1.0, gamma = 0.4),
  bin_logit  = list(fam = "binomial", p = 6, n = 200, K = 1, seed = 121, nsize = 1, lscale = 1.5),
  bin_x      = list(fam = "binomial", p = 6, n = 200, K = 1, seed = 122, nsize = 1, lscale = 1.5, gamma = 0.5),
  bin_probit = list(fam = "bin_probit", p = 6, n = 200, K = 1, seed = 123),
  bin_cloglog= list(fam = "bin_cloglog", p = 6, n = 200, K = 1, seed = 124),
  bin_n10    = list(fam = "binomial", p = 5, n = 150, K = 1, seed = 125, nsize = 10),
  nb2        = list(fam = "nbinom2", p = 5, n = 200, K = 1, seed = 131, b0 = 1.0),
  nb2_x      = list(fam = "nbinom2", p = 5, n = 200, K = 1, seed = 132, b0 = 1.0, gamma = 0.4),
  nb1        = list(fam = "nbinom1", p = 5, n = 200, K = 1, seed = 133, b0 = 1.0),
  beta       = list(fam = "beta", p = 5, n = 150, K = 1, seed = 141),
  gamma      = list(fam = "gamma", p = 5, n = 150, K = 1, seed = 142, b0 = 0.5),
  lognormal  = list(fam = "lognormal", p = 5, n = 150, K = 1, seed = 143),
  student    = list(fam = "student", p = 5, n = 200, K = 1, seed = 144),
  tweedie    = list(fam = "tweedie", p = 5, n = 200, K = 1, seed = 145, b0 = 0.5),
  ord_probit = list(fam = "ordinal_probit", p = 5, n = 200, K = 1, seed = 151),
  ord_logit  = list(fam = "ordinal_logit", p = 5, n = 200, K = 1, seed = 152),
  ord_x      = list(fam = "ordinal_probit", p = 5, n = 200, K = 1, seed = 153, gamma = 0.5),
  betabin    = list(fam = "betabinomial", p = 5, n = 200, K = 1, seed = 154, nsize = 10),
  trpois     = list(fam = "trunc_poisson", p = 5, n = 200, K = 1, seed = 161),
  trnb2      = list(fam = "trunc_nbinom2", p = 5, n = 250, K = 1, seed = 162),
  trnb1      = list(fam = "trunc_nbinom1", p = 5, n = 250, K = 1, seed = 163),
  cenpois    = list(fam = "cens_poisson", p = 5, n = 200, K = 1, seed = 164, b0 = 1.0),
  dgamma     = list(fam = "delta_gamma", p = 5, n = 250, K = 1, seed = 171),
  dlnorm     = list(fam = "delta_lognormal", p = 5, n = 250, K = 1, seed = 172),
  dbeta      = list(fam = "delta_beta", p = 5, n = 250, K = 1, seed = 173),
  zip        = list(fam = "zip", p = 5, n = 250, K = 1, seed = 181),
  zinb       = list(fam = "zinb", p = 5, n = 300, K = 1, seed = 182),
  zib        = list(fam = "zib", p = 5, n = 250, K = 1, seed = 183, nsize = 10),
  mixed      = list(fam = "mixed", p = 6, n = 200, K = 1, seed = 191)
)


# Scorecard rows ext_getREsd (Gaussian latent base) and ext_ordination_uncertainty
# (Poisson latent base: the model both engines can run). Same seeds and formulas
# as docs/dev-log/parity-scorecard/sim_data.R + rows_r.R on claude/parity-scorecard-1202.
ids <- c("gauss", "pois")
for (id in ids) {
  d <- gen(SPEC[[id]])
  write.csv(d, file.path(outdir, paste0(id, ".csv")), row.names = FALSE, na = "NA")
}

Sys.setenv(OPENBLAS_NUM_THREADS = "1", OMP_NUM_THREADS = "1")
rlib <- Sys.getenv("R_LIBS_USER", unset = "")
if (nzchar(rlib)) .libPaths(c(strsplit(rlib, .Platform$path.sep)[[1]], .libPaths()))
suppressPackageStartupMessages(library(gllvmTMB))
TMB::openmp(1)

longify <- function(W) {
  yc <- grep("^y[0-9]+$", names(W), value = TRUE)
  p <- length(yc); n <- nrow(W)
  tn <- paste0("t", seq_len(p))
  data.frame(
    site = factor(rep(W$unit, each = p)),
    trait = factor(rep(tn, times = n), levels = tn),
    value = as.vector(t(as.matrix(W[, yc, drop = FALSE])))
  )
}
ctl <- gllvmTMBcontrol(n_init = 1L)
fit_latent <- function(id, fam) {
  W <- read.csv(file.path(outdir, paste0(id, ".csv")))
  gllvmTMB(
    value ~ 0 + trait + latent(0 + trait | site, d = 1, unique = FALSE),
    data = longify(W), unit = "site", trait = "trait", family = fam, control = ctl
  )
}
write_vec <- function(v, path) write.csv(data.frame(value = as.numeric(v)), path, row.names = FALSE)

fg <- fit_latent("gauss", gaussian())
fp <- fit_latent("pois", poisson())

tdg <- tidy(fg)
write_vec(tdg$estimate, file.path(outdir, "gauss_beta.csv"))
write.csv(extract_Sigma(fg, level = "unit", part = "shared")$Sigma,
          file.path(outdir, "gauss_Sshared.csv"), row.names = FALSE)
write_vec(fg$report$sigma_eps, file.path(outdir, "gauss_sigma_eps.csv"))
write_vec(as.numeric(logLik(fg)), file.path(outdir, "gauss_loglik.csv"))
lv <- getLV(fg, se = TRUE)
write.csv(as.matrix(lv$scores), file.path(outdir, "gauss_lv_scores.csv"), row.names = FALSE)
write.csv(as.matrix(lv$se), file.path(outdir, "gauss_lv_se.csv"), row.names = FALSE)

resd <- tryCatch(getREsd(fg), error = function(e) conditionMessage(e))
writeLines(if (is.character(resd)) resd else "ok", file.path(outdir, "gauss_getREsd_status.txt"))

tdp <- tidy(fp)
write_vec(tdp$estimate, file.path(outdir, "pois_beta.csv"))
write.csv(extract_Sigma(fp, level = "unit", part = "shared")$Sigma,
          file.path(outdir, "pois_Sshared.csv"), row.names = FALSE)
write_vec(as.numeric(logLik(fp)), file.path(outdir, "pois_loglik.csv"))
ou <- ordination_uncertainty(fp, level = "unit")
write.csv(as.matrix(ou$scores), file.path(outdir, "pois_ord_scores.csv"), row.names = FALSE)
write.csv(as.matrix(ou$se), file.path(outdir, "pois_ord_se.csv"), row.names = FALSE)
cat("generate done\n")
cat("gauss ll", format(as.numeric(logLik(fg)), digits = 17), "\n")
cat("pois ll", format(as.numeric(logLik(fp)), digits = 17), "\n")
