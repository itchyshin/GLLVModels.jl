# sim_data.R -- simulate every scorecard dataset with fixed seeds; write CSVs (wide: one row per
# unit x replicate, columns y1..yp, covariates x1,x2, N (trials), etc.). Both R and Julia read
# the SAME csv.   Usage: Rscript sim_data.R <outdir>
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
for (id in names(SPEC)) {
  d <- gen(SPEC[[id]])
  write.csv(d, file.path(outdir, paste0(id, ".csv")), row.names = FALSE, na = "NA")
}
cat("wrote", length(SPEC), "datasets to", outdir, "\n")

## ---- structured datasets: phylogeny, spatial, animal/kernel -------------------------------------
suppressPackageStartupMessages(library(ape))
set.seed(301); m <- 40; p <- 4
tr <- rcoal(m, tip.label = paste0("sp", 1:m)); tr$edge.length <- tr$edge.length / max(node.depth.edgelength(tr))
write.tree(tr, file.path(outdir, "phylo.nwk"))
Cm <- vcv(tr, corr = FALSE)[paste0("sp", 1:m), paste0("sp", 1:m)]
write.csv(Cm, file.path(outdir, "phylo_vcv.csv"), row.names = FALSE)
Lc <- chol(Cm)
Lam <- c(0.9, -0.6, 0.7, 0.5)
z <- as.vector(t(Lc) %*% rnorm(m))
b <- c(0.2, -0.1, 0.3, 0)
Yph <- sapply(1:p, function(j) b[j] + Lam[j] * z + rnorm(m, 0, 0.3))
dph <- data.frame(unit = 1:m, species = paste0("sp", 1:m)); for (j in 1:p) dph[[paste0("y", j)]] <- Yph[, j]
write.csv(dph, file.path(outdir, "phylo.csv"), row.names = FALSE)
## phylo with 2 latent axes / poisson counts
Ypc <- sapply(1:p, function(j) rpois(m, exp(1 + 0.5 * Lam[j] * z)))
dpc <- data.frame(unit = 1:m, species = paste0("sp", 1:m)); for (j in 1:p) dpc[[paste0("y", j)]] <- Ypc[, j]
write.csv(dpc, file.path(outdir, "phylo_pois.csv"), row.names = FALSE)
## spatial: n sites on unit square, Matern-ish exponential field, p traits sharing one field
set.seed(302); ns <- 80
co <- cbind(runif(ns), runif(ns)); D <- as.matrix(dist(co)); Ks <- exp(-D / 0.3)
zs <- as.vector(t(chol(Ks + 1e-8 * diag(ns))) %*% rnorm(ns))
Ysp <- sapply(1:p, function(j) b[j] + Lam[j] * zs + rnorm(ns, 0, 0.3))
dsp <- data.frame(unit = 1:ns, lon = co[, 1], lat = co[, 2]); for (j in 1:p) dsp[[paste0("y", j)]] <- Ysp[, j]
write.csv(dsp, file.path(outdir, "spatial.csv"), row.names = FALSE)
## animal / pedigree: 3 generations
set.seed(303); na <- 60
ped <- data.frame(id = 1:na, sire = c(rep(NA, 10), sample(1:10, 50, TRUE)), dam = c(rep(NA, 10), sample(1:10, 50, TRUE)))
ped$dam[11:na] <- sapply(11:na, function(i) { d <- sample(1:10, 1); while (!is.na(ped$sire[i]) && d == ped$sire[i]) d <- sample(1:10, 1); d })
write.csv(ped, file.path(outdir, "ped.csv"), row.names = FALSE, na = "NA")
Ai <- NULL
Amat <- diag(na)
for (i in 1:na) { s <- ped$sire[i]; d <- ped$dam[i]
  if (!is.na(s) && !is.na(d)) { for (j in seq_len(i - 1)) { Amat[i, j] <- Amat[j, i] <- 0.5 * (Amat[j, s] + Amat[j, d]) }; Amat[i, i] <- 1 + 0.5 * Amat[s, d] } }
write.csv(Amat, file.path(outdir, "animal_A.csv"), row.names = FALSE)
za <- as.vector(t(chol(Amat + 1e-8 * diag(na))) %*% rnorm(na))
Yan <- sapply(1:p, function(j) b[j] + Lam[j] * za + rnorm(na, 0, 0.3))
dan <- data.frame(unit = 1:na, animal = 1:na); for (j in 1:p) dan[[paste0("y", j)]] <- Yan[, j]
write.csv(dan, file.path(outdir, "animal.csv"), row.names = FALSE)
cat("wrote structured datasets\n")

## ---- 4 Dec fixtures for numeric ext_* rows (appended; earlier datasets are unchanged) -------------------
## lvx: Gaussian latent fit whose latent score has a predictor, u_s = z_s + alpha * x1_s (ext_extract_lv_effects)
set.seed(401); nlv <- 200; plv <- 5
Lv <- c(0.9, 0.7, -0.5, 0.6, 0.4); xlv <- rnorm(nlv); zlv <- rnorm(nlv) + 0.8 * xlv
Ylv <- sapply(1:plv, function(j) c(-0.2, 0.1, 0.3, 0, 0.2)[j] + Lv[j] * zlv + rnorm(nlv, 0, 0.5))
Ylv <- scale(Ylv, scale = FALSE); xlv <- xlv - mean(xlv)   # centred: the Julia X_lv / confirmatory fits are zero-mean (no intercept), R estimates intercepts
dlv <- data.frame(unit = 1:nlv, x1 = xlv); for (j in 1:plv) dlv[[paste0("y", j)]] <- Ylv[, j]
write.csv(dlv, file.path(outdir, "lvx.csv"), row.names = FALSE)
## conf: Gaussian one-axis fit with trait 5 truly unrelated to the axis (confirmatory loading rows)
set.seed(402); ncf <- 200; Lcf <- c(0.9, 0.7, 0.5, 0.6, 0); zcf <- rnorm(ncf)
Ycf <- sapply(1:5, function(j) c(0.1, -0.1, 0.2, 0, 0.3)[j] + Lcf[j] * zcf + rnorm(ncf, 0, 0.4))
Ycf <- scale(Ycf, scale = FALSE)   # centred (see lvx)
dcf <- data.frame(unit = 1:ncf); for (j in 1:5) dcf[[paste0("y", j)]] <- Ycf[, j]
write.csv(dcf, file.path(outdir, "conf.csv"), row.names = FALSE)
## cross: host and partner lineages (24 + 16 nodes) with a bipartite association matrix W (ext_make_cross_kernel, ext_profile_cross_rho)
set.seed(403); nH <- 24; nP <- 16
trH <- rcoal(nH, tip.label = paste0("h", 1:nH)); trP <- rcoal(nP, tip.label = paste0("q", 1:nP))
AH <- cov2cor(vcv(trH)[paste0("h", 1:nH), paste0("h", 1:nH)]); AP <- cov2cor(vcv(trP)[paste0("q", 1:nP), paste0("q", 1:nP)])
Wc <- matrix(rbinom(nH * nP, 1, 0.25), nH, nP); Wc[cbind(1:nH, ((0:(nH - 1)) %% nP) + 1)] <- 1
write.csv(AH, file.path(outdir, "cross_AH.csv"), row.names = FALSE); write.csv(AP, file.path(outdir, "cross_AP.csv"), row.names = FALSE)
write.csv(Wc, file.path(outdir, "cross_W.csv"), row.names = FALSE)
Kc <- gllvmTMB::make_cross_kernel(AH, AP, Wc, rho = 0.5)
ncr <- nH + nP; zcr <- as.vector(t(chol(Kc + 1e-8 * diag(ncr))) %*% rnorm(ncr)); Lcr <- c(0.9, -0.6, 0.7, 0.5)
Ycr <- sapply(1:4, function(j) c(0.2, -0.1, 0.3, 0)[j] + Lcr[j] * zcr + rnorm(ncr, 0, 0.3))
dcr <- data.frame(unit = 1:ncr); for (j in 1:4) dcr[[paste0("y", j)]] <- Ycr[, j]
write.csv(dcr, file.path(outdir, "cross.csv"), row.names = FALSE)
cat("wrote 4 Dec fixtures\n")
