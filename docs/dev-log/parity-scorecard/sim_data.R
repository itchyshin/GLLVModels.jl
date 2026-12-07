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

## ---- second fixtures (night-gllvm-1206n, 6 Dec): new seeds / missing cells for rows that passed on one dataset only.
## Own seeds, so the datasets above are unchanged.
SPEC2 <- list(
  pois_s2      = list(fam = "poisson", p = 6, n = 120, K = 1, seed = 211, b0 = 0.8),
  bin_logit_s2 = list(fam = "binomial", p = 5, n = 250, K = 1, seed = 212, nsize = 1, lscale = 1.2),
  nb2_s2       = list(fam = "nbinom2", p = 6, n = 180, K = 1, seed = 213, b0 = 1.2),
  gamma_s2     = list(fam = "gamma", p = 6, n = 150, K = 1, seed = 214, b0 = 0.3),
  beta_s2      = list(fam = "beta", p = 6, n = 180, K = 1, seed = 215),
  gauss_k2_s2  = list(fam = "gaussian", p = 5, n = 150, K = 2, seed = 216),
  ord_probit_s2= list(fam = "ordinal_probit", p = 6, n = 180, K = 1, seed = 217),
  pois_na      = list(fam = "poisson", p = 5, n = 150, K = 1, seed = 221, b0 = 1.0, na = 0.1),
  bin_na       = list(fam = "binomial", p = 6, n = 200, K = 1, seed = 222, nsize = 1, lscale = 1.5, na = 0.1),
  nb2_na       = list(fam = "nbinom2", p = 5, n = 200, K = 1, seed = 223, b0 = 1.0, na = 0.1),
  gamma_na     = list(fam = "gamma", p = 5, n = 150, K = 1, seed = 224, b0 = 0.5, na = 0.1)
)
for (id in names(SPEC2)) write.csv(gen(SPEC2[[id]]), file.path(outdir, paste0(id, ".csv")), row.names = FALSE, na = "NA")
cat("wrote", length(SPEC2), "second-fixture datasets to", outdir, "\n")

## ---- second fixtures, batch B (night-gllvm-1206n, 6 Dec): own seeds 231-249.
SPEC3 <- list(
  nb1_s2         = list(fam = "nbinom1", p = 6, n = 200, K = 1, seed = 232, b0 = 1.2),
  tweedie_s2     = list(fam = "tweedie", p = 6, n = 200, K = 1, seed = 233, b0 = 0.3),
  lognormal_s2   = list(fam = "lognormal", p = 6, n = 150, K = 1, seed = 234),
  trpois_s2      = list(fam = "trunc_poisson", p = 6, n = 180, K = 1, seed = 235),
  betabin_s2     = list(fam = "betabinomial", p = 6, n = 180, K = 1, seed = 236, nsize = 10),
  zip_s2         = list(fam = "zip", p = 6, n = 250, K = 1, seed = 237),
  student_s2     = list(fam = "student", p = 6, n = 200, K = 1, seed = 238),
  bin_probit_s2  = list(fam = "bin_probit", p = 5, n = 250, K = 1, seed = 239),
  bin_cloglog_s2 = list(fam = "bin_cloglog", p = 5, n = 250, K = 1, seed = 240),
  ord_logit_s2   = list(fam = "ordinal_logit", p = 6, n = 200, K = 1, seed = 241),
  pois_k2_s2     = list(fam = "poisson", p = 7, n = 180, K = 2, seed = 242, b0 = 1.0)
)
for (id in names(SPEC3)) write.csv(gen(SPEC3[[id]]), file.path(outdir, paste0(id, ".csv")), row.names = FALSE, na = "NA")
## varying trials: y ~ Bin(10, p) thinned to N_i of the 10 trials at random (hypergeometric), so y' ~ Bin(N_i, p) exactly
local({ d <- gen(list(fam = "binomial", p = 5, n = 150, K = 1, seed = 231, nsize = 10)); set.seed(2311)
  Nv <- sample(2:10, nrow(d), replace = TRUE); for (j in 1:5) { y <- d[[paste0("y", j)]]; d[[paste0("y", j)]] <- rhyper(nrow(d), y, 10 - y, Nv) }
  d$N <- Nv; write.csv(d, file.path(outdir, "bin_ntv.csv"), row.names = FALSE, na = "NA") })
cat("wrote", length(SPEC3) + 1, "batch-B second-fixture datasets to", outdir, "\n")

## ---- second fixtures, batch C (night-gllvm-1206n, 6 Dec): own seeds 251-258 (covariate rows, K = 2 rows).
SPEC4 <- list(
  pois_x_s2  = list(fam = "poisson", p = 6, n = 180, K = 1, seed = 251, b0 = 0.8, gamma = -0.5),
  bin_x_s2   = list(fam = "binomial", p = 5, n = 250, K = 1, seed = 252, nsize = 1, lscale = 1.2, gamma = 0.7),
  nb2_x_s2   = list(fam = "nbinom2", p = 6, n = 200, K = 1, seed = 253, b0 = 1.2, gamma = -0.3),
  ord_x_s2   = list(fam = "ordinal_probit", p = 6, n = 200, K = 1, seed = 254, gamma = -0.6),
  gauss_x_s2 = list(fam = "gaussian", p = 6, n = 150, K = 1, seed = 255, gamma = -0.4),
  bin_k2     = list(fam = "binomial", p = 7, n = 250, K = 2, seed = 256, nsize = 1, lscale = 1.5),
  nb2_k2     = list(fam = "nbinom2", p = 6, n = 250, K = 2, seed = 257, b0 = 1.0),
  gamma_k2   = list(fam = "gamma", p = 6, n = 200, K = 2, seed = 258, b0 = 0.5)
)
for (id in names(SPEC4)) write.csv(gen(SPEC4[[id]]), file.path(outdir, paste0(id, ".csv")), row.names = FALSE, na = "NA")
cat("wrote", length(SPEC4), "batch-C second-fixture datasets to", outdir, "\n")

## ---- second fixtures, batch D (night-gllvm-1206n, 6 Dec): structured rows. Own seeds 311-313 (set here, so later blocks are unchanged).
local({
  suppressPackageStartupMessages(library(ape))
  ## second tree: 50 species, 5 traits, unit height
  set.seed(311); m <- 50; p <- 5
  tr <- rcoal(m, tip.label = paste0("sp", 1:m)); tr$edge.length <- tr$edge.length / max(node.depth.edgelength(tr))
  write.tree(tr, file.path(outdir, "phylo2.nwk"))
  Cm <- vcv(tr, corr = FALSE)[paste0("sp", 1:m), paste0("sp", 1:m)]
  write.csv(Cm, file.path(outdir, "phylo2_vcv.csv"), row.names = FALSE)
  z <- as.vector(t(chol(Cm)) %*% rnorm(m)); Lam <- c(0.8, -0.5, 0.6, 0.4, -0.7); b <- c(0.1, -0.2, 0.3, 0, 0.2)
  Y <- sapply(1:p, function(j) b[j] + Lam[j] * z + rnorm(m, 0, 0.35))
  d <- data.frame(unit = 1:m, species = paste0("sp", 1:m)); for (j in 1:p) d[[paste0("y", j)]] <- Y[, j]
  write.csv(d, file.path(outdir, "phylo2.csv"), row.names = FALSE)
  ## unbalanced replicates: 50 units with 1..6 replicates each; unit effects u ~ N(0, L L' + 0.2 I), residual SD 0.5
  set.seed(312); n <- 50; p <- 4; nrep <- sample(1:6, n, replace = TRUE); unit <- rep(1:n, nrep); N <- length(unit)
  Lb <- c(0.7, -0.5, 0.6, 0.4); Sb <- tcrossprod(Lb) + diag(0.2, p); bb <- c(0.2, -0.1, 0.3, 0)
  U <- matrix(rnorm(n * p), n, p) %*% chol(Sb)
  Yr <- sapply(1:p, function(j) bb[j] + U[unit, j] + rnorm(N, 0, 0.5))
  d <- data.frame(unit = unit, rep = sequence(nrep)); for (j in 1:p) d[[paste0("y", j)]] <- Yr[, j]
  write.csv(d, file.path(outdir, "gauss_rep_unbal.csv"), row.names = FALSE)
  ## kernel_latent with a spatial (exponential) kernel: 60 points, 4 traits
  set.seed(313); nk <- 60; p <- 4
  co <- cbind(runif(nk), runif(nk)); Kk <- exp(-as.matrix(dist(co)) / 0.25)
  write.csv(Kk, file.path(outdir, "kern2_K.csv"), row.names = FALSE)
  zk <- as.vector(t(chol(Kk + 1e-8 * diag(nk))) %*% rnorm(nk)); Lk <- c(0.9, -0.6, 0.5, 0.7); bk <- c(0, 0.2, -0.1, 0.3)
  Yk <- sapply(1:p, function(j) bk[j] + Lk[j] * zk + rnorm(nk, 0, 0.3))
  d <- data.frame(unit = 1:nk); for (j in 1:p) d[[paste0("y", j)]] <- Yk[, j]
  write.csv(d, file.path(outdir, "kern2.csv"), row.names = FALSE)
})
cat("wrote batch-D structured second fixtures (phylo2, gauss_rep_unbal, kern2) to", outdir, "\n")

## ---- second fixtures, batch E (night-gllvm-1206n, 6 Dec): second copies of the base datasets that the method / extractor rows read.
## Same shape (p, n, K, family, covariate effect) as the base dataset; only the seed differs (261-269).
SPEC5 <- list(
  gauss_e2      = modifyList(SPEC$gauss, list(seed = 261)),
  pois_e2       = modifyList(SPEC$pois, list(seed = 262)),
  gauss_k2_e2   = modifyList(SPEC$gauss_k2, list(seed = 263)),
  gauss_x_e2    = modifyList(SPEC$gauss_x, list(seed = 264)),
  pois_x_e2     = modifyList(SPEC$pois_x, list(seed = 265)),
  pois_k2_e2    = modifyList(SPEC$pois_k2, list(seed = 266)),
  ord_probit_e2 = modifyList(SPEC$ord_probit, list(seed = 267)),
  bin_logit_e2  = modifyList(SPEC$bin_logit, list(seed = 268)),
  bin_probit_e2 = modifyList(SPEC$bin_probit, list(seed = 269))
)
for (id in names(SPEC5)) write.csv(gen(SPEC5[[id]]), file.path(outdir, paste0(id, ".csv")), row.names = FALSE, na = "NA")
cat("wrote", length(SPEC5), "batch-E second-fixture datasets to", outdir, "\n")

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

## ---- 4 Dec fixtures, lane C (appended; earlier datasets are unchanged) ---------------------------------
## mi: Gaussian one-axis fit with ONE site-level predictor x (slope b_x shared by all traits) modelled x ~ N(mu_x, s_x^2), 20% of x missing
## (ext_predict_missing_imputed). y_s = a + b_x x_s 1 + Lambda z_s + eps.
set.seed(404); nmi <- 150; pmi <- 5
Lmi <- c(0.8, 0.6, -0.5, 0.4, 0.7); ami <- c(0.3, -0.2, 0.1, 0, 0.2); xmi <- 0.5 + 0.8 * rnorm(nmi); zmi <- rnorm(nmi)
Ymi <- sapply(1:pmi, function(j) ami[j] + 0.9 * xmi + Lmi[j] * zmi + rnorm(nmi, 0, 0.4))
xmi_obs <- xmi; xmi_obs[sample(nmi, 30)] <- NA
dmi <- data.frame(unit = 1:nmi, x = xmi_obs); for (j in 1:pmi) dmi[[paste0("y", j)]] <- Ymi[, j]
write.csv(dmi, file.path(outdir, "mi.csv"), row.names = FALSE, na = "NA")
cat("wrote lane-C fixtures\n")
## temporal: AR1 panel, 40 series x 12 occasions x 3 traits (ext_temporal). x_{s,t} = phi x_{s,t-1} + sqrt(1-phi^2) e_t, e_t ~ N(0, Lambda Lambda' + diag(Psi)),
## y = b + x + N(0, sigma_eps^2). Wide csv (series, occasion, y1..y3); each side builds its own long form.
set.seed(405); ns_t <- 40; nt_t <- 12; phi_t <- 0.6; Lt <- c(0.8, 0.5, -0.6); Pt <- c(0.3, 0.2, 0.25); bt <- c(0.2, -0.1, 0.3)
St <- tcrossprod(Lt) + diag(Pt); Rt <- chol(St)
rows_t <- lapply(seq_len(ns_t), function(s) {
  X <- matrix(0, nt_t, 3); X[1, ] <- rnorm(3) %*% Rt
  for (t in 2:nt_t) X[t, ] <- phi_t * X[t - 1, ] + sqrt(1 - phi_t^2) * (rnorm(3) %*% Rt)
  Y <- sweep(X, 2, bt, "+") + matrix(rnorm(nt_t * 3, 0, 0.4), nt_t, 3)
  data.frame(series = s, occasion = seq_len(nt_t), y1 = Y[, 1], y2 = Y[, 2], y3 = Y[, 3])
})
write.csv(do.call(rbind, rows_t), file.path(outdir, "temporal.csv"), row.names = FALSE)
cat("wrote temporal fixture\n")
## isdm: integrated SDM, 3 sources (gbif, lit = Poisson-log counts; survey = Bernoulli-cloglog detection) x 4 traits x 80 cells (ext_isdm).
## eta = alpha_t + beta_t env + src_shift + lambda_t z_cell; count rows ~ Poisson(support exp(eta)), survey rows ~ Bernoulli(1 - exp(-support exp(eta))).
## long csv, all numeric: cell, trait (1..4), src (1 gbif, 2 lit, 3 survey), support, env, value.
set.seed(406); nis <- 80; pis <- 4
env_i <- as.numeric(scale(runif(nis))); z_i <- rnorm(nis); al_i <- c(-0.2, 0.1, 0.3, -0.1); be_i <- c(0.4, -0.3, 0.2, 0.3); la_i <- c(0.7, 0.5, -0.6, 0.4)
sh_i <- c(0, -0.4, 0.2); sup_i <- c(1.5, 1.2, 0.9)
disd <- do.call(rbind, lapply(1:3, function(s) { d <- expand.grid(cell = 1:nis, trait = 1:pis)
  eta <- al_i[d$trait] + be_i[d$trait] * env_i[d$cell] + sh_i[s] + la_i[d$trait] * z_i[d$cell]
  d$src <- s; d$support <- sup_i[s]; d$env <- env_i[d$cell]
  d$value <- if (s < 3) rpois(nrow(d), sup_i[s] * exp(eta)) else rbinom(nrow(d), 1, -expm1(-sup_i[s] * exp(eta))); d }))
write.csv(disd, file.path(outdir, "isdm.csv"), row.names = FALSE)
cat("wrote isdm fixture\n")

## ---- seed-2 copy of every dataset (night-gllvm-1206n, 6 Dec): this script rerun once with every set.seed() seed shifted by 1000,
## into <outdir>/seed2 (same shapes, new draws). Appended last, so every dataset above is unchanged. Used by the <row>_seed2 rows.
if (!exists("SEED_SHIFT")) local({
  e <- new.env(parent = globalenv()); e$SEED_SHIFT <- 1000L
  e$set.seed <- function(seed, ...) base::set.seed(seed + 1000L, ...)
  e$commandArgs <- function(...) file.path(outdir, "seed2")
  sys.source("sim_data.R", envir = e)
})
