# rows5_data.R <outdir> -- fixtures for rows5.tsv, written for both languages. Fixed seeds; <outdir>/seed2 holds a
# second copy of every dataset with seed + 1000 (total_var: seed 902). The `cross` block is the same code and seed as sim_data.R (draft PR 1657),
# so ext_predict_cross_covariance uses the dataset of ext_extract_Gamma.
suppressPackageStartupMessages({ library(gllvmTMB); library(ape) })
here <- dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1]))
source(file.path(here, "rows5_r.R"))   # nominal_fit()
top <- commandArgs(TRUE)[1]
csv <- function(x, dir, f) write.csv(x, file.path(dir, f), row.names = FALSE)

make_all <- function(outdir, add) {
  dir.create(outdir, showWarnings = FALSE, recursive = TRUE)
  ## cross: host and partner lineages (24 + 16 nodes), bipartite association W, 4 traits on one kernel axis
  set.seed(403 + add); nH <- 24; nP <- 16
  trH <- rcoal(nH, tip.label = paste0("h", 1:nH)); trP <- rcoal(nP, tip.label = paste0("q", 1:nP))
  AH <- cov2cor(vcv(trH)[paste0("h", 1:nH), paste0("h", 1:nH)]); AP <- cov2cor(vcv(trP)[paste0("q", 1:nP), paste0("q", 1:nP)])
  W <- matrix(rbinom(nH * nP, 1, 0.25), nH, nP); W[cbind(1:nH, ((0:(nH - 1)) %% nP) + 1)] <- 1
  csv(AH, outdir, "cross_AH.csv"); csv(AP, outdir, "cross_AP.csv"); csv(W, outdir, "cross_W.csv")
  K <- make_cross_kernel(AH, AP, W, rho = 0.5)
  n <- nH + nP; z <- as.vector(t(chol(K + 1e-8 * diag(n))) %*% rnorm(n)); L <- c(0.9, -0.6, 0.7, 0.5)
  Y <- sapply(1:4, function(j) c(0.2, -0.1, 0.3, 0)[j] + L[j] * z + rnorm(n, 0, 0.3))
  d <- data.frame(unit = 1:n); for (j in 1:4) d[[paste0("y", j)]] <- Y[, j]
  csv(d, outdir, "cross.csv")

  ## sep: two more kernels on the same 40 nodes: distance decay between random points, and a random correlation matrix
  set.seed(503 + add); xy <- matrix(runif(2 * n), n, 2)
  csv(exp(-as.matrix(dist(xy)) / 0.3), outdir, "sep_dist.csv")
  csv(cov2cor(tcrossprod(matrix(rnorm(n * 8), n, 8))), outdir, "sep_rand.csv")

  ## slope: 80 individuals x 6 occasions, 3 traits; own random intercept and slope per trait, all independent; shared residual SD
  set.seed(703 + add); ni <- 80; no <- 6; g <- rep(1:ni, each = no); x <- rnorm(ni * no)
  s0 <- c(0.8, 0.5, 0.6); s1 <- c(0.5, 0.3, 0.7); d <- data.frame(unit = g, x = x)
  for (j in 1:3) d[[paste0("y", j)]] <- c(0.2, -0.1, 0.4)[j] + rnorm(ni, 0, s0[j])[g] + (c(0.3, -0.2, 0)[j] + rnorm(ni, 0, s1[j])[g]) * x + rnorm(ni * no, 0, 0.4)
  csv(d, outdir, "slope.csv")

  ## total_var: 200 units observed once, 4 traits on one latent axis, each trait with its own unique SD (the reviewer's two datasets, seeds 901 and 902)
  set.seed(if (add == 0) 901 else 902); nt <- 200; pt <- 4; Lt <- c(.9, -.6, .7, .5); psi <- c(.5, .6, .4, .7)
  Yt <- outer(rnorm(nt), Lt) + sweep(matrix(rnorm(nt * pt), nt), 2, psi, "*") + rep(c(.2, -.1, .3, 0), each = nt)
  d <- data.frame(unit = 1:nt); for (j in 1:pt) d[[paste0("y", j)]] <- Yt[, j]
  csv(d, outdir, "total_var.csv")

  ## nominal: 300 units x 4 replicates; two Gaussian traits and one 3-category trait on two shared unit-level factors
  set.seed(603 + add); nu <- 300; nr <- 4; Ln <- rbind(c(1.0, 0.3), c(-0.4, 0.8), c(1.0, 0.6), c(-0.6, 0.9))
  u <- (matrix(rnorm(2 * nu), nu, 2) %*% t(Ln))[rep(1:nu, each = nr), ]; own <- matrix(rnorm(2 * nu, 0, 0.5), nu, 2)[rep(1:nu, each = nr), ]
  cat3 <- apply(u[, 3:4], 1, function(e) sample.int(3, 1, prob = c(1, exp(e)))); N <- nrow(u)
  csv(data.frame(unit = rep(rep(1:nu, each = nr), 3), trait = rep(c("g1", "g2", "cat"), each = N), family = rep(c("g", "g", "m"), each = N),
                 value = c(u[, 1] + own[, 1] + rnorm(N, 0, 0.4), u[, 2] + own[, 2] + rnorm(N, 0, 0.4), cat3)), outdir, "nominal.csv")
  f <- nominal_fit(outdir)             # Julia has no such fit: the formula row gets the covariance that R fitted, at 17 digits
  for (lr in c("auto", "none")) {
    S <- suppressMessages(extract_Sigma(f, level = "unit", part = "total", link_residual = lr)$Sigma)
    write.csv(format(S, digits = 17), file.path(outdir, paste0("nominal_Sigma_", lr, ".csv")), row.names = FALSE, quote = FALSE)
  }
}
make_all(top, 0); make_all(file.path(top, "seed2"), 1000)
