# gen_gauss_y.R -- regenerate gauss_y.csv, the scorecard "gauss" dataset (refs #1649).
# Usage (from this directory): Rscript gen_gauss_y.R [out.csv]   (default gauss_y.csv)
# This is the "gauss" entry of the parity scorecard's sim_data.R (spec: gaussian, p = 5, n = 150, K = 1,
# seed 101), cut down to that one dataset and to the y columns. sim_data.R is not on main; it is
# docs/dev-log/parity-scorecard/sim_data.R on branch claude/gllvm-drivers-1204 (commit 2fbd7f0fb). The random
# draws are taken in the same order as there (Z, x1, x2, then the residuals of each trait). Checked on Totoro
# (R 4.6.1): the output equals the committed gauss_y.csv to 9e-17 (max abs difference), with a few values
# differing in the 15th printed digit, so it matches in value but not byte for byte.
a <- commandArgs(TRUE); out <- if (length(a)) a[1] else "gauss_y.csv"
set.seed(101)
p <- 5; n <- 150; K <- 1
L <- matrix(seq(0.8, 0.3, length.out = p), p, K)        # loadings
b <- seq(-0.3, 0.4, length.out = p)                     # trait intercepts
Zu <- matrix(rnorm(n * K), n, K)                        # latent scores
x1 <- rnorm(n); x2 <- rnorm(n)                          # covariates drawn in sim_data.R; unused here
eta <- matrix(rep(b, each = n), n, p) + Zu %*% t(L)
Y <- vapply(seq_len(p), function(j) eta[, j] + rnorm(n, 0, 0.5 + 0.05 * j), numeric(n))
colnames(Y) <- paste0("y", seq_len(p))
write.csv(as.data.frame(Y), out, row.names = FALSE, quote = FALSE)
