# Generator for the R side of the predictive_check Monte Carlo parity test.
# Run:  Rscript make_r_reference.R   (writes next to this script)
#
# 1. Simulates one Poisson data set (p = 4 traits, n = 80 units, one latent
#    factor) and writes it as y_poisson.csv (4 rows = traits, 80 columns).
# 2. Fits it with gllvmTMB (loadings-only latent term, so Sigma = Lambda Lambda^T).
# 3. Draws 10 seeds x 200 replicate data sets with simulate(condition_on_RE = FALSE)
#    (new latent scores per replicate, like GLLVModels.simulate) and writes, for each
#    seed, trait and statistic (mean, sd, zero_fraction over the 80 units), the mean
#    and the SD of that statistic across the 200 replicates.
# 4. Writes the observed statistics and the fitted beta and Lambda Lambda^T.
suppressMessages(library(gllvmTMB))
dir <- tryCatch(dirname(normalizePath(sub("^--file=", "",
         grep("^--file=", commandArgs(FALSE), value = TRUE)[1]))), error = function(e) ".")
if (is.na(dir) || !nzchar(dir)) dir <- "."
p <- 4; n <- 80; nsim <- 200; seeds <- 1:10
set.seed(1)
lam <- c(0.8, 0.5, -0.6, 0.3); z <- rnorm(n); b0 <- c(0.5, 1, 0.2, 0.8)
Y <- sapply(seq_len(p), function(t) rpois(n, exp(b0[t] + lam[t] * z)))  # n x p
Y <- t(Y)                                                               # p x n
write.table(Y, file.path(dir, "y_poisson.csv"), sep = ",", row.names = FALSE,
            col.names = FALSE)
df <- data.frame(unit = factor(rep(seq_len(n), p)),
                 trait = factor(rep(paste0("t", seq_len(p)), each = n)),
                 y = as.vector(t(Y)))
fit <- suppressWarnings(gllvmTMB(y ~ 0 + trait + latent(0 + trait | unit, d = 1, unique = FALSE),
                                 data = df, family = poisson(), unit = "unit"))
stopifnot(fit$opt$convergence == 0)
stats <- list(mean = mean, sd = sd, zero_fraction = function(x) mean(x == 0))
stat_of <- function(v, f) f(v)
rows <- list(); k <- 0
for (s in seeds) {
  sim <- simulate(fit, nsim = nsim, seed = s, condition_on_RE = FALSE)  # (p*n) x nsim
  stopifnot(nrow(sim) == p * n, ncol(sim) == nsim)
  for (t in seq_len(p)) {
    blk <- sim[((t - 1) * n + 1):(t * n), , drop = FALSE]
    for (nm in names(stats)) {
      v <- apply(blk, 2, stats[[nm]])
      k <- k + 1
      ob <- stats[[nm]](Y[t, ])
      pv <- min(2 * min(mean(v <= ob), mean(v >= ob)), 1)  # same formula as GLLVModels.predictive_check
      rows[[k]] <- data.frame(seed = s, stat = nm, trait = t, sim_mean = mean(v), sim_sd = sd(v), p_value = pv)
    }
  }
}
out <- do.call(rbind, rows)
out$sim_mean <- signif(out$sim_mean, 8); out$sim_sd <- signif(out$sim_sd, 8)
write.csv(out, file.path(dir, "r_sim_summary.csv"), row.names = FALSE, quote = FALSE)
obs <- do.call(rbind, lapply(seq_len(p), function(t) do.call(rbind, lapply(names(stats), function(nm)
  data.frame(stat = nm, trait = t, observed = signif(stats[[nm]](Y[t, ]), 8))))))
write.csv(obs, file.path(dir, "r_observed.csv"), row.names = FALSE, quote = FALSE)
Lam <- fit$report$Lambda_B
LLt <- Lam %*% t(Lam)
fp <- data.frame(term = c(paste0("beta", seq_len(p)), paste0("LLt", seq_len(p), seq_len(p))),
                 value = signif(c(unname(fit$opt$par[names(fit$opt$par) == "b_fix"]), diag(LLt)), 10))
fp <- rbind(fp, data.frame(term = "objective", value = signif(fit$opt$objective, 10)))
write.csv(fp, file.path(dir, "r_fit.csv"), row.names = FALSE, quote = FALSE)
cat("done\n")
