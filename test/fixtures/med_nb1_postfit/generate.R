# Regenerate from this directory with Rscript generate.R.
# Oracle: gllvmTMB 0.9.2, itchyshin/gllvmTMB@0e60c077003aec9b3b138ace1e6bfd416ac72031.
library(gllvmTMB)
stopifnot(packageVersion("gllvmTMB") == "0.9.2")

set.seed(1862)
n <- 96L
log_exposure <- seq(log(0.35), log(3.4), length.out = n)
mu <- 3.2 * exp(log_exposure)
data <- data.frame(
  unit = factor(seq_len(n)), trait = factor(rep("count", n)),
  log_exposure = log_exposure, count = rnbinom(n, mu = mu, size = mu / 0.9)
)
fit <- gllvmTMB(
  count ~ 1 + offset(log_exposure),
  data = data, unit = "unit", trait = "trait", family = nbinom1()
)
stopifnot(inherits(fit, "gllvmTMB_multi"), fit$opt$convergence == 0L, fit$sd_report$pdHess)
prediction <- predict(fit, type = "response")
stopifnot(identical(prediction$unit, data$unit))
pred <- prediction$est
rq <- residuals(fit, type = "randomized_quantile", seed = 711L)
stopifnot(identical(rq$.row, seq_len(n)), all(rq$observed == data$count),
          all(rq$status == "ok"), any(data$count == 0L), length(pred) == n)
set.seed(711L)
draw <- runif(n)
stopifnot(max(abs(rq$cdf_lower + draw * (rq$cdf_upper - rq$cdf_lower) - rq$u)) < 1e-14)

write.table(
  data.frame(count = data$count, log_exposure, draw, mean = pred,
             residual = rq$residual),
  "data.tsv", row.names = FALSE, quote = FALSE, sep = "\t"
)
write.table(
  data.frame(loglik = as.numeric(logLik(fit)), phi = fit$report$phi_nbinom1),
  "fit.tsv", row.names = FALSE, quote = FALSE, sep = "\t"
)
