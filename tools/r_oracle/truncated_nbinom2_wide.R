library(gllvmTMB)
args <- commandArgs(TRUE)
out <- args[[1L]]
candidate <- "--candidate-names" %in% args[-1L]
set.seed(98221)
n <- 220L
unit <- seq_len(n)
off <- 0.2 * sin(unit * 0.41)
eta <- outer(rnorm(n), c(0.7, 0.62, -0.55)) +
  outer(rep(1, n), c(1.3, 1.7, 1.2)) + off
mu <- exp(eta)
size <- rep(c(1.6, 5, 2.1), each = n)
p0 <- dnbinom(0, mu = mu, size = size)
y <- matrix(qnbinom(p0 + (1 - p0) * runif(length(mu)), mu = mu, size = size), nrow = n)
full <- data.frame(unit, off, a = y[, 1L], b = y[, 2L], c = y[, 3L])
form <- if (candidate) {
  responses(a, b, c) ~ 1 + latent(1 | unit, d = 1, unique = FALSE) + offset(off)
} else {
  traits(a, b, c) ~ 1 + latent(1 | unit, d = 1, unique = FALSE) + offset(off)
}
for (key in c("complete", "masked")) {
  data <- full
  if (key == "masked") data$b[unit %% 11L == 0L] <- NA
  fit <- gllvmTMB(form, data, unit = "unit", family = truncated_nbinom2(),
                  missing = miss_control(response = "include"),
                  control = gllvmTMBcontrol(se = FALSE, n_init = 1L))
  stopifnot(fit$opt$convergence == 0L)
  L <- getLoadings(fit)
  stopifnot(identical(dim(L), c(3L, 1L)))
  write.csv(data, file.path(out, paste0(key, "-data.csv")), row.names = FALSE)
  write.csv(tcrossprod(L), file.path(out, paste0(key, "-cov.csv")), row.names = FALSE)
  write.csv(data.frame(loglik = as.numeric(logLik(fit)), nobs = nobs(fit)),
            file.path(out, paste0(key, "-fit.csv")), row.names = FALSE)
}
