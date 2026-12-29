# Compare training predictions and residuals on matched-gaussian.csv.
library(gllvmTMB)
stopifnot(packageVersion("gllvmTMB") == "0.9.3")
args <- commandArgs(TRUE)
wide <- read.csv(args[[1L]])
traits <- names(wide)[-1L]
long <- data.frame(id = rep(wide$id, times = length(traits)), stack(wide[traits]))
names(long)[2:3] <- c("value", "trait")
fit <- gllvmTMB(
  value ~ 0 + trait + latent(0 + trait | id, d = 1, unique = FALSE),
  data = long, trait = "trait", unit = "id"
)
stopifnot(identical(fit$fit_health$convergence_status, "converged"),
          isTRUE(fit$use$rr_B), !isTRUE(fit$use$diag_B))
conditional <- predict(fit, type = "response", re_form = ~.)
fixed <- predict(fit, type = "response", re_form = ~0)
rq <- residuals(fit, type = "randomized_quantile", scale = "normal")
d <- diagnostic_table(rq, table = "data")
keys <- function(x) paste(x$id, x$trait, sep = "/")
stopifnot(identical(keys(conditional), keys(fixed)), identical(keys(conditional), keys(fit$data)),
          identical(conditional$est, predict(fit, type = "link", re_form = ~.)$est),
          identical(conditional$est, fitted(fit, type = "response", re_form = ~.)),
          identical(as.character(d$trait), as.character(conditional$trait)),
          identical(d$.row, seq_len(nrow(conditional))), all(d$status == "ok"),
          any(abs(conditional$est - fixed$est) > 1e-3))
write.csv(data.frame(id = conditional$id, response = conditional$trait,
                     conditional_mean = conditional$est, fixed_mean = fixed$est,
                     residual = d$residual), args[[2L]], row.names = FALSE)

if (length(args) == 3L) {
  out <- args[[3L]]
  dir.create(out, recursive = TRUE, showWarnings = FALSE)
  coefficients <- coef(fit)
  covariance <- vcov(fit)
  correlation <- vcov(fit, corr = TRUE)
  stopifnot(identical(names(coefficients), paste0("trait", traits)),
            identical(dimnames(covariance), list(names(coefficients), names(coefficients))),
            identical(dimnames(correlation), dimnames(covariance)),
            isTRUE(all.equal(unname(correlation), unname(cov2cor(covariance)))))
  write.csv(data.frame(response = traits, estimate = unname(coefficients)),
            file.path(out, "r-coef.csv"), row.names = FALSE)
  for (what in c("covariance", "correlation")) {
    write.table(get(what), file.path(out, paste0("r-fixed-", what, ".csv")),
                sep = ",", row.names = FALSE, col.names = FALSE)
  }
  ll <- logLik(fit)
  write.csv(data.frame(loglik = as.numeric(ll), nobs = nobs(fit), dof = attr(ll, "df"),
                       aic = AIC(fit), bic = BIC(fit), deviance = deviance(fit)),
            file.path(out, "r-gaussian-metrics.csv"), row.names = FALSE)
  sigma_eps <- as.numeric(fit$report$sigma_eps)
  latent_covariance <- suppressMessages(extract_Sigma(fit, level = "unit", part = "shared"))$Sigma
  conditional_covariance <- diag(sigma_eps^2, nrow = length(traits))
  marginal_covariance <- latent_covariance[traits, traits] + conditional_covariance
  aligned_rows <- match(paste(rep(wide$id, each = length(traits)), rep(traits, nrow(wide)), sep = "/"),
                        keys(conditional))
  stopifnot(!anyNA(aligned_rows), length(unique(aligned_rows)) == nrow(long))
  check_draws <- function(draws, mean, covariance) {
    stopifnot(identical(dim(draws), c(nrow(long), 128L)), all(is.finite(draws)))
    centered <- sweep(draws[aligned_rows, , drop = FALSE], 1, mean[aligned_rows])
    samples <- matrix(centered, nrow = length(traits))
    se_cov <- sqrt((outer(diag(covariance), diag(covariance)) + covariance^2) / ncol(samples))
    stopifnot(all(abs(rowMeans(samples)) < 6 * sqrt(diag(covariance) / ncol(samples))),
              all(abs(cov(t(samples)) - covariance) < 6 * se_cov))
  }
  marginal <- simulate(fit, nsim = 128L, seed = 62)
  conditional_draws <- simulate(fit, nsim = 128L, seed = 62, condition_on_RE = TRUE)
  stopifnot(identical(marginal, simulate(fit, nsim = 128L, seed = 62, condition_on_RE = FALSE)),
            identical(dim(simulate(fit, seed = 62)), c(nrow(long), 1L)),
            inherits(tryCatch(simulate(fit, n = 2), error = identity), "gllvmTMB_simulate_n_use_nsim"))
  check_draws(marginal, fixed$est, marginal_covariance)
  check_draws(conditional_draws, conditional$est, conditional_covariance)
  write.table(marginal_covariance, file.path(out, "r-marginal-covariance.csv"), sep = ",",
              row.names = FALSE, col.names = FALSE)
  write.table(conditional_covariance, file.path(out, "r-conditional-covariance.csv"), sep = ",",
              row.names = FALSE, col.names = FALSE)
  cat("R Gaussian simulation on retained rows passed\n")
}
