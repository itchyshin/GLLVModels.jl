# Check the pinned NB2 model against the stored interior-dispersion fixture.
library(gllvmTMB)
stopifnot(packageVersion("gllvmTMB") == "0.9.3")
args <- commandArgs(TRUE)
directory <- args[[1L]]
data <- read.csv(file.path(directory, "counts.csv"))
fit <- gllvmTMB(
  value ~ 0 + trait + latent(0 + trait | unit, d = 2, unique = FALSE),
  data = data, trait = "trait", unit = "unit", family = nbinom2()
)
stopifnot(identical(fit$fit_health$convergence_status, "converged"),
          isTRUE(fit$use$rr_B), !isTRUE(fit$use$diag_B))
link <- predict(fit, type = "link", re_form = ~.)
response <- predict(fit, type = "response", re_form = ~.)
fixed <- predict(fit, type = "link", re_form = ~0)
keys <- function(x) paste(x$unit, x$trait, sep = "/")
stopifnot(identical(keys(link), keys(response)), identical(keys(link), keys(fixed)),
          identical(keys(link), keys(fit$data)), identical(predict(fit), link),
          isTRUE(all.equal(exp(link$est), response$est, tolerance = 1e-12)),
          isTRUE(all.equal(fitted(fit, type = "response"), response$est)))
if (identical(args[-1L], "--candidate-names")) {
  candidate_long <- transform(data, response = trait)
  candidate_wide <- reshape(data, timevar = "trait", idvar = "unit", direction = "wide")
  names(candidate_wide) <- sub("^value\\.", "", names(candidate_wide))
  candidate_fits <- list(
    gllvmTMB(value ~ 0 + response + latent(0 + response | unit, d = 2, unique = FALSE),
             candidate_long, response = "response", unit = "unit", family = nbinom2()),
    gllvmTMB(responses(a, b, c, d, e) ~ 1 + latent(1 | unit, d = 2, unique = FALSE),
             candidate_wide, unit = "unit", family = nbinom2())
  )
  for (candidate in candidate_fits) {
    pred <- predict(candidate, type = "response")
    labels <- paste(pred[[candidate$unit_col]], pred[[candidate$trait_col]], sep = "/")
    order <- match(keys(response), labels)
    stopifnot(identical(candidate$fit_health$convergence_status, "converged"), !anyNA(order),
              isTRUE(all.equal(as.numeric(logLik(fit)), as.numeric(logLik(candidate)), tolerance = 1e-6)),
              max(abs(pred$est[order] - response$est)) < 1e-3)
  }
  cat("R NB2 preferred names agree with the legacy call\n")
}
labels <- sort(unique(data$trait))
dispersion <- as.numeric(fit$report$phi_nbinom2)
stopifnot(length(dispersion) == length(labels), all(is.finite(dispersion)), all(dispersion > 0))
size <- dispersion[match(link$trait, labels)]
observed <- as.numeric(data$value[match(keys(link), keys(data))])
stopifnot(identical(observed, as.numeric(fit$tmb_data$y)))
rq <- residuals(fit, type = "randomized_quantile", scale = "normal", seed = 92)
diagnostic <- diagnostic_table(rq, table = "data")
stopifnot(identical(diagnostic$.row, seq_len(nrow(link))), all(diagnostic$status == "ok"),
          max(abs(diagnostic$cdf_lower - pnbinom(observed - 1, mu = response$est, size = size))) < 1e-12,
          max(abs(diagnostic$cdf_upper - pnbinom(observed, mu = response$est, size = size))) < 1e-12,
          all(diagnostic$u >= diagnostic$cdf_lower & diagnostic$u <= diagnostic$cdf_upper))
write.csv(data.frame(unit = link$unit, response = link$trait, link = link$est,
                     mean = response$est, fixed_link = fixed$est, size = size,
                     cdf_lower = diagnostic$cdf_lower, cdf_upper = diagnostic$cdf_upper),
          file.path(directory, "r-rows.csv"), row.names = FALSE)
sigma <- suppressMessages(extract_Sigma(fit, level = "unit", part = "shared"))$Sigma
write.table(sigma[labels, labels], file.path(directory, "r-covariance.csv"), sep = ",",
            col.names = FALSE, row.names = FALSE)
ll <- logLik(fit)
write.csv(data.frame(loglik = as.numeric(ll), nobs = nobs(fit), dof = attr(ll, "df"),
                     aic = AIC(fit), bic = BIC(fit)),
          file.path(directory, "r-fit-metrics.csv"), row.names = FALSE)
health <- check_gllvmTMB(fit, laplace_accuracy = FALSE)
write.csv(health[, c("component", "status")], file.path(directory, "r-health.csv"), row.names = FALSE)
cat("R NB2 checkpoint passed\n")
