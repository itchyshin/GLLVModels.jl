# Single-trial logit checkpoint using the core070 Bernoulli fixture.
library(gllvmTMB)
stopifnot(packageVersion("gllvmTMB") == "0.9.3")
expected_lib <- Sys.getenv("GLLVM_BINOMIAL_R_LIBRARY")
stopifnot(nzchar(expected_lib),
          identical(normalizePath(find.package("gllvmTMB")),
                    normalizePath(file.path(expected_lib, "gllvmTMB"))))
args <- commandArgs(TRUE)
directory <- args[[1L]]
dir.create(directory, recursive = TRUE, showWarnings = FALSE)
RNGversion("4.0.0")
set.seed(90101, kind = "Mersenne-Twister", normal.kind = "Inversion", sample.kind = "Rejection")
n <- 160L
labels <- c("a", "b", "c")
eta <- c(-0.35, 0.1, 0.4) + outer(c(0.5, -0.4, 0.3), rnorm(n))
data <- data.frame(unit = rep(seq_len(n), each = length(labels)),
                   trait = rep(labels, n),
                   value = rbinom(length(eta), 1, as.vector(plogis(eta))))
write.csv(setNames(data, c("unit", "response", "value")),
          file.path(directory, "responses.csv"), row.names = FALSE)
fit <- gllvmTMB(
  value ~ 0 + trait + latent(0 + trait | unit, d = 1, unique = FALSE),
  data, trait = "trait", unit = "unit", family = stats::binomial(link = "logit")
)
stopifnot(identical(fit$fit_health$convergence_status, "converged"),
          isTRUE(fit$use$rr_B), !isTRUE(fit$use$diag_B), nrow(fit$data) == nrow(data))
link <- predict(fit, type = "link", re_form = ~.)
prob <- predict(fit, type = "response", re_form = ~.)
fixed <- predict(fit, type = "link", re_form = ~0)
keys <- function(x) paste(x$unit, x$trait, sep = "/")
stopifnot(identical(names(link), c("unit", "trait", "est")),
          identical(keys(link), keys(fit$data)), identical(keys(link), keys(prob)),
          identical(keys(link), keys(fixed)), identical(predict(fit), link),
          isTRUE(all.equal(plogis(link$est), prob$est, tolerance = 1e-12)),
          isTRUE(all.equal(fitted(fit, type = "response", re_form = ~.), prob$est)),
          any(abs(link$est - fixed$est) > 1e-3))
if (identical(args[-1L], "--candidate-names")) {
  candidate_long <- transform(data, response = trait)
  candidate_wide <- reshape(data, timevar = "trait", idvar = "unit", direction = "wide")
  names(candidate_wide) <- sub("^value\\.", "", names(candidate_wide))
  candidate_fits <- list(
    gllvmTMB(value ~ 0 + response + latent(0 + response | unit, d = 1, unique = FALSE),
             candidate_long, response = "response", unit = "unit", family = binomial()),
    gllvmTMB(responses(a, b, c) ~ 1 + latent(1 | unit, d = 1, unique = FALSE),
             candidate_wide, unit = "unit", family = binomial())
  )
  for (candidate in candidate_fits) {
    candidate_prob <- predict(candidate, type = "response")
    candidate_keys <- paste(candidate_prob[[candidate$unit_col]], candidate_prob[[candidate$trait_col]], sep = "/")
    row_order <- match(keys(prob), candidate_keys)
    stopifnot(identical(candidate$fit_health$convergence_status, "converged"),
              isTRUE(candidate$use$rr_B), !isTRUE(candidate$use$diag_B), !anyNA(row_order),
              isTRUE(all.equal(as.numeric(logLik(fit)), as.numeric(logLik(candidate)), tolerance = 1e-6)),
              max(abs(prob$est - candidate_prob$est[row_order])) < 1e-4)
  }
  cat("R Bernoulli preferred names agree with the legacy call\n")
}
observed <- as.numeric(data$value[match(keys(link), keys(data))])
stopifnot(!anyNA(observed), identical(observed, as.numeric(fit$tmb_data$y)))
rq <- residuals(fit, type = "randomized_quantile", scale = "normal", seed = 92)
diag <- diagnostic_table(rq, table = "data")
stopifnot(identical(diag$.row, seq_len(nrow(link))), all(diag$status == "ok"),
          identical(as.numeric(diag$observed), observed),
          max(abs(diag$cdf_lower - pbinom(observed - 1, 1, prob$est))) < 1e-12,
          max(abs(diag$cdf_upper - pbinom(observed, 1, prob$est))) < 1e-12,
          all(diag$u >= diag$cdf_lower & diag$u <= diag$cdf_upper),
          inherits(tryCatch(residuals(fit, type = "pearson"), error = identity), "error"))
write.csv(data.frame(unit = link$unit, response = link$trait, link = link$est,
                     probability = prob$est, fixed_link = fixed$est,
                     pearson = (observed - prob$est) / sqrt(prob$est * (1 - prob$est)),
                     cdf_lower = diag$cdf_lower, cdf_upper = diag$cdf_upper),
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
print(health)
cat("R Bernoulli checkpoint passed\n")
