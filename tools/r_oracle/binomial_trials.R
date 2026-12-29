library(gllvmTMB)
stopifnot(packageVersion("gllvmTMB") == "0.9.3")
args <- commandArgs(TRUE)
out <- args[[1L]]
RNGversion("4.0.0")
set.seed(122621L)
n <- 100L
labels <- c("a", "b", "c")
eta <- c(-0.35, 0.1, 0.4) + outer(c(0.65, -0.55, 0.7), rnorm(n))
units <- rep(seq_len(n), each = length(labels))
traits <- rep(labels, n)
trials <- 3L + (seq_along(units) %% 8L)
successes <- rbinom(length(units), trials, plogis(c(eta)))
data <- data.frame(unit = units, trait = traits, successes, failures = trials - successes, trials)
fit <- gllvmTMB(cbind(successes, failures) ~ 0 + trait +
                  latent(0 + trait | unit, d = 1, unique = FALSE),
                data, trait = "trait", unit = "unit", family = binomial())
stopifnot(identical(fit$fit_health$convergence_status, "converged"),
          isTRUE(fit$use$rr_B), !isTRUE(fit$use$diag_B))
link <- predict(fit, type = "link")
response <- predict(fit, type = "response")
rq <- diagnostic_table(residuals(fit, seed = 41), table = "data")
keys <- function(x) paste(x$unit, x$trait)
idx <- match(keys(link), keys(data))
stopifnot(!anyNA(idx), identical(keys(link), keys(response)),
          all(rq$observed == data$successes[idx]),
          max(abs(plogis(link$est) - response$est)) < 1e-12,
          max(abs(rq$cdf_lower - pbinom(data$successes[idx] - 1, data$trials[idx], response$est))) < 1e-12,
          max(abs(rq$cdf_upper - pbinom(data$successes[idx], data$trials[idx], response$est))) < 1e-12)

trials_fit <- gllvmTMB(successes ~ 0 + trait + latent(0 + trait | unit, d = 1, unique = FALSE),
                       data, trait = "trait", unit = "unit", family = binomial(), weights = trials)
wide <- reshape(data[c("unit", "trait", "successes", "failures", "trials")],
                idvar = "unit", timevar = "trait", direction = "wide")
if ("--candidate-names" %in% args[-1L]) {
  wide_formula <- responses(a = cbind(successes.a, failures.a),
                            b = cbind(successes.b, trials.b - successes.b),
                            c = cbind(successes.c, failures.c)) ~
    1 + latent(1 | unit, d = 1, unique = FALSE)
} else {
  wide_formula <- traits(a = cbind(successes.a, failures.a),
                         b = cbind(successes.b, trials.b - successes.b),
                         c = cbind(successes.c, failures.c)) ~
    1 + latent(1 | unit, d = 1, unique = FALSE)
}
wide_fit <- gllvmTMB(wide_formula, wide, unit = "unit", family = binomial())
for (check in list(trials_fit, wide_fit)) {
  values <- predict(check, type = "response")
  observed_keys <- paste(values[[check$unit_col]], values[[check$trait_col]])
  order <- match(keys(response), observed_keys)
  stopifnot(identical(check$fit_health$convergence_status, "converged"),
            !anyNA(order), nobs(check) == nobs(fit),
            isTRUE(all.equal(as.numeric(logLik(check)), as.numeric(logLik(fit)), tolerance = 1e-7)),
            max(abs(response$est - values$est[order])) < 1e-4)
}
write.csv(data, file.path(out, "data.csv"), row.names = FALSE)
write.csv(data.frame(unit = link$unit, response = link$trait, link = link$est,
                     mean = response$est, lower = rq$cdf_lower, upper = rq$cdf_upper),
          file.path(out, "r-rows.csv"), row.names = FALSE)
ll <- logLik(fit)
write.csv(data.frame(loglik = as.numeric(ll), nobs = nobs(fit), dof = attr(ll, "df"),
                     aic = AIC(fit), bic = BIC(fit)), file.path(out, "metrics.csv"), row.names = FALSE)
cat("Grouped binomial forms and predictions agree in R\n")

# Mix a single-trial column with grouped counts, omitting individual cells.
wide$mixed_a <- rbinom(n, 1L, plogis(eta[1, ]))
wide$successes.b[c(4L, 19L)] <- NA_integer_
wide$successes.c[c(17L, 88L)] <- 0L
wide$failures.c[c(17L, 88L)] <- 0L
mixed_formula <- if ("--candidate-names" %in% args[-1L]) {
  responses(mixed_a, b = cbind(successes.b, failures.b),
            c = cbind(successes.c, failures.c)) ~ 1 + latent(1 | unit, d = 1, unique = FALSE)
} else {
  traits(mixed_a, b = cbind(successes.b, failures.b),
         c = cbind(successes.c, failures.c)) ~ 1 + latent(1 | unit, d = 1, unique = FALSE)
}
mixed_fit <- gllvmTMB(mixed_formula, wide, unit = "unit", family = binomial())
mixed_link <- predict(mixed_fit, type = "link")
mixed_rq <- diagnostic_table(residuals(mixed_fit, seed = 41), table = "data")
stopifnot(identical(mixed_fit$fit_health$convergence_status, "converged"),
          nobs(mixed_fit) == 296L, nrow(mixed_link) == 296L,
          all(mixed_rq$status == "ok"))
write.csv(wide, file.path(out, "mixed_data.csv"), row.names = FALSE)
write.csv(data.frame(unit = mixed_link[[mixed_fit$unit_col]],
                     response = mixed_link[[mixed_fit$trait_col]], link = mixed_link$est,
                     lower = mixed_rq$cdf_lower, upper = mixed_rq$cdf_upper),
          file.path(out, "mixed_links.csv"), row.names = FALSE)
writeLines(sprintf("%.17g", as.numeric(logLik(mixed_fit))), file.path(out, "mixed_ll.txt"))
cat("Mixed binomial trial counts, missing counts and zero-trial cells passed in R\n")
