# Refresh the pinned R model for the existing frozen Beta and Gamma datasets.
library(gllvmTMB)
stopifnot(packageVersion("gllvmTMB") == "0.9.3")
args <- commandArgs(TRUE)
kind <- match.arg(args[[1L]], c("beta", "gamma"))
file <- args[[2L]]
directory <- args[[3L]]
dir.create(directory, recursive = TRUE, showWarnings = FALSE)
original <- read.csv(file)
labels <- letters[seq_len(length(unique(original$trait)))]
data <- data.frame(unit = original$site, trait = labels[original$trait], value = original$y)
family <- if (kind == "beta") Beta() else Gamma(link = "log")
fit <- gllvmTMB(value ~ 0 + trait + latent(0 + trait | unit, d = 1, unique = FALSE),
                data, trait = "trait", unit = "unit", family = family)
stopifnot(identical(fit$fit_health$convergence_status, "converged"),
          isTRUE(fit$use$rr_B), !isTRUE(fit$use$diag_B))
link <- predict(fit, type = "link", re_form = ~.)
means <- predict(fit, type = "response", re_form = ~.)
fixed <- predict(fit, type = "link", re_form = ~0)
keys <- function(x) paste(x$unit, x$trait, sep = "/")
stopifnot(identical(keys(link), keys(means)), identical(keys(link), keys(fixed)),
          identical(keys(link), keys(fit$data)), identical(predict(fit), link),
          isTRUE(all.equal(fitted(fit, type = "response"), means$est)))
if ("--candidate-names" %in% args[-(1:3)]) {
  candidate_long <- transform(data, response = trait)
  candidate_wide <- reshape(data, timevar = "trait", idvar = "unit", direction = "wide")
  names(candidate_wide) <- sub("^value\\.", "", names(candidate_wide))
  candidates <- list(
    gllvmTMB(value ~ 0 + response + latent(0 + response | unit, d = 1, unique = FALSE),
             candidate_long, response = "response", unit = "unit", family = family),
    gllvmTMB(responses(a, b, c, d, e) ~ 1 + latent(1 | unit, d = 1, unique = FALSE),
             candidate_wide, unit = "unit", family = family)
  )
  for (candidate in candidates) {
    candidate_pred <- predict(candidate, type = "response")
    aligned <- match(keys(means), paste(candidate_pred[[candidate$unit_col]],
                                         candidate_pred[[candidate$trait_col]], sep = "/"))
    stopifnot(identical(candidate$fit_health$convergence_status, "converged"), !anyNA(aligned),
              isTRUE(all.equal(as.numeric(logLik(candidate)), as.numeric(logLik(fit)), tolerance = 1e-6)),
              max(abs(candidate_pred$est[aligned] - means$est)) < 1e-3)
  }
}
sigma <- suppressMessages(extract_Sigma(fit, level = "unit", part = "shared"))$Sigma
write.table(sigma[labels, labels], file.path(directory, "r-covariance.csv"), sep = ",",
            col.names = FALSE, row.names = FALSE)
phi <- fit$report[[paste0("phi_", kind)]][match(link$trait, labels)]
stopifnot(all(is.finite(phi)), all(phi > 0))
observed <- data$value[match(keys(link), keys(data))]
u <- if (kind == "beta") pbeta(observed, means$est * phi, (1 - means$est) * phi) else
  pgamma(observed, phi, scale = means$est / phi)
diag <- diagnostic_table(residuals(fit, type = "randomized_quantile", scale = "normal"),
                         table = "data")
stopifnot(all(diag$status == "ok"), identical(diag$.row, seq_len(nrow(link))),
          max(abs(diag$cdf_lower - u)) < 1e-10, identical(diag$cdf_lower, diag$cdf_upper))
write.csv(data.frame(unit = link$unit, response = link$trait, link = link$est,
                     mean = means$est, fixed_link = fixed$est, dispersion = phi, cdf = u),
          file.path(directory, "r-rows.csv"), row.names = FALSE)
ll <- logLik(fit)
write.csv(data.frame(loglik = as.numeric(ll), nobs = nobs(fit), dof = attr(ll, "df"),
                     aic = AIC(fit), bic = BIC(fit)),
          file.path(directory, "r-fit-metrics.csv"), row.names = FALSE)
cat("Pinned R checkpoint passed for", kind, "\n")
