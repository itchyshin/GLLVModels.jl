# Keep one row for every unit and response, masking some measured values.
library(gllvmTMB)
stopifnot(packageVersion("gllvmTMB") == "0.9.3")
args <- commandArgs(TRUE)
wide <- read.csv(args[[1L]])
out <- args[[2L]]
dir.create(out, recursive = TRUE, showWarnings = FALSE)
labels <- names(wide)[-1L]
data <- data.frame(unit = rep(wide$id, each = length(labels)),
                   trait = rep(labels, nrow(wide)),
                   value = as.vector(t(as.matrix(wide[labels]))))
mask <- data$unit %% 6L == 0L & data$trait == labels[(data$unit %/% 6L) %% length(labels) + 1L]
data$value[mask] <- NA_real_
write.csv(setNames(data, c("unit", "response", "value")), file.path(out, "masked.csv"), row.names = FALSE)
fit <- gllvmTMB(
  value ~ 0 + trait + latent(0 + trait | unit, d = 1, unique = FALSE),
  data, unit = "unit", trait = "trait", missing = miss_control(response = "include")
)
stopifnot(identical(fit$fit_health$convergence_status, "converged"),
          nrow(fit$data) == nrow(data), nobs(fit) == sum(!mask))
prediction <- predict(fit, type = "response")
diag <- diagnostic_table(residuals(fit, type = "randomized_quantile", scale = "normal"),
                         table = "data")
keys <- function(x) paste(x$unit, x$trait, sep = "/")
original <- match(keys(prediction), keys(data))
stopifnot(identical(keys(prediction), keys(fit$data)), !anyNA(original),
          all(is.finite(prediction$est)), identical(diag$.row, seq_len(nrow(data))),
          all(diag$status[mask[original]] == "missing_response"),
          all(is.na(diag$residual[mask[original]])), all(diag$status[!mask[original]] == "ok"))
for (condition in c(FALSE, TRUE)) {
  draws <- simulate(fit, nsim = 2L, seed = 612L, condition_on_RE = condition)
  stopifnot(identical(is.na(draws[, 1]), mask[original]),
            identical(is.na(draws[, 2]), mask[original]))
}

write.csv(data.frame(unit = prediction$unit, response = prediction$trait,
                     mean = prediction$est, residual = diag$residual),
          file.path(out, "r-rows.csv"), row.names = FALSE)
ll <- logLik(fit)
write.csv(data.frame(loglik = as.numeric(ll), nobs = nobs(fit), dof = attr(ll, "df"),
                     aic = AIC(fit), bic = BIC(fit)),
          file.path(out, "r-fit.csv"), row.names = FALSE)
if ("--candidate-names" %in% args[-(1:2)]) {
  wide_masked <- reshape(data, timevar = "trait", idvar = "unit", direction = "wide")
  names(wide_masked) <- sub("^value\\.", "", names(wide_masked))
  named <- gllvmTMB(responses(a, b, c) ~ 1 + latent(1 | unit, d = 1, unique = FALSE),
                     wide_masked, unit = "unit", missing = miss_control(response = "include"))
  named_prediction <- predict(named, type = "response")
  order <- match(keys(prediction), paste(named_prediction[[named$unit_col]],
                                         named_prediction[[named$trait_col]], sep = "/"))
  stopifnot(identical(named$fit_health$convergence_status, "converged"), !anyNA(order),
            nobs(named) == nobs(fit),
            isTRUE(all.equal(as.numeric(logLik(named)), as.numeric(ll), tolerance = 1e-6)),
            max(abs(named_prediction$est[order] - prediction$est)) < 1e-4)
}
cat("Gaussian missing responses and retained rows passed in R\n")
