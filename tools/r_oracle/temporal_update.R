# Fit and replay the stored AR1 fixture at the current R pin.
library(gllvmTMB)
stopifnot(packageVersion("gllvmTMB") == "0.9.3")
args <- commandArgs(TRUE)
out <- args[[1L]]
data <- read.csv(file.path(out, "panel.csv"))
names(data)[3L] <- "trait"
fit <- gllvmTMB(
  value ~ 0 + trait + temporal_indep(0 + trait | series, time = occasion, structure = "ar1"),
  data, unit = "series", trait = "trait", family = gaussian()
)
changed <- transform(data, value = value + 0.035 * cos(occasion + match(trait, sort(unique(trait)))))
revised <- update(fit, data = changed)
call <- update(fit, data = changed, evaluate = FALSE)
stopifnot(is.call(call), identical(fit$opt$convergence, 0L), identical(revised$opt$convergence, 0L),
          isTRUE(all.equal(as.numeric(logLik(eval(call))), as.numeric(logLik(revised)), tolerance = 1e-10)),
          abs(as.numeric(logLik(fit)) - as.numeric(logLik(revised))) > 1e-3)
for (case in c("original", "changed")) {
  object <- if (case == "original") fit else revised
  temporal <- extract_temporal(object)
  ll <- logLik(object)
  write.csv(data.frame(loglik = as.numeric(ll), nobs = nobs(object), dof = attr(ll, "df"),
                       persistence = temporal$time$value, n_series = temporal$parameters$n_series,
                       n_pairs = temporal$parameters$n_pairs),
            file.path(out, paste0(case, "-r-summary.csv")), row.names = FALSE)
  write.csv(temporal$variance, file.path(out, paste0(case, "-r-variance.csv")), row.names = FALSE)
}
future <- expand.grid(series = unique(data$series)[c(1L, 3L)],
                      occasion = max(data$occasion) + c(1, 3),
                      trait = rev(sort(unique(data$trait))), stringsAsFactors = FALSE)
forecast <- forecast_temporal(fit, future, se.fit = TRUE)
stopifnot(identical(names(forecast), c("series", "occasion", "trait", "est", "se.fit")),
          max(abs(forecast$est - forecast_temporal(fit, future)$est)) < 1e-10,
          all(forecast$se.fit > 0),
          inherits(tryCatch(forecast_temporal(fit, future[-1L, ]), error = identity),
                   "gllvmTMB_temporal_forecast_panel"),
          inherits(tryCatch(forecast_temporal(fit, transform(future, occasion = occasion - 4)),
                            error = identity), "gllvmTMB_temporal_forecast_not_future"))
write.csv(forecast, file.path(out, "r-forecast.csv"), row.names = FALSE)
if ("--candidate-names" %in% args[-1L]) {
  data$response <- data$trait
  current <- gllvmTMB(
    value ~ 0 + response + temporal_indep(0 + response | series, time = occasion, structure = "ar1"),
    data, unit = "series", response = "response", family = gaussian()
  )
  stopifnot(identical(current$opt$convergence, 0L),
            isTRUE(all.equal(as.numeric(logLik(current)), as.numeric(logLik(fit)), tolerance = 1e-6)))
}
cat("R AR1 fit and update replay passed\n")
