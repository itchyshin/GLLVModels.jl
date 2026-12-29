# Read counts.csv created by poisson_checkpoint.jl and write the pinned R oracle.
library(gllvmTMB)
stopifnot(packageVersion("gllvmTMB") == "0.9.3")
expected_lib <- Sys.getenv("GLLVM_POISSON_R_LIBRARY")
if (nzchar(expected_lib)) {
  stopifnot(identical(normalizePath(find.package("gllvmTMB")),
                      normalizePath(file.path(expected_lib, "gllvmTMB"))))
}
args <- commandArgs(TRUE)
directory <- args[[1L]]
check_candidate_names <- identical(args[-1L], "--candidate-names")
data <- read.csv(file.path(directory, "counts.csv"))
names(data)[2L] <- "trait"
fit <- gllvmTMB(
  value ~ 0 + trait + latent(0 + trait | unit, d = 1, unique = FALSE),
  data = data, trait = "trait", unit = "unit",
  family = poisson(link = "log"), REML = FALSE, engine = "tmb"
)
stopifnot(
  identical(fit$fit_health$convergence_status, "converged"),
  isTRUE(fit$use$rr_B), !isTRUE(fit$use$diag_B),
  nrow(fit$data) == nrow(data)
)
link <- predict(fit, type = "link", re_form = ~.)
response <- predict(fit, type = "response", re_form = ~.)
fixed_link <- predict(fit, type = "link", re_form = ~0)
fixed_response <- predict(fit, type = "response", re_form = ~0)
keys <- function(x) paste(x$unit, x$trait, sep = "/")
stopifnot(
  identical(names(link), c("unit", "trait", "est")),
  identical(keys(link), keys(fit$data)),
  identical(keys(link), keys(response)),
  identical(keys(link), keys(fixed_link)),
  identical(keys(link), keys(fixed_response)),
  identical(predict(fit), link),
  isTRUE(all.equal(exp(link$est), response$est, tolerance = 1e-12)),
  isTRUE(all.equal(exp(fixed_link$est), fixed_response$est, tolerance = 1e-12)),
  isTRUE(all.equal(fitted(fit, type = "response", re_form = ~.), response$est)),
  any(abs(link$est - fixed_link$est) > 1e-3),
  inherits(tryCatch(predict(fit, "response"), error = identity), "gllvmTMB_predict_type_positional")
)
observed <- as.numeric(fit$tmb_data$y)
stopifnot(identical(observed, as.numeric(data$value[match(keys(fit$data), keys(data))])))

if (check_candidate_names) {
  candidate_long <- transform(data, response = trait)
  candidate_wide <- reshape(data, timevar = "trait", idvar = "unit", direction = "wide")
  names(candidate_wide) <- sub("^value\\.", "", names(candidate_wide))
  named_fits <- list(
    gllvmTMB(value ~ 0 + response + latent(0 + response | unit, d = 1, unique = FALSE),
             candidate_long, response = "response", unit = "unit",
             family = poisson(link = "log"), REML = FALSE, engine = "tmb"),
    gllvmTMB(responses(a, b, c, d) ~ 1 + latent(1 | unit, d = 1, unique = FALSE),
             candidate_wide, unit = "unit",
             family = poisson(link = "log"), REML = FALSE, engine = "tmb")
  )
  for (candidate in named_fits) {
    candidate_response <- predict(candidate, type = "response")
    candidate_keys <- paste(candidate_response[[candidate$unit_col]],
                            candidate_response[[candidate$trait_col]], sep = "/")
    row_order <- match(keys(response), candidate_keys)
    stopifnot(
      identical(candidate$fit_health$convergence_status, "converged"),
      isTRUE(candidate$use$rr_B), !isTRUE(candidate$use$diag_B),
      !anyNA(row_order),
      isTRUE(all.equal(as.numeric(logLik(fit)), as.numeric(logLik(candidate)), tolerance = 1e-6)),
      max(abs(response$est - candidate_response$est[row_order])) < 1e-4
    )
  }
  cat("R Poisson preferred names agree with the legacy call\n")
}

rq <- residuals(fit, type = "randomized_quantile", scale = "normal", seed = 92)
diag <- diagnostic_table(rq, table = "data")
stopifnot(
  identical(diag$.row, seq_len(nrow(link))),
  identical(as.character(diag$trait), as.character(link$trait)),
  identical(diag$observed, observed),
  all(diag$status == "ok"),
  max(abs(diag$cdf_lower - ppois(observed - 1, response$est))) < 1e-12,
  max(abs(diag$cdf_upper - ppois(observed, response$est))) < 1e-12,
  all(diag$u >= diag$cdf_lower & diag$u <= diag$cdf_upper),
  isTRUE(all.equal(diag$residual, qnorm(diag$u), tolerance = 1e-12)),
  inherits(tryCatch(residuals(fit, type = "pearson"), error = identity), "error")
)

# Native gllvmTMB refuses type="pearson". This is an independent formula
# from the observed counts and its conditional predictions.
pearson <- (observed - response$est) / sqrt(response$est)
write.table(data.frame(unit = link$unit, response = link$trait, link = link$est,
                       mean = response$est, fixed_link = fixed_link$est, fixed_mean = fixed_response$est,
                       pearson, cdf_lower = diag$cdf_lower, cdf_upper = diag$cdf_upper),
            file.path(directory, "r-rows.csv"), sep = ",", row.names = FALSE, quote = FALSE)
labels <- c("a", "b", "c", "d")
sigma <- suppressMessages(extract_Sigma(fit, level = "unit", part = "shared"))$Sigma
write.table(sigma[labels, labels], file.path(directory, "r-covariance.csv"), sep = ",",
            col.names = FALSE, row.names = FALSE)
ll <- logLik(fit)
stopifnot(nobs(fit) == nrow(data), attr(ll, "df") == 2L * length(labels))
writeLines(sprintf("%.17g", as.numeric(ll)), file.path(directory, "r-loglik.txt"))
write.table(data.frame(nobs = nobs(fit), dof = attr(ll, "df"), aic = AIC(fit), bic = BIC(fit)),
            file.path(directory, "r-fit-metrics.csv"), sep = ",",
            row.names = FALSE, quote = FALSE)
health <- check_gllvmTMB(fit, laplace_accuracy = FALSE)
checks <- c("optimizer_convergence", "convergence_status", "pd_hessian", "max_gradient")
stopifnot(all(health$status[match(checks, health$component)] == "PASS"))
write.table(health[, c("component", "status")], file.path(directory, "r-health.csv"),
            sep = ",", row.names = FALSE, quote = FALSE)
print(health)
cat("R Poisson checkpoint passed\n")
