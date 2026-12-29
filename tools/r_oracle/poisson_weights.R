# Verify power-weighted Poisson point prediction and the inference boundary.
library(gllvmTMB)
stopifnot(packageVersion("gllvmTMB") == "0.9.3")
args <- commandArgs(TRUE)
input <- read.csv(args[[1L]])
out <- args[[2L]]
names(input)[2L] <- "trait"
input$case_weight <- c(0.5, 0.85, 1.4, 2.1)[1L + input$unit %% 4L]
fit <- gllvmTMB(
  value ~ 0 + trait + latent(0 + trait | unit, d = 1, unique = FALSE),
  input, trait = "trait", unit = "unit", family = poisson(), weights = case_weight
)
stopifnot(isTRUE(fit$likelihood_weights$active),
          identical(fit$fit_health$convergence_status, "converged"),
          nobs(fit) == nrow(input))
refused <- function(expr, class) {
  inherits(tryCatch(force(expr), error = identity), class)
}
stopifnot(refused(logLik(fit), "gllvmTMB_weighted_objective_no_logLik"),
          refused(AIC(fit), "gllvmTMB_weighted_objective_no_information_criterion"),
          refused(BIC(fit), "gllvmTMB_weighted_objective_no_information_criterion"),
          refused(vcov(fit), "gllvmTMB_weighted_inference_unsupported"))
link <- predict(fit, type = "link")
response <- predict(fit, type = "response")
stopifnot(identical(link[c("unit", "trait")], response[c("unit", "trait")]),
          isTRUE(all.equal(exp(link$est), response$est)))
write.csv(data.frame(unit = link$unit, response = link$trait,
                     link = link$est, mean = response$est),
          file.path(out, "r-rows.csv"), row.names = FALSE)
cat("Weighted Poisson fits, predictions, observation count and refusals passed in R\n")

# Reverse the rows to check that the supplied weights stay tied to their units.
wide <- reshape(input[c("unit", "trait", "value")], idvar = "unit",
                timevar = "trait", direction = "wide")
names(wide) <- sub("^value[.]", "", names(wide))
wide <- wide[rev(seq_len(nrow(wide))), , drop = FALSE]
wide$case_weight <- input$case_weight[match(wide$unit, input$unit)]
wide_formula <- if ("--candidate-names" %in% args[-c(1L, 2L)]) {
  responses(a, b, c, d) ~ 1 + latent(1 | unit, d = 1, unique = FALSE)
} else {
  traits(a, b, c, d) ~ 1 + latent(1 | unit, d = 1, unique = FALSE)
}
wide_fit <- gllvmTMB(wide_formula, wide, unit = "unit", family = poisson(),
                     weights = wide$case_weight)
wide_link <- predict(wide_fit, type = "link")
indices <- match(paste(link$unit, link$trait),
                 paste(wide_link[[wide_fit$unit_col]], wide_link[[wide_fit$trait_col]]))
stopifnot(identical(wide_fit$fit_health$convergence_status, "converged"),
          nobs(wide_fit) == nobs(fit), !anyNA(indices),
          max(abs(wide_link$est[indices] - link$est)) < 1e-4,
          refused(logLik(wide_fit), "gllvmTMB_weighted_objective_no_logLik"),
          refused(AIC(wide_fit), "gllvmTMB_weighted_objective_no_information_criterion"),
          refused(BIC(wide_fit), "gllvmTMB_weighted_objective_no_information_criterion"))
cat("Reversed wide weighted Poisson fit passed in R\n")

unweighted <- gllvmTMB(wide_formula, wide, unit = "unit", family = poisson())
unit_weights <- gllvmTMB(wide_formula, wide, unit = "unit", family = poisson(),
                         weights = rep(1, nrow(wide)))
stopifnot(isTRUE(all.equal(logLik(unit_weights), logLik(unweighted))),
          isTRUE(all.equal(AIC(unit_weights), AIC(unweighted))),
          isTRUE(all.equal(BIC(unit_weights), BIC(unweighted))),
          refused(gllvmTMB(wide_formula, wide, unit = "unit", family = poisson(),
                            weights = wide$case_weight[-1L]), "error"),
          refused(gllvmTMB(wide_formula, wide, unit = "unit", family = poisson(),
                            weights = matrix(wide$case_weight, nrow = 1L)), "error"))
cat("Unit weights preserve ordinary Poisson likelihood reporting in R\n")

wide$zero_weight <- ifelse(wide$unit %% 4L == 1L, 0, wide$case_weight)
zero_fit <- gllvmTMB(wide_formula, wide, unit = "unit", family = poisson(),
                     weights = wide$zero_weight)
zero_link <- predict(zero_fit, type = "link")
fixed_link <- predict(zero_fit, type = "link", re_form = ~0)
zero_rq <- diagnostic_table(residuals(zero_fit, seed = 43), table = "data")
zero_units <- wide$unit[wide$zero_weight == 0]
zero <- zero_link[[zero_fit$unit_col]] %in% zero_units
indices <- match(paste(zero_link[[zero_fit$unit_col]], zero_link[[zero_fit$trait_col]]),
                 paste(input$unit, input$trait))
observed <- input$value[indices]
mu <- exp(zero_link$est)
stopifnot(identical(zero_fit$fit_health$convergence_status, "converged"),
          !anyNA(indices), sum(zero) == 100L,
          nobs(zero_fit) == nrow(input), all(zero_rq$status == "ok"),
          identical(as.numeric(zero_rq$observed), as.numeric(observed)),
          max(abs(zero_link$est[zero] - fixed_link$est[zero])) < 1e-10,
          max(abs(zero_rq$cdf_lower - ppois(observed - 1, mu))) < 1e-12,
          max(abs(zero_rq$cdf_upper - ppois(observed, mu))) < 1e-12)
write.csv(data.frame(unit = zero_link[[zero_fit$unit_col]],
                     response = zero_link[[zero_fit$trait_col]], link = zero_link$est,
                     lower = zero_rq$cdf_lower, upper = zero_rq$cdf_upper),
          file.path(out, "r-zero-rows.csv"), row.names = FALSE)
cat("Zero-weight Poisson units preserve measured-cell counts and training diagnostics in R\n")
