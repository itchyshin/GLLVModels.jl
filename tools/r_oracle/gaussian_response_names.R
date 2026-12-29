# Run with the candidate gllvmTMB library and matched-gaussian.csv.
library(gllvmTMB)

wide <- read.csv(commandArgs(TRUE)[[1L]])
names(wide)[1L] <- "unit"
measurements <- stack(wide[c("a", "b", "c")])
long <- data.frame(
  unit = rep(wide$unit, times = 3L),
  response = measurements$ind,
  value = measurements$values
)
legacy <- transform(long, trait = response)

fitted_models <- list(
  wide = gllvmTMB(
    responses(a, b, c) ~ 1 + latent(1 | unit, d = 1, unique = FALSE),
    data = wide, unit = "unit"
  ),
  wide_legacy = gllvmTMB(
    traits(a, b, c) ~ 1 + latent(1 | unit, d = 1, unique = FALSE),
    data = wide, unit = "unit"
  ),
  long = gllvmTMB(
    value ~ 0 + response + latent(0 + response | unit, d = 1, unique = FALSE),
    data = long, response = "response", unit = "unit"
  ),
  long_legacy = gllvmTMB(
    value ~ 0 + trait + latent(0 + trait | unit, d = 1, unique = FALSE),
    data = legacy, trait = "trait", unit = "unit"
  )
)
labels <- c("a", "b", "c")
get_sigma <- function(fit) suppressMessages(extract_Sigma(fit)$Sigma[labels, labels])
reference <- fitted_models$wide
# Values from the pinned 217a2e6b R oracle on this CSV.
reference_sigma <- matrix(c(
   0.951612611829320,  0.808691790258696, -0.696784385580977,
   0.808691790258696,  0.687235965036907, -0.592135712783986,
  -0.696784385580977, -0.592135712783986,  0.510195508081958
), 3L)
stopifnot(
  abs(as.numeric(logLik(reference)) + 214.9776265364866) < 1e-6,
  max(abs(get_sigma(reference) - reference_sigma)) < 1e-4
)
for (fit in fitted_models) {
  stopifnot(
    identical(fit$fit_health$convergence_status, "converged"),
    abs(as.numeric(logLik(fit) - logLik(reference))) < 1e-6,
    max(abs(get_sigma(fit) - get_sigma(reference))) < 1e-5
  )
}
cat("R Gaussian response naming comparisons passed\n")
