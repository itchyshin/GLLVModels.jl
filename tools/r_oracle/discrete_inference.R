# Check the fixed-effect block on the three stored discrete fixtures.
library(gllvmTMB)
stopifnot(packageVersion("gllvmTMB") == "0.9.3")
args <- commandArgs(TRUE)
root <- args[[1L]]
out <- args[[2L]]
dir.create(out, recursive = TRUE, showWarnings = FALSE)
cases <- list(
  poisson = list(path = "poisson-wide-final/counts.csv", family = poisson(), rank = 1),
  bernoulli = list(path = "binomial-bernoulli-default-r/responses.csv", family = binomial(), rank = 1),
  nb2 = list(path = "nb2-interior/counts.csv", family = nbinom2(), rank = 2)
)
for (case in names(cases)) {
  specification <- cases[[case]]
  data <- read.csv(file.path(root, specification$path))
  names(data)[2L] <- "trait"
  rank <- specification$rank
  fit <- gllvmTMB(value ~ 0 + trait + latent(0 + trait | unit, d = rank, unique = FALSE),
                 data, trait = "trait", unit = "unit", family = specification$family)
  stopifnot(identical(fit$fit_health$convergence_status, "converged"))
  labels <- sort(unique(data$trait))
  estimates <- coef(fit)
  covariance <- vcov(fit)
  terms <- paste0("b_fix[", seq_along(labels), "]")
  intervals <- confint(fit, parm = terms, method = "wald")
  halfwidth <- qnorm(0.975) * sqrt(diag(covariance))
  stopifnot(identical(names(estimates), paste0("trait", labels)),
            identical(dimnames(covariance), list(names(estimates), names(estimates))),
            identical(rownames(intervals), terms), all(is.finite(covariance)),
            max(abs(intervals[, 1] - (estimates - halfwidth))) < 1e-10,
            max(abs(intervals[, 2] - (estimates + halfwidth))) < 1e-10)
  write.csv(data.frame(response = labels, estimate = unname(estimates),
                       lower = intervals[, 1], upper = intervals[, 2]),
            file.path(out, paste0(case, "-r-fixed.csv")), row.names = FALSE)
  write.table(covariance, file.path(out, paste0(case, "-r-vcov.csv")), sep = ",",
              row.names = FALSE, col.names = FALSE)
  cat("R discrete inference passed for", case, "\n")
}
