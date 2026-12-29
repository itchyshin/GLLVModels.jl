# Compare fitted Gaussian design rows and the ordinary residual df convention.
library(gllvmTMB)
stopifnot(packageVersion("gllvmTMB") == "0.9.3")
args <- commandArgs(TRUE)
gaussian <- read.csv(args[[1L]])
diagonal <- read.csv(args[[2L]])
binomial <- read.csv(args[[3L]])
poisson <- read.csv(args[[4L]])
out <- args[[5L]]
candidate <- "--candidate-names" %in% args[-(1:5)]

gaussian_formula <- if (candidate) {
  responses(a, b, c) ~ 1 + latent(1 | id, d = 1, unique = FALSE)
} else {
  traits(a, b, c) ~ 1 + latent(1 | id, d = 1, unique = FALSE)
}
diagonal_formula <- if (candidate) {
  responses(a, b, c, d) ~ 1 + latent(1 | id, d = 1, unique = TRUE)
} else {
  traits(a, b, c, d) ~ 1 + latent(1 | id, d = 1, unique = TRUE)
}
write_training <- function(fit, name) {
  stopifnot(identical(fit$fit_health$convergence_status, "converged"))
  X <- model.matrix(fit)
  frame <- model.frame(fit)
  k <- attr(logLik(fit), "df")
  stopifnot(nrow(X) == nrow(frame), nrow(X) == nobs(fit),
            df.residual(fit) == nrow(X) - k)
  write.csv(X, file.path(out, paste0(name, "-matrix.csv")), row.names = FALSE)
  write.csv(frame, file.path(out, paste0(name, "-frame.csv")), row.names = FALSE)
  write.csv(data.frame(nobs = nrow(X), dof = k, residual_df = df.residual(fit)),
            file.path(out, paste0(name, "-metrics.csv")), row.names = FALSE)
}
complete <- gllvmTMB(gaussian_formula, gaussian, unit = "id", family = gaussian())
write_training(complete, "complete")
gaussian$a[gaussian$id %% 6L == 0L] <- NA_real_
masked <- gllvmTMB(gaussian_formula, gaussian, unit = "id", family = gaussian(),
                   missing = miss_control(response = "include"))
write_training(masked, "masked")
unique_fit <- gllvmTMB(diagonal_formula, diagonal, unit = "id", family = gaussian())
write_training(unique_fit, "diagonal")

b <- gllvmTMB(cbind(successes, failures) ~ 0 + trait +
                latent(0 + trait | unit, d = 1, unique = FALSE),
              binomial, trait = "trait", unit = "unit", family = binomial())
stopifnot(identical(b$fit_health$convergence_status, "converged"),
          df.residual(b) == 294)
writeLines(as.character(df.residual(b)), file.path(out, "binomial-df.txt"))

names(poisson)[2L] <- "trait"
poisson$wt <- c(0.5, 0.85, 1.4, 2.1)[1L + poisson$unit %% 4L]
poisson_formula <- value ~ 0 + trait + latent(0 + trait | unit, d = 1, unique = FALSE)
ordinary <- gllvmTMB(poisson_formula, poisson, trait = "trait", unit = "unit", family = poisson())
stopifnot(identical(ordinary$fit_health$convergence_status, "converged"),
          df.residual(ordinary) == 392)
w <- gllvmTMB(poisson_formula, poisson, trait = "trait", unit = "unit",
              family = poisson(), weights = wt)
stopifnot(identical(w$fit_health$convergence_status, "converged"),
          inherits(tryCatch(df.residual(w), error = identity), "gllvmTMB_weighted_objective_no_logLik"))
va <- gllvmTMB(poisson_formula, poisson, trait = "trait", unit = "unit", family = poisson(),
               control = gllvmTMBcontrol(integration = "va"))
va_error <- tryCatch(df.residual(va), error = identity)
stopifnot(inherits(va, "gllvmTMB_va"), inherits(va_error, "error"),
          grepl("variational fit", conditionMessage(va_error), fixed = TRUE))
cat("Training designs, residual df and likelihood refusals passed in R\n")
