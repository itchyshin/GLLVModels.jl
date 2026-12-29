# Verify the saved design under sum contrasts and a later option change.
library(gllvmTMB)
stopifnot(packageVersion("gllvmTMB") == "0.9.3")
args <- commandArgs(TRUE)
wide <- read.csv(args[[1L]])
Y <- as.matrix(wide[c("a", "b", "c")])
treatment <- factor(c("forest", "grassland", "urban")[1L + wide$id %% 3L])
data <- data.frame(unit = rep(wide$id, times = ncol(Y)),
                   response = rep(c("a", "b", "c"), each = nrow(Y)),
                   treatment = rep(treatment, times = ncol(Y)),
                   value = c(Y + c(0.35, -0.15, -0.20)[as.integer(treatment)]))
data$value[data$unit %% 10L == 0L & data$response == "b"] <- NA_real_
options(contrasts = c("contr.sum", "contr.poly"))
if ("--candidate-names" %in% args[-(1:2)]) {
  fit <- gllvmTMB(value ~ 0 + response + treatment + latent(0 + response | unit, d = 1, unique = FALSE),
                   data, unit = "unit", response = "response", family = gaussian(),
                   missing = miss_control(response = "include"))
} else {
  fit <- gllvmTMB(value ~ 0 + trait + treatment + latent(0 + trait | unit, d = 1, unique = FALSE),
                   transform(data, trait = response), unit = "unit", trait = "trait", family = gaussian(),
                   missing = miss_control(response = "include"))
}
X <- model.matrix(fit)
options(contrasts = c("contr.treatment", "contr.poly"))
stopifnot(identical(fit$fit_health$convergence_status, "converged"),
          identical(X, model.matrix(fit)),
          nrow(X) == nrow(model.frame(fit)), nrow(X) == nobs(fit),
          identical(attr(terms(fit), "term.labels"), c(fit$trait_col, "treatment")))
write.csv(data, file.path(args[[2L]], "data.csv"), row.names = FALSE)
write.csv(X, file.path(args[[2L]], "matrix.csv"), row.names = FALSE)
se <- sqrt(diag(vcov(standard_errors(fit))))
stopifnot(length(se) == ncol(X), all(is.finite(se)))
write.csv(data.frame(term = names(se), se = unname(se)),
          file.path(args[[2L]], "r-masked-se.csv"), row.names = FALSE)
write.csv(model.frame(fit), file.path(args[[2L]], "frame.csv"), row.names = FALSE)
writeLines(attr(terms(fit), "term.labels"), file.path(args[[2L]], "terms.txt"))
write.csv(data.frame(loglik = as.numeric(logLik(fit)), residual_df = df.residual(fit)),
          file.path(args[[2L]], "metrics.csv"), row.names = FALSE)
cat("Saved Gaussian contrast design passed in R\n")

wide_formula <- if ("--candidate-names" %in% args[-(1:2)]) {
  responses(a, b, c) ~ 1 + latent(1 | id, d = 1, unique = FALSE)
} else {
  traits(a, b, c) ~ 1 + latent(1 | id, d = 1, unique = FALSE)
}
wide_fit <- gllvmTMB(wide_formula, wide, unit = "id", family = gaussian())
stopifnot(identical(wide_fit$fit_health$convergence_status, "converged"),
          identical(attr(terms(wide_fit), "term.labels"), wide_fit$trait_col),
          nrow(model.frame(wide_fit)) == nobs(wide_fit))
writeLines(attr(terms(wide_fit), "term.labels"), file.path(args[[2L]], "wide-terms.txt"))
cat("Wide Gaussian fixed-effect terms passed in R\n")
