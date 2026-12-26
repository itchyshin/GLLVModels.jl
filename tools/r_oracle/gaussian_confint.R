# Usage: Rscript --vanilla gaussian_confint.R matched-gaussian.csv
# Set R_LIBS_USER to the library containing the pinned gllvmTMB build.
library(gllvmTMB)
stopifnot(packageVersion("gllvmTMB") == "0.9.3")
wide <- read.csv(commandArgs(TRUE)[[1L]])
traits <- names(wide)[-1L]
d <- data.frame(id = rep(wide$id, times = length(traits)), stack(wide[traits]))
names(d)[2:3] <- c("value", "trait")
fit <- gllvmTMB(
  value ~ 0 + trait + latent(0 + trait | id, d = 1, unique = FALSE),
  data = d, trait = "trait", unit = "id"
)
stopifnot(identical(fit$fit_health$convergence_status, "converged"),
          isTRUE(fit$use$rr_B), !isTRUE(fit$use$diag_B))
target <- "b_fix[1]"
default <- confint(fit, parm = target)
profile <- confint(fit, parm = target, method = "profile")
wald <- confint(fit, parm = target, method = "wald")
stopifnot(
  identical(unname(default), unname(profile)),
  identical(rownames(default), target),
  identical(dim(default), c(1L, 2L)),
  all(is.finite(c(profile, wald))),
  max(abs(profile - wald)) > 1e-6
)
selected <- confint(fit, parm = c("b_fix[3]", target))
lower_level <- confint(fit, parm = target, level = 0.90, method = "wald")
stopifnot(identical(rownames(selected), c(target, "b_fix[3]")),
          identical(colnames(default), c("2.5 %", "97.5 %")),
          identical(colnames(lower_level), c("5.0 %", "95.0 %")))
invalid <- tryCatch(confint(fit, parm = target, method = "unsupported"),
                    error = identity)
stopifnot(inherits(invalid, "error"))
print(list(
  likelihood = as.numeric(logLik(fit)), default = default, wald = wald,
  kept_data_rows = nrow(fit$data), invalid_method = conditionMessage(invalid)
), digits = 16)
