# Usage: Rscript --vanilla gaussian_vp.R matched-vp.csv
# Set R_LIBS_USER to the library containing the pinned gllvmTMB build.
library(gllvmTMB)
stopifnot(packageVersion("gllvmTMB") == "0.9.3")
wide <- read.csv(commandArgs(TRUE)[[1L]])
traits <- names(wide)[-1L]
d <- data.frame(id = rep(wide$id, times = length(traits)), stack(wide[traits]))
names(d)[2:3] <- c("value", "trait")
fit <- gllvmTMB(
  value ~ 0 + trait + latent(0 + trait | id, d = 1, unique = TRUE),
  data = d, trait = "trait", unit = "id"
)
stopifnot(identical(fit$fit_health$convergence_status, "converged"),
          isTRUE(fit$use$rr_B), isTRUE(fit$use$diag_B))
vp <- VP(fit)
stopifnot(identical(colnames(vp), c("rr_B", "diag_B", "residual")),
          max(abs(rowSums(vp) - 1)) < 1e-12)
sigma <- tcrossprod(fit$report$Lambda_B) +
  diag(as.numeric(fit$report$sd_B)^2 + fit$report$sigma_eps^2)
print(list(
  likelihood = as.numeric(logLik(fit)), vp = vp,
  folded_diag = vp[, "diag_B"] + vp[, "residual"], covariance = sigma,
  fixed_residual_sd = fit$report$sigma_eps
), digits = 16)
