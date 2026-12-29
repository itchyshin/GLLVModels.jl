args <- commandArgs(TRUE)
out <- args[[1L]]
source("tools/r_oracle/cross_lineage_current.R")
grid <- c(0.65, -0.8, 0.1, -0.3, 0.3, 0.85)
refit <- function(K, rho) {
  if (rho == 0.1) stop("deliberately refused grid point")
  gllvmTMB(value ~ 0 + trait + kernel_latent(species, K = K, d = 3,
           name = "cross", unique = FALSE), data = d, unit = "site",
           trait = "trait", family = gaussian(), control = ctl)
}
prof <- profile_cross_rho(A_H, A_P, W, grid, refit, keep_fits = TRUE,
                          metrics = function(fit, K, rho) list(residual_sd = fit$report$sigma_eps[[1L]]))
stopifnot(identical(prof$rho, grid), prof$status[3] == "error",
          any(prof$status == "ok"), inherits(attr(prof, "fits")[[3L]], "error"))
write.csv(prof, file.path(out, "profile-rho.csv"), row.names = FALSE)
write.csv(as.data.frame(profile_cross_rho_ci(prof)), file.path(out, "profile-ci.csv"), row.names = FALSE)
toy <- data.frame(rho = c(0.75, -0.75, 0.25, NA, -0.25, 0),
                  delta_deviance = c(6, 7, 2, NA, 1.5, 0))
toy_ci <- profile_cross_rho_ci(toy, level = 0.9)
stopifnot(toy_ci$lower_bounded, toy_ci$upper_bounded)
write.csv(as.data.frame(toy_ci), file.path(out, "profile-ci-toy.csv"), row.names = FALSE)
cat("Pinned R fixed-kernel profile and interval fixtures succeeded.\n")
