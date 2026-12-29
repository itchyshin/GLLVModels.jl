library(gllvmTMB)
stopifnot(as.character(packageVersion("gllvmTMB")) == "0.9.3")
args <- commandArgs(TRUE)
root <- args[[1L]]
out <- args[[2L]]
data <- read.csv(file.path(root, "rendered", "matched-gaussian.csv"))
latent <- gllvmTMB(traits(a, b, c) ~ 1 + latent(1 | id, d = 1, unique = FALSE),
                   data, unit = "id")
long <- read.csv(file.path(root, "gaussian-zero-rank-api", "pin", "masked-slope-data.csv"))
long$trait <- long$response
masked <- gllvmTMB(value ~ 0 + trait + x, long, unit = "unit", trait = "trait",
                   family = gaussian(), missing = miss_control(response = "include"))
summaries <- lapply(list(wide = latent, masked = masked), function(fit) {
  capture.output(s <- sanity_multi(fit))
  printed <- capture.output(d <- gllvmTMB_diagnose(fit, verbose = FALSE))
  stopifnot(length(printed) == 0L, identical(s, d$sanity))
  stopifnot(isTRUE(s$converged), isTRUE(s$pd_hessian), isTRUE(s$sdreport_ok),
            s$max_gradient < 0.01, is.finite(s$max_se))
  data.frame(converged = s$converged, pd_hessian = s$pd_hessian,
             sdreport_ok = s$sdreport_ok, max_gradient = s$max_gradient, max_se = s$max_se)
})
write.csv(do.call(rbind, summaries), file.path(out, "r-sanity.csv"))
