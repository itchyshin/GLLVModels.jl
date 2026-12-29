library(gllvmTMB)
stopifnot(as.character(packageVersion("gllvmTMB")) == "0.9.3")
logLik.cross_rho_probe <- function(object, ...) object$value
refit <- function(K, rho) {
  structure(list(value = -(rho - 0.25)^2, opt = list(convergence = 1L),
                 fit_health = list(pd_hessian = FALSE)), class = "cross_rho_probe")
}
warned <- NULL
out <- withCallingHandlers(
  profile_cross_rho(matrix(1), matrix(1), matrix(1), c(-0.25, 0.25), refit),
  warning = function(w) {
    warned <<- conditionMessage(w)
    invokeRestart("muffleWarning")
  })
stopifnot(grepl("No grid point has a converged refit", warned, fixed = TRUE),
          attr(out, "best_rho") == 0.25, identical(out$is_best, c(FALSE, TRUE)))
cat("Pinned R warns and selects a finite, unhealthy refit when no healthy refit exists.\n")
