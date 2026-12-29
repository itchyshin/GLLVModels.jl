# Pinned fixed-effect covariance and Wald inference for retained count fits.
# Args: output directory, Poisson and grouped binomial fixture directories,
# and optional --candidate-names.
library(gllvmTMB)
stopifnot(packageVersion("gllvmTMB") == "0.9.3")
args <- commandArgs(TRUE)
stopifnot(length(args) %in% 3:4)
out <- args[[1L]]
dirs <- c(poisson = args[[2L]], "grouped-binomial" = args[[3L]])
selector <- if ("--candidate-names" %in% args) "response" else "trait"
stopifnot(!"stderror" %in% getNamespaceExports("gllvmTMB"))

write_full <- function(tab, filename) {
  columns <- lapply(tab, function(x) if (is.double(x)) sprintf("%.17g", x) else x)
  write.csv(as.data.frame(columns, check.names = FALSE),
            file.path(out, filename), row.names = FALSE)
}

for (tag in names(dirs)) {
  grouped <- tag == "grouped-binomial"
  data <- read.csv(file.path(dirs[[tag]], "long.csv"))
  formula <- if (grouped) {
    cbind(value, failure) ~ 0 + response + latent(0 + response | unit, d = 1, unique = FALSE)
  } else {
    count ~ 0 + response + latent(0 + response | unit, d = 1, unique = FALSE)
  }
  fit_at <- function(se) {
    args <- list(formula = formula, data = data, unit = "unit",
                 family = if (grouped) binomial() else poisson(),
                 missing = miss_control(response = "include"),
                 control = gllvmTMBcontrol(
                   se = se, n_init = 1L, laplace_auto_refit = FALSE, optimizer = "optim",
                   optArgs = list(method = "BFGS", control = list(reltol = 1e-13, maxit = 1000))
                 ))
    args[[selector]] <- "response"
    do.call(gllvmTMB, args)
  }
  fit <- fit_at(TRUE)
  stopifnot(identical(fit$convergence_status, "converged"), isTRUE(fit$sd_report$pdHess),
            nobs(fit) == if (grouped) 353L else 355L)
  V <- vcov(fit)
  R <- vcov(fit, corr = TRUE)
  ci <- confint(fit, method = "wald", parm = "b_fix[1]")
  repeats <- confint(fit, method = "wald", parm = c("b_fix[2]", "b_fix[1]", "b_fix[2]"))
  se <- sqrt(diag(fit$sd_report$cov.fixed))
  stopifnot(all(dim(V) == c(3L, 3L)), identical(rownames(V), colnames(V)),
            identical(rownames(V), rownames(R)), identical(rownames(ci), "b_fix[1]"),
            identical(rownames(repeats), c("b_fix[1]", "b_fix[2]")),
            max(abs(sqrt(diag(V)) - se[1:3])) < 1e-12)
  write_full(as.data.frame(as.table(V), responseName = "covariance"), paste0(tag, "-vcov.csv"))
  write_full(as.data.frame(as.table(R), responseName = "correlation"), paste0(tag, "-correlation.csv"))
  write_full(data.frame(row = rownames(ci), ci, check.names = FALSE), paste0(tag, "-wald-b_fix1.csv"))
  write_full(data.frame(index = seq_along(se), parameter = names(se), standard_error = unname(se)),
             paste0(tag, "-fixed-working-se.csv"))
  skipped <- fit_at(FALSE)
  stopifnot(is.null(skipped$sd_report),
            inherits(tryCatch(vcov(skipped), error = identity), "gllvmTMB_confint_no_sdreport"),
            inherits(tryCatch(confint(skipped, method = "wald", parm = "b_fix[1]"), error = identity),
                     "gllvmTMB_confint_no_sdreport"))
  cat(tag, nobs(fit), fit$convergence_status, "
")
}
