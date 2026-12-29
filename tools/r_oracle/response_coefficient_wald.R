library(gllvmTMB)
args <- commandArgs(TRUE)
stopifnot(packageVersion("gllvmTMB") == "0.9.3")
dat <- read.csv(file.path(args[1L], "varied-basis-missing-training.csv"))
K <- as.matrix(read.csv(file.path(args[1L], "kernel.csv"), check.names = FALSE))
rownames(K) <- colnames(K)
dat$response <- factor(dat$trait, levels = colnames(K))
dat$trait <- dat$response
identifier <- if ("responses" %in% getNamespaceExports("gllvmTMB")) "response" else "trait"

fit_coefficient <- function(kind, policy, se) {
  rhs <- switch(kind,
    iid = paste0("column_coef(1 + x_var | ", identifier, ")"),
    kernel = paste0("kernel_coef(1 + x_var | ", identifier, ", K = K, rho = 0.58)"),
    slope = paste0("kernel_slope(x_var | ", identifier, ", K = K)"))
  formula <- as.formula(paste("value ~ 1 + x_var +", rhs))
  options <- list(formula = formula, data = dat, unit = "unit", silent = TRUE,
                  control = gllvmTMBcontrol(se = se),
                  missing = miss_control(response = policy))
  options[[identifier]] <- identifier
  do.call(gllvmTMB, options)
}

selectors <- list(all = NULL, numeric = c(2L, 1L, 2L),
                  terms = c("x_var", "(Intercept)", "x_var"),
                  target = c("b_fix[2]", "b_fix[1]", "b_fix[2]"))
for (kind in c("iid", "kernel", "slope")) {
  for (policy in c("drop", "include")) {
    fit <- fit_coefficient(kind, policy, TRUE)
    stopifnot(fit$fit_health$convergence_status == "converged", nobs(fit) == 267L)
    estimates <- coef(fit)
    width <- qnorm(.95) * sqrt(diag(vcov(fit)))
    for (name in names(selectors)) {
      call <- list(object = fit, level = .9, method = "wald")
      if (name != "all") call$parm <- selectors[[name]]
      result <- do.call(confint, call)
      expected <- if (name == "target") seq_along(estimates) else
        if (name == "all") seq_along(estimates) else c(2L, 1L, 2L)
      stopifnot(identical(colnames(result), c("5.0 %", "95.0 %")),
                max(abs(result[, 1L] - (estimates - width)[expected])) < 1e-9,
                max(abs(result[, 2L] - (estimates + width)[expected])) < 1e-9)
      write.table(data.frame(term = rownames(result), lower = result[, 1L],
                             upper = result[, 2L]),
                  file.path(args[2L], paste(kind, policy, paste0(name, ".tsv"), sep = "-")),
                  row.names = FALSE, quote = FALSE, sep = "\t")
    }
  }
}
skipped <- fit_coefficient("iid", "include", FALSE)
err <- tryCatch(confint(skipped, method = "wald"), error = conditionMessage)
stopifnot(is.character(err), grepl("needs standard errors", err, fixed = TRUE))
cat("Six measured fits, 24 named Wald tables and the skipped-SE refusal passed.\n")
