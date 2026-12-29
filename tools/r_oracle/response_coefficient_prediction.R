library(gllvmTMB)
stopifnot(as.character(packageVersion("gllvmTMB")) == "0.9.3")
out <- commandArgs(TRUE)[[1L]]
dat <- read.csv(file.path(out, "varied-basis-missing-training.csv"))
K <- as.matrix(read.csv(file.path(out, "kernel.csv"), check.names = FALSE))
rownames(K) <- colnames(K)
dat$trait <- factor(dat$trait, levels = colnames(K))
fresh <- data.frame(unit = c(3L, 22L, 3L, 45L, 47L), trait = c("r03", "r01", "r02", "r03", "r01"),
                    x_var = c(-0.7, 0.1, NA, 1.3, 0.1))
control <- gllvmTMBcontrol(se = FALSE)
capture <- function(name, expression) {
  warnings <- character()
  value <- withCallingHandlers(suppressMessages(expression),
    warning = function(w) {
      warnings <<- c(warnings, conditionMessage(w))
      invokeRestart("muffleWarning")
    })
  write.csv(value, file.path(out, paste0("coef-predict-", name, ".csv")), row.names = FALSE)
  writeLines(warnings, file.path(out, paste0("coef-predict-", name, "-warnings.txt")))
  value
}

for (kind in c("iid", "kernel", "slope")) {
  formula <- switch(kind,
    iid = value ~ 1 + x_var + column_coef(1 + x_var | trait),
    kernel = value ~ 1 + x_var + kernel_coef(1 + x_var | trait, K = K, rho = 0.58),
    slope = value ~ 1 + x_var + kernel_slope(x_var | trait, K = K))
  for (policy in c("drop", "include")) {
    key <- paste(kind, policy, sep = "-")
    fit <- gllvmTMB(formula, dat, trait = "trait", unit = "unit",
                    missing = miss_control(response = policy), control = control, silent = TRUE)
    conditional <- capture(paste0(key, "-training"), predict(fit))
    fixed <- capture(paste0(key, "-training-fixed"), predict(fit, re_form = ~0))
    stopifnot(identical(names(conditional), c("unit", "trait", "est")),
              nrow(conditional) == if (policy == "include") 288L else 267L,
              max(abs(conditional$est - fixed$est)) > 0.1,
              isTRUE(all.equal(conditional$est, stats::fitted(fit))))
    fresh_default <- capture(paste0(key, "-fresh"), predict(fit, newdata = fresh))
    fresh_fixed <- capture(paste0(key, "-fresh-fixed"), predict(fit, newdata = fresh, re_form = ~0))
    stopifnot(identical(fresh_default, fresh_fixed), identical(which(is.na(fresh_fixed$est)), 3L))
    fallback <- readLines(file.path(out, paste0("coef-predict-", key, "-fresh-warnings.txt")))
    stopifnot(any(grepl("cannot re-add every active random-effect tier", fallback)))
    se_failure <- tryCatch(predict(fit, se.fit = TRUE), error = identity)
    stopifnot(inherits(se_failure, "error"), grepl("requires the fit", conditionMessage(se_failure)))

    fit_se <- gllvmTMB(formula, dat, trait = "trait", unit = "unit",
                      missing = miss_control(response = policy),
                      control = gllvmTMBcontrol(se = TRUE), silent = TRUE)
    fixed_se <- capture(paste0(key, "-training-fixed-se"), predict(fit_se, re_form = ~0, se.fit = TRUE))
    conditional_se <- capture(paste0(key, "-training-se"), predict(fit_se, type = "response", se.fit = TRUE))
    idx <- which(names(fit_se$sd_report$par.fixed) == "b_fix")
    covariance <- fit_se$sd_report$cov.fixed[idx, idx, drop = FALSE]
    X <- fit_se$X_fix
    manual <- sqrt(rowSums((X %*% covariance) * X))
    fresh_se <- tryCatch(predict(fit_se, newdata = fresh, se.fit = TRUE), error = identity)
    stopifnot(isTRUE(fit_se$sd_report$pdHess), identical(names(fixed_se), c("unit", "trait", "est", "se.fit")),
              identical(fixed_se[["se.fit"]], conditional_se[["se.fit"]]),
              all(is.finite(manual)), max(abs(manual - fixed_se[["se.fit"]])) < 1e-12,
              inherits(fresh_se, "gllvmTMB_predict_se_newdata_unsupported"))
    if (kind == "iid" && policy == "include") {
      fit_se$sd_report$pdHess <- FALSE
      unavailable <- suppressWarnings(predict(fit_se, se.fit = TRUE, type = "response"))
      stopifnot(all(is.na(unavailable[["se.fit"]])),
                identical(unavailable$est, conditional_se$est))
    }
  }
}
write.csv(fresh, file.path(out, "coef-predict-newdata.csv"), row.names = FALSE)

wide <- read.csv(file.path(out, "wide-reference-interleaved", "wide.csv"))
metadata <- read.csv(file.path(out, "wide-reference-interleaved", "metadata.csv"))
wide_lhs <- paste0("traits(", paste(metadata$trait, collapse = ", "), ")")
wide_formula <- as.formula(paste(wide_lhs, "~ 0 + pathway + x:pathway + column_coef(1 + x | trait)"))
wide_fit <- gllvmTMB(wide_formula, wide, unit = "unit", column_data = metadata,
                    control = control, silent = TRUE)
metadata_fresh <- data.frame(unit = c(3L, 18L, 19L), trait = c("r02", "r05", "r08"),
                             x = c(-0.3, 0.6, NA), pathway = "C4")
capture("wide-pathway-fresh", predict(wide_fit, newdata = metadata_fresh, re_form = ~0))
write.csv(metadata_fresh, file.path(out, "coef-predict-newdata-pathway.csv"), row.names = FALSE)

factor_fit <- gllvmTMB(value ~ 1 + pathway + x:pathway + column_coef(1 + x | trait),
                      read.csv(file.path(out, "training.csv")), trait = "trait", unit = "unit",
                      column_data = metadata, control = control, silent = TRUE)
capture("long-factor-fresh", predict(factor_fit, newdata = metadata_fresh, re_form = ~0))

failure <- function(expression, message) {
  err <- tryCatch(expression, error = identity)
  stopifnot(inherits(err, "error"), grepl(message, conditionMessage(err), fixed = TRUE))
}
failure(predict(wide_fit, newdata = metadata_fresh[c("unit", "x", "pathway")], re_form = ~0),
        "must be in long format")
failure(predict(wide_fit, newdata = metadata_fresh[c("unit", "trait", "x")], re_form = ~0),
        "pathway")
failure(predict(wide_fit, newdata = transform(metadata_fresh, pathway = "new"), re_form = ~0),
        "unseen level")
