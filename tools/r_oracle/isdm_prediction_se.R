library(gllvmTMB)
args <- commandArgs(TRUE)
data <- read.delim(args[[1L]])
out <- args[[2L]]
selector <- if ("--candidate-names" %in% args) list(response = "response") else list(trait = "response")
families <- isdm_sources(
  literature = isdm_source(poisson(), observation = ~ 1 + obs),
  survey = binomial("cloglog"),
  gbif = isdm_source(poisson(), observation = ~ 1 + obs)
)
f0 <- value ~ 0 + response + response:env + offset(log_support)
f1 <- update(f0, . ~ . + latent(0 + response | unit, d = 1, unique = FALSE))

fit_source <- function(formula, data, se = TRUE) {
  do.call(gllvmTMB, c(list(formula = formula, data = data, unit = "unit",
    family = families, control = gllvmTMBcontrol(se = se, n_init = 1L), silent = TRUE),
    selector))
}

write_data <- function(data, file) {
  write.table(data, file.path(out, file), sep = "\t", row.names = FALSE, quote = FALSE)
}

write_case <- function(name, fit, data) {
  stopifnot(fit$opt$convergence == 0L, isTRUE(fit$sd_report$pdHess))
  block <- names(fit$sd_report$par.fixed) == "b_fix"
  V <- fit$sd_report$cov.fixed[block, block, drop = FALSE]
  X <- fit$X_fix
  link <- predict(fit, se.fit = TRUE)
  fixed <- predict(fit, re_form = ~0, se.fit = TRUE)
  response <- predict(fit, type = "response", se.fit = TRUE)
  fixed_response <- predict(fit, type = "response", re_form = ~0, se.fit = TRUE)
  expected <- sqrt(rowSums((X %*% V) * X))
  derivative <- function(eta) {
    ifelse(data$isdm_source == "survey", exp(eta - exp(eta)), exp(eta))
  }
  stopifnot(length(expected) == nrow(data), all(is.finite(expected)),
    identical(link$se.fit, fixed$se.fit),
    max(abs(link$se.fit - expected)) < 1e-12,
    max(abs(response$se.fit - expected * derivative(link$est))) < 1e-12,
    max(abs(fixed_response$se.fit - expected * derivative(fixed$est))) < 1e-12)
  public_vcov <- vcov(fit)
  public_corr <- vcov(fit, corr = TRUE)
  stopifnot(identical(fit$X_fix_names, colnames(public_vcov)),
            identical(rownames(public_vcov), colnames(public_vcov)),
            max(abs(public_vcov - V)) < 1e-14,
            max(abs(public_corr - cov2cor(V))) < 1e-14)
  write_data(public_vcov, paste0(name, "-fixed-covariance.tsv"))
  write_data(public_corr, paste0(name, "-fixed-correlation.tsv"))
  write_data(data.frame(row = data$row, unit = data$unit, label = data$response,
    source = data$isdm_source, link = link$est, fixed_link = fixed$est,
    se_link = link$se.fit, se_response = response$se.fit,
    se_fixed_response = fixed_response$se.fit), paste0(name, "-predictions.tsv"))
}

grouped <- fit_source(f1, data)
write_case("rank-one", grouped, data)
write_case("rank-zero", fit_source(f0, data), data)

dropped <- data
dropped$value[c(3L, 78L, 142L)] <- NA_real_
write_case("drop", fit_source(f1, dropped), dropped[!is.na(dropped$value), ])

missing_cov <- tryCatch(predict(fit_source(f0, data, se = FALSE), se.fit = TRUE),
                        error = identity)
fresh_rows <- tryCatch(predict(grouped, newdata = data[1L, ], se.fit = TRUE),
                       error = identity)
stopifnot(inherits(missing_cov, "gllvmTMB_predict_se_no_sdreport"),
          inherits(fresh_rows, "gllvmTMB_predict_se_newdata_unsupported"))
# Exercise the R reporting branch independently of the fitted Hessian.
invalid <- grouped
invalid$sd_report$pdHess <- FALSE
reported <- character()
unavailable <- withCallingHandlers(predict(invalid, se.fit = TRUE),
  warning = function(w) {
    reported <<- c(reported, conditionMessage(w))
    invokeRestart("muffleWarning")
  })
stopifnot(all(is.na(unavailable$se.fit)), length(reported) == 1L,
          grepl("not positive-definite", reported, fixed = TRUE))
cat("Pinned R rank zero, rank one, dropped rows and uncertainty refusals passed.\n")
