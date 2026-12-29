library(gllvmTMB)
stopifnot(as.character(packageVersion("gllvmTMB")) == "0.9.3")
out <- commandArgs(TRUE)[[1L]]
dat <- read.csv(file.path(out, "training.csv"))
K <- as.matrix(read.csv(file.path(out, "kernel.csv"), check.names = FALSE))
rownames(K) <- colnames(K)
dat$trait <- factor(dat$trait, levels = colnames(K))
p <- nrow(K)
response_id <- as.integer(dat$trait)
dat$x_var <- dat$x + 0.20 * sin(dat$unit * response_id)
rows_lost <- with(dat, (unit + response_id) %% 13L == 0L)
ctl <- gllvmTMBcontrol(se = FALSE)
run <- function(kind, policy, mask) {
  modified <- dat
  if (mask) modified$value[rows_lost] <- NA_real_
  formula <- if (kind == "iid") {
    value ~ 1 + x_var + column_coef(1 + x_var | trait)
  } else {
    value ~ 1 + x_var + kernel_coef(1 + x_var | trait, K = K, rho = 0.58)
  }
  fit <- gllvmTMB(formula, modified, trait = "trait", unit = "unit",
                  control = ctl, missing = miss_control(response = policy), silent = TRUE)
  result <- extract_Sigma(fit, level = "column_coef")
  C <- if (kind == "iid") diag(p) else result$K_rho
  good <- !is.na(modified$value)
  Z <- cbind(1, modified$x_var[good])
  ids <- response_id[good]
  V <- (Z %*% result$Sigma %*% t(Z)) * C[ids, ids]
  sigma <- fit$report$sigma_eps[[1L]]
  L <- chol(V + diag(sigma^2, nrow(V)))
  yw <- forwardsolve(t(L), modified$value[good])
  xw <- forwardsolve(t(L), Z)
  beta <- qr.coef(qr(xw), yw)
  direct <- -0.5 * (length(yw) * log(2 * pi) + 2 * sum(log(diag(L))) +
                   sum((yw - drop(xw %*% beta))^2))
  likelihood <- as.numeric(logLik(fit))
  stopifnot(fit$opt$convergence == 0L, abs(likelihood - direct) < 2e-6)
  cat(kind, policy, if (mask) "missing" else "complete", "nobs", nobs(fit),
      "observed", sum(good), "likelihood", likelihood, "direct error", likelihood - direct, "\n")
  fitted_values <- suppressMessages(stats::fitted(fit))
  frame <- stats::model.frame(fit)
  stopifnot(nrow(frame) == sum(good), length(fitted_values) == nrow(fit$data))
  key <- paste(kind, if (mask) policy else "complete", sep = "-")
  write.csv(data.frame(unit = fit$data$unit, response = fit$data$trait,
                       measurement = fit$data$value, fitted = fitted_values),
            file.path(out, paste0("varied-", key, "-fitted.csv")), row.names = FALSE)
  fit_observed <- !is.na(fit$data$value)
  frame_ids <- data.frame(unit = fit$data$unit[fit_observed], response = fit$data$trait[fit_observed])
  write.csv(cbind(frame_ids, stats::model.matrix(fit)),
            file.path(out, paste0("varied-", key, "-design.csv")), row.names = FALSE)
  c(loglik = likelihood, observed = sum(good), nobs = nobs(fit), sigma = sigma,
    s11 = result$Sigma[1L, 1L], s12 = result$Sigma[1L, 2L], s22 = result$Sigma[2L, 2L], retained = nrow(fit$data))
}
for (kind in c("iid", "kernel")) {
  complete <- run(kind, "drop", FALSE)
  drop <- run(kind, "drop", TRUE)
  include <- run(kind, "include", TRUE)
  stopifnot(isTRUE(all.equal(drop[c("loglik", "sigma", "s11", "s12", "s22")],
                             include[c("loglik", "sigma", "s11", "s12", "s22")], tolerance = 2e-6)))
  write.csv(rbind(complete, drop, include), file.path(out, paste0("varied-", kind, "-stats.csv")))
}
write.csv(dat, file.path(out, "varied-basis-complete-training.csv"), row.names = FALSE)
dat$value[rows_lost] <- NA_real_
write.csv(dat, file.path(out, "varied-basis-missing-training.csv"), row.names = FALSE)

wide_input <- read.csv(file.path(out, "wide-reference-interleaved", "wide.csv"))
metadata <- read.csv(file.path(out, "wide-reference-interleaved", "metadata.csv"))
for (j in seq_along(colnames(K))) {
  absent <- (wide_input$unit + j) %% 13L == 0L
  wide_input[[colnames(K)[j]]][absent] <- NA_real_
}
write.csv(wide_input, file.path(out, "varied-wide-missing.csv"), row.names = FALSE)
wide_lhs <- paste0("traits(", paste(colnames(K), collapse = ", "), ")")
wide_formula <- as.formula(paste(wide_lhs,
  "~ 0 + pathway + x:pathway + kernel_coef(1 + x | trait, K = K, rho = 0.58)"))
for (policy in c("drop", "include")) {
  fit <- gllvmTMB(wide_formula, wide_input, unit = "unit", column_data = metadata,
                  control = ctl, missing = miss_control(response = policy), silent = TRUE)
  stopifnot(fit$opt$convergence == 0L, nobs(fit) == 267L)
  write.csv(data.frame(unit = fit$data$unit, response = fit$data$trait,
                       fitted = suppressMessages(stats::fitted(fit))),
            file.path(out, paste0("varied-wide-", policy, "-fitted.csv")), row.names = FALSE)
  write.csv(data.frame(loglik = as.numeric(logLik(fit)), nobs = nobs(fit)),
            file.path(out, paste0("varied-wide-", policy, "-fit.csv")), row.names = FALSE)
}

slope_formula <- value ~ 1 + x_var + kernel_slope(x_var | trait, K = K)
for (policy in c("drop", "include")) {
  fit <- gllvmTMB(slope_formula, dat, trait = "trait", unit = "unit",
                  control = ctl, missing = miss_control(response = policy), silent = TRUE)
  covariance <- extract_Sigma(fit, level = "column_slope")
  stopifnot(fit$opt$convergence == 0L, nobs(fit) == 267L)
  write.csv(data.frame(unit = fit$data$unit, response = fit$data$trait,
                       fitted = suppressMessages(stats::fitted(fit))),
            file.path(out, paste0("varied-slope-", policy, "-fitted.csv")), row.names = FALSE)
  write.csv(data.frame(loglik = as.numeric(logLik(fit)), nobs = nobs(fit), variance = covariance$Sigma[1, 1]),
            file.path(out, paste0("varied-slope-", policy, "-fit.csv")), row.names = FALSE)
}
