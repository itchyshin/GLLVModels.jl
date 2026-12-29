library(gllvmTMB)
args <- commandArgs(TRUE)
out <- args[[1L]]
preferred <- identical(args[[2L]], "preferred")
dir.create(out, recursive = TRUE, showWarnings = FALSE)

unit <- sprintf("u%02d", 1:24)
x <- cos((1:24) / 5)
a <- 1 + sin(1:24)
b <- 2 + cos(1:24)
a[c(2L, 23L)] <- NA_real_
b[c(3L, 23L)] <- NA_real_
wide <- data.frame(unit, a, b)
long <- rbind(data.frame(unit, response = "a", value = a + 0.8*x, x),
              data.frame(unit, response = "b", value = b + 0.8*x, x))
long <- long[c(seq(48L,2L,-2L), seq(1L,47L,2L)), ]
options(digits = 17)
write.csv(wide, file.path(out, "wide-data.csv"), row.names = FALSE)
write.csv(long, file.path(out, "long-data.csv"), row.names = FALSE)
for (layout in c("wide", "long")) {
  for (policy in c("include", "drop")) {
    missing_policy <- miss_control(response = policy)
    control <- gllvmTMBcontrol(optimizer = "optim", optArgs = list(method = "BFGS",
                                  control = list(reltol = 1e-14, maxit = 1000)))
    if (layout == "wide") {
      fm <- if (preferred) responses(a,b) ~ 1 else traits(a,b) ~ 1
      fit <- gllvmTMB(fm, wide, unit = "unit", family = gaussian(), missing = missing_policy, control = control)
    } else if (preferred) {
      fit <- gllvmTMB(value ~ 0 + response + x, long, response = "response",
                      unit = "unit", family = gaussian(), missing = missing_policy, control = control)
    } else {
      fit <- gllvmTMB(value ~ 0 + response + x, long, trait = "response",
                      unit = "unit", family = gaussian(), missing = missing_policy, control = control)
    }
    stopifnot(identical(fit$convergence_status, "converged"))
    a <- predict_missing(fit, se = TRUE)
    b <- predict_missing(fit, type = "response")
    stopifnot(identical(a$est, b$est), nobs(fit) == 44L)
    if (policy == "include") {
      if (layout == "wide") {
        y <- c(wide$a, wide$b)
        X <- model.matrix(~ 0 + response, list(response = rep(c("a","b"), each = nrow(wide))))
        missed <- cbind(a$original_row, match(a$trait, c("a", "b")))
        grid <- missed[, 1L] + (missed[, 2L] - 1L) * nrow(wide)
      } else {
        y <- long$value
        X <- model.matrix(~ 0 + response + x, long)
        grid <- a$original_row
      }
      measured <- !is.na(y)
      design <- X[measured, , drop = FALSE]
      beta <- qr.solve(design, y[measured])
      variance <- mean((y[measured] - design %*% beta)^2)
      rows <- X[grid, , drop = FALSE]
      mean_se <- sqrt(rowSums((rows %*% solve(crossprod(design))) * rows) * variance)
      stopifnot(max(abs(a$est - drop(rows %*% beta))) < 2e-7,
                max(abs(a$se_confidence - mean_se)) < 2e-7,
                max(abs(a$se_prediction - sqrt(mean_se^2 + variance))) < 2e-7)
    }
    id <- paste(layout, policy, sep = "-")
    write.csv(a, file.path(out, paste0(id, ".csv")), row.names = FALSE)
    write.csv(data.frame(loglik = as.numeric(logLik(fit)), nobs = nobs(fit)),
              file.path(out, paste0(id, "-fit.csv")), row.names = FALSE)
  }
}
