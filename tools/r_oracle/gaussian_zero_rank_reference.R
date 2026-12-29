library(gllvmTMB)
args <- commandArgs(TRUE)
wide <- read.csv(args[[1L]])
out <- args[[2L]]
candidate <- "--candidate-names" %in% args[-(1L:2L)]
label <- if (candidate) "response" else "trait"
n <- nrow(wide)
base <- data.frame(
  unit = rep(wide$id, 3L),
  response = rep(c("a", "b", "c"), each = n),
  value = c(wide$a, wide$b, wide$c),
  x = rep(sin(wide$id / 5), 3L)
)
names(base)[2L] <- label

for (case in c("intercepts", "shared-slope", "masked-slope")) {
  data <- base
  if (case == "masked-slope") {
    data$value[data$unit %% 6L == 0L & data[[label]] != "b"] <- NA_real_
  }
  terms <- if (case == "intercepts") label else c(label, "x")
  form <- reformulate(terms, response = "value", intercept = FALSE)
  fit <- do.call(gllvmTMB, c(list(formula = form, data = data, unit = "unit", family = gaussian(),
                                 missing = miss_control(response = "include")),
                            setNames(list(label), label)))
  measured <- !is.na(data$value)
  x <- model.matrix(form, data[measured, , drop = FALSE])
  y <- data$value[measured]
  ls <- lm.fit(x, y)
  sigma <- sqrt(mean(ls$residuals^2))
  ll <- sum(dnorm(ls$residuals, mean = 0, sd = sigma, log = TRUE))
  param <- as.numeric(coef(fit))
  se <- unname(sqrt(diag(vcov(fit))))
  expected_se <- sigma * sqrt(diag(solve(crossprod(x))))
  stopifnot(fit$opt$convergence == 0L, nobs(fit) == length(y),
            max(abs(param - ls$coefficients)) < 1e-4,
            abs(as.numeric(logLik(fit)) - ll) < 1e-6,
            max(abs(se - expected_se)) < 1e-4)
  se_name <- names(coef(fit))
  canon <- function(name) sub(paste0("^", label), "response", name)
  pred <- predict(fit, type = "response", re_form = ~0)
  response_col <- intersect(c("trait", "response"), names(pred))
  stopifnot(length(response_col) == 1L)
  row <- match(paste(data$unit[measured], data[[label]][measured]),
               paste(pred$unit, pred[[response_col]]))
  stopifnot(!anyNA(row), !anyDuplicated(row),
            max(abs(pred$est[row] - drop(x %*% param))) < 1e-10)
  write.csv(data.frame(unit = data$unit[measured], response = data[[label]][measured],
                       estimate = pred$est[row]),
            file.path(out, paste0(case, "-prediction.csv")), row.names = FALSE)
  write.csv(data.frame(unit = data$unit, response = data[[label]], value = data$value, x = data$x),
            file.path(out, paste0(case, "-data.csv")), row.names = FALSE)
  write.csv(data.frame(term = canon(se_name), estimate = param, se = se, sigma = sigma,
                       loglik = as.numeric(logLik(fit)), nobs = length(y)),
            file.path(out, paste0(case, "-metrics.csv")), row.names = FALSE)
}

small <- if (candidate) responses(a, b, c) ~ 1 else traits(a, b, c) ~ 1
large <- if (candidate) {
  responses(a, b, c) ~ 1 + latent(1 | id, d = 1, unique = FALSE)
} else {
  traits(a, b, c) ~ 1 + latent(1 | id, d = 1, unique = FALSE)
}
zero <- gllvmTMB(small, wide, unit = "id", family = gaussian())
one <- gllvmTMB(large, wide, unit = "id", family = gaussian())
comparison <- anova(zero, one)
stopifnot(comparison$test[2L] == "refused", is.na(comparison$p.value[2L]))
write.csv(data.frame(LRT = comparison$LRT[2L]),
          file.path(out, "anova-first-latent.csv"), row.names = FALSE)
interval <- confint(zero, parm = "b_fix[1]", method = "profile")
stopifnot(identical(dim(interval), c(1L, 2L)), all(is.finite(interval)))
write.csv(data.frame(lower = interval[1L, 1L], upper = interval[1L, 2L]),
          file.path(out, "intercept-profile.csv"), row.names = FALSE)
