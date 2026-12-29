library(gllvmTMB)
args <- commandArgs(TRUE)
out <- args[[1]]
label <- if ("--candidate-names" %in% args[-1L]) "response" else "trait"
terms <- reformulate(label, response = "value", intercept = FALSE)
n <- 96L
u <- (seq_len(n) - 0.5) / n
cases <- list(
  exp = list(family = exponential(), y = c(qexp(u, rate = 0.7), qexp(rev(u), rate = 1.2))),
  ztp = list(family = truncated_poisson(), y = c(rep(c(1,2,2,3,4,5), n / 6L),
                                               rep(c(1,1,1,2,3,4), n / 6L)))
)
for (name in names(cases)) {
  case <- cases[[name]]
  d <- data.frame(unit = rep(seq_len(n), 2L), trait = factor(rep(c("a","b"), each = n)),
                  value = case$y)
  names(d)[names(d) == "trait"] <- label
  model <- c(list(formula = terms, data = d, unit = "unit", family = case$family),
             setNames(list(label), label))
  fit <- do.call(gllvmTMB, model)
  invalid <- d
  invalid$value[1L] <- 0
  invalid_call <- model
  invalid_call$data <- invalid
  stopifnot(inherits(tryCatch(do.call(gllvmTMB, invalid_call), error = identity), "error"))
  stopifnot(fit$opt$convergence == 0L)
  beta <- unname(coef(fit))
  mu <- exp(beta)
  rowmean <- unname(tapply(d$value, d[[label]], mean))
  expected_mean <- if (name == "exp") mu else mu / -expm1(-mu)
  stopifnot(max(abs(expected_mean - rowmean)) < 1e-4)
  lambda <- rep(mu, each = n)
  ywide <- data.frame(unit = seq_len(n), a = case$y[seq_len(n)], b = case$y[n + seq_len(n)])
  wide_terms <- if (label == "response") responses(a, b) ~ 1 else traits(a, b) ~ 1
  wide <- gllvmTMB(wide_terms, data = ywide, unit = "unit", family = case$family)
  stopifnot(wide$opt$convergence == 0L,
            abs(as.numeric(logLik(wide)) - as.numeric(logLik(fit))) < 1e-6)
  report <- predict(fit, type = "response", re_form = ~0)
  fitted_label <- intersect(c("response", "trait"), names(report))
  stopifnot(length(fitted_label) == 1L)
  order <- match(paste(d$unit, d[[label]]), paste(report$unit, report[[fitted_label]]))
  stopifnot(length(order) == nrow(d), !anyNA(order), !anyDuplicated(order))
  write.csv(data.frame(unit = d$unit, response = d[[label]], prediction = report$est[order]),
            file.path(out, paste0(name, "-predictions.csv")), row.names = FALSE)
  ll <- if (name == "exp") sum(dexp(case$y, rate = 1 / lambda, log = TRUE)) else
    sum(dpois(case$y, lambda, log = TRUE) - log(-expm1(-lambda)))
  stopifnot(abs(as.numeric(logLik(fit)) - ll) < 1e-6)
  write.csv(d, file.path(out, paste0(name, "-data.csv")), row.names = FALSE)
  se <- sqrt(diag(vcov(fit)))
  stopifnot(length(se) == length(beta), all(is.finite(se)), all(se > 0))
  write.csv(data.frame(beta, expected_mean, rowmean, ll, se = unname(se)),
            file.path(out, paste0(name, "-metrics.csv")), row.names = FALSE)
}
