library(gllvmTMB)
args <- commandArgs(TRUE)
out <- args[[1L]]
candidate <- "--candidate-names" %in% args[-1L]
family <- truncated_nbinom2()
stopifnot(identical(truncated_nbinom2(link = "log")$link, family$link))
nonlog <- truncated_nbinom2(link = "identity")
stopifnot(identical(nonlog$link, "identity"))
n <- 120L
u <- (seq_len(n) - 0.5) / n
mu <- c(2.5, 7)
dispersion <- c(1.3, 4.5)
p0 <- dnbinom(0, mu = mu, size = dispersion)
quantiles <- function(i) qnbinom(p0[i] + (1 - p0[i]) * u,
                                 mu = mu[i], size = dispersion[i])
wide <- data.frame(unit = seq_len(n), a = quantiles(1L), b = rev(quantiles(2L)))
label <- if (candidate) "response" else "trait"
d <- data.frame(unit = rep(wide$unit, 2L), response = rep(c("a", "b"), each = n),
                value = c(wide$a, wide$b))
names(d)[2L] <- label
terms <- reformulate(label, response = "value", intercept = FALSE)
fit <- do.call(gllvmTMB, c(list(formula = terms, data = d, unit = "unit", family = family),
                          setNames(list(label), label)))
wide_formula <- if (candidate) responses(a, b) ~ 1 else traits(a, b) ~ 1
wide_fit <- gllvmTMB(wide_formula, wide, unit = "unit", family = family)
wrong_link <- tryCatch(gllvmTMB(wide_formula, wide, unit = "unit", family = nonlog),
                       error = identity)
stopifnot(inherits(wrong_link, "error"),
          grepl("only the log link", conditionMessage(wrong_link), fixed = TRUE))
stopifnot(fit$opt$convergence == 0L, wide_fit$opt$convergence == 0L)
stopifnot(abs(as.numeric(logLik(fit)) - as.numeric(logLik(wide_fit))) < 1e-6)
bad <- wide
bad$a[1L] <- 0
stopifnot(inherits(tryCatch(gllvmTMB(wide_formula, bad, unit = "unit", family = family),
                           error = identity), "error"))
par <- fit$opt$par
est <- exp(unname(par[names(par) == "log_phi_truncnb2"]))
stopifnot(length(est) == 2L)
beta <- unname(coef(fit))
m <- rep(exp(beta), each = n)
r <- rep(est, each = n)
ll <- sum(dnbinom(d$value, mu = m, size = r, log = TRUE) -
          log1p(-dnbinom(0, mu = m, size = r)))
stopifnot(abs(as.numeric(logLik(fit)) - ll) < 1e-6)
pred <- predict(fit, type = "response", re_form = ~0)
result_label <- intersect(c("response", "trait"), names(pred))
stopifnot(length(result_label) == 1L)
idx <- match(paste(d$unit, d[[label]]), paste(pred$unit, pred[[result_label]]))
stopifnot(!anyNA(idx), !anyDuplicated(idx))
se <- unname(sqrt(diag(vcov(fit))))
stopifnot(length(se) == 2L, all(is.finite(se)), all(se > 0))
write.csv(data.frame(unit = d$unit, response = d[[label]], value = d$value,
                     rate = pred$est[idx], mean = m / (-expm1(-r * log1p(m / r)))),
          file.path(out, "data.csv"), row.names = FALSE)
write.csv(data.frame(beta = beta, dispersion = est, loglik = ll, se = se),
          file.path(out, "metrics.csv"), row.names = FALSE)
