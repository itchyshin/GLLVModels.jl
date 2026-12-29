library(gllvmTMB)
args <- commandArgs(TRUE)
out <- args[[1L]]
candidate <- "--candidate-names" %in% args[-1L]
n <- 100L
u <- (seq_len(n) - 0.5) / n
unit <- rep(seq_len(n), 2L)
trait <- rep(c("a", "b"), each = n)
log_sd <- 0.58
d <- data.frame(unit, trait,
                value = c(qlnorm(u, .3, log_sd), qlnorm(rev(u), 1.1, log_sd)))
fits <- list()
for (link in c("log", "identity", "inverse")) {
  fits[[link]] <- tryCatch(gllvmTMB(value ~ 0 + trait, d, unit = "unit", trait = "trait",
                                  family = lognormal(link = link)), error = identity)
}
for (link in c("identity", "inverse")) {
  stopifnot(inherits(fits[[link]], "error"),
            grepl("only the log link", conditionMessage(fits[[link]]), fixed = TRUE))
}
fit <- fits$log
stopifnot(fit$opt$convergence == 0L)
beta <- unname(coef(fit))
sigma <- sqrt(mean((log(d$value) - rep(beta, each = n))^2))
ll <- sum(dlnorm(d$value, meanlog = rep(beta, each = n), sdlog = sigma, log = TRUE))
stopifnot(abs(as.numeric(logLik(fit)) - ll) < 1e-6)
report <- predict(fit, type = "response", re_form = ~0)
key <- match(paste(d$unit, d$trait), paste(report$unit, report$trait))
stopifnot(!anyNA(key), !anyDuplicated(key))
stopifnot(max(abs(report$est[key] - exp(rep(beta, each = n) + sigma^2 / 2))) < 1e-6)
write.csv(transform(d, prediction = report$est[key]), file.path(out, "lognormal-data.csv"), row.names = FALSE)
se <- unname(sqrt(diag(vcov(fit))))
stopifnot(length(se) == length(beta))
write.csv(data.frame(beta, sigma, ll, se), file.path(out, "lognormal-model.csv"), row.names = FALSE)
wide <- data.frame(unit = seq_len(n), a = d$value[seq_len(n)], b = d$value[n + seq_len(n)])
formula <- if (candidate) responses(a, b) ~ 1 else traits(a, b) ~ 1
wide_fit <- gllvmTMB(formula, wide, unit = "unit", family = lognormal())
stopifnot(wide_fit$opt$convergence == 0L,
          abs(as.numeric(logLik(wide_fit)) - ll) < 1e-6)


latent_counts <- c(qpois(u, 3.0), qpois(rev(u), 5.4))
limit <- rep(c(4L, 6L), each = n)
d <- data.frame(unit, trait, value = pmin(latent_counts, limit),
                censored = as.integer(latent_counts >= limit))
fit <- gllvmTMB(cbind(value, censored) ~ 0 + trait, d, unit = "unit", trait = "trait",
                family = censored_poisson())
stopifnot(fit$opt$convergence == 0L)
beta <- unname(coef(fit))
rate <- rep(exp(beta), each = n)
ll <- sum(ifelse(d$censored == 1L,
                 ppois(d$value - 1L, rate, lower.tail = FALSE, log.p = TRUE),
                 dpois(d$value, rate, log = TRUE)))
stopifnot(abs(as.numeric(logLik(fit)) - ll) < 1e-6)
write.csv(d, file.path(out, "censored-data.csv"), row.names = FALSE)
se <- unname(sqrt(diag(vcov(fit))))
stopifnot(length(se) == length(beta), sum(d$value == 0 & d$censored == 0) > 0L)
write.csv(data.frame(beta, ll, se), file.path(out, "censored-model.csv"), row.names = FALSE)

d$censored[seq(11L, nrow(d), by = 11L)] <- NA_integer_
masked <- gllvmTMB(cbind(value, censored) ~ 0 + trait, d, unit = "unit", trait = "trait",
                   family = censored_poisson(), missing = miss_control(response = "include"))
stopifnot(masked$opt$convergence == 0L, nobs(masked) == sum(!is.na(d$censored)))
write.csv(d, file.path(out, "censored-masked.csv"), row.names = FALSE)
write.csv(data.frame(beta = unname(coef(masked)), ll = as.numeric(logLik(masked))),
          file.path(out, "censored-masked-model.csv"), row.names = FALSE)

d$censored[1L] <- 2L
bad <- tryCatch(gllvmTMB(cbind(value, censored) ~ 0 + trait, d, unit = "unit", trait = "trait",
                        family = censored_poisson()), error = identity)
stopifnot(inherits(bad, "error"), grepl("strict 0/1", conditionMessage(bad), fixed = TRUE))


set.seed(60452)
n <- 160L
values <- exp(matrix(rep(c(0.3, 1.1, -0.2), each = n), n) +
              outer(rnorm(n), c(0.62, -0.44, 0.78)) + matrix(rnorm(n * 3L, sd = 0.45), n))
d <- data.frame(unit = seq_len(n), a = values[, 1], b = values[, 2], c = values[, 3])
formula <- if (candidate) {
  responses(a, b, c) ~ 1 + latent(1 | unit, d = 1, unique = FALSE)
} else {
  traits(a, b, c) ~ 1 + latent(1 | unit, d = 1, unique = FALSE)
}
fit <- gllvmTMB(formula, d, unit = "unit", family = lognormal())
stopifnot(fit$opt$convergence == 0L)
beta <- unname(coef(fit))
L <- getLoadings(fit)
sigma <- exp(unname(fit$opt$par[names(fit$opt$par) == "log_sigma_eps"]))
stopifnot(length(beta) == 3L, length(sigma) == 1L, identical(dim(L), c(3L, 1L)))
write.csv(d, file.path(out, "lognormal-latent-data.csv"), row.names = FALSE)
write.csv(data.frame(a = beta[1], b = beta[2], c = beta[3], sigma,
                     loglik = as.numeric(logLik(fit))),
          file.path(out, "lognormal-latent-model.csv"), row.names = FALSE)
write.csv(tcrossprod(L), file.path(out, "lognormal-latent-cov.csv"), row.names = FALSE)

pred <- predict(fit, type = "response")
ref_unit <- rep(d$unit, 3L)
ref_response <- rep(c("a", "b", "c"), each = n)
idx <- match(paste(ref_unit, ref_response), paste(pred$unit, pred$trait))
stopifnot(!anyNA(idx), !anyDuplicated(idx))
write.csv(data.frame(unit = ref_unit, response = ref_response, estimate = pred$est[idx]),
          file.path(out, "lognormal-latent-prediction.csv"), row.names = FALSE)
