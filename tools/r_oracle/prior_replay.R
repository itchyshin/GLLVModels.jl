library(gllvmTMB)

args <- commandArgs(TRUE)
out <- args[[1L]]
candidate <- "--candidate-names" %in% args[-1L]
d <- expand.grid(response = c("a", "b"), unit = seq_len(32L), stringsAsFactors = FALSE)
d$value <- ifelse(d$response == "a", 0.7, 0.1) +
  0.52 * sin(d$unit * 1.21 + (d$response == "b") * 0.63) +
  0.28 * cos(d$unit * 0.54)
d$other <- d$value - 0.08 * cos(d$unit * 0.91)
write.csv(d, file.path(out, "panel.csv"), row.names = FALSE)
if (candidate) {
  label <- "response"
} else {
  names(d)[names(d) == "response"] <- "trait"
  label <- "trait"
}
d[[label]] <- factor(d[[label]])
form <- reformulate(label, response = "value", intercept = FALSE)
new_form <- reformulate(label, response = "other", intercept = FALSE)
pk <- data.frame(
  prior = c("normal(0,0.6)", "gamma(0.8,2)"),
  class = c("fixef", "residual_sd"), dpar = c("mu", "sigma"),
  coef = c(paste0(label, "a"), "(Intercept)"), scale = c("link", "natural_sd")
)
ctrl <- gllvmTMBcontrol(priors = pk, se = FALSE, n_init = 1L)
selector <- setNames(list(label), label)
args_fit <- c(list(formula = form, data = d, unit = "unit", family = gaussian()), selector)
f <- suppressWarnings(do.call(gllvmTMB, c(args_fit, list(control = ctrl))))
ordinary <- suppressWarnings(do.call(gllvmTMB, args_fit))
stopifnot(grepl("supported for temporal latent and prior-table fits",
                conditionMessage(tryCatch(update(ordinary), error = identity)), fixed = TRUE))
changed <- d[rev(seq_len(nrow(d))), , drop = FALSE]
changed$value <- changed$value + 0.13 * sin(changed$unit * 0.76)
revised <- suppressWarnings(update(f, data = changed))
saved <- update(f, data = changed, evaluate = FALSE)
stopifnot(is.call(saved), identical(saved$control$prior_table, pk))
replayed <- suppressWarnings(eval(saved))
switched <- suppressWarnings(update(f, data = changed, formula = new_form))
same <- suppressWarnings(update(f))
result <- function(fit) {
  stopifnot(fit$opt$convergence == 0L, identical(fit$prior_table, pk),
            identical(fit$prior_table_resolved, f$prior_table_resolved))
  par <- fit$opt$par
  stopifnot(length(par[names(par) == "b_fix"]) == 2L)
  stopifnot(identical(unname(coef(fit)), unname(par[names(par) == "b_fix"])))
  unname(c(coef(fit), exp(par[["log_sigma_eps"]]),
           suppressWarnings(as.numeric(logLik(fit))),
           fit$objective_components$fixed_effect_prior_nll,
           fit$objective_components$residual_sd_prior_nll,
           fit$objective_components$optimization_nll))
}
stopifnot(isTRUE(all.equal(result(f), result(same), tolerance = 1e-10)),
          isTRUE(all.equal(result(revised), result(replayed), tolerance = 1e-10)),
          abs(result(revised)[4] - result(f)[4]) > 1e-3)
results <- as.data.frame(rbind(original = result(f), revised = result(revised),
                               switched = result(switched)))
names(results) <- c("a", "b", "sigma", "loglik", "fixed_penalty", "sd_penalty", "nll")
write.csv(results, file.path(out, "r-replay.csv"), row.names = FALSE)
se <- function(fit) {
  restored <- standard_errors(fit)
  stopifnot(isTRUE(restored$sd_report$pdHess), identical(restored$opt$par, fit$opt$par))
  fixed <- summary(restored$sd_report, "fixed")
  keep <- rownames(fixed) %in% c("b_fix", "log_sigma_eps")
  stopifnot(identical(rownames(fixed)[keep], c("b_fix", "b_fix", "log_sigma_eps")))
  unname(fixed[keep, "Std. Error"])
}
write.csv(as.data.frame(rbind(se(f), se(revised), se(switched))),
          file.path(out, "r-prior-se.csv"), row.names = FALSE)

cat("R Gaussian prior-table replay and ordinary-fit refusal passed\n")
