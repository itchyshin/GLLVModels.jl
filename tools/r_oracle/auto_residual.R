library(gllvmTMB)
args <- commandArgs(TRUE)
out <- args[[1L]]
candidate <- "--candidate-names" %in% args
selector <- if (candidate) list(response = "response") else list(trait = "response")
options(digits = 17L)

fit_panel <- function(data, formula, family, ...) {
  fit <- do.call(gllvmTMB, c(list(formula = formula, data = data, unit = "unit",
    family = family, control = gllvmTMBcontrol(se = FALSE, n_init = 1L),
    silent = TRUE, ...), selector))
  stopifnot(fit$opt$convergence == 0L)
  fit
}

report_ok <- function(fit) {
  report <- withCallingHandlers(withVisible(check_auto_residual(fit)),
    warning = function(w) stop(conditionMessage(w)),
    message = function(m) stop(conditionMessage(m)))
  stopifnot(!report$visible,
            identical(report$value, list(status = "ok", messages = character())))
  report$value$status
}

write_data <- function(data, name) {
  write.table(data, file.path(out, paste0(name, ".tsv")),
    sep = "\t", quote = FALSE, row.names = FALSE)
}

set.seed(17920L)
n <- 160L
z <- rnorm(n)
means <- c(-0.25, 0.15, 0.30)
loadings <- c(0.92, 0.78, -0.62)
cuts <- list(c(0, 0.8, 1.5), c(0, 1.1), c(0, 0.9, 1.9))
y <- sapply(seq_along(means), function(r) {
  findInterval(means[r] + loadings[r] * z + rnorm(n), cuts[[r]]) + 1L
})
panel <- data.frame(unit = rep(seq_len(n), each = 3L),
  response = factor(rep(c("a", "b", "c"), n)), value = c(t(y)))
formula <- value ~ 0 + response + latent(0 + response | unit, d = 1, unique = FALSE)
probit <- report_ok(fit_panel(panel, formula, ordinal_probit()))
logit <- report_ok(fit_panel(panel, formula, ordinal_logit()))
write_data(panel, "ordinal")

set.seed(1227L)
n <- 80L
z <- rnorm(n)
y <- cbind(rnorm(n, 0.4 + 0.6 * z, 0.5), rpois(n, exp(0.6 - 0.25 * z)),
           rbinom(n, 1, plogis(-0.3 + 0.7 * z)))
mixed <- data.frame(unit = rep(seq_len(n), each = 3L),
  response = factor(rep(c("a", "b", "c"), n)), value = c(t(y)),
  family = rep(c("g", "p", "b"), n))
families <- list(g = gaussian(), p = poisson(), b = binomial())
attr(families, "family_var") <- "family"
between <- report_ok(fit_panel(mixed, formula, families))
write_data(mixed, "between-responses")

make_sources <- function(detection) {
  set.seed(7L)
  units <- paste0("c", seq_len(30L))
  env <- as.numeric(scale(runif(length(units))))
  sources <- c("gbif", "literature", "survey")
  do.call(rbind, lapply(sources, function(source) {
    data <- expand.grid(unit = units, response = c("sp1", "sp2"))
    data$env <- env[match(data$unit, units)]
    data$isdm_source <- source
    observed_detection <- detection && source == "survey"
    support <- if (observed_detection) 0.9 else 1.5
    eta <- c(-0.1, 0.2)[data$response] + c(0.4, -0.3)[data$response] * data$env
    data$value <- if (observed_detection) {
      rbinom(nrow(data), 1L, -expm1(-support * exp(eta)))
    } else {
      rpois(nrow(data), support * exp(eta))
    }
    data$log_support <- log(support)
    data
  }))
}

source_formula <- value ~ 0 + response + response:env + response:source +
  offset(log_support) + latent(0 + response | unit, d = 1, unique = FALSE)
fit_source <- function(data, family) {
  data$source <- factor(data$isdm_source, levels = c("gbif", "literature", "survey"))
  fit_panel(data, source_formula, family)
}
source_mixed <- make_sources(TRUE)
f <- fit_source(source_mixed,
  isdm_sources(gbif = poisson(), literature = poisson(), survey = binomial("cloglog")))
err <- tryCatch(check_auto_residual(f), error = identity)
stopifnot(inherits(err, "gllvmTMB_auto_residual_incoherent"))
msg <- conditionMessage(err)
for (fragment in c("sp1", "sp2", "poisson, binomial", 'link_residual = "none"')) {
  stopifnot(grepl(fragment, msg, fixed = TRUE))
}
write_data(source_mixed, "within-responses")

source_count <- make_sources(FALSE)
count <- report_ok(fit_source(source_count,
  isdm_sources(gbif = poisson(), literature = poisson(), survey = poisson())))
write_data(source_count, "all-count-sources")

nonfit <- tryCatch(check_auto_residual(list()), error = identity)
stopifnot(inherits(nonfit, "error"))
write_data(data.frame(case = c("probit", "logit", "between", "within", "count", "nonfit"),
  status = c(probit, logit, between, "refused", count, "refused")), "verdicts")
