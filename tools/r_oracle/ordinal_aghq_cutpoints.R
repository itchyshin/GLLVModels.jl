library(gllvmTMB)
args <- commandArgs(TRUE)
runtime <- normalizePath(args[[1L]])
out <- normalizePath(args[[2L]])
stopifnot(identical(normalizePath(find.package("gllvmTMB")),
                    normalizePath(file.path(runtime, "R-4.5/gllvmTMB"))))
fixture <- file.path(runtime, "saved-se/ordinal-latent/final-pin")
data <- read.csv(file.path(fixture, "complete-data.csv"))
stopifnot(identical(names(data), c("unit", "trait", "value")), nrow(data) == 480L)
data$trait <- factor(data$trait, levels = c("a", "b", "c"))
formula <- value ~ 0 + trait + latent(0 + trait | unit, d = 1, unique = FALSE)
keys <- data.frame(trait = c("a", "a", "b", "c", "c"),
                   cutpoint_index = c(2L, 3L, 2L, 2L, 3L),
                   cutpoint_label = c("cutpoint_2", "cutpoint_3", "cutpoint_2",
                                      "cutpoint_2", "cutpoint_3"))

fit_at <- function(nodes) {
  set.seed(17920L)
  warnings <- character()
  fit <- tryCatch(withCallingHandlers(gllvmTMB(
    formula, data, unit = "unit", trait = "trait", family = ordinal_probit(),
    missing = miss_control(response = "include"),
    control = gllvmTMBcontrol(aghq = if (nodes == 0L) FALSE else nodes,
                              aghq_ridge = Inf, n_init = 1L, se = nodes == 0L)
  ), warning = function(w) {
    warnings <<- c(warnings, class(w)[1L])
    invokeRestart("muffleWarning")
  }), error = identity)
  list(fit = fit, warnings = warnings)
}

write_full <- function(report, name) {
  txt <- lapply(report, function(x) {
    if (is.double(x)) ifelse(is.na(x), NA_character_, sprintf("%.17g", x)) else x
  })
  write.csv(as.data.frame(txt, check.names = FALSE), file.path(out, name), row.names = FALSE)
}

clean <- function(x) gsub("[\r\n\t]+", " ", x)
report_at <- function(fit, nodes) {
  report <- extract_cutpoints(fit, quiet = TRUE)
  stopifnot(identical(report[names(keys)], keys), all(is.finite(report$tau_estimate)))
  stopifnot(identical(report$tau_estimate, as.numeric(fit$report$ordinal_cutpoints)))
  stopifnot(if (nodes == 0L) all(is.finite(report$tau_se)) else all(is.na(report$tau_se)))
  # Rebuild free thresholds from the fitted log increments and the fixed zero.
  log_spacing <- unname(fit$opt$par[names(fit$opt$par) == "ordinal_log_increments"])
  stopifnot(length(log_spacing) == 5L)
  reconstructed <- unlist(lapply(split(log_spacing, keys$trait), function(x) cumsum(exp(x))),
                         use.names = FALSE)
  stopifnot(max(abs(report$tau_estimate - reconstructed)) < 1e-12)
  write_full(report, sprintf("R-k%s.csv", nodes))
  report
}

baseline <- fit_at(0L)$fit
stopifnot(!inherits(baseline, "error"), !isTRUE(baseline$aghq$used),
          baseline$opt$convergence == 0L, nobs(baseline) == 480L)
laplace <- report_at(baseline, 0L)
archived <- read.csv(file.path(fixture, "complete-cutpoints.csv"))
stopifnot(identical(laplace[names(keys)], archived[names(keys)]),
          max(abs(laplace$tau_estimate - archived$tau_estimate)) < 3e-4,
          max(abs(laplace$tau_se - archived$tau_se)) < 3e-4)

status <- lapply(c(0L, 3L, 5L), function(nodes) {
  probe <- if (nodes == 0L) list(fit = baseline, warnings = character()) else fit_at(nodes)
  fit <- probe$fit
  warning_classes <- paste(c("-", probe$warnings), collapse = "|")
  if (inherits(fit, "error")) {
    stopifnot(nodes > 0L, any(grepl("aghq", class(fit), ignore.case = TRUE)) ||
                grepl("aghq|quadrature", conditionMessage(fit), ignore.case = TRUE))
    return(data.frame(requested = nodes, actual = "error", actual_nodes = NA_integer_,
      converged = FALSE, nobs = NA_integer_, loglik = NA_real_, warnings = warning_classes,
      detail = paste(class(fit)[1L], clean(conditionMessage(fit)))))
  }
  actual <- if (isTRUE(fit$aghq$used)) "aghq" else "laplace"
  if (actual == "aghq") {
    stopifnot(identical(fit$aghq$k, nodes), identical(fit$aghq$blocks, "z_B"),
              !isTRUE(fit$aghq$nested_poisson), !isTRUE(fit$aghq$penalised))
  }
  if (nodes > 0L) {
    reported <- report_at(fit, nodes)
    if (actual == "laplace") {
      stopifnot(grepl("laplace|failed|ineligible", fit$aghq$reason, ignore.case = TRUE),
                max(abs(reported$tau_estimate - laplace$tau_estimate)) < 3e-4)
    }
  }
  stopifnot(nobs(fit) == 480L)
  data.frame(requested = nodes, actual = actual, actual_nodes = if (actual == "aghq") nodes else 1L,
             converged = if (actual == "aghq") isTRUE(fit$aghq$converged) else fit$opt$convergence == 0L,
             nobs = nobs(fit), loglik = as.numeric(logLik(fit)), warnings = warning_classes,
             detail = clean(fit$aghq$reason))
})
status <- do.call(rbind, status)
write_full(status, "R-status.csv")
print(status, row.names = FALSE)
