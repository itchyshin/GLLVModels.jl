library(gllvmTMB)
stopifnot(as.character(packageVersion("gllvmTMB")) == "0.9.3")
args <- commandArgs(TRUE)
out <- args[[1L]]
fixtures <- args[[2L]]
verb <- if ("--responses" %in% args) "responses" else "traits"
refuses <- function(expr) stopifnot(inherits(tryCatch(force(expr), error = identity), "error"))

record <- function(tag, path, rank, family, kind, tier = "gh") {
  data <- read.csv(file.path(fixtures, path), na.strings = "missing")
  fields <- names(data)[-1L]
  if (kind == "binomial") {
    p <- length(fields) / 2L
    fields <- sprintf("r%d = cbind(s%d, f%d)", seq_len(p), seq_len(p), seq_len(p))
  }
  formula <- as.formula(sprintf("%s(%s) ~ 1 + latent(1 | unit, d = %d, unique = FALSE)",
                                verb, paste(fields, collapse = ", "), rank))
  ctrl <- gllvmTMBcontrol(integration = "va", se = FALSE, va_eval_method = tier, warn_runaway = FALSE)
  fit <- gllvmTMB(formula, data, unit = "unit", family = family, control = ctrl,
                  missing = miss_control(response = "include"), silent = TRUE)
  stopifnot(inherits(fit, "gllvmTMB_va"), fit$status == "healthy")
  covariance <- vcov(fit)
  interval90 <- confint(fit, level = .9)
  interval95 <- confint(fit)
  selected <- confint(fit, parm = c(3, 1, 3), level = .9)
  named <- confint(fit, parm = rownames(covariance)[c(3, 1, 3)], level = .9)
  stopifnot(identical(as.vector(selected), as.vector(interval90[c(3,1,3), ])),
            identical(named, selected))
  for (result in list(covariance, interval90, interval95)) {
    stopifnot(attr(result, "route") == "va_wald_profile_schur",
              identical(attr(result, "calibrated"), FALSE),
              attr(result, "uncertainty_basis") == "VA-Wald profiled Schur information")
  }
  if (tag == "gaussian-one") {
    refuses(confint(fit, parm = 0)); refuses(confint(fit, parm = "no-such-beta"))
    refuses(confint(fit, level = 0)); refuses(confint(fit, level = 1))
  }
  if (tier == "jj") refuses(getLV(fit, se = TRUE))
  exports <- list(data = data, covariance = data.frame(term = rownames(covariance), covariance, check.names = FALSE),
                  interval90 = data.frame(term = rownames(interval90), interval90, check.names = FALSE),
                  interval95 = data.frame(term = rownames(interval95), interval95, check.names = FALSE))
  for (name in names(exports)) {
    write.csv(exports[[name]], file.path(out, paste0("va-wald-", tag, "-", name, ".csv")),
              row.names = FALSE, na = "missing")
  }
  cat(tag, "profiled beta count", nrow(covariance), "eval method", tier, "
")
}
record("gaussian-one", "va-gaussian-fit-one-data.csv", 1, gaussian(), "gaussian")
record("gaussian-two", "va-gaussian-fit-two-data.csv", 2, gaussian(), "gaussian")
record("gaussian-masked", "va-gaussian-fit-masked-data.csv", 2, gaussian(), "gaussian")
record("lognormal-masked", "va-gaussian-fit-log-masked-data.csv", 2, lognormal(), "lognormal")
record("poisson-complete", "va-poisson-fit-complete-data.csv", 1, poisson(), "poisson")
record("poisson-two", "va-poisson-fit-two-data.csv", 2, poisson(), "poisson")
record("poisson-masked", "va-poisson-fit-masked-data.csv", 1, poisson(), "poisson")
record("binomial-probit", "va-binomial-links-paired/va-binomial-links-fit-1-probit-data.csv",
       1, binomial(link = "probit"), "binomial")
record("binomial-cloglog", "va-binomial-links-paired/va-binomial-links-fit-2-cloglog-data.csv",
       2, binomial(link = "cloglog"), "binomial")
record("binomial-logit", "va-binomial-links-paired/va-binomial-links-fit-1-logit-data.csv",
       1, binomial(), "binomial")
record("binomial-jj", "va-binomial-links-paired/va-binomial-links-fit-1-logit-data.csv",
       1, binomial(), "binomial", "jj")
