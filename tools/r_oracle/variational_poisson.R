library(gllvmTMB)
stopifnot(as.character(packageVersion("gllvmTMB")) == "0.9.3")
args <- commandArgs(TRUE)
out <- args[[1L]]
wide_verb <- if ("--responses" %in% args) "responses" else "traits"
ctrl <- gllvmTMBcontrol(integration = "va", se = FALSE, warn_runaway = FALSE)
include <- miss_control(response = "include")
write_fixture <- function(value, tag, key) {
  write.csv(value, file.path(out, paste0("va-poisson-fit-", tag, "-", key, ".csv")),
            row.names = FALSE, na = "missing")
}
make_wide <- function(counts) {
  labels <- paste0("r", seq_len(nrow(counts)))
  data.frame(unit = sprintf("u%03d", seq_len(ncol(counts))),
             setNames(as.data.frame(t(counts)), labels))
}
fit <- function(data, rank, ...) {
  labels <- names(data)[-1L]
  model <- sprintf("%s(%s) ~ 1 + latent(1 | unit, d = %d, unique = FALSE)",
                   wide_verb, paste(labels, collapse = ", "), rank)
  gllvmTMB(as.formula(model), data, unit = "unit", family = poisson(),
           control = ctrl, silent = TRUE, ...)
}
record <- function(model, data, tag) {
  stopifnot(inherits(model, "gllvmTMB_va"), model$status == "healthy",
            model$eval_method == "gh")
  ord <- extract_ordination(model)
  post <- getLV(model, se = TRUE)
  stopifnot(identical(ord$scores, post$scores), !attr(post$se, "calibrated"),
            identical(extract_latent_scores(model), ord$scores),
            identical(getLoadings(model), ord$loadings),
            is.null(extract_latent_scores(model, level = "unit_obs")))
  for (method in list(logLik, predict, weights)) {
    err <- tryCatch(method(model), error = identity)
    stopifnot(inherits(err, "error"), grepl("not defined", conditionMessage(err), fixed = TRUE))
  }
  summary <- summary(model)
  write_fixture(data, tag, "data")
  write_fixture(summary$estimates, tag, "parameters")
  write_fixture(data.frame(positions = nobs(model), elbo = summary$header$elbo), tag, "objective")
  write_fixture(data.frame(unit = ord$row_id, ord$scores, sd = post$se), tag, "scores")
  write_fixture(data.frame(response = rownames(ord$loadings), ord$loadings), tag, "loadings")
}
refusal <- function(value, phrase) {
  err <- tryCatch(force(value), error = identity)
  stopifnot(inherits(err, "error"), grepl(phrase, conditionMessage(err), fixed = TRUE))
}

set.seed(290172L)
n <- 130L
p <- 5L
eta <- outer(c(0.52, -0.48, 0.63, 0.35, -0.38), rnorm(n)) + c(0.6, 0.15, 0.5, 0.7, 0.4)
Y <- matrix(rpois(n * p, exp(eta)), nrow = p)
wide <- make_wide(Y)
complete <- fit(wide, 1L)
record(complete, wide, "complete")
weighted <- fit(wide, 1L, weights = rep(1, n))
near <- suppressWarnings(fit(wide, 1L, weights = rep(1 + 1e-9, n)))
stopifnot(abs(summary(complete)$header$elbo - summary(weighted)$header$elbo) < 1e-8,
          abs(summary(complete)$header$elbo - summary(near)$header$elbo) < 1e-8)
refusal(suppressWarnings(fit(wide, 1L, weights = seq(1, 2, length.out = n))), "per-observation")
# Record the pinned overflow behavior separately from the Julia refusal.
oversized <- suppressWarnings(fit(wide, 1L, weights = rep(.Machine$double.xmax, n)))
stopifnot(inherits(oversized, "gllvmTMB_va"),
          abs(summary(complete)$header$elbo - summary(oversized)$header$elbo) < 1e-8)
refusal(fit(wide, 3L), "maximum of 2")
masked <- wide
masked$r2[12L] <- masked$r5[58L] <- NA_integer_
record(fit(masked, 1L, missing = include), masked, "masked")
refusal(fit(masked, 1L), "design is not complete")
bad <- wide
bad$r1[1L] <- -1L
stopifnot(inherits(tryCatch(fit(bad, 1L), error = identity), "error"))

set.seed(87623L)
n <- 150L
p <- 7L
L <- matrix(c(0.64, -0.49, 0.59, 0.51, 0.05, -0.18, 0.12,
              0.05, 0.21, 0.01, 0.12, 0.58, -0.72, 0.54), nrow = p)
eta <- L %*% matrix(rnorm(2L * n), 2L) + seq(0.4, 0.9, length.out = p)
Y <- matrix(rpois(n * p, exp(eta)), nrow = p)
Y[2L, 16L] <- Y[6L, 81L] <- NA_integer_
Y[, 129L] <- NA_integer_
wide_two <- make_wide(Y)
two <- fit(wide_two, 2L, missing = include)
record(two, wide_two, "two")
stopifnot(max(abs(getLV(two)[129L, ])) < 2e-5,
          max(abs(getLV(two, se = TRUE)$se[129L, ] - 1)) < 2e-5)
cat("Three Poisson VA fits, unit weights and the checked refusals passed.\n")
