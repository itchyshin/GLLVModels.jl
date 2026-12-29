library(gllvmTMB)
stopifnot(as.character(packageVersion("gllvmTMB")) == "0.9.3")
args <- commandArgs(TRUE)
out <- args[[1L]]
wide_verb <- if ("--responses" %in% args) "responses" else "traits"
ctrl <- gllvmTMBcontrol(integration = "va", se = FALSE, warn_runaway = FALSE)
include <- miss_control(response = "include")
write_fixture <- function(value, tag, key) {
  write.csv(value, file.path(out, paste0("va-gaussian-fit-", tag, "-", key, ".csv")),
            row.names = FALSE, na = "missing")
}
make_wide <- function(Y) {
  labels <- paste0("r", seq_len(nrow(Y)))
  data.frame(unit = sprintf("u%03d", seq_len(ncol(Y))), setNames(as.data.frame(t(Y)), labels))
}
fit <- function(data, rank, control = ctrl, family = gaussian(), ...) {
  labels <- names(data)[-1L]
  model <- sprintf("%s(%s) ~ 1 + latent(1 | unit, d = %d, unique = FALSE)",
                   wide_verb, paste(labels, collapse = ", "), rank)
  gllvmTMB(as.formula(model), data, unit = "unit", family = family,
           control = control, silent = TRUE, ...)
}
record <- function(model, data, tag, varying_sd) {
  stopifnot(inherits(model, "gllvmTMB_va"), model$status == "healthy",
            model$eval_method == "gh")
  ord <- extract_ordination(model)
  s <- summary(model)
  sd <- tryCatch(getLV(model, se = TRUE), error = identity)
  stopifnot(identical(getLV(model), ord$scores), identical(extract_latent_scores(model), ord$scores),
            identical(getLoadings(model), ord$loadings),
            is.null(getLV(model, level = "unit_obs")))
  if (varying_sd) {
    stopifnot(!inherits(sd, "error"), identical(sd$scores, ord$scores), !attr(sd$se, "calibrated"))
    write_fixture(data.frame(unit = ord$row_id, sd$se), tag, "sd")
  } else {
    stopifnot(inherits(sd, "error"), grepl("constant across units", conditionMessage(sd), fixed = TRUE))
  }
  for (method in list(logLik, predict, weights, sigma)) {
    stopifnot(inherits(tryCatch(method(model), error = identity), "error"))
  }
  write_fixture(data, tag, "data")
  write_fixture(s$estimates, tag, "parameters")
  write_fixture(data.frame(positions = nobs(model), elbo = s$header$elbo), tag, "objective")
  write_fixture(data.frame(unit = ord$row_id, ord$scores), tag, "scores")
  write_fixture(data.frame(response = rownames(ord$loadings), ord$loadings), tag, "loadings")
}
refuses <- function(x, phrase) {
  e <- tryCatch(force(x), error = identity)
  stopifnot(inherits(e, "error"), grepl(phrase, conditionMessage(e), fixed = TRUE))
}

set.seed(95020L)
n <- 170L
p <- 5L
Y <- outer(c(0.6, 0.85, -0.5, 1.1, 0.4), rnorm(n)) +
  matrix(rnorm(n * p), p) * c(0.55, 0.7, 0.35, 0.65, 0.8) + c(0.25, -0.45, 0.4, 0.05, 0.2)
wide <- make_wide(Y)
one <- fit(wide, 1L)
record(one, wide, "one", FALSE)
refuses(fit(wide, 3L), "maximum of 2")

set.seed(62111L)
n <- 180L
p <- 6L
L <- matrix(c(0.8, 0.73, -0.58, 0.08, 0.11, -0.1,
              0.05, -0.12, 0.2, 0.92, -0.72, 1.1), nrow = p)
Y <- L %*% matrix(rnorm(2L * n), 2L) + seq(-0.4, 0.5, length.out = p) +
     matrix(rnorm(p * n), p) * c(0.46, 0.63, 0.41, 0.5, 0.73, 0.62)
wide <- make_wide(Y)
record(fit(wide, 2L), wide, "two", FALSE)
drop <- wide
drop[26L, -1L] <- NA_real_
record(fit(drop, 2L), drop, "drop", FALSE)
wide$r1[8L] <- wide$r2[64L] <- wide$r4[153L] <- NA_real_
wide[26L, -1L] <- NA_real_
masked <- fit(wide, 2L, missing = include)
record(masked, wide, "masked", TRUE)
posterior <- getLV(masked, se = TRUE)
stopifnot(max(abs(posterior$scores[26L, ])) < 2e-5,
          max(abs(posterior$se[26L, ] - 1)) < 2e-5)
refuses(fit(wide, 2L), "design is not complete")

# R admits the two-response shape. The covariance decomposition depends on
# the optimizer even though the implied marginal model is effectively the same.
small <- make_wide(Y[1:2, ])
auto <- fit(small, 1L)
manual <- fit(small, 1L, control = gllvmTMBcontrol(integration = "va", se = FALSE,
                                               warn_runaway = FALSE, optimizer = "nlminb"))
variance <- function(model) {
  L <- as.matrix(getLoadings(model))
  t <- summary(model)$estimates
  shared <- tcrossprod(L)
  residual <- exp(2 * t$estimate[t$parameter == "log_sigma"])
  list(shared = shared, marginal = shared + diag(residual), elbo = summary(model)$header$elbo)
}
a <- variance(auto)
b <- variance(manual)
stopifnot(auto$status == "healthy", manual$status == "healthy",
          abs(a$elbo - b$elbo) < 1e-6,
          max(abs(a$marginal - b$marginal)) < 1e-4,
          max(abs(a$shared - b$shared)) > 1e-3)
write_fixture(small, "small", "data")
lognormal_wide <- function(data) {
  data[-1L] <- lapply(data[-1L], exp)
  data
}
wide_one <- read.csv(file.path(out, "va-gaussian-fit-one-data.csv"), na.strings = "missing")
positive_one <- lognormal_wide(wide_one)
positive_masked <- lognormal_wide(wide)
one_log <- fit(positive_one, 1L, family = lognormal())
two_log <- fit(positive_masked, 2L, family = lognormal(), missing = include)
record(one_log, positive_one, "log-one", FALSE)
record(two_log, positive_masked, "log-masked", TRUE)
bad <- positive_one
bad$r1[1L] <- 0
stopifnot(inherits(tryCatch(fit(bad, 1L, family = lognormal()), error = identity), "error"))
cat("Four Gaussian VA fits, two Lognormal VA fits and the pinned boundary checks passed.\n")
