library(gllvmTMB)
stopifnot(as.character(packageVersion("gllvmTMB")) == "0.9.3")
args <- commandArgs(TRUE)
out <- args[[1L]]
wide_verb <- if ("--responses" %in% args) "responses" else "traits"
control <- gllvmTMBcontrol(integration = "va", se = FALSE, warn_runaway = FALSE)
include <- miss_control(response = "include")
wide <- function(y) {
  labels <- paste0("r", seq_len(nrow(y)))
  data.frame(unit = sprintf("u%03d", seq_len(ncol(y))), setNames(as.data.frame(t(y)), labels))
}
fit <- function(data, rank, ...) {
  code <- sprintf("%s(%s) ~ 1 + latent(1 | unit, d = %d, unique = FALSE)",
                  wide_verb, paste(names(data)[-1L], collapse = ", "), rank)
  gllvmTMB(as.formula(code), data, unit = "unit", family = Gamma(link = "log"),
           control = control, silent = TRUE, ...)
}
write_fixture <- function(value, tag, key) {
  write.csv(value, file.path(out, paste0("va-gamma-fit-", tag, "-", key, ".csv")),
            row.names = FALSE, na = "missing")
}
record <- function(model, data, tag) {
  stopifnot(inherits(model, "gllvmTMB_va"), model$status == "healthy", model$eval_method == "gh")
  s <- summary(model)
  ord <- extract_ordination(model)
  posterior <- getLV(model, se = TRUE)
  logshape <- s$estimates$estimate[s$estimates$parameter == "log_phi_gamma"]
  stopifnot(s$header$family == "Gamma", s$header$link == "log", !s$header$calibrated,
            length(logshape) == ncol(data) - 1L, diff(range(exp(logshape))) > 2,
            identical(ord$scores, getLV(model)), identical(ord$scores, posterior$scores),
            identical(extract_latent_scores(model), ord$scores),
            identical(getLoadings(model), ord$loadings), !attr(posterior$se, "calibrated"))
  for (method in list(logLik, predict, sigma, weights)) {
    stopifnot(inherits(tryCatch(method(model), error = identity), "error"))
  }
  write_fixture(data, tag, "data")
  write_fixture(s$estimates, tag, "parameters")
  write_fixture(data.frame(positions = nobs(model), elbo = s$header$elbo), tag, "objective")
  write_fixture(data.frame(unit = ord$row_id, ord$scores, sd = posterior$se), tag, "scores")
  write_fixture(data.frame(response = rownames(ord$loadings), ord$loadings), tag, "loadings")
}
refuses <- function(value, phrase = NULL) {
  error <- tryCatch(force(value), error = identity)
  stopifnot(inherits(error, "error"))
  if (!is.null(phrase)) stopifnot(grepl(phrase, conditionMessage(error), fixed = TRUE))
}

set.seed(17594L)
n <- 140L
p <- 5L
shape <- c(2.1, 6.0, 3.4, 7.5, 4.4)
eta <- outer(c(0.43, -0.45, 0.53, 0.37, -0.32), rnorm(n)) + c(0.25, 0.45, 0.05, -0.25, 0.35)
Y <- matrix(rgamma(n * p, rep(shape, n), rate = as.vector(shape / exp(eta))), p)
complete <- wide(Y)
record(fit(complete, 1L), complete, "one")
Y[4L, 19L] <- Y[2L, 120L] <- NA_real_
masked <- wide(Y)
record(fit(masked, 1L, missing = include), masked, "masked")
refuses(fit(masked, 1L), "design is not complete")
refuses(fit(complete, 1L, disp_group = NULL), "unused argument")
refuses(fit(complete, 3L), "maximum of 2")
bad <- complete
bad$r1[1L] <- 0
refuses(fit(bad, 1L))

set.seed(92442L)
n <- 170L
p <- 7L
shape <- c(2.1, 6.0, 3.4, 7.5, 4.4, 3.0, 6.7)
L <- matrix(c(0.55, -0.49, 0.5, 0.44, 0.05, -0.18, 0.1,
              0.05, 0.21, 0.01, 0.12, 0.55, -0.66, 0.55), nrow = p)
eta <- L %*% matrix(rnorm(2L * n), 2L) + seq(0.2, 0.6, length.out = p)
Y <- matrix(rgamma(n * p, rep(shape, n), rate = as.vector(shape / exp(eta))), p)
Y[4L, 19L] <- Y[2L, 120L] <- NA_real_
Y[, 141L] <- NA_real_
two <- wide(Y)
model <- fit(two, 2L, missing = include)
record(model, two, "two")
posterior <- getLV(model, se = TRUE)
stopifnot(max(abs(posterior$scores[141L, ])) < 3e-5,
          max(abs(posterior$se[141L, ] - 1)) < 3e-5)
cat("Three Gamma variational fits with per-response shapes and the pinned refusals passed.\n")
