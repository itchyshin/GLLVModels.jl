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
  gllvmTMB(as.formula(code), data, unit = "unit", family = truncated_nbinom2(),
           control = control, silent = TRUE, ...)
}
write_fixture <- function(value, tag, key) {
  write.csv(value, file.path(out, paste0("va-truncnb2-fit-", tag, "-", key, ".csv")),
            row.names = FALSE, na = "missing")
}
record <- function(model, data, tag) {
  stopifnot(inherits(model, "gllvmTMB_va"), model$status == "healthy", model$eval_method == "gh")
  s <- summary(model)
  ord <- extract_ordination(model)
  posterior <- getLV(model, se = TRUE)
  logsize <- s$estimates$estimate[s$estimates$parameter == "log_phi_truncnb2"]
  stopifnot(s$header$family == "truncated_nbinom2", s$header$link == "log", !s$header$calibrated,
            length(logsize) == ncol(data) - 1L, diff(range(exp(logsize))) > 2,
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

draw_counts <- function(n, p, rank, seed, informative) {
  set.seed(seed)
  sizes <- if (informative) c(0.75, 1.6, 1.1, 2.1, 1.25, 2.7, 3.5) else c(2.8, 8, 3.8, 4.5, 12, 7, 4)
  size <- sizes[seq_len(p)]
  loading <- matrix(c(0.54, -0.53, 0.55, 0.37, 0.05, 0.08, -0.09,
                      -0.05, 0.12, 0.16, 0.14, 0.53, -0.67, 0.51), nrow = 7)
  loading <- loading[seq_len(p), seq_len(rank), drop = FALSE]
  base <- if (informative) seq(1.0, 1.65, length.out = p) else seq(0.65, 1.4, length.out = p)
  mu <- exp(loading %*% matrix(rnorm(rank*n), rank) + base)
  p0 <- dnbinom(0, mu = as.vector(mu), size = rep(size, n))
  y <- matrix(qnbinom(p0 + runif(n*p) * (1 - p0), mu = as.vector(mu), size = rep(size, n)), p)
  stopifnot(all(y > 0), any(y == 1))
  y
}

masked_data <- function(y, rank) {
  y[1L, 12L] <- y[3L, 55L] <- NA_integer_
  if (rank == 2L) y[, 139L] <- NA_integer_
  wide(y)
}

y <- draw_counts(210L, 5L, 1L, 17283L, TRUE)
complete <- wide(y)
record(fit(complete, 1L), complete, "one")
masked <- masked_data(y, 1L)
record(fit(masked, 1L, missing = include), masked, "masked")
refuses(fit(masked, 1L), "design is not complete")
refuses(fit(complete, 1L, disp_group = NULL), "unused argument")
refuses(fit(complete, 3L), "maximum of 2")
for (invalid in c(0, -1, 0.5)) {
  bad <- complete
  bad$r1[1L] <- invalid
  refuses(fit(bad, 1L))
}

two <- masked_data(draw_counts(230L, 7L, 2L, 73236L, TRUE), 2L)
model <- fit(two, 2L, missing = include)
record(model, two, "two")
posterior <- getLV(model, se = TRUE)
stopifnot(max(abs(posterior$scores[139L, ])) < 3e-5,
          max(abs(posterior$se[139L, ] - 1)) < 3e-5)

for (rank in c(1L, 2L)) {
  weak <- if (rank == 1L) {
    masked_data(draw_counts(180L, 5L, 1L, 17283L, FALSE), 1L)
  } else {
    masked_data(draw_counts(200L, 7L, 2L, 73236L, FALSE), 2L)
  }
  record(fit(weak, rank, missing = include), weak, paste0("weak", rank))
}
cat("Three informative truncated NB2 fits, two weak-size fit records, and pinned refusals passed.\n")
