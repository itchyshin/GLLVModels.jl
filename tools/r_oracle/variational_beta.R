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
  gllvmTMB(as.formula(code), data, unit = "unit", family = Beta(),
           control = control, silent = TRUE, ...)
}
write_fixture <- function(value, tag, key) {
  write.csv(value, file.path(out, paste0("va-beta-fit-", tag, "-", key, ".csv")),
            row.names = FALSE, na = "missing")
}
record <- function(model, data, tag) {
  stopifnot(inherits(model, "gllvmTMB_va"), model$status == "healthy", model$eval_method == "gh")
  s <- summary(model)
  ord <- extract_ordination(model)
  posterior <- getLV(model, se = TRUE)
  logshape <- s$estimates$estimate[s$estimates$parameter == "log_phi_beta"]
  stopifnot(s$header$family == "Beta", s$header$link == "logit", !s$header$calibrated,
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

draw_proportions <- function(n, p, rank, seed) {
  set.seed(seed)
  precision <- c(8, 15, 9, 22, 13, 10, 17)[seq_len(p)]
  loading <- matrix(c(0.50, -0.43, 0.55, 0.33, 0.05, 0.08, -0.09,
                      -0.05, 0.12, 0.16, 0.14, 0.49, -0.64, 0.48), nrow = 7)
  loading <- loading[seq_len(p), seq_len(rank), drop = FALSE]
  mu <- plogis(loading %*% matrix(rnorm(rank * n), rank) + seq(-0.55, 0.6, length.out = p))
  matrix(rbeta(n * p, shape1 = mu * precision, shape2 = (1 - mu) * precision), p)
}

stopifnot(identical(Beta()$family, "Beta"), identical(Beta()$link, Beta(link = "logit")$link))
Y <- draw_proportions(170L, 5L, 1L, 18915L)
complete <- wide(Y)
record(fit(complete, 1L), complete, "one")
Y[1L, 12L] <- Y[3L, 55L] <- NA_real_
masked <- wide(Y)
record(fit(masked, 1L, missing = include), masked, "masked")
refuses(fit(masked, 1L), "design is not complete")
refuses(fit(complete, 1L, disp_group = NULL), "unused argument")
refuses(fit(complete, 3L), "maximum of 2")
for (invalid in c(0, 1)) {
  bad <- complete
  bad$r1[1L] <- invalid
  refuses(fit(bad, 1L))
}

Y <- draw_proportions(190L, 7L, 2L, 53068L)
Y[1L, 12L] <- Y[3L, 55L] <- NA_real_
Y[, 139L] <- NA_real_
two <- wide(Y)
model <- fit(two, 2L, missing = include)
record(model, two, "two")
posterior <- getLV(model, se = TRUE)
stopifnot(max(abs(posterior$scores[139L, ])) < 3e-5,
          max(abs(posterior$se[139L, ] - 1)) < 3e-5)
cat("Three Beta variational fits with per-response precisions and the pinned refusals passed.\n")
