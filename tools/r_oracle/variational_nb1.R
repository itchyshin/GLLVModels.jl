library(gllvmTMB)
stopifnot(as.character(packageVersion("gllvmTMB")) == "0.9.3")
args <- commandArgs(TRUE)
out <- args[[1L]]
verb <- if ("--responses" %in% args) "responses" else "traits"
ctrl <- gllvmTMBcontrol(integration = "va", se = FALSE, warn_runaway = FALSE)
include <- miss_control(response = "include")

record <- function(model, data, tag) {
  stopifnot(inherits(model, "gllvmTMB_va"), model$status == "healthy", model$eval_method == "gh")
  s <- summary(model)
  posterior <- getLV(model, se = TRUE)
  ord <- extract_ordination(model)
  stopifnot(s$header$family == "nbinom1", s$header$link == "log", !s$header$calibrated,
            identical(ord$scores, posterior$scores), identical(ord$loadings, getLoadings(model)),
            !attr(posterior$se, "calibrated"))
  p <- ncol(data) - 1L
  dispersions <- s$estimates$estimate[s$estimates$parameter == "log_phi_nbinom1"]
  stopifnot(length(dispersions) == p)
  for (method in list(logLik, predict, sigma, weights)) {
    stopifnot(inherits(tryCatch(method(model), error = identity), "error"))
  }
  if (model$q == 2L) {
    stopifnot(max(abs(posterior$scores[139L, ])) < 3e-5, max(abs(posterior$se[139L, ] - 1)) < 3e-5)
  }
  exports <- list(data = data, parameters = s$estimates,
                  objective = data.frame(positions = nobs(model), elbo = s$header$elbo),
                  loadings = data.frame(response = rownames(ord$loadings), ord$loadings),
                  scores = data.frame(unit = ord$row_id, ord$scores, sd = posterior$se))
  for (key in names(exports)) {
    write.csv(exports[[key]], file.path(out, paste0("va-nbinom1-fit-", tag, "-", key, ".csv")),
              row.names = FALSE, na = "missing")
  }
  cat(tag, "ELBO", sprintf("%.17g", s$header$elbo), "\n")
}

refuses <- function(expr, phrase = NULL) {
  error <- tryCatch(force(expr), error = identity)
  stopifnot(inherits(error, "error"))
  if (!is.null(phrase)) stopifnot(grepl(phrase, conditionMessage(error), fixed = TRUE))
}

stopifnot(identical(nbinom1()$family, "nbinom1"), identical(nbinom1()$link, "log"))
for (rank in c(1L, 2L)) {
  set.seed(if (rank == 1L) 49202L else 60431L)
  n <- if (rank == 1L) 175L else 200L
  p <- if (rank == 1L) 5L else 7L
  phi <- rep(c(0.85, 1.17, 1.25, 0.9, 1.5, 1.1, 0.91)[seq_len(p)], n)
  L <- matrix(c(0.50, -0.44, 0.61, 0.38, -0.22, -0.15, 0.03,
                0.1, 0.07, 0.12, -0.15, 0.1, 0.48, -0.56), 7L)
  mu <- exp(L[seq_len(p), seq_len(rank), drop = FALSE] %*% matrix(rnorm(n*rank), rank) + seq(-0.05, 0.65, length.out = p))
  values <- rnbinom(n*p, size = mu/phi, mu = mu)
  stopifnot(any(values == 0), any(values > 0))
  Y <- matrix(values, p)
  names <- paste0("r", seq_len(p))
  wide <- function(y) data.frame(unit = sprintf("u%03d", seq_len(n)), setNames(as.data.frame(t(y)), names))
  formula <- function(d) as.formula(sprintf("%s(%s) ~ 1 + latent(1 | unit, d = %d, unique = FALSE)",
                                            verb, paste(names, collapse = ", "), d))
  fit <- function(data, family, ..., d = rank) {
    gllvmTMB(formula(d), data, unit = "unit", family = family, control = ctrl, silent = TRUE, ...)
  }
  if (rank == 1L) {
    complete <- wide(Y)
    record(fit(complete, nbinom1()), complete, "one-complete")
  }
  Y[1L, 12L] <- Y[2L, 87L] <- NA_real_
  if (rank == 2L) Y[, 139L] <- NA_real_
  data <- wide(Y)
  record(fit(data, nbinom1(), missing = include), data, if (rank == 1L) "one-masked" else "two-masked")
  if (rank == 1L) {
    refuses(fit(data, nbinom1()), "design is not complete")
    refuses(fit(data, nbinom1(link = "identity"), missing = include))
    invalid <- data
    invalid$r1[1L] <- -1
    refuses(fit(invalid, nbinom1(), missing = include))
    invalid$r1[1L] <- 1.5
    refuses(fit(invalid, nbinom1(), missing = include))
    refuses(fit(data, nbinom1(), missing = include, d = 3L), "maximum of 2")
  }
}
