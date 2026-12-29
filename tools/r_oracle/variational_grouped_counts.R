library(gllvmTMB)
stopifnot(as.character(packageVersion("gllvmTMB")) == "0.9.3")
args <- commandArgs(TRUE)
out <- args[[1L]]
wide_verb <- if ("--responses" %in% args) "responses" else "traits"
control <- gllvmTMBcontrol(integration = "va", se = FALSE, warn_runaway = FALSE)
include <- miss_control(response = "include")

fit <- function(data, lhs, rank, family, ...) {
  formula <- as.formula(sprintf("%s(%s) ~ 1 + latent(1 | unit, d = %d, unique = FALSE)",
                                wide_verb, paste(lhs, collapse = ", "), rank))
  gllvmTMB(formula, data, unit = "unit", family = family,
           control = control, silent = TRUE, ...)
}

record <- function(model, data, family, tag) {
  stopifnot(inherits(model, "gllvmTMB_va"), model$status == "healthy", model$eval_method == "gh")
  s <- summary(model)
  posterior <- getLV(model, se = TRUE)
  ord <- extract_ordination(model)
  stopifnot(s$header$family == family, !s$header$calibrated,
            identical(ord$scores, posterior$scores), identical(ord$loadings, getLoadings(model)),
            !attr(posterior$se, "calibrated"))
  for (method in list(logLik, predict, sigma, weights)) {
    stopifnot(inherits(tryCatch(method(model), error = identity), "error"))
  }
  exports <- list(data = data, parameters = s$estimates,
                  objective = data.frame(positions = nobs(model), elbo = s$header$elbo),
                  loadings = data.frame(response = rownames(ord$loadings), ord$loadings),
                  scores = data.frame(unit = ord$row_id, ord$scores, sd = posterior$se))
  for (key in names(exports)) {
    write.csv(exports[[key]], file.path(out, paste0("va-grouped-count-", tag, "-", key, ".csv")),
              row.names = FALSE, na = "missing")
  }
  cat(tag, "ELBO", sprintf("%.17g", s$header$elbo), "\n")
  invisible(s$estimates)
}

refuses <- function(expr, phrase = NULL) {
  err <- tryCatch(force(expr), error = identity)
  stopifnot(inherits(err, "error"))
  if (!is.null(phrase)) stopifnot(grepl(phrase, conditionMessage(err), fixed = TRUE))
}

bb <- function(n, p, rank, seed) {
  set.seed(seed)
  precision <- c(4.6, 13, 5.1, 16, 7.5, 13, 4.1)[seq_len(p)]
  loading <- matrix(c(0.73, -0.69, 0.69, 0.59, 0.05, 0.08, -0.09,
                      -0.05, 0.12, 0.16, 0.14, 0.81, -0.96, 0.74), nrow = 7)
  loading <- loading[seq_len(p), seq_len(rank), drop = FALSE]
  mu <- plogis(loading %*% matrix(rnorm(rank*n), rank) + seq(-0.55, 0.6, length.out = p))
  probabilities <- rbeta(n*p, mu * precision, (1 - mu) * precision)
  trials <- matrix(sample(8:20, p*n, replace = TRUE), p)
  y <- matrix(rbinom(n*p, size = as.vector(trials), prob = probabilities), p)
  y[1L, 12L] <- y[3L, 55L] <- NA_integer_
  y[4L, 78L] <- trials[4L, 78L] <- 0L
  if (rank == 2L) y[, 139L] <- NA_integer_
  data <- data.frame(unit = sprintf("u%03d", seq_len(n)))
  for (j in seq_len(p)) {
    data[[paste0("s", j)]] <- y[j, ]
    data[[paste0("f", j)]] <- trials[j, ] - y[j, ]
  }
  data$t4 <- data$s4 + data$f4
  lhs <- sprintf("r%d = cbind(s%d, f%d)", seq_len(p), seq_len(p), seq_len(p))
  lhs[4L] <- "r4 = cbind(s4, t4 - s4)"
  family <- betabinomial()
  model <- fit(data, lhs, rank, family, missing = include)
  tag <- if (rank == 1L) "bb-one" else "bb-two"
  est <- record(model, data, "betabinomial", tag)
  phi <- exp(est$estimate[est$parameter == "log_phi_betabinom"])
  stopifnot(length(phi) == p, diff(range(phi)) > 4)
  if (rank == 1L) {
    refuses(fit(data, lhs, rank, family), "design is not complete")
    bad <- data
    bad$s4[1L] <- bad$t4[1L] + 1L
    refuses(fit(bad, lhs, rank, family, missing = include))
    refuses(fit(data, lhs, 3L, family, missing = include), "maximum of 2")
    refuses(fit(data, lhs, rank, family, missing = include, disp_group = NULL), "unused argument")
    data$binary <- as.integer(data$s5 >= data$f5)
    lhs[5L] <- "binary"
    mixed <- fit(data, lhs, rank, family, missing = include)
    est <- record(mixed, data, "betabinomial", "bb-mixed")
    stopifnot(abs(tail(est$estimate[est$parameter == "log_phi_betabinom"], 1L) - 1) < 2e-12)
  } else {
    post <- getLV(model, se = TRUE)
    stopifnot(max(abs(post$scores[139L, ])) < 3e-5,
              max(abs(post$se[139L, ] - 1)) < 3e-5)
  }
}
bb(170L, 5L, 1L, 18915L)
bb(190L, 7L, 2L, 53068L)

tp <- function(n, p, rank, seed) {
  set.seed(seed)
  loading <- matrix(c(0.65, -0.59, 0.67, 0.42, 0.05, 0.08, -0.09,
                      -0.05, 0.12, 0.16, 0.14, 0.61, -0.74, 0.56), nrow = 7)
  loading <- loading[seq_len(p), seq_len(rank), drop = FALSE]
  rate <- exp(loading %*% matrix(rnorm(rank*n), rank) + seq(0.25, 0.9, length.out = p))
  zero <- exp(-rate)
  y <- matrix(qpois(zero + runif(n*p) * (1 - zero), rate), p)
  stopifnot(all(y > 0), any(y == 1))
  if (rank == 2L) {
    y[1L, 12L] <- y[3L, 55L] <- NA_integer_
    y[, 139L] <- NA_integer_
  }
  labels <- paste0("r", seq_len(p))
  data <- data.frame(unit = sprintf("u%03d", seq_len(n)), setNames(as.data.frame(t(y)), labels))
  family <- truncated_poisson()
  model <- if (rank == 1L) fit(data, labels, rank, family) else fit(data, labels, rank, family, missing = include)
  est <- record(model, data, "truncated_poisson", if (rank == 1L) "tp-one" else "tp-two")
  stopifnot(!any(grepl("phi|sigma", est$parameter)))
  if (rank == 2L) {
    refuses(fit(data, labels, rank, family), "design is not complete")
    post <- getLV(model, se = TRUE)
    stopifnot(max(abs(post$scores[139L, ])) < 3e-5,
              max(abs(post$se[139L, ] - 1)) < 3e-5)
  }
  bad <- data
  bad$r1[1L] <- 0L
  refuses(fit(bad, labels, rank, family, missing = include))
}
tp(170L, 5L, 1L, 39813L)
tp(190L, 7L, 2L, 4082L)
