library(gllvmTMB)
out <- commandArgs(TRUE)[[1L]]
control <- gllvmTMBcontrol(integration = "va", se = FALSE, warn_runaway = FALSE)
policy <- miss_control(response = "include")
args <- commandArgs(TRUE)
verb <- if ("--responses" %in% args) "responses" else "traits"
refuses <- function(expr, phrase = NULL) {
  error <- tryCatch(force(expr), error = identity)
  stopifnot(inherits(error, "error"))
  if (!is.null(phrase) && !grepl(phrase, conditionMessage(error), fixed = TRUE)) {
    stop(conditionMessage(error))
  }
}

for (tag in c("one-complete", "one-masked", "two-unequal", "two-binary-mixed")) {
  rank <- if (startsWith(tag, "one-")) 1L else 2L
  set.seed(82146L + rank)
  p <- if (rank == 1L) 5L else 7L
  n <- 210L
  L <- matrix(c(0.69, -0.66, 0.53, 0.7, -0.42, -0.25, 0.03,
                0.05, 0.15, 0.22, -0.23, 0.1, 0.74, -0.66), 7L)
  eta <- L[seq_len(p), seq_len(rank), drop = FALSE] %*% matrix(rnorm(n*rank), rank) +
    seq(-0.3, 0.4, length.out = p)
  eta <- eta + matrix(rnorm(n*p), p)
  widths <- if (rank == 1L) rep(1L, p) else c(1L, 2L, 1L, 2L, 1L, 2L, 1L)
  if (tag == "two-binary-mixed") widths <- c(0L,2L,1L,2L,0L,2L,1L)
  y <- vapply(seq_len(p), function(j) {
    cuts <- switch(widths[j]+1L, 0, c(0,0.82), c(0,0.64,1.3))
    findInterval(eta[j, ], cuts) + 1L
  }, integer(n))
  if (tag != "one-complete") y[12L, 1L] <- y[87L, 2L] <- NA_integer_
  if (rank == 2L) y[139L, ] <- NA_integer_
  responses <- paste0("r", seq_len(p))
  data <- data.frame(unit = sprintf("u%03d", seq_len(n)), setNames(as.data.frame(y), responses))
  make_formula <- function(d) as.formula(sprintf("%s(%s) ~ 1 + latent(1 | unit, d = %d, unique = FALSE)",
                                                  verb, paste(responses, collapse = ", "), d))
  formula <- make_formula(rank)
  run <- function(data, ..., d = rank) {
    gllvmTMB(make_formula(d), data, unit = "unit", family = ordinal_probit(),
             control = control, silent = TRUE, ...)
  }
  if (tag == "one-masked") {
    ordered_data <- data
    for (j in seq_len(p)) ordered_data[[responses[j]]] <- ordered(data[[responses[j]]], levels = 1:3)
  }
  fit <- if (tag == "one-complete") run(data) else
    run(if (tag == "one-masked") ordered_data else data, missing = policy)
  stopifnot(inherits(fit, "gllvmTMB_va"), fit$status == "healthy")
  point <- summary(fit)
  ord <- extract_ordination(fit)
  posterior <- getLV(fit, se = TRUE)
  stopifnot(identical(ord$scores, posterior$scores), identical(ord$loadings, getLoadings(fit)))
  stopifnot(sum(point$estimates$parameter == "ordinal_log_increments") == sum(widths))
  for (method in list(logLik,predict,sigma,weights,extract_cutpoints)) refuses(method(fit))
  exports <- list(data = data, parameters = point$estimates,
                  cutcounts = data.frame(widths = widths),
                  objective = data.frame(positions = nobs(fit), elbo = point$header$elbo),
                  loadings = data.frame(response = rownames(ord$loadings), ord$loadings),
                  scores = data.frame(unit = ord$row_id, ord$scores, sd = posterior$se))
  for (key in names(exports)) {
    write.csv(exports[[key]], file.path(out, paste0("va-ordinal-fit-", tag, "-", key, ".csv")),
              row.names = FALSE, na = "missing")
  }
  cat(tag, point$header$family, point$header$link, "ELBO", sprintf("%.17g", point$header$elbo), "\n")
  if (tag == "one-masked") {
    refuses(run(data), "design is not complete")
    bad <- data
    bad$r1[1L] <- 0
    refuses(run(bad, missing = policy))
    bad$r1[1L] <- 1.5
    refuses(run(bad, missing = policy))
    bad$r1[!is.na(bad$r1)] <- 1
    refuses(run(bad, missing = policy), "fewer than two observed categories")
  }
}
