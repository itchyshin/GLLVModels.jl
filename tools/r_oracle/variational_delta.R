library(gllvmTMB)
out <- commandArgs(TRUE)[[1L]]
ctrl <- gllvmTMBcontrol(integration = "va", se = FALSE, warn_runaway = FALSE)
args <- commandArgs(TRUE)
verb <- if ("--responses" %in% args) "responses" else "traits"
policy <- miss_control(response = "include")

record <- function(model, data, kind, tag) {
  stopifnot(inherits(model, "gllvmTMB_va"), model$status == "healthy", model$eval_method == "gh")
  s <- summary(model)
  ord <- extract_ordination(model)
  scores <- getLV(model, se = TRUE)
  label <- if (kind == "gamma") "log_phi_gamma_delta" else "log_sigma_lognormal_delta"
  stopifnot(s$header$family == paste0("delta_", kind), s$header$link == "log",
            length(s$estimates$estimate[s$estimates$parameter == label]) == ncol(data)-1L,
            identical(ord$scores, scores$scores), identical(ord$loadings, getLoadings(model)),
            !attr(scores$se, "calibrated"))
  for (method in list(logLik, predict, sigma, weights)) {
    stopifnot(inherits(tryCatch(method(model), error = identity), "error"))
  }
  exports <- list(data = data, parameters = s$estimates,
                  objective = data.frame(positions = nobs(model), elbo = s$header$elbo),
                  loadings = data.frame(response = rownames(ord$loadings), ord$loadings),
                  scores = data.frame(unit = ord$row_id, ord$scores, sd = scores$se))
  for (key in names(exports)) {
    write.csv(exports[[key]], file.path(out, paste0("va-delta-fit-", tag, "-", key, ".csv")),
              row.names = FALSE, na = "missing")
  }
  cat(tag, "ELBO", sprintf("%.17g", s$header$elbo), "\n")
}

refuses <- function(expr, phrase = NULL) {
  error <- tryCatch(force(expr), error = identity)
  stopifnot(inherits(error, "error"))
  if (!is.null(phrase)) stopifnot(grepl(phrase, conditionMessage(error), fixed = TRUE))
}

for (rank in 1:2) {
  for (kind in c("lognormal", "gamma")) {
    set.seed(60971L + rank + if (kind == "gamma") 110L else 0L)
    n <- 165L
    p <- if (rank == 1L) 5L else 7L
    L <- matrix(c(0.50, -0.44, 0.61, 0.38, -0.22, -0.15, 0.03,
                  0.1, 0.07, 0.12, -0.15, 0.1, 0.48, -0.56), 7L)
    eta <- L[seq_len(p), seq_len(rank), drop = FALSE] %*% matrix(rnorm(n*rank), rank) +
      seq(-0.3, 0.65, length.out = p)
    phi <- rep(c(0.52, 0.7, 0.46, 0.61, 0.75, 0.64, 0.55)[seq_len(p)], n)
    present <- rbinom(n*p, 1, plogis(eta))
    positive <- if (kind == "gamma") rgamma(n*p, shape = 1/phi^2, scale = exp(eta)*phi^2) else
      rlnorm(n*p, meanlog = eta, sdlog = phi)
    Y <- matrix(ifelse(present == 1, positive, 0), p)
    names <- paste0("r", seq_len(p))
    wide <- function(y) data.frame(unit = sprintf("u%03d", seq_len(n)), setNames(as.data.frame(t(y)), names))
    formula <- function(d) as.formula(sprintf("%s(%s) ~ 1 + latent(1 | unit, d = %d, unique = FALSE)",
                                              verb, paste(names, collapse = ", "), d))
    factory <- if (kind == "gamma") delta_gamma else delta_lognormal
    fit <- function(data, family = factory(), ..., d = rank) {
      gllvmTMB(formula(d), data, unit = "unit", family = family, control = ctrl, silent = TRUE, ...)
    }
    stopifnot(any(Y == 0), any(Y > 0), identical(factory()$link, c("logit", "log")))
    stopifnot(identical(factory(type = "poisson-link")$link, c("log", "log")))
    if (rank == 1L) {
      data <- wide(Y)
      record(fit(data), data, kind, paste0("one-", kind, "-complete"))
    }
    Y[1L, 12L] <- Y[2L, 87L] <- NA_real_
    if (rank == 2L) Y[, 139L] <- NA_real_
    data <- wide(Y)
    tag <- paste0(if (rank == 1L) "one-" else "two-", kind, "-masked")
    record(fit(data, missing = policy), data, kind, tag)
    if (rank == 1L) {
      refuses(fit(data), "design is not complete")
      refuses(fit(data, factory(type = "poisson-link"), missing = policy), "only the standard (logit/log)")
      refuses(fit(data, factory(link1 = "probit"), missing = policy), "only logit (presence)")
      refuses(fit(data, factory(link2 = "identity"), missing = policy), "only log (positive component)")
      bad <- data
      bad$r1[1L] <- -0.5
      refuses(fit(bad, missing = policy))
    }
  }
}
