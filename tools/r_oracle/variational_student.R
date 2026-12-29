library(gllvmTMB)
stopifnot(as.character(packageVersion("gllvmTMB")) == "0.9.3")
args <- commandArgs(TRUE)
out <- args[[1L]]
verb <- if ("--responses" %in% args) "responses" else "traits"
ctrl <- gllvmTMBcontrol(integration = "va", se = FALSE, warn_runaway = FALSE)
include <- miss_control(response = "include")

record <- function(model, data, tag, fixed) {
  stopifnot(inherits(model, "gllvmTMB_va"), model$status == "healthy", model$eval_method == "gh")
  s <- summary(model)
  posterior <- getLV(model, se = TRUE)
  ord <- extract_ordination(model)
  stopifnot(s$header$family == "student", s$header$link == "identity", !s$header$calibrated,
            identical(ord$scores, posterior$scores), identical(ord$loadings, getLoadings(model)),
            !attr(posterior$se, "calibrated"))
  p <- ncol(data) - 1L
  scales <- s$estimates$estimate[s$estimates$parameter == "log_sigma_student"]
  dfs <- s$estimates$estimate[s$estimates$parameter == "log_df_student"]
  stopifnot(length(scales) == p, length(dfs) == if (fixed) 0L else p)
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
    write.csv(exports[[key]], file.path(out, paste0("va-student-fit-", tag, "-", key, ".csv")),
              row.names = FALSE, na = "missing")
  }
  cat(tag, "ELBO", sprintf("%.17g", s$header$elbo), "\n")
}

refuses <- function(expr, phrase = NULL) {
  error <- tryCatch(force(expr), error = identity)
  stopifnot(inherits(error, "error"))
  if (!is.null(phrase)) stopifnot(grepl(phrase, conditionMessage(error), fixed = TRUE))
}

stopifnot(identical(student()$family, "student"), is.null(student()$df), student(df = 4.5)$df == 4.5)
refuses(student(df = 1), "df")
for (rank in 1:2) {
  set.seed(if (rank == 1L) 7708L else 61534L)
  n <- if (rank == 1L) 220L else 240L
  p <- if (rank == 1L) 5L else 7L
  nu <- c(2.5, 3.0, 6.0, 4.5, 3.5, 3.8, 2.8)[seq_len(p)]
  sigma <- c(0.55, 0.8, 1.0, 0.7, 0.65, 0.5, 0.85)[seq_len(p)]
  L <- matrix(c(0.6, -0.55, 0.72, 0.48, -0.45, -0.15, 0.07,
                0.12, 0.08, 0.17, -0.25, 0.13, 0.61, -0.64), 7L)
  eta <- L[seq_len(p), seq_len(rank), drop = FALSE] %*% matrix(rnorm(n*rank), rank) + seq(0.0, 0.6, length.out = p)
  Y <- eta + matrix(rt(n*p, df = rep(nu, n)) * rep(sigma, n), p)
  names <- paste0("r", seq_len(p))
  wide <- function(y) data.frame(unit = sprintf("u%03d", seq_len(n)), setNames(as.data.frame(t(y)), names))
  formula <- function(d) as.formula(sprintf("%s(%s) ~ 1 + latent(1 | unit, d = %d, unique = FALSE)",
                                            verb, paste(names, collapse = ", "), d))
  fit <- function(data, family, ..., d = rank) {
    gllvmTMB(formula(d), data, unit = "unit", family = family, control = ctrl, silent = TRUE, ...)
  }
  if (rank == 1L) {
    complete <- wide(Y)
    record(fit(complete, student()), complete, "one-complete", FALSE)
  }
  Y[1L, 12L] <- Y[2L, 87L] <- NA_real_
  if (rank == 2L) Y[, 139L] <- NA_real_
  data <- wide(Y)
  for (fixed in c(FALSE, TRUE)) {
    family <- if (fixed) student(df = 4.5) else student()
    mode <- if (fixed) "fixed" else "estimated"
    tag <- paste0(if (rank == 1L) "one-" else "two-", mode)
    record(fit(data, family, missing = include), data, tag, fixed)
  }
  if (rank == 1L) {
    refuses(fit(data, student()), "design is not complete")
    refuses(fit(data, student(link = "log"), missing = include))
    refuses(fit(data, student(), missing = include, d = 3L), "maximum of 2")
  }
}
