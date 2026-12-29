library(gllvmTMB)

args <- commandArgs(TRUE)
out <- args[[1L]]
candidate <- "--candidate-names" %in% args[-1L]
set.seed(17502)
n <- 170L
id <- seq_len(n)
offset <- 0.18 * sin(id * 0.4)
score <- rnorm(n)
for (family_name in c("exp", "ztp")) {
  eta <- outer(score, c(0.65, 0.75, -0.58)) +
    outer(rep(1, n), if (family_name == "exp") c(0.3, 0.2, -0.15) else c(0.9, 0.6, 1.05)) +
    if (family_name == "ztp") offset else 0
  rate <- exp(eta)
  u <- matrix(runif(length(rate)), n)
  if (family_name == "exp") {
    values <- -log1p(-u) * rate
    family <- exponential()
  } else {
    p0 <- exp(-rate)
    values <- qpois(p0 + (1 - p0) * u, lambda = rate)
    family <- truncated_poisson()
  }
  full <- data.frame(id = id, off = offset, a = values[, 1], b = values[, 2], c = values[, 3])
  wide_base <- if (candidate) {
    responses(a, b, c) ~ 1 + latent(1 | id, d = 1, unique = FALSE)
  } else {
    traits(a, b, c) ~ 1 + latent(1 | id, d = 1, unique = FALSE)
  }
  wide_offset <- wide_base
  wide_offset[[3L]] <- call("+", wide_base[[3L]], quote(offset(off)))
  wide_formula <- if (family_name == "ztp") wide_offset else wide_base
  if (family_name == "exp") {
    refused <- tryCatch(gllvmTMB(wide_offset, full, unit = "id", family = family),
                        error = identity)
    stopifnot(inherits(refused, "error"))
    message <- gsub("[[:space:]]+", " ", conditionMessage(refused))
    if (!grepl("offsets are supported for count families", message, fixed = TRUE)) stop(refused)
  }
  for (case in c("complete", "masked")) {
    data <- full
    if (case == "masked") data$b[id %% 11L == 0L] <- NA_real_
    fit <- gllvmTMB(wide_formula, data, unit = "id", family = family,
                    missing = miss_control(response = "include"),
                    control = gllvmTMBcontrol(se = FALSE, n_init = 1L))
    stopifnot(fit$opt$convergence == 0L)
    L <- getLoadings(fit)
    stopifnot(identical(dim(L), c(3L, 1L)))
    key <- paste(family_name, case, sep = "-")
    write.csv(data, file.path(out, paste0(key, "-data.csv")), row.names = FALSE)
    write.csv(tcrossprod(L), file.path(out, paste0(key, "-cov.csv")), row.names = FALSE)
    write.csv(data.frame(loglik = as.numeric(logLik(fit)), nobs = nobs(fit)),
              file.path(out, paste0(key, "-fit.csv")), row.names = FALSE)
  }
}
