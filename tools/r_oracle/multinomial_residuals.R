suppressPackageStartupMessages(library(gllvmTMB))
d <- read.delim(commandArgs(TRUE)[1L])
selector <- commandArgs(TRUE)[[3L]]
formula <- as.formula(sprintf("value ~ 0 + %s + (0 + %s):bill", selector, selector))
names(d)[[2L]] <- selector
d <- d[c(5:nrow(d), 1:4), ]
d$value <- factor(d$value, levels = c("frugivore", "insectivore", "granivore", "unused"))
d$value[d$unit == 29] <- NA

write_residuals <- function(table, filename) {
  # Preserve round-trip doubles when comparing the entire seeded sequence.
  for (column in names(table)) {
    if (!is.double(table[[column]])) next
    values <- table[[column]]
    table[[column]] <- ifelse(is.na(values), NA_character_, sprintf("%.17g", values))
  }
  write.table(table, file.path(commandArgs(TRUE)[2L], filename),
              row.names = FALSE, quote = FALSE, sep = "\t")
}
for (policy in c("drop", "include")) {
  w <- rep(c(1, 0.5, 0), length.out = nrow(d))
  for (weighted in c(FALSE, TRUE)) {
    args <- list(formula, d, unit = "unit", family = multinomial(baseline = "granivore"),
                 missing = miss_control(response = policy),
                 weights = if (weighted) rep(w, each = 2L) else NULL)
    if (selector == "response") args$response <- selector
    fit <- suppressWarnings(do.call(gllvmTMB, args))
    default <- residuals(fit)
    masked <- is.na(fit$data$value)
    stopifnot(all(default$status[!masked] == "unsupported_family"),
              all(default$status[masked] == "missing_response"),
              all(default$observed[masked] == 0),
              all(is.na(default$residual)))
    try_residuals <- function(...) tryCatch(residuals(fit, ...), error = identity)
    stopifnot(inherits(try_residuals(type = "pearson"), "error"),
              inherits(try_residuals(trait = "unknown"), "error"),
              inherits(try_residuals(type = "simulation_rank", nsim = 1L), "error"),
              inherits(try_residuals(type = "simulation_rank", nsim = 9L, ndraws = 10L), "error"))
    for (type in c("randomized_quantile", "simulation_rank")) {
      res <- residuals(fit, type = type, nsim = 9, seed = 81, scale = "uniform")
      key <- paste(policy, weighted, type, sep = "-")
      cat(key, paste(table(res$status), names(table(res$status)), collapse = ", "), "\n")
      if (type == "simulation_rank") {
        sim <- simulate(fit, nsim = 9, seed = 81, condition_on_RE = TRUE)
        valid <- res$status == "ok"
        y <- res$observed[valid]
        set.seed(82)
        expected <- (rowSums(sim[valid, ] < y) +
                       runif(sum(valid)) * (1 + rowSums(sim[valid, ] == y))) / 10
        stopifnot(isTRUE(all.equal(expected, res$u[valid], tolerance = 1e-15)))
        set.seed(432)
        prior_seed <- .Random.seed
        normal <- residuals(fit, type = type, ndraws = 9L, seed = 81,
                            condition_on_RE = FALSE)
        stopifnot(identical(.Random.seed, prior_seed), identical(normal$u, res$u),
                  identical(normal$residual, qnorm(res$u)), !any(normal$condition_on_RE))
        write_residuals(normal, paste0("resid-normal-", key, ".tsv"))
        selected <- residuals(fit, type = type, nsim = 9, seed = 81, scale = "uniform",
                              trait = c("unmatched", "diet:frugivore", "diet:frugivore"))
        reselected <- res$u[match(selected$.row, res$.row)]
        cat(key, "selected", nrow(selected), "matches full report", identical(selected$u,reselected), "\n")
        write_residuals(selected, paste0("resid-selected-", key, ".tsv"))
      }
      write_residuals(res, paste0("resid-", key, ".tsv"))
    }
  }
}
