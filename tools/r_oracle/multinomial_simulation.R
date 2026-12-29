suppressPackageStartupMessages(library(gllvmTMB))
d <- read.delim(commandArgs(TRUE)[[1L]])
selector <- commandArgs(TRUE)[[3L]]
names(d)[[2L]] <- selector
formula <- as.formula(sprintf("value ~ 0 + %s + (0 + %s):bill", selector, selector))
d <- d[c(5:nrow(d), 1:4), ]
d$value <- factor(d$value, levels = c("frugivore", "insectivore", "granivore", "unused"))
d$value[d$unit == 29] <- NA
for (policy in c("drop", "include")) {
  for (weighted in c(FALSE, TRUE)) {
    w <- rep(c(1, 0.5, 0), length.out = nrow(d))
    w[d$unit == 29] <- 2
    arguments <- list(formula, d, unit = "unit", family = multinomial(baseline = "granivore"),
                      missing = miss_control(response = policy),
                      weights = if (weighted) rep(w, each = 2L) else NULL)
    if (selector == "response") arguments$response <- selector
    fit <- suppressWarnings(do.call(gllvmTMB, arguments))
    prob <- predict(fit, type = "response")
    observed <- !is.na(fit$data$value)
    unit <- as.character(fit$data$unit)
    group <- fit$tmb_data$multinom_group_id
    set.seed(90210)
    expected <- replicate(3L, {
      y <- numeric(length(group))
      for (idx in split(seq_along(group), group)) {
        p <- prob$est[prob$unit == unit[idx[1L]]]
        k <- sample.int(length(p), 1L, prob = p)
        if (k > 1L) y[idx[k - 1L]] <- 1
      }
      y[!observed] <- NA_real_
      y
    })
    response <- simulate(fit, nsim = 3L, seed = 90210, condition_on_RE = TRUE)
    marginal <- simulate(fit, nsim = 3L, seed = 90210)
    one <- simulate(fit, nsim = 1L, seed = 90210, condition_on_RE = TRUE)
    fresh <- tryCatch(simulate(fit, seed = 90210, newdata = d[1L, ]), error = identity)
    stopifnot(inherits(fresh, "gllvmTMB_multinomial_predict_newdata"))
    link <- predict(fit, type = "link")
    stopifnot(as.character(link$unit) == unit)
    stopifnot(identical(unname(response), unname(expected)),
              identical(response, marginal),
              identical(drop(one), response[,1L]))
    cat(policy, weighted, "matches independent categorical draws;", nrow(response), "rows;",
        sum(is.na(response[,1L])), "masked rows\n")
    label <- paste(policy, weighted, sep = "-")
    write.table(cbind(data.frame(unit, group, observed, category = link$category), response),
                file.path(commandArgs(TRUE)[[2L]], paste0("sim-pilot-", label, ".tsv")),
                row.names = FALSE, quote = FALSE, sep = "\t")
  }
}

# Match the one-sample probability order independently of estimated values.
lower <- 0.924394314473909
rounding_tie <- c(lower + 2^-53, lower, 0.7304221233100424)
normalized <- rounding_tie / sum(rounding_tie)
stopifnot(rounding_tie[1L] != rounding_tie[2L], normalized[1L] == normalized[2L])
probability_cases <- list(
  c(1, 1, 1),
  c(1, 3, 3, 1, 0),
  c(0.1, 0.2, 0.3, 0.4),
  c(0, 0, 1),
  rounding_tie,
  rep(1, 300),
  rep(c(1, 3, 0, 5), 80)
)
reference <- lapply(probability_cases, function(p) {
  set.seed(328L)
  replicate(128L, sample.int(length(p), 1L, prob = p))
})
write.table(do.call(rbind, reference),
            file.path(commandArgs(TRUE)[[2L]], "sampler.tsv"),
            row.names = FALSE, col.names = FALSE, quote = FALSE, sep = "\t")
