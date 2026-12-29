args <- commandArgs(TRUE)
directory <- args[[1L]]
source("tools/r_oracle/poisson_checkpoint.R")
rows <- diagnostic_table(residuals(fit, type = "randomized_quantile", seed = 92))
qq <- predictive_check(fit, type = "rq_qq", seed = 92)
stopifnot(identical(rows, diagnostic_table(qq)))
write.csv(rows, file.path(directory, "poisson-rq-rows.csv"), row.names = FALSE)
root <- predictive_check(fit, type = "rootogram", nsim = 400, seed = 92, max_count = 8)
points <- root$data
stopifnot(nrow(points) == 40L, all(points$nsim == 400L),
          all(table(points$trait) == 10L), all(is.finite(points$root_diff)))
stopifnot(all(abs(points$root_diff - (sqrt(points$observed) - sqrt(points$expected))) < 1e-12))
write.csv(points, file.path(directory, "poisson-rootogram.csv"), row.names = FALSE)
write.csv(diagnostic_table(root, table = "data"), file.path(directory, "poisson-rootogram-cells.csv"), row.names = FALSE)
for (label in unique(as.character(points$trait))) {
  section <- points[points$trait == label, ]
  means <- response$est[as.character(response$trait) == label]
  probs <- cbind(sapply(0:8, function(k) dpois(k, means)), ppois(8, means, lower.tail = FALSE))
  targets <- colSums(probs)
  sem <- sqrt(colSums(probs * (1 - probs)) / 400)
  cat(label, max(abs(section$expected - targets) / sem), "\n")
  stopifnot(identical(as.character(section$count_label), c(as.character(0:8), ">8")),
            max(abs(section$expected - targets) / sem) < 6)
}
cat("Pinned R Poisson diagnostics verified row tables, 40 bins and conditional expected frequencies.\n")
marginal <- predictive_check(fit, type = "rootogram", ndraws = 400, seed = 92,
                             max_count = 8, condition_on_RE = FALSE)
stopifnot(identical(points$observed, marginal$data$observed),
          any(points$expected != marginal$data$expected))
write.csv(diagnostic_table(marginal), file.path(directory, "poisson-rootogram-marginal.csv"),
          row.names = FALSE)
