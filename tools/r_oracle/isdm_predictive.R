library(gllvmTMB)
args <- commandArgs(TRUE)
input <- read.csv(args[[1L]])
data <- input
out <- args[[2L]]
candidate <- "--candidate-names" %in% args
selectors <- function(response) {
  if (candidate) list(response = response) else list(trait = response)
}
families <- isdm_sources(
  literature = isdm_source(poisson(), observation = ~ 1 + obs),
  survey = binomial("cloglog"),
  gbif = isdm_source(poisson(), observation = ~ 1 + obs)
)
fit_source <- function(formula, data, family = families, response = "response", unit = "unit") {
  fit <- do.call(gllvmTMB, c(list(formula = formula, data = data, unit = unit,
    family = family, control = gllvmTMBcontrol(se = FALSE, n_init = 1L),
    silent = TRUE), selectors(response)))
  stopifnot(fit$opt$convergence == 0L)
  fit
}
write_data <- function(data, file) {
  data[] <- lapply(data, function(column) {
    if (is.double(column)) return(sprintf("%.17g", column))
    column
  })
  write.table(data, file.path(out, paste0(file, ".tsv")),
              sep = "\t", quote = FALSE, row.names = FALSE)
}
formula <- value ~ 0 + response + response:env + offset(log_support) +
  latent(0 + response | unit, d = 1, unique = FALSE)
data$value[c(3L, 78L, 142L)] <- NA_real_
retained <- data[!is.na(data$value), ]
fit <- fit_source(formula, data)
stopifnot(nobs(fit) == 177L)
seed <- 1924L

draws <- simulate(fit, nsim = 13L, seed = seed, condition_on_RE = TRUE)
root <- predictive_check(fit, type = "rootogram", ndraws = 13L, seed = seed, max_count = 4L)
dat <- diagnostic_table(root)
stopifnot(identical(unique(dat$count_label), factor(c(0:4, ">4"), levels = c(0:4, ">4"))),
          identical(unique(dat$family), "poisson"),
          nrow(dat) == 12L, all(dat$root_diff == sqrt(dat$observed) - sqrt(dat$expected)))
for (label in unique(retained$response)) {
  keep <- retained$response == label & retained$isdm_source != "survey"
  bins <- function(values) tabulate(pmin(values, 5L) + 1L, nbins = 6L)
  rows <- dat[dat$trait == label, ]
  stopifnot(identical(rows$observed, bins(retained$value[keep])),
    isTRUE(all.equal(rows$expected, rowMeans(apply(draws[keep, , drop=FALSE], 2L, bins)))))
}
write_data(dat, "rootogram-capped")
auto <- diagnostic_table(predictive_check(fit, type = "rootogram", nsim = 13L, seed = seed))
stopifnot(sum(dat$observed) == sum(auto$observed))
write_data(auto, "rootogram-auto")
one <- diagnostic_table(predictive_check(fit, type = "rootogram", nsim = 13L,
    seed = seed, max_count = 4L, trait = "sp2"))
stopifnot(all(one$trait == "sp2"), all(one$expected == dat$expected[dat$trait == "sp2"]))
write_data(one, "rootogram-selected")
built <- ggplot2::ggplot_build(root)
xy <- built$data[[2L]]
panels <- built$layout$layout[as.integer(xy$PANEL), ]
write_data(data.frame(trait = panels$trait, family = panels$family, x = as.numeric(xy$x),
    ymin = xy$ymin, ymax = xy$ymax), "rootogram-bars")

cat("Pinned R rootogram: pooled bins, response selection, automatic range and plotted bars verified.\n")
for (stat in c("mean", "median", "zero_fraction")) {
  plot <- predictive_check(fit, type = "stat_grouped", group = "family",
    stat = stat, nsim = 13L, seed = seed)
  dat <- diagnostic_table(plot)
  stat_fun <- switch(stat, mean = mean, median = median, zero_fraction = function(x) mean(x == 0))
  stopifnot(identical(as.character(dat$group), c("binomial", "poisson")))
  for (j in seq_len(nrow(dat))) {
    keep <- if (dat$group[j] == "binomial") retained$isdm_source == "survey" else retained$isdm_source != "survey"
    q <- quantile(apply(draws[keep, , drop=FALSE], 2L, stat_fun), c(.025, .5, .975))
    stopifnot(abs(dat$observed[j] - stat_fun(retained$value[keep])) < 1e-12,
      isTRUE(all.equal(unname(q), c(dat$sim_low[j], dat$sim_median[j], dat$sim_high[j]))))
  }
  write_data(dat, paste0("stat-grouped-",stat))
}
bad <- tryCatch(predictive_check(fit, type = "stat_grouped", group = "unit", seed = seed), error=identity)
stopifnot(inherits(bad, "error"), grepl("diagnostic row metadata", conditionMessage(bad)))
p <- predictive_check(fit, type = "dens_overlay", nsim = 13L, seed = seed, trait = "sp2")
d <- diagnostic_table(p)
stopifnot(nrow(d) == sum(retained$response == "sp2") * 14L, all(d$trait == "sp2"),
          sum(d$source == "observed") == sum(retained$response == "sp2"))
write_data(d, "density-inputs")
built <- ggplot2::ggplot_build(p)
for (j in 1:2) {
  write_data(built$data[[j]][c("x", "density")], paste0("density-layer-", j))
}
cat("Pinned grouped statistics, unit-column refusal and selected-response density inputs passed.\n")

if ("--render" %in% args) {
  ggplot2::ggsave(file.path(out, "rootogram-r.png"), root, width=8, height=4, dpi=140)
  grouped <- predictive_check(fit, type = "stat_grouped", group = "family",
    stat = "zero_fraction", nsim = 13L, seed = seed)
  ggplot2::ggsave(file.path(out, "grouped-r.png"), grouped, width=6, height=4, dpi=140)
  ggplot2::ggsave(file.path(out, "density-r.png"), p, width=6, height=4, dpi=140)
}
