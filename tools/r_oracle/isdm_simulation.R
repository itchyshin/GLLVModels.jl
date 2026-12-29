library(gllvmTMB)
args <- commandArgs(TRUE)
input <- read.csv(args[[1L]])
data <- input
unique_data <- read.csv(args[[2L]])
out <- args[[3L]]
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
set.seed(731L)
state <- .Random.seed
conditional <- as.matrix(simulate(fit, nsim = 3L, seed = seed, condition_on_RE = TRUE))
marginal <- as.matrix(simulate(fit, nsim = 3L, seed = seed))
stopifnot(identical(state, .Random.seed), identical(dim(conditional), c(177L, 3L)),
          identical(dim(marginal), c(177L, 3L)), !identical(conditional, marginal))
single <- as.matrix(simulate(fit, seed = seed, condition_on_RE = TRUE))
stopifnot(identical(dim(single), c(177L, 1L)), identical(single[, 1L], conditional[, 1L]))
write_loadings <- function(fit, name) {
  loadings <- as.numeric(fit$report$Lambda_B)
  unique_sd <- if (isTRUE(fit$use$diag_B)) fit$report$sd_B else rep(0, length(loadings))
  write_data(data.frame(loadings, unique_sd), name)
}
write_loadings(fit, "loadings")
write_data(conditional, "conditional")
write_data(marginal, "marginal")
write_data(retained[c("row", "unit", "response", "isdm_source")], "training-rows")

fresh <- retained[c(120L, 13L, 117L, 63L), ]
fresh$unit[2L] <- "new-unit"
fresh_draws <- simulate(fit, nsim = 3L, seed = seed, newdata = fresh)
stopifnot(identical(fresh_draws, simulate(fit, nsim = 3L, seed = seed, newdata = fresh,
  condition_on_RE = TRUE)), all(fresh_draws[fresh$isdm_source == "survey", ] %in% 0:1))
write_data(fresh[c("row", "unit", "response", "isdm_source")], "fresh-rows")
write_data(fresh_draws, "fresh")

check_rank <- function(draws, cond, trait = NULL, scale = "uniform") {
  keep <- is.null(trait) | retained$response %in% trait
  observed <- retained$value[keep]
  values <- draws[keep, , drop = FALSE]
  set.seed(seed + 1L)
  expected <- (rowSums(values < observed) + runif(nrow(values),
    max = rowSums(values == observed) + 1L)) / (ncol(values) + 1L)
  actual <- residuals(fit, type = "simulation_rank", nsim = ncol(values), seed = seed,
                      trait = trait, scale = scale, condition_on_RE = cond)
  stopifnot(identical(actual$.row, which(keep)), max(abs(expected - actual$u)) < 1e-12)
  if (scale == "normal") stopifnot(max(abs(qnorm(expected) - actual$residual)) < 1e-12)
  actual
}
write_data(check_rank(conditional, TRUE), "rank-conditional")
write_data(check_rank(conditional, TRUE, trait = "sp2"), "rank-selected")
write_data(check_rank(marginal, FALSE, scale = "normal"), "rank-marginal-normal")
plot <- predictive_check(fit, type = "rq_qq", residual_type = "simulation_rank",
                         nsim = 3L, condition_on_RE = TRUE, seed = seed)
points <- ggplot2::ggplot_build(plot)
xy <- points$data[[1L]]
panel <- points$layout$layout[as.integer(xy$PANEL), ]
stopifnot(nrow(points$layout$layout) == 4L, nrow(xy) == 177L)
write_data(data.frame(trait = panel$trait, family = panel$family,
  theoretical = xy$theoretical, sample = xy$sample), "rank-qq-points")

formula0 <- value ~ 0 + response + response:env + offset(log_support)
fit0 <- fit_source(formula0, input)
fixed <- simulate(fit0, nsim = 2L, seed = seed)
stopifnot(identical(fixed, simulate(fit0, nsim = 2L, seed = seed, condition_on_RE = TRUE)))
write_data(fixed, "zero-rank")

unique_formula <- value ~ 0 + trait + trait:env + trait:src_gbif + trait:src_inat +
  offset(log_support) + latent(0 + trait | cell_id, d = 1)
unique_family <- isdm_sources(gbif = poisson(), inat = poisson(), survey = binomial("cloglog"))
fit_unique <- fit_source(unique_formula, unique_data, family = unique_family, response = "trait", unit = "cell_id")
stopifnot(isTRUE(fit_unique$use$diag_B))
write_loadings(fit_unique, "unique-loadings")
write_data(simulate(fit_unique, nsim = 2L, seed = seed), "unique-marginal")
write_data(simulate(fit_unique, nsim = 2L, seed = seed, condition_on_RE = TRUE), "unique-conditional")

bad_source <- fresh
bad_source$isdm_source[1L] <- "unknown"
stopifnot(inherits(tryCatch(simulate(fit, newdata = bad_source), error = identity), "error"),
  inherits(tryCatch(simulate(fit, nsim = 0L), error = identity), "error"),
  inherits(tryCatch(simulate(fit, n = 1L), error = identity), "gllvmTMB_simulate_n_use_nsim"))
cat("Pinned R integrated-source simulation, simulation ranks, and Q-Q fixtures passed.\n")
