library(gllvmTMB)
stopifnot(as.character(packageVersion("gllvmTMB")) == "0.9.3")
out <- commandArgs(TRUE)[[1L]]
dat <- read.csv(file.path(out, "varied-basis-missing-training.csv"))
K <- as.matrix(read.csv(file.path(out, "kernel.csv"), check.names = FALSE))
rownames(K) <- colnames(K)
dat$trait <- factor(dat$trait, levels = colnames(K))
grid <- read.csv(file.path(out, "coef-predict-newdata.csv"))
control <- gllvmTMBcontrol(se = FALSE)
capture <- function(expr) {
  warning_text <- character()
  value <- withCallingHandlers(suppressMessages(expr), warning = function(w) {
    warning_text <<- c(warning_text, conditionMessage(w))
    invokeRestart("muffleWarning")
  })
  list(value = value, warnings = warning_text)
}
store <- function(key, values) write.csv(values, file.path(out, paste0("coef-sim-public-", key, ".csv")),
                                        row.names = FALSE)
nsim <- 4L
for (kind in c("iid", "kernel", "slope")) {
  formula <- switch(kind,
    iid = value ~ 1 + x_var + column_coef(1 + x_var | trait),
    kernel = value ~ 1 + x_var + kernel_coef(1 + x_var | trait, K = K, rho = 0.58),
    slope = value ~ 1 + x_var + kernel_slope(x_var | trait, K = K))
  for (policy in c("drop", "include")) {
    key <- paste(kind, policy, sep = "-")
    seed <- if (policy == "drop") -41L else 914L
    fit <- gllvmTMB(formula, dat, trait = "trait", unit = "unit", control = control,
                    missing = miss_control(response = policy), silent = TRUE)
    set.seed(2L)
    state <- .Random.seed
    conditional <- capture(simulate(fit, nsim = nsim, seed = seed, condition_on_RE = TRUE))
    fallback <- capture(simulate(fit, nsim, seed = seed, condition_on_RE = FALSE))
    fresh <- capture(simulate(fit, nsim = nsim, seed = seed, newdata = grid))
    one <- simulate(fit, seed = seed, condition_on_RE = TRUE)
    stopifnot(identical(state, .Random.seed), !length(conditional$warnings),
              any(grepl("Falling back to conditional simulation", fallback$warnings)),
              any(grepl("cannot re-add every active random-effect tier", fresh$warnings)),
              identical(conditional$value, fallback$value), identical(one[, 1L], conditional$value[, 1L]))
    store(paste0(key, "-conditional"), conditional$value)
    store(paste0(key, "-fresh"), fresh$value)
    both <- residuals(fit, type = "simulation_rank", nsim = nsim, seed = seed)
    selected <- residuals(fit, type = "simulation_rank", ndraws = nsim, seed = seed,
                          trait = c("r01", "r02"), scale = "uniform")
    marginal <- capture(residuals(fit, type = "simulation_rank", nsim = nsim, seed = seed,
                                  condition_on_RE = FALSE))
    stopifnot(identical(state, .Random.seed),
              identical(both$residual, marginal$value$residual),
              !any(marginal$value$condition_on_RE),
              any(grepl("Falling back to conditional simulation", marginal$warnings)))
    store(paste0(key, "-ranks"), both)
    store(paste0(key, "-selected"), selected)
    if (key == "kernel-include") {
      plot <- predictive_check(fit, type = "rq_qq", residual_type = "simulation_rank",
                               trait = c("r01", "r02"), nsim = nsim, seed = seed)
      data <- attr(plot, "gllvmTMB_diagnostic")$data
      normal_subset <- residuals(fit, type = "simulation_rank", nsim = nsim, seed = seed,
                                  trait = c("r01", "r02"))
      stopifnot(identical(data, normal_subset))
      store(paste0(key, "-qq"), data)
      ggplot2::ggsave(file.path(out, "coef-simulation-rank-r.png"), plot, width = 7, height = 3.7, dpi = 130)
    }
    cat(key, "training draws", paste(dim(conditional$value), collapse = "x"),
        "masked", sum(is.na(conditional$value[, 1L])), "selected", nrow(selected), "\n")
  }
}

wide <- read.csv(file.path(out, "varied-wide-missing.csv"))
metadata <- read.csv(file.path(out, "wide-reference-interleaved", "metadata.csv"))
wide_lhs <- paste0("traits(", paste(colnames(K), collapse = ", "), ")")
wide_formula <- as.formula(paste(wide_lhs,
  "~ 0 + pathway + x:pathway + kernel_coef(1 + x | trait, K = K, rho = 0.58)"))
for (policy in c("drop", "include")) {
  fit <- gllvmTMB(wide_formula, wide, unit = "unit", column_data = metadata,
                  control = control, missing = miss_control(response = policy), silent = TRUE)
  draws <- simulate(fit, nsim = nsim, seed = 914L, condition_on_RE = TRUE)
  store(paste0("wide-", policy), draws)
  store(paste0("wide-", policy, "-ranks"), residuals(fit, type = "simulation_rank", seed = 914L, nsim = nsim))
}
