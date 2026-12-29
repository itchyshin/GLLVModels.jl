library(gllvmTMB)
args <- commandArgs(TRUE)
input <- read.csv(args[[1L]])
out <- args[[2L]]
selector <- if ("--candidate-names" %in% args) list(response = "response") else list(trait = "response")
family <- isdm_sources(
  literature = isdm_source(poisson(), observation = ~ 1 + obs),
  survey = binomial("cloglog"),
  gbif = isdm_source(poisson(), observation = ~ 1 + obs)
)
formula <- value ~ 0 + response + response:env + offset(log_support) +
  latent(0 + response | unit, d = 1, unique = FALSE)
fit_sources <- function(data) {
  do.call(gllvmTMB, c(list(formula = formula, data = data, unit = "unit",
    family = family, control = gllvmTMBcontrol(se = FALSE, n_init = 1L), silent = TRUE),
    selector))
}
write_data <- function(data, name) {
  write.table(data, file.path(out, name), sep = "\t", quote = FALSE, row.names = FALSE)
}

seed <- 1924L
set.seed(731L)
rng <- .Random.seed
for (case in c("complete", "drop")) {
  data <- input
  if (case == "drop") data$value[c(3L, 78L, 142L)] <- NA_real_
  fit <- fit_sources(data)
  retained <- data[!is.na(data$value), ]
  stopifnot(fit$opt$convergence == 0L, nobs(fit) == nrow(retained))
  uniform <- residuals(fit, scale = "uniform", seed = seed)
  normal <- residuals(fit, scale = "normal", seed = seed)
  selected <- residuals(fit, scale = "uniform", seed = seed, trait = "sp2")
  mixed_selector <- residuals(fit, scale = "uniform", seed = seed,
    trait = c("sp2", "absent"))
  no_match <- tryCatch(residuals(fit, seed = seed, trait = "absent"), error = identity)
  pearson <- tryCatch(residuals(fit, type = "pearson"), error = identity)
  stopifnot(identical(rng, .Random.seed), inherits(no_match, "error"),
    inherits(pearson, "error"), identical(selected, mixed_selector),
    identical(uniform$.row, seq_len(nrow(retained))),
    identical(uniform$trait, retained$response), all(uniform$status == "ok"),
    max(abs(normal$residual - qnorm(uniform$u))) < 1e-13,
    max(abs(selected$u - uniform$u[uniform$trait == "sp2"])) > 0.01)
  write_data(cbind(input_row = retained$row, uniform), paste0(case, "-uniform.tsv"))
  write_data(normal, paste0(case, "-normal.tsv"))
  write_data(selected, paste0(case, "-selected.tsv"))
  write_data(data.frame(input_row = retained$row, eta = predict(fit)$est),
             paste0(case, "-link.tsv"))
  status <- diagnostic_table(normal, table = "row_status")
  stopifnot(nrow(status) == 1L, status$status == "ok")
  write_data(status, paste0(case, "-status.tsv"))

  if (case == "drop") {
    plot <- predictive_check(fit, type = "rq_qq", seed = seed)
    plotted <- diagnostic_table(plot)
    stopifnot(inherits(plot, "ggplot"), all(plotted$residual == normal$residual))
    built <- ggplot2::ggplot_build(plot)
    layout <- built$layout$layout
    points <- built$data[[1L]]
    panel <- layout[as.integer(points$PANEL), ]
    stopifnot(nrow(layout) == 4L, nrow(points) == nrow(retained),
              setequal(as.character(layout$family), c("poisson", "binomial")))
    write_data(data.frame(trait = panel$trait, family = panel$family,
      theoretical = points$theoretical, sample = points$sample), "plot-points.tsv")
    if ("--draw" %in% args) {
      ggplot2::ggsave(file.path(out, "rq-r.png"), plot, width = 8, height = 5, dpi = 110)
    }
  }
}
cat("Pinned integrated-source residuals, selectors and four drawn Q-Q facets passed.\n")
