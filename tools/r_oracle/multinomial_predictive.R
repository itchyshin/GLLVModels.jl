suppressPackageStartupMessages(library(gllvmTMB))
suppressPackageStartupMessages(library(ggplot2))

args <- commandArgs(TRUE)
selector <- args[[3L]]
d <- read.delim(args[[1L]])
names(d)[[2L]] <- selector
d <- d[c(5:nrow(d), 1:4), ]
d$value <- factor(d$value, levels = c("insectivore", "frugivore", "granivore", "unused"))
d$value[d$unit == 29] <- NA
formula <- as.formula(sprintf("value ~ 0 + %s + (0 + %s):bill", selector, selector))

write_table <- function(rows, dir, label) {
  for (column in names(rows)) {
    if (!is.double(rows[[column]])) next
    values <- rows[[column]]
    rows[[column]] <- ifelse(is.na(values), NA_character_, sprintf("%.17g", values))
  }
  write.table(rows, file.path(dir, paste0(label, ".tsv")),
              quote = FALSE, row.names = FALSE, sep = "\t")
}

render <- function(fit, dir, label, draw_file = FALSE, ...) {
  fig <- predictive_check(fit, nsim = 9L, seed = 81L, ...)
  metadata <- attr(fig, "gllvmTMB_diagnostic")
  chart <- suppressWarnings(ggplot_build(fig))
  if (draw_file) {
    suppressWarnings(ggsave(file.path(dir, paste0(label, ".png")), plot = fig,
                             width = 9, height = 4, dpi = 100, bg = "white"))
  }
  write_table(metadata$data, dir, paste0(label, "-metadata"))
  for (layer in seq_along(chart$data)) {
    write_table(chart$data[[layer]], dir, paste0(label, "-layer-", layer))
  }
  list(metadata = metadata$data, layers = chart$data)
}

for (policy in c("drop", "include")) {
  dir <- file.path(args[[2L]], policy)
  dir.create(dir, showWarnings = FALSE, recursive = TRUE)
  importance <- rep(c(1, 0.5, 0), length.out = nrow(d))
  call_args <- list(formula, d, unit = "unit", family = multinomial(baseline = "granivore"),
                    missing = miss_control(response = policy),
                    weights = if (policy == "include") rep(importance, each = 2L) else NULL)
  if (selector == "response") call_args$response <- selector
  fit <- suppressWarnings(do.call(gllvmTMB, call_args))

  exact <- predictive_check(fit, nsim = 9L, seed = 81L)
  exact_rows <- attr(exact, "gllvmTMB_diagnostic")$data
  exact_build <- tryCatch(suppressWarnings(ggplot_build(exact)), error = identity)
  stopifnot(inherits(exact_build, "error"),
            all(exact_rows$status %in% c("unsupported_family", "missing_response")))
  write_table(exact_rows, dir, "exact-metadata")
  writeLines(conditionMessage(exact_build), file.path(dir, "exact-build-error.txt"))

  rank <- render(fit, dir, "rank", draw_file = TRUE, residual_type = "simulation_rank")
  selected <- render(fit, dir, "selected", residual_type = "simulation_rank", trait = "diet:frugivore")
  stopifnot(nrow(rank$layers[[1L]]) == 238L,
            nrow(selected$layers[[1L]]) == 119L)
  render(fit, dir, "mean", draw_file = TRUE, type = "stat_grouped")
  render(fit, dir, "median", type = "stat_grouped", stat = "median", group = "trait_id")
  render(fit, dir, "zero-fraction", type = "stat_grouped", stat = "zero_fraction")
  render(fit, dir, "density", draw_file = TRUE, type = "dens_overlay")
  root <- tryCatch(predictive_check(fit, type = "rootogram", nsim = 9L, seed = 81L), error = identity)
  stopifnot(inherits(root, "error"))
  writeLines(conditionMessage(root), file.path(dir, "rootogram-error.txt"))
}
