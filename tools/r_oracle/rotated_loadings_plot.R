library(gllvmTMB)
args <- commandArgs(TRUE)
out <- args[[1L]]
table <- read.delim(args[[2L]], check.names = FALSE, stringsAsFactors = FALSE)
wide <- read.csv(args[[3L]])
options(digits = 17)

emit <- function(plot, name) {
  built <- ggplot2::ggplot_build(plot)
  tiles <- built$data[[1L]]
  labs <- if (length(built$data) == 2L) built$data[[2L]] else NULL
  panel <- built$layout$panel_params[[1L]]
  x <- panel$x$get_labels()
  y <- panel$y$get_labels()
  columns <- c("x", "y", "xmin", "xmax", "ymin", "ymax", "fill", "PANEL")
  tsv <- function(suffix, data) {
    write.table(data, file.path(out, paste0(name, "-", suffix, ".tsv")),
                sep = "\t", row.names = FALSE)
  }
  tsv("tiles", tiles[, columns])
  tsv("axes", data.frame(axis = rep(c("x", "y"), c(length(x), length(y))), label = c(x, y)))
  if (!is.null(labs)) {
    tsv("labels", labs[, c("x", "y", "label", "colour", "PANEL")])
  }
}

for (order in c("dominant", "abs_loading", "trait")) {
  emit(plot_rotated_loadings(table, sort = order, show_values = TRUE, digits = 3), order)
}
mixed <- rbind(transform(table, level = "unit_obs", loading = -loading),
               transform(table, level = "unit"))
emit(plot_rotated_loadings(mixed, limits = c(-0.4, 0.8), digits = 1), "facets")
emit(plot_rotated_loadings(mixed, facet = "none", show_values = FALSE), "combined")
big <- table[rep(seq_len(nrow(table)), 11L), ]
emit(plot_rotated_loadings(big), "hidden")
stopifnot(length(ggplot2::ggplot_build(plot_rotated_loadings(big))$data) == 1L)

fit <- if ("--responses" %in% args) {
  gllvmTMB(responses(d, b, a, c) ~ 1 + latent(1 | unit, d = 2, unique = FALSE),
           data = wide, unit = "unit", control = gllvmTMBcontrol(se = FALSE))
} else {
  gllvmTMB(traits(d, b, a, c) ~ 1 + latent(1 | unit, d = 2, unique = FALSE),
           data = wide, unit = "unit", control = gllvmTMBcontrol(se = FALSE))
}
stopifnot(fit$opt$convergence == 0L)
fitted_plot <- plot_rotated_loadings(fit, digits = 3)
fitted_table <- attr(fitted_plot, "gllvmTMB_data")
write.table(fitted_table[, c("trait", "axis", "loading", "loading_scale")],
            file.path(out, "fit-values.tsv"), sep = "\t", row.names = FALSE)
emit(fitted_plot, "fit")
grDevices::svg(file.path(out, "fit.svg"), width = 7, height = 4)
print(fitted_plot)
invisible(grDevices::dev.off())
