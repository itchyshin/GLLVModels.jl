library(gllvmTMB)
library(ggplot2)
args <- commandArgs(TRUE)
out <- args[[2L]]
options(digits = 17)
emit <- function(p, name) {
  b <- ggplot_build(p)
  labels <- vapply(p$layers, function(l) class(l$geom)[1L], "")
  for (i in seq_along(labels)) {
    file <- file.path(out, paste0(name, "-", labels[i], ".tsv"))
    write.table(b$data[[i]], file, row.names = FALSE, sep = "\t")
  }
  write.table(b$layout$layout, file.path(out, paste0(name, "-panels.tsv")),
              row.names = FALSE, sep = "\t")
}
rows <- data.frame(
  trait = factor(c("d","b","a","d","b","a"), levels = c("d","b","a")),
  axis = factor(rep(c("LV2","LV1"), each=3), levels=c("LV2","LV1")),
  estimate = c(0.65,0.1,0,0.5,-0.3,0.05),
  se = c(0.1,0.15,NA,0.1,NA,NA),
  lower = c(0.43,-0.15,NA,0.1,-0.52,NA),
  upper = c(0.91,0.32,NA,0.65,-0.08,NA),
  pinned = c(FALSE,FALSE,TRUE,FALSE,FALSE,FALSE),
  pd_hessian = FALSE,
  loading_scale = "standardized")
emit(plot_loadings_confidence_eye(rows, null_region = c(-0.1, 0.1)), "mixed")
emit(plot_loadings_confidence_eye(rows, sort_by = "magnitude", ylim = c(-0.2, 0.7)), "magnitude")
emit(plot_loadings_confidence_eye(transform(rows, lower = NA_real_, upper = NA_real_)), "hollow")
stopifnot(inherits(try(plot_loadings_confidence_eye(rows, loading_scale = "raw"), silent = TRUE), "try-error"))

wide <- read.csv(args[[1L]])
labels <- c("d","b","a","c")
pins <- matrix(NA_real_, 4L, 2L, dimnames = list(labels, c("f1","f2")))
pins[1L,2L] <- 0
control <- gllvmTMBcontrol()
if ("--responses" %in% args) {
  fit <- gllvmTMB(responses(d,b,a,c) ~ 0 + latent(1 | unit, d = 2, unique = FALSE),
                 wide, unit = "unit", lambda_constraint = list(unit = pins), control = control)
} else {
  fit <- gllvmTMB(traits(d,b,a,c) ~ 0 + latent(1 | unit, d = 2, unique = FALSE),
                 wide, unit = "unit", lambda_constraint = list(unit = pins), control = control)
}
stopifnot(fit$opt$convergence == 0L, isTRUE(fit$sd_report$pdHess))
p <- plot_loadings_confidence_eye(fit, conf_level = 0.9, loading_scale = "standardized",
                                  null_region = c(-0.2, 0.2))
emit(p, "fitted")
grDevices::svg(file.path(out, "fitted.svg"), width = 7, height = 6)
print(p)
invisible(grDevices::dev.off())

long_wide <- read.csv("docs/src/assets/gaussian-unit-effect-sd.csv")
labels <- c("a","b","c")
long_wide[labels] <- lapply(long_wide[labels], function(y) y - mean(y))
long <- stack(long_wide[labels])
names(long) <- c("value", "response")
long$unit <- rep(long_wide$id, length(labels))
pin <- matrix(c(0.65, NA_real_, NA_real_), ncol = 1L, dimnames = list(labels, "LV1"))
steering <- gllvmTMBcontrol(optimizer = "optim",
                          optArgs = list(method = "BFGS", control = list(reltol = 1e-13)))
if ("--responses" %in% args) {
  long_fit <- gllvmTMB(value ~ 0 + latent(0 + response | unit, d = 1, unique = FALSE),
                      long, unit = "unit", response = "response", lambda_constraint = list(unit = pin),
                      control = steering)
} else {
  names(long)[names(long) == "response"] <- "trait"
  long_fit <- gllvmTMB(value ~ 0 + latent(0 + trait | unit, d = 1, unique = FALSE),
                      long, unit = "unit", trait = "trait", lambda_constraint = list(unit = pin),
                      control = steering)
}
stopifnot(long_fit$opt$convergence == 0L, isTRUE(long_fit$sd_report$pdHess))
for (scale in c("raw","standardized")) {
  long_figure <- plot_loadings_confidence_eye(long_fit, conf_level = 0.9, loading_scale = scale,
                                               null_region = c(-0.2, 0.2))
  emit(long_figure, paste0("long-", scale))
}
