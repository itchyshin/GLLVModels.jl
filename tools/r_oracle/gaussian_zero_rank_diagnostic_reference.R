library(gllvmTMB)
args <- commandArgs(TRUE)
data <- read.csv(args[[1L]])
out <- args[[2L]]
names(data)[names(data) == "response"] <- "trait"
fit <- gllvmTMB(value ~ 0 + trait + x, data, unit = "unit", trait = "trait",
                family = gaussian(), missing = miss_control(response = "include"))
raw <- residuals(fit, type = "randomized_quantile", seed = 412)
rows <- diagnostic_table(raw, table = "data")
status <- diagnostic_table(raw, table = "row_status")
stopifnot(is.data.frame(rows), nrow(rows) == nrow(data), sum(status$n) == nrow(rows))
write.csv(rows, file.path(out, "residual-rows.csv"), row.names = FALSE)
write.csv(status, file.path(out, "residual-status.csv"), row.names = FALSE)
p <- predictive_check(fit, type = "rq_qq", seed = 412)
stopifnot(inherits(p, "ggplot"))
for (table in c("data", "row_status", "fit_health_status", "check_gllvmTMB")) {
  result <- diagnostic_table(p, table = table)
  stopifnot(is.data.frame(result), nrow(result) > 0L)
  write.csv(result, file.path(out, paste0("qq-", table, ".csv")), row.names = FALSE)
}
err <- tryCatch(diagnostic_table(data), error = identity)
stopifnot(inherits(err, "error"))
built <- ggplot2::ggplot_build(p)
points <- built$data[[1L]]
panels <- built$layout$layout
write.csv(data.frame(trait = panels$trait[match(points$PANEL, panels$PANEL)],
                     theoretical = points$theoretical, sample = points$sample),
          file.path(out, "qq-points.csv"), row.names = FALSE)
uniform <- diagnostic_table(residuals(fit, type = "randomized_quantile", trait = "b",
                                       scale = "uniform", seed = 412))
write.csv(uniform, file.path(out, "selected-uniform.csv"), row.names = FALSE)
