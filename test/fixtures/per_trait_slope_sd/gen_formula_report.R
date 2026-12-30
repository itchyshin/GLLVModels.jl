# Run with the pinned gllvmTMB library. Args: fixture CSV, output directory, pin|candidate.
args <- commandArgs(TRUE)
suppressPackageStartupMessages(library(gllvmTMB))
stopifnot(as.character(packageVersion("gllvmTMB")) == "0.9.3")
TMB::openmp(1)
wide <- read.csv(args[[1L]])
out <- args[[2L]]
candidate <- identical(args[[3L]], "candidate")
dir.create(out, recursive = TRUE, showWarnings = FALSE)
long <- data.frame(unit = rep(wide$unit, 3L), x = rep(wide$x, 3L),
                   response = rep(c("t1", "t2", "t3"), each = nrow(wide)),
                   value = as.numeric(as.matrix(wide[c("t1", "t2", "t3")])))
long <- long[rev(seq_len(nrow(long))), ]
wide_formula <- if (candidate) responses(t1, t2, t3) ~ 1 + unique(1 + x | unit) else
  traits(t1, t2, t3) ~ 1 + unique(1 + x | unit)
ctl <- gllvmTMBcontrol(optArgs = list(control = list(rel.tol = 1e-12, x.tol = 1e-12)))
fit_wide <- suppressWarnings(gllvmTMB(wide_formula, data = wide, unit = "unit", control = ctl, silent = TRUE))
long_call <- list(formula = value ~ 0 + response + unique(1 + x | unit),
                  data = long, unit = "unit", control = ctl, silent = TRUE)
long_call[[if (candidate) "response" else "trait"]] <- "response"
fit_long <- suppressWarnings(do.call(gllvmTMB, long_call))
rows <- list()
for (layout in c("wide", "long")) {
  model <- if (layout == "wide") fit_wide else fit_long
  stopifnot(model$tmb_data$use_diag_B_slope == 1L, model$tmb_data$use_rr_B_slope == 0L)
  for (scale in c("sd", "variance")) {
    result <- slope_sd_ci(model, level = .90, scale = scale)
    stopifnot(nrow(result) == 3L, all(result$status == "ok"), !attr(result, "calibrated"))
    rows[[length(rows) + 1L]] <- data.frame(layout, measured = nobs(model),
                                            loglik = as.numeric(logLik(model)), result)
    if (layout == "wide") {
      header <- head(capture.output(print(result)), 5L)
      writeLines(header, file.path(out, paste0("formula_", scale, "_heading.txt")))
    }
  }
}
write.table(do.call(rbind, rows), file.path(out, "formula_slope_report.tsv"), row.names = FALSE,
            quote = FALSE, sep = "\t")
