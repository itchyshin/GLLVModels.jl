library(gllvmTMB)
stopifnot(as.character(packageVersion("gllvmTMB")) == "0.9.3")
out <- commandArgs(TRUE)[[1L]]
dat <- read.csv(file.path(out, "varied-basis-missing-training.csv"))
K <- as.matrix(read.csv(file.path(out, "kernel.csv"), check.names = FALSE))
rownames(K) <- colnames(K)
dat$trait <- factor(dat$trait, levels = colnames(K))
control <- gllvmTMBcontrol(se = FALSE)
for (kind in c("iid", "kernel", "slope")) {
  formula <- switch(kind,
    iid = value ~ 1 + x_var + column_coef(1 + x_var | trait),
    kernel = value ~ 1 + x_var + kernel_coef(1 + x_var | trait, K = K, rho = 0.58),
    slope = value ~ 1 + x_var + kernel_slope(x_var | trait, K = K))
  for (policy in c("drop", "include")) {
    fit <- gllvmTMB(formula, dat, trait = "trait", unit = "unit",
                    missing = miss_control(response = policy), control = control, silent = TRUE)
    f <- suppressMessages(fitted(fit))
    z <- (fit$data$value - f) / fit$report$sigma_eps[[1L]]
    normal <- stats::residuals(fit, seed = 59)
    uniform <- stats::residuals(fit, scale = "uniform", seed = 59)
    subset <- stats::residuals(fit, trait = "r01", seed = 59)
    stopifnot(nrow(normal) == nrow(fit$data),
              identical(is.na(normal$residual), is.na(z)),
              max(abs(normal$residual - z), na.rm = TRUE) < 1e-9,
              max(abs(uniform$residual - pnorm(z)), na.rm = TRUE) < 1e-9,
              identical(subset$.row, normal$.row[normal$trait == "r01"]))
    key <- paste(kind, policy, sep = "-")
    write.csv(normal, file.path(out, paste0("coef-residual-", key, "-normal.csv")), row.names = FALSE)
    write.csv(uniform, file.path(out, paste0("coef-residual-", key, "-uniform.csv")), row.names = FALSE)
    write.csv(subset, file.path(out, paste0("coef-residual-", key, "-selected.csv")), row.names = FALSE)
    cat(key, "rows", nrow(normal), "masked", sum(is.na(z)), "selected", nrow(subset), "\n")
    if (key == "kernel-include") {
      expect <- stats::residuals(fit, seed = 59, trait = c("r01", "r02"))
      plot <- predictive_check(fit, type = "rq_qq", trait = c("r01", "r02"), seed = 59,
                               nsim = 20L, condition_on_RE = FALSE)
      matched <- attr(plot, "gllvmTMB_diagnostic")$data
      stopifnot(identical(matched, expect))
      built <- ggplot2::ggplot_build(plot)
      points <- built$data[[1L]]
      panel <- built$layout$layout
      write.csv(data.frame(trait = panel$trait[match(points$PANEL, panel$PANEL)],
                           theoretical = points$theoretical, sample = points$sample),
                file.path(out, "coef-residual-qq-points.csv"), row.names = FALSE)
      ggplot2::ggsave(file.path(out, "coef-residual-r.png"), plot, width = 7, height = 3.7, dpi = 130)
    }
  }
}

wide <- read.csv(file.path(out, "varied-wide-missing.csv"))
metadata <- read.csv(file.path(out, "wide-reference-interleaved", "metadata.csv"))
wide_lhs <- paste0("traits(", paste(colnames(K), collapse = ", "), ")")
formula <- as.formula(paste(wide_lhs,
  "~ 0 + pathway + x:pathway + kernel_coef(1 + x | trait, K = K, rho = 0.58)"))
for (policy in c("drop", "include")) {
  fit <- gllvmTMB(formula, wide, unit = "unit", column_data = metadata, control = control,
                  missing = miss_control(response = policy), silent = TRUE)
  values <- stats::residuals(fit, seed = 59)
  stopifnot(nrow(values) == nrow(fit$data), sum(values$status == "ok") == 267L)
  write.csv(values, file.path(out, paste0("coef-residual-wide-", policy, ".csv")), row.names = FALSE)
}
