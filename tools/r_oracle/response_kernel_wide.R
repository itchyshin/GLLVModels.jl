library(gllvmTMB)
stopifnot(as.character(packageVersion("gllvmTMB")) == "0.9.3")
args <- commandArgs(TRUE)
out <- args[[1L]]
layout <- if (length(args) > 1L) args[[2L]] else "interleaved"
stopifnot(layout %in% c("interleaved", "contiguous"))
wide_out <- file.path(out, paste0("wide-reference-", layout))
dir.create(wide_out, showWarnings = FALSE)
long <- read.csv(file.path(out, "training.csv"))
K <- as.matrix(read.csv(file.path(out, "kernel.csv"), check.names = FALSE))
rownames(K) <- colnames(K)
labels <- colnames(K)
long$trait <- factor(long$trait, levels = labels)
groups <- c("C3", "C4", "CAM")
pathway <- if (layout == "interleaved") rep(groups, times = 6) else rep(groups, each = 6)
metadata <- data.frame(trait = labels, pathway = factor(pathway))
wide <- data.frame(unit = unique(long$unit), x = long$x[match(unique(long$unit), long$unit)])
for (label in labels) wide[[label]] <- long$value[long$trait == label]
ctl <- gllvmTMBcontrol(se = FALSE)
for (bar in c("|", "||")) for (strength in c("0.58", "NULL")) {
  marker <- paste0("kernel_coef(1 + x ", bar, " trait, K = K, name = 'env', rho = ", strength, ")")
  rhs <- paste("0 + pathway + x:pathway +", marker)
  long_formula <- as.formula(paste("value ~", rhs))
  wide_formula <- as.formula(paste0("traits(", paste(labels, collapse = ","), ") ~ ", rhs))
  fit_r <- function(formula, data, extra) suppressMessages(
    do.call(gllvmTMB, c(list(formula = formula, data = data, column_data = metadata,
                            unit = "unit", control = ctl, silent = TRUE), extra)))
  l <- fit_r(long_formula, long, list(trait = "trait"))
  w <- fit_r(wide_formula, wide, list())
  ls <- suppressMessages(extract_Sigma(l, level = "column_coef"))
  ws <- suppressMessages(extract_Sigma(w, level = "column_coef"))
  keyed_rows <- function(fit) order(fit$tmb_data$trait_id, fit$tmb_data$site_id)
  lr <- keyed_rows(l)
  wr <- keyed_rows(w)
  likelihood_delta <- abs(l$opt$objective - w$opt$objective)
  stopifnot(l$opt$convergence == 0L, w$opt$convergence == 0L,
            likelihood_delta < 1e-8,
            isTRUE(all.equal(l$opt$par, w$opt$par, tolerance = 1e-5)),
            identical(l$tmb_data$y[lr], w$tmb_data$y[wr]),
            identical(colnames(l$tmb_data$X_fix), colnames(w$tmb_data$X_fix)),
            identical(unname(l$tmb_data$X_fix[lr, ]), unname(w$tmb_data$X_fix[wr, ])),
            isTRUE(all.equal(ls, ws, tolerance = 1e-5)))
  cat("Keyed row design and values agree; likelihood delta", likelihood_delta, "\n")
  key <- paste(if (bar == "|") "full" else "diagonal", if (strength == "NULL") "estimated" else "fixed", sep = "-")
  cat(key, "logLik", as.numeric(logLik(l)), "rho", ls$rho,
      "nfixed", length(l$tmb_obj$env$parList(l$opt$par)$b_fix), "\n")
  write.csv(l$tmb_data$X_fix[lr, ], file.path(wide_out, paste0(key, "-design.csv")), row.names = FALSE)
  write.csv(ls$Sigma, file.path(wide_out, paste0(key, "-basis-covariance.csv")), row.names = FALSE)
  write.csv(data.frame(loglik = as.numeric(logLik(l)), rho = ls$rho),
            file.path(wide_out, paste0(key, "-fit.csv")), row.names = FALSE)
}
write.csv(wide, file.path(wide_out, "wide.csv"), row.names = FALSE)
write.csv(metadata, file.path(wide_out, "metadata.csv"), row.names = FALSE)

slope_formula <- as.formula(paste0("traits(", paste(labels, collapse = ","),
                                   ") ~ 1 + kernel_slope(x | trait, K = K)"))
slope_error <- tryCatch(gllvmTMB(slope_formula, wide, unit = "unit", control = ctl,
                                 silent = TRUE), error = identity)
stopifnot(inherits(slope_error, "error"),
          grepl("slope helpers currently require long-format", conditionMessage(slope_error)))
cat("Pinned R refuses kernel_slope on a wide table.\n")
