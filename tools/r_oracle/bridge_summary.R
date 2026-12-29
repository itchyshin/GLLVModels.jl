# Run with the training fixtures and resolved JuliaCall environment from bridge_juliacall.R.
suppressPackageStartupMessages(library(gllvmTMB))
args <- commandArgs(TRUE)
stopifnot(length(args) %in% c(5L, 6L), packageVersion("gllvmTMB") == "0.9.3")
options(gllvmTMB.julia_project = args[[2L]], gllvmTMB.GLLVModels.jl.path = args[[3L]],
        gllvmTMB.julia_home = args[[4L]])
out <- args[[5L]]
wide_verb <- if ("--responses" %in% args) "responses" else "traits"
form <- as.formula(sprintf("%s(r3, r1, r4, r2) ~ 1 + latent(1 | unit, d = 1, unique = FALSE)",
                           wide_verb))
dir.create(out, showWarnings = FALSE, recursive = TRUE)
save_frame <- function(x, file) {
  write.table(x, file, quote = TRUE, sep = "\t", row.names = FALSE)
}
for (tag in c("gaussian", "poisson", "poisson-masked")) {
  payload <- function(field) {
    as.matrix(read.table(file.path(args[[1L]], paste0(tag, "-payload-", field, ".tsv"))))
  }
  labels <- as.vector(payload("labels"))
  units <- as.vector(payload("units"))
  y <- payload("y")
  dimnames(y) <- list(labels, units)
  if (tag == "poisson-masked") y[payload("mask") == 0] <- NA_real_
  data <- data.frame(unit = units, t(y), check.names = FALSE)
  family <- if (tag == "gaussian") gaussian() else poisson()
  fit <- gllvmTMB(form,
                  data, unit = "unit", engine = "julia", family = family,
                  missing = miss_control(response = "include"))
  result <- summary(fit)
  stopifnot(inherits(result, "summary.gllvmTMB_julia"), result$status$partial,
            result$header$engine == "julia", result$header$nobs == sum(!is.na(y)))
  save_frame(as.data.frame(result$header), file.path(out, paste0(tag, "-header.tsv")))
  save_frame(data.frame(field = names(result$status), value = vapply(result$status,
     function(x) if (length(x)) as.character(x)[1L] else NA_character_, "")),
     file.path(out, paste0(tag, "-status.tsv")))
  save_matrix <- function(x, field) {
    stopifnot(!is.null(rownames(x)))
    columns <- colnames(x)
    if (is.null(columns)) columns <- paste0("LV", seq_len(ncol(x)))
    values <- data.frame(row = rep(rownames(x), ncol(x)),
                         column = rep(columns, each = nrow(x)),
                         estimate = as.vector(x))
    save_frame(values, file.path(out, paste0(tag, "-", field, ".tsv")))
  }
  save_matrix(result$covariance$Sigma, "Sigma")
  save_matrix(result$covariance$correlation, "correlation")
  save_matrix(result$coefficients$loadings, "loadings")
  save_frame(data.frame(term = names(result$covariance$communality),
                        estimate = unname(result$covariance$communality)),
             file.path(out, paste0(tag, "-communality.tsv")))
  for (digits in c(2L, 3L)) {
    printed <- capture.output(print(result, digits = digits))
    writeLines(printed, file.path(out, paste0(tag, "-print-", digits, ".txt")))
  }
  for (kind in c("fixed", "ran_pars", "cutpoint")) {
    values <- tidy(fit, effects = kind)
    save_frame(values, file.path(out, paste0(tag, "-tidy-", kind, ".tsv")))
    cat(tag, kind, nrow(values), "\n")
  }
  refuse <- tryCatch(tidy(fit, conf.int = TRUE), error = identity)
  stopifnot(inherits(refuse, "gllvmTMB_julia_gate"))
}
