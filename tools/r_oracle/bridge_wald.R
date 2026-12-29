# Use the bridge_postfit.jl fixtures and the isolated environment for bridge_juliacall.R.
suppressPackageStartupMessages(library(gllvmTMB))
args <- commandArgs(TRUE)
stopifnot(length(args) %in% c(5L, 6L), as.character(packageVersion("gllvmTMB")) == "0.9.3")
verb <- if ("--responses" %in% args) "responses" else "traits"
options(gllvmTMB.julia_project = args[[2L]],
        gllvmTMB.GLLVModels.jl.path = args[[3L]],
        gllvmTMB.julia_home = args[[4L]])
out <- args[[5L]]
dir.create(out, showWarnings = FALSE, recursive = TRUE)
form <- as.formula(sprintf("%s(r3,r1,r4,r2) ~ 1 + latent(1 | unit, d = 1, unique = FALSE)", verb))
refusal <- function(expr, needle) {
  answer <- tryCatch(force(expr), error = conditionMessage)
  stopifnot(is.character(answer), grepl(needle, answer, fixed = TRUE))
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
  run <- function(...) gllvmTMB(form, data, unit = "unit", engine = "julia",
     family = family, missing = miss_control(response = "include"), ...)
  fit <- run()
  stopifnot(inherits(fit, "gllvmTMB_julia"), !is.null(fit$bridge_input),
            is.null(fit$ci_method))
  ci <- confint(fit)
  ci90 <- confint(fit, method = "wald", level = 0.9)
  indices <- c(nrow(ci90), 1L, nrow(ci90))
  terms <- rownames(ci90)[indices]
  selected <- confint(fit, parm = indices, method = "wald", level = 0.9)
  stopifnot(identical(ci, confint(fit, method = "wald")),
            identical(selected, confint(fit, parm = terms, method = "wald", level = 0.9)),
            identical(rownames(selected), terms),
            identical(colnames(ci90), c("5.0 %", "95.0 %")),
            identical(attr(ci, "ci_method"), "wald"),
            identical(attr(ci, "ci_status"), "available"),
            identical(attr(ci, "ci_note"), ""),
            all(ci[, 1] <= ci90[, 1]), all(ci[, 2] >= ci90[, 2]))
  refusal(confint(fit, method = "stored"), "GJL-GATE-NO-CI-PAYLOAD")
  stored <- run(ci_method = "wald", ci_level = 0.9)
  stopifnot(identical(ci90, confint(stored, level = 0.9, method = "stored")),
            identical(ci90, confint(stored, level = 0.9)),
            identical(selected, confint(stored, level = 0.9, parm = terms)),
            identical(ci, confint(stored, method = "wald")))
  for (bad in c(0, -1, nrow(ci) + 1, 1.2, NA_real_)) {
    refusal(confint(stored, parm = bad, level = 0.9), "Out-of-range")
  }
  empty <- confint(stored, parm = integer(), level = 0.9)
  stopifnot(identical(dim(empty), c(0L, 2L)), length(attr(empty, "ci_method")) == 0L,
            length(attr(empty, "ci_status")) == 0L, length(attr(empty, "ci_note")) == 0L)
  refusal(confint(stored, parm = "Lambda", level = 0.9), "Unknown `parm`")
  refusal(confint(stored), "cannot recompute a different level")
  refusal(confint(stored, method = "invalid"), "should be one of")
  file <- file.path(out, paste0(tag, ".tsv"))
  con <- file(file, "wt")
  cat("level\tterm\tlower\tupper\tmethod\tstatus\n", file = con)
  for (level in c(0.95, 0.9)) {
    bounds <- if (level == 0.95) ci else ci90
    writeLines(sprintf("%.2f\t%s\t%.17g\t%.17g\t%s\t%s", level, rownames(bounds),
       bounds[, 1], bounds[, 2], attr(bounds, "ci_method"), attr(bounds, "ci_status")), con)
  }
  close(con)
  cat(tag, nrow(ci), "terms, two levels, exact selectors and stores passed\n")
}
