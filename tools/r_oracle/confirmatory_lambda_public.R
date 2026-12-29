suppressPackageStartupMessages(library(gllvmTMB))
out <- commandArgs(TRUE)[1L]
dir.create(out, recursive = TRUE, showWarnings = FALSE)

species <- letters[1:5]
group <- c("A", "B", "A", "B", NA_character_)
axes <- list(A = 1L, B = 2L)
run_case <- function(name, expr) {
  warnings <- character()
  result <- withCallingHandlers(
    tryCatch(force(expr), error = identity),
    warning = function(w) {
      warnings <<- c(warnings, conditionMessage(w))
      invokeRestart("muffleWarning")
    }
  )
  writeLines(warnings, file.path(out, paste0(name, "-warnings.txt")))
  if (inherits(result, "error")) {
    writeLines(conditionMessage(result), file.path(out, paste0(name, "-error.txt")))
    return(invisible(result))
  }
  reported <- data.frame(response = rownames(result), result, check.names = FALSE)
  write.table(reported, file.path(out, paste0(name, ".tsv")), sep = "\t",
              row.names = FALSE, quote = FALSE)
  invisible(result)
}

run_case("default", confirmatory_lambda(species, group, 2L, axes))
run_case("automatic", confirmatory_lambda(species, group, 2L, axes, NULL))
run_case("explicit", confirmatory_lambda(
  species, group, 2L, axes, c("c", "d"), c("alpha", "beta")
))
run_case("multi_axis", confirmatory_lambda(species, group, 3L, list(A = c(1L, 3L), B = 2L)))
run_case("numeric_groups", confirmatory_lambda(
  species, c(1, 2, 1, 2, NA_real_), 2L, c("1" = 1L, "2" = 2L)
))
run_case("unknown_group", confirmatory_lambda(
  species, group, 2L, list(absent = 1L, B = 2L)
))
run_case("unknown_automatic", confirmatory_lambda(
  species, group, 2L, list(absent = 1L, A = 1L, B = 2L), NULL
))
run_case("upper_free", confirmatory_lambda(species, group, 2L, list(A = 2L, B = 1L)))
run_case("upper_fixed", confirmatory_lambda(species, group, 2L, list(A = 2L, B = 1L),
                                           c("a", NA_character_)))
run_case("upper_pin", confirmatory_lambda(species, group, 2L, axes, c(NA_character_, "a")))
run_case("unknown_anchor", confirmatory_lambda(species, group, 2L, axes, c("f", "d")))
run_case("axis_range", confirmatory_lambda(species, group, 2L, list(A = 3L, B = 2L)))
run_case("axis_labels", confirmatory_lambda(
  species, group, 2L, axes, axis_labels = "alpha"
))

stopifnot(any(grepl("will have no estimated loading",
                   readLines(file.path(out, "upper_free-warnings.txt")), fixed = TRUE)))
stopifnot(length(readLines(file.path(out, "upper_fixed-warnings.txt"))) == 0L)

# Use the established six-response fixture to check that each public fitted
# layout consumes the builder's matrix in the expected order.
values <- t(as.matrix(read.csv("test/fixtures/confirmatory_lambda_1649_Y.csv", header = FALSE)))
colnames(values) <- letters[1:6]
values <- sweep(values, 2L, colMeans(values))
wide <- data.frame(unit = seq_len(nrow(values)), values)
long <- data.frame(unit = rep(wide$unit, ncol(values)),
                   response = rep(colnames(values), each = nrow(values)),
                   value = as.vector(values))
args <- commandArgs(TRUE)
helper <- if ("--responses" %in% args) "responses" else "traits"
selector <- if (helper == "responses") "response" else "trait"
wide_formula <- stats::as.formula(paste0(
  helper, "(a,b,c,d,e,f) ~ 0 + latent(1 | unit, d = 2, unique = FALSE)"
))
long_formula <- value ~ 0 + latent(0 + response | unit, d = 2, unique = FALSE)
M <- confirmatory_lambda(colnames(values), rep(c("A", "B"), 3L), 2L,
                         list(A = 1L, B = 2L))
ctrl <- gllvmTMBcontrol(n_init = 1L, init_jitter = 0,
                       optArgs = list(control = list(rel.tol = 1e-12,
                         x.tol = 1e-12, eval.max = 2000L, iter.max = 1500L)))
options(digits = 17L)
write.table(wide, file.path(out, "fit-data.tsv"), sep = "\t", row.names = FALSE,
            quote = FALSE)
for (layout in c("wide", "long")) {
  params <- list(if (layout == "wide") wide_formula else long_formula,
                 if (layout == "wide") wide else long, unit = "unit",
                 lambda_constraint = list(unit = M), control = ctrl, silent = TRUE)
  if (layout == "long") params[[selector]] <- "response"
  fit <- do.call(gllvmTMB, params)
  stopifnot(fit$opt$convergence == 0L)
  estimated <- fit$report$Lambda_B
  stopifnot(identical(dim(estimated), dim(M)), all(estimated[is.finite(M)] == M[is.finite(M)]))
  covariance <- tcrossprod(estimated) + diag(as.numeric(fit$report$sigma_eps)^2, ncol(values))
  write.table(covariance, file.path(out, paste0("fit-", layout, "-covariance.tsv")),
              sep = "\t", row.names = FALSE, col.names = FALSE)
  writeLines(format(as.numeric(logLik(fit)), digits = 17L),
             file.path(out, paste0("fit-", layout, "-ll.txt")))
}
