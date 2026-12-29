options(cli.num_colors = 1L, cli.unicode = FALSE)
suppressPackageStartupMessages(library(gllvmTMB))

definitions <- new.env(parent = baseenv())
sys.source(commandArgs(trailingOnly = TRUE)[1], envir = definitions, keep.source = FALSE)
stopifnot(!("check_identifiability" %in% getNamespaceExports("gllvmTMB")))
stopifnot(is.function(getS3method("print", "gllvmTMB_identifiability")))
for (name in c("check_identifiability", "print.gllvmTMB_identifiability")) {
  actual <- get(name, envir = asNamespace("gllvmTMB"), inherits = FALSE)
  expected <- get(name, envir = definitions, inherits = FALSE)
  stopifnot(identical(formals(actual), formals(expected)),
            identical(deparse(body(actual), control = "keepNA"),
                      deparse(body(expected), control = "keepNA")))
  cat(name, "matches the pinned source\n")
}

new_report <- function(flags, loadings, recovery, hessian) {
  structure(list(n_reps = 5L, n_converged = 4L, flags = flags,
                 loadings = loadings, recovery = recovery, hessian = hessian),
            class = "gllvmTMB_identifiability")
}
observe <- function(result) {
  messages <- character()
  visible <- NULL
  output <- capture.output(visible <- withCallingHandlers(withVisible(print(result)),
    message = function(c) {
      messages <<- c(messages, trimws(conditionMessage(c)))
      invokeRestart("muffleMessage")
    }))
  stopifnot(!visible$visible, identical(visible$value, result))
  list(messages = messages, output = output)
}
empty <- observe(new_report(character(), list(), data.frame(), data.frame()))
stopifnot(any(grepl("Flags: none", empty$messages, fixed = TRUE)), length(empty$output) == 0)
report <- observe(new_report(c("rank_deficient", "loading_collapse"),
  list(B = matrix(c(-1, .12345, -.5, .25), 2), W = matrix(c(0, .25), 2)),
  data.frame(param = sprintf("LABEL%02i", 1:12)),
  data.frame(min_eig = c(1, NA, 5), condition_number = c(6, 12, NA),
             n_zero_eig = c(0L, 1L, NA_integer_), pdHess = c(TRUE, FALSE, NA))))
stopifnot(any(grepl("Replicates: 5 (4 converged)", report$messages, fixed = TRUE)),
  any(grepl("Flags: rank_deficient, loading_collapse", report$messages, fixed = TRUE)),
  any(grepl("Recovery (first 10 rows)", report$messages, fixed = TRUE)),
  any(grepl("Tier.*B", report$messages)), any(grepl("Tier.*W", report$messages)),
  any(grepl("min_eig: +median = 3", report$messages)),
  any(grepl("condition_number: +median = 9", report$messages)),
  any(grepl("pdHess rate: +0[.]5", report$messages)),
  any(grepl("n_zero_eig sum: +1", report$messages)),
  any(grepl("LABEL10", report$output, fixed = TRUE)),
  !any(grepl("LABEL11", report$output, fixed = TRUE)),
  any(grepl("0.5617", report$output, fixed = TRUE)))
cat("PINNED_IDENTIFIABILITY_PRINT_OK\n")
cat(report$messages, sep = "\n")
cat(report$output, sep = "\n")
print(packageVersion("gllvmTMB"))
print(system.file(package = "gllvmTMB"))
