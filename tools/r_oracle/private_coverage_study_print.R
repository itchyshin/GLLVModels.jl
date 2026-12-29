options(cli.num_colors = 1L, cli.unicode = FALSE)
suppressPackageStartupMessages(library(gllvmTMB))

definitions <- new.env(parent = baseenv())
sys.source(commandArgs(trailingOnly = TRUE)[1], envir = definitions, keep.source = FALSE)
stopifnot(!("coverage_study" %in% getNamespaceExports("gllvmTMB")))
registered_printer <- getS3method("print", "gllvmTMB_coverage_study")
stopifnot(identical(registered_printer,
                    get("print.gllvmTMB_coverage_study", envir = asNamespace("gllvmTMB"))))
for (name in c("coverage_study", "print.gllvmTMB_coverage_study")) {
  actual <- get(name, envir = asNamespace("gllvmTMB"), inherits = FALSE)
  expected <- get(name, envir = definitions, inherits = FALSE)
  stopifnot(identical(formals(actual), formals(expected)),
            identical(deparse(body(actual), control = "keepNA"),
                      deparse(body(expected), control = "keepNA")))
  cat(name, "matches the pinned source\n")
}

new_report <- function(coverage, n_failed_refits) {
  structure(list(
    coverage = coverage,
    intervals = data.frame(rep = integer(), parm = character(), method = character(),
                           truth = numeric(), lower = numeric(), upper = numeric(),
                           covered = logical()),
    n_failed_refits = as.integer(n_failed_refits),
    call = quote(coverage_study(fit))
  ), class = "gllvmTMB_coverage_study")
}
observe <- function(result) {
  messages <- character()
  printed <- NULL
  output <- capture.output(printed <- withCallingHandlers(withVisible(print(result)),
    message = function(condition) {
      messages <<- c(messages, trimws(conditionMessage(condition)))
      invokeRestart("muffleMessage")
    }))
  stopifnot(!printed$visible, identical(printed$value, result))
  list(messages = messages, output = output)
}
has <- function(lines, fragment) any(grepl(fragment, lines, fixed = TRUE))

coverage <- data.frame(parm = c("complete-target", "second-target"),
                       method = c("profile", "wald"), n_reps = c(100L, 98L),
                       n_covered = c(95L, 95L), n_excluded = c(0L, 0L),
                       rate = c(.95, 95 / 98), passes_94pct = c(TRUE, TRUE))
complete <- observe(new_report(coverage, 0L))
stopifnot(has(complete$messages, "gllvmTMB coverage study"),
          has(complete$messages, "Replicates: 100 (0 failed refits)"),
          has(complete$messages, "(parm x method) rows: 2"),
          has(complete$messages, "Exploratory prototype rates (not a coverage-calibration gate)"),
          has(complete$messages, "All rows exceed the legacy 94% threshold"),
          has(complete$messages, "this does not establish calibrated coverage."),
          has(complete$output, "complete-target"),
          has(complete$output, "second-target"))

coverage$parm[2] <- "unavailable-target"
coverage$n_covered[2] <- 0L
coverage$n_excluded[2] <- 98L
coverage$rate[2] <- NA_real_
coverage$passes_94pct[2] <- FALSE
unsuccessful <- observe(new_report(coverage, 3L))
stopifnot(has(unsuccessful$messages, "Replicates: 100 (3 failed refits)"),
          has(unsuccessful$messages, "Exploratory prototype rates (not a coverage-calibration gate)"),
          has(unsuccessful$messages, "1 of 2 (parm x method) rows fall below the legacy 94% threshold."),
          has(unsuccessful$messages, "confint_inspect"),
          has(unsuccessful$output, "unavailable-target"),
          has(unsuccessful$output, "NA"),
          !has(unsuccessful$messages, "All rows exceed"))

empty <- observe(new_report(coverage[FALSE, ], 4L))
stopifnot(has(empty$messages, "Replicates: 0 (4 failed refits)"),
          has(empty$messages, "(parm x method) rows: 0"),
          !has(empty$messages, "94% threshold"),
          !has(empty$messages, "Exploratory prototype rates"),
          length(empty$output) == 0L)
cat("PINNED_COVERAGE_STUDY_PRINT_OK\n")
for (name in c("complete", "unsuccessful", "empty")) {
  report <- get(name)
  cat("\nFixture: ", name, "\n", sep = "")
  cat(report$messages, sep = "\n")
  cat(report$output, sep = "\n")
}
print(packageVersion("gllvmTMB"))
print(system.file(package = "gllvmTMB"))
