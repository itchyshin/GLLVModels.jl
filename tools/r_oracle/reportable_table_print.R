suppressPackageStartupMessages(library(gllvmTMB))

args <- commandArgs(TRUE)
wide <- read.csv(args[1L])
output <- args[2L]
dir.create(output, recursive=TRUE, showWarnings=FALSE)
options(width=200L, digits=7L)

long <- data.frame(
  unit=rep(wide$unit, each=3L),
  response=rep(c("a", "b", "c"), nrow(wide)),
  value=as.vector(t(wide[c("a", "b", "c")]))
)
# The frozen package predates the shared response names used by the candidate.
wide_formula <- if ("responses" %in% getNamespaceExports("gllvmTMB")) {
  responses(a, b, c) ~ 1 + latent(1 | unit, d=1, unique=FALSE)
} else {
  traits(a, b, c) ~ 1 + latent(1 | unit, d=1, unique=FALSE)
}
response_arg <- if ("response" %in% names(formals(gllvmTMB))) "response" else "trait"
long_arguments <- list(
  formula=value ~ 0 + response + latent(0 + response | unit, d=1, unique=FALSE),
  data=long, unit="unit", silent=TRUE
)
long_arguments[[response_arg]] <- "response"
fits <- list(
  wide=gllvmTMB(wide_formula, wide, unit="unit", silent=TRUE),
  long=do.call(gllvmTMB, long_arguments)
)

write_report <- function(rows, file, has_provenance) {
  shown <- capture.output(result <- withVisible(print(rows, row.names=FALSE)))
  stopifnot(
    inherits(rows, "gllvmTMB_reportable_table"),
    !result$visible,
    identical(result$value, rows),
    nrow(rows) == 6L,
    identical("validation_row" %in% names(rows), has_provenance),
    !any(grepl("validation_row", shown, fixed=TRUE))
  )
  if (has_provenance) stopifnot(all(!is.na(rows$validation_row)))
  write.table(rows, file.path(output, paste0(file, "-rows.tsv")),
              row.names=FALSE, sep="\t", quote=FALSE)
  writeLines(shown, file.path(output, paste0(file, "-print.txt")))
}

for (layout in names(fits)) {
  fit <- fits[[layout]]
  for (measure in c("covariance", "correlation")) {
    rows <- extract_Sigma_table(fit, measure=measure, entries="offdiag")
    write_report(rows, paste(layout, measure, sep="-"), has_provenance=TRUE)
  }
  rows <- extract_correlations(fit, tier="unit", entries="offdiag")
  write_report(rows, paste(layout, "correlations", sep="-"), has_provenance=FALSE)
}
