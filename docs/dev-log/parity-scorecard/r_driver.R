# r_driver.R <row_id> <datadir> <outdir>  -- run ONE row on the R side (gllvmTMB), write <outdir>/<row_id>.R.tsv
args <- commandArgs(TRUE); ROWID <- args[1]; DATADIR <- args[2]; OUTDIR <- args[3]
dir.create(OUTDIR, showWarnings = FALSE, recursive = TRUE)
suppressPackageStartupMessages(library(gllvmTMB))
# Pin: the scorecard is only valid against gllvmTMB at this commit. Fail loudly if the installed build differs.
# GLLVM_R_PIN names another commit on purpose (for example a newer gllvmTMB main); the installed build must still match it.
PIN_SHA <- Sys.getenv("GLLVM_R_PIN", "77fe55fa5")
prov <- file.path(find.package("gllvmTMB"), "build-provenance.dcf")
got <- if (file.exists(prov)) tryCatch(read.dcf(prov, fields = "GitSHA")[1, 1], error = function(e) NA_character_) else NA_character_
if (is.na(got) || !startsWith(got, PIN_SHA))
  stop(sprintf("gllvmTMB pin mismatch: need commit %s, installed build at %s reports %s (see install_gllvmtmb.sh)",
               PIN_SHA, find.package("gllvmTMB"), if (is.na(got)) "no build-provenance.dcf" else got), call. = FALSE)
here <- dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1]))
source(file.path(here, "rows_r.R"))
out_file <- file.path(OUTDIR, paste0(ROWID, ".R.tsv"))
t0 <- proc.time()[["elapsed"]]
res <- tryCatch({
  if (is.null(ROW[[ROWID]])) stop("NO_R_ROW_DEFINED")
  list(ok = TRUE, val = ROW[[ROWID]](DATADIR))
}, error = function(e) list(ok = FALSE, msg = conditionMessage(e)))
rt <- proc.time()[["elapsed"]] - t0
lines <- c(paste0("#runtime\t", signif(rt, 4)))
if (!res$ok) {
  lines <- c(lines, paste0("#error\t", gsub("[\t\n\r]+", " ", substr(res$msg, 1, 400))))
} else {
  v <- res$val
  if (!is.null(v$.rule)) lines <- c(lines, paste0("#rule\t", v$.rule))
  if (!is.null(v$.note)) lines <- c(lines, paste0("#note\t", gsub("[\t\n\r]+", " ", v$.note)))
  v$.rule <- NULL; v$.note <- NULL
  for (k in names(v)) { x <- v[[k]]
    if (is.numeric(x) || is.logical(x)) { x <- as.numeric(x)
      if (length(x) == 1) lines <- c(lines, paste0(k, "\t", format(x, digits = 15)))
      else for (i in seq_along(x)) lines <- c(lines, paste0(k, ".", i, "\t", format(x[i], digits = 15)))
    } else lines <- c(lines, paste0("#txt.", k, "\t", gsub("[\t\n\r]+", " ", paste(as.character(x), collapse = ","))))
  }
}
writeLines(lines, out_file)
writeLines("done", file.path(OUTDIR, paste0(ROWID, ".R.done")))
