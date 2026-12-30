library(gllvmTMB)
args <- commandArgs(TRUE)
stopifnot(packageVersion("gllvmTMB") == "0.9.3",
          normalizePath(dirname(find.package("gllvmTMB"))) ==
              normalizePath(Sys.getenv("R_LIBS_USER")))
tab <- read.csv(args[[1L]], stringsAsFactors = FALSE, na.strings = "NA")
class(tab) <- c("gllvmTMB_ridge_path", "data.frame")
writeLines(capture.output(print(tab)), args[[2L]])
