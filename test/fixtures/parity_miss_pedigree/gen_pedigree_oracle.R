#!/usr/bin/env Rscript
# PROVENANCE: numeric oracles for pedigree_to_A / pedigree_to_Ainv_sparse parity vs gllvmTMB.
# Loads only R/pedigree-precision.R and R/animal-keyword.R from a gllvmTMB checkout.
#
# Usage: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 Rscript gen_pedigree_oracle.R [GLLVMTMB_DIR] [OUT_JSON]

args <- commandArgs(trailingOnly = TRUE)
initial <- commandArgs(trailingOnly = FALSE)
file_arg <- sub("^--file=", "", initial[grep("^--file=", initial)])
script_dir <- if (length(file_arg)) dirname(normalizePath(file_arg)) else getwd()
gllvm_dir <- if (length(args) >= 1L) args[[1L]] else Sys.getenv("GLLVMTMB_DIR", "/tmp/gllvmTMB")
out_json <- if (length(args) >= 2L) args[[2L]] else file.path(script_dir, "oracle.json")

.libPaths(unique(c(Sys.getenv("R_LIBS_USER", "~/R/library"), .libPaths())))
suppressPackageStartupMessages({
  library(Matrix)
  library(cli)
})
if (!dir.exists(gllvm_dir)) stop("gllvmTMB checkout not found: ", gllvm_dir)
sys.source(file.path(gllvm_dir, "R/pedigree-precision.R"), envir = .GlobalEnv)
sys.source(file.path(gllvm_dir, "R/animal-keyword.R"), envir = .GlobalEnv)

sire <- c(0L, 0L, 0L, 0L, 1L, 1L, 2L, 2L, 5L, 7L, 9L, 9L)
dam <- c(0L, 0L, 0L, 0L, 3L, 3L, 4L, 4L, 6L, 8L, 10L, 6L)
ids <- paste0("i", seq_len(12L))
parent_labels <- function(index) ifelse(index == 0L, NA_character_, ids[pmax(index, 1L)])
ped <- data.frame(id = ids, sire = parent_labels(sire), dam = parent_labels(dam), stringsAsFactors = FALSE)

A <- pedigree_to_A(ped)
Ainv <- pedigree_to_Ainv_sparse(ped)
chk_solve <- max(abs(as.matrix(solve(Ainv)) - A))
stopifnot(chk_solve <= 1e-8)

if (!requireNamespace("jsonlite", quietly = TRUE)) {
  install.packages("jsonlite", repos = "https://cloud.r-project.org",
                   lib = Sys.getenv("R_LIBS_USER", "~/R/library"))
}
receipt <- list(
  schema_version = "parity-miss-pedigree-oracle-1",
  gllvmtmb_repo = "https://github.com/itchyshin/gllvmTMB",
  gllvmtmb_dir = normalizePath(gllvm_dir),
  r_version = paste(R.version$major, R.version$minor, sep = "."),
  session_info = paste(capture.output(sessionInfo()), collapse = "\n"),
  pedigree = list(
    id = ids,
    sire = as.list(parent_labels(sire)),
    dam = as.list(parent_labels(dam))
  ),
  A_rowmajor = as.vector(t(A)),
  n = nrow(A),
  Ainv_i = as.integer(Ainv@i + 1L),
  Ainv_p = as.integer(Ainv@p),
  Ainv_x = as.numeric(Ainv@x),
  ordered_ids_after_Ainv = rownames(Ainv),
  max_solve_Ainv_vs_A = chk_solve
)
jsonlite::write_json(receipt, out_json, auto_unbox = TRUE, pretty = TRUE, digits = 17, na = "null")
cat("Wrote", out_json, "\n")