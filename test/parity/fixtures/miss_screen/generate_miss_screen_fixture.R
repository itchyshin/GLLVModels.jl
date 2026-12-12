# Generate the miss_screen R-vs-Julia fixture from gllvmTMB::screen_gllvmTMB.
#
# Writes screen_cells.csv, screen_columns.csv, and PROVENANCE next to this
# script. Values are screen-table cells only. This script does not copy
# gllvmTMB source.
#
#   OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
#     Rscript test/parity/fixtures/miss_screen/generate_miss_screen_fixture.R

Sys.setenv(OPENBLAS_NUM_THREADS = "1", OMP_NUM_THREADS = "1")
Sys.setlocale("LC_ALL", "C")
options(OutDec = ".")

args <- commandArgs(trailingOnly = FALSE)
file_arg <- grep("^--file=", args, value = TRUE)
if (length(file_arg) != 1L) {
  stop("Run this file with Rscript so --file= is set.")
}
out_dir <- dirname(normalizePath(sub("^--file=", "", file_arg)))

suppressPackageStartupMessages(library(gllvmTMB))
TMB::openmp(1)

rep_len <- function(x, n) rep(x, length.out = n)

screen_one <- function(expr) {
  suppressWarnings(suppressMessages(eval(expr)))
}

scenarios <- list()

scenarios$doc_example <- screen_one(quote({
  df <- data.frame(
    study = factor(seq_len(12)),
    a = c(rep(1, 10), 0, 0),
    b = c(rep(1, 10), 0, 0),
    c = rep(c(0, 1), 6)
  )
  screen_gllvmTMB(
    traits(a, b, c) ~ 1 + latent(1 | study, d = 2),
    data = df, unit = "study", family = binomial()
  )
}))

scenarios$doc_probit <- screen_one(quote({
  df <- data.frame(
    study = factor(seq_len(12)),
    a = c(rep(1, 10), 0, 0),
    b = c(rep(1, 10), 0, 0),
    c = rep(c(0, 1), 6)
  )
  screen_gllvmTMB(
    traits(a, b, c) ~ 1 + latent(1 | study, d = 2),
    data = df, unit = "study", family = binomial(link = "probit")
  )
}))

scenarios$sparse_dup <- screen_one(quote({
  n <- 20
  df <- data.frame(
    unit = factor(seq_len(n)),
    rare = c(1, rep(0, n - 1)),
    all_zero = 0,
    base = rep(c(0, 1), length.out = n),
    base_dup = rep(c(0, 1), length.out = n),
    base_comp = 1 - rep(c(0, 1), length.out = n)
  )
  screen_gllvmTMB(
    traits(rare, all_zero, base, base_dup, base_comp) ~ 1 + latent(1 | unit, d = 2),
    data = df, unit = "unit", family = binomial()
  )
}))

scenarios$one_hot <- screen_one(quote({
  n <- 30
  df <- data.frame(
    unit = factor(seq_len(n)),
    A = rep(c(1, 0, 0), length.out = n),
    B = rep(c(0, 1, 0), length.out = n),
    C = rep(c(0, 0, 1), length.out = n),
    D = rep(c(0, 1), length.out = n)
  )
  screen_gllvmTMB(
    traits(A, B, C, D) ~ 1 + latent(1 | unit, d = 2),
    data = df, unit = "unit", family = binomial()
  )
}))

scenarios$one_hot_constant <- screen_one(quote({
  n <- 30
  df <- data.frame(
    unit = factor(seq_len(n)),
    A = rep(c(1, 0, 0), length.out = n),
    B = rep(c(0, 1, 0), length.out = n),
    C = rep(c(0, 0, 1), length.out = n),
    D = rep(1, n)
  )
  screen_gllvmTMB(
    traits(A, B, C, D) ~ 1 + latent(1 | unit, d = 2),
    data = df, unit = "unit", family = binomial()
  )
}))

scenarios$one_hot_dup <- screen_one(quote({
  n <- 30
  df <- data.frame(
    unit = factor(seq_len(n)),
    A = rep(c(1, 0, 0), length.out = n),
    B = rep(c(0, 1, 0), length.out = n),
    C = rep(c(0, 0, 1), length.out = n),
    D = rep(c(0, 0, 1), length.out = n)
  )
  screen_gllvmTMB(
    traits(A, B, C, D) ~ 1 + latent(1 | unit, d = 2),
    data = df, unit = "unit", family = binomial()
  )
}))

scenarios$design_risk <- screen_one(quote({
  df <- data.frame(
    unit = factor(seq_len(12)),
    x = rep(c(0, 1), 6),
    x_dup = rep(c(0, 1), 6),
    a = rep(c(0, 1), 6),
    b = rep(c(1, 0), 6)
  )
  screen_gllvmTMB(
    traits(a, b) ~ x + x_dup + latent(1 | unit, d = 2),
    data = df, unit = "unit", family = binomial()
  )
}))

scenarios$strong_assoc <- screen_one(quote({
  n <- 1000
  x <- rep(c(0, 1), each = n / 2)
  y <- x
  y[c(1:10, 501:510)] <- 1 - y[c(1:10, 501:510)]
  df <- data.frame(unit = factor(seq_len(n)), x = x, y = y)
  screen_gllvmTMB(
    traits(x, y) ~ 1,
    data = df, unit = "unit", family = binomial()
  )
}))

scenarios$long_rare <- screen_one(quote({
  df <- data.frame(
    unit = factor(seq_len(20)),
    trait = factor("indicator"),
    y = c(1, rep(0, 19))
  )
  screen_gllvmTMB(
    y ~ 1, data = df, unit = "unit", trait = "trait", family = binomial()
  )
}))

scenarios$long_balanced <- screen_one(quote({
  df <- data.frame(
    unit = factor(seq_len(20)),
    trait = factor("indicator"),
    y = rep(c(0, 1), 10)
  )
  screen_gllvmTMB(
    y ~ 1, data = df, unit = "unit", trait = "trait", family = binomial()
  )
}))

scenarios$long_no_unit <- screen_one(quote({
  df <- data.frame(
    trait = factor("indicator"),
    y = c(0, 1, 0, 1, 1)
  )
  screen_gllvmTMB(
    y ~ 1, data = df, trait = "trait", family = binomial()
  )
}))

scenarios$long_na <- screen_one(quote({
  df <- data.frame(
    unit = factor(seq_len(5)),
    trait = factor("indicator"),
    y = c(1, 0, NA, 0, 1)
  )
  screen_gllvmTMB(
    y ~ 1, data = df, unit = "unit", trait = "trait", family = binomial()
  )
}))

scenarios$weights <- screen_one(quote({
  df <- data.frame(
    unit = factor(seq_len(4)),
    trait = factor("indicator"),
    y = c(1, 2, 3, 0)
  )
  screen_gllvmTMB(
    y ~ 1, data = df, unit = "unit", trait = "trait", family = binomial(),
    weights = c(5, 5, 5, 4)
  )
}))

scenarios$malformed_binary <- screen_one(quote({
  df <- data.frame(
    unit = factor(seq_len(5)),
    trait = factor("indicator"),
    y = c(0, 1, 2, 0, 1)
  )
  screen_gllvmTMB(
    y ~ 1, data = df, unit = "unit", trait = "trait", family = binomial()
  )
}))

scenarios$malformed_cbind <- screen_one(quote({
  df <- data.frame(
    unit = factor(seq_len(4)),
    trait = factor("indicator"),
    success = c(1, 2, -1, 3),
    failure = c(3, 2, 5, 0)
  )
  screen_gllvmTMB(
    cbind(success, failure) ~ 1,
    data = df, unit = "unit", trait = "trait", family = binomial()
  )
}))

scenarios$unsupported_poisson <- screen_one(quote({
  df <- data.frame(
    unit = factor(seq_len(6)),
    trait = factor("count"),
    y = c(0, 1, 0, 2, 3, 0)
  )
  screen_gllvmTMB(
    y ~ 1, data = df, unit = "unit", trait = "trait", family = poisson()
  )
}))

scenarios$unsupported_gaussian <- screen_one(quote({
  df <- data.frame(
    unit = factor(seq_len(3)),
    trait = factor("y"),
    y = c(0, 1, 0.2)
  )
  screen_gllvmTMB(
    y ~ 1, data = df, unit = "unit", trait = "trait", family = gaussian()
  )
}))

scenarios$wide_na <- screen_one(quote({
  cvec <- rep(c(0, 1), 6)
  cvec[1] <- NA
  df <- data.frame(
    study = factor(seq_len(12)),
    a = c(rep(1, 10), 0, 0),
    b = c(rep(1, 10), 0, 0),
    c = cvec
  )
  screen_gllvmTMB(
    traits(a, b, c) ~ 1 + latent(1 | study, d = 2),
    data = df, unit = "study", family = binomial()
  )
}))

scenarios$affine_indep <- screen_one(quote({
  df <- data.frame(
    unit = factor(seq_len(8)),
    x = c(0, 1, 0, 1, 0, 1, 0, 1),
    y = c(0, 0, 1, 1, 0, 1, 1, 0)
  )
  screen_gllvmTMB(
    traits(x, y) ~ 1 + latent(1 | unit, d = 1),
    data = df, unit = "unit", family = binomial()
  )
}))

tables <- c(
  "summary", "traits", "pairs", "response_dependencies", "units",
  "design", "separation", "recommendations", "settings"
)

ref <- scenarios$doc_example
for (nm in names(scenarios)) {
  for (tab in tables) {
    if (!identical(names(scenarios[[nm]][[tab]]), names(ref[[tab]]))) {
      stop("Column names differ for ", nm, " / ", tab)
    }
  }
}

cell_rows <- list()
for (nm in names(scenarios)) {
  scr <- scenarios[[nm]]
  for (tab in tables) {
    df <- scr[[tab]]
    if (nrow(df) == 0L) {
      next
    }
    for (i in seq_len(nrow(df))) {
      for (col in names(df)) {
        val <- df[[col]][[i]]
        if (length(val) != 1L || is.na(val)) {
          kind <- "missing"
          out <- ""
        } else if (is.logical(val)) {
          kind <- "bool"
          out <- if (isTRUE(val)) "true" else "false"
        } else if (is.numeric(val)) {
          kind <- "number"
          out <- format(val, digits = 17, scientific = FALSE, trim = TRUE)
        } else {
          kind <- "string"
          out <- as.character(val)
        }
        cell_rows[[length(cell_rows) + 1L]] <- data.frame(
          scenario = nm, table = tab, row = i, column = col,
          kind = kind, value = out, stringsAsFactors = FALSE
        )
      }
    }
  }
}
cells <- do.call(rbind, cell_rows)
write.csv(cells, file.path(out_dir, "screen_cells.csv"), row.names = FALSE)

schema <- do.call(rbind, lapply(tables, function(tab) {
  data.frame(
    table = tab,
    position = seq_along(names(ref[[tab]])),
    column = names(ref[[tab]]),
    stringsAsFactors = FALSE
  )
}))
write.csv(schema, file.path(out_dir, "screen_columns.csv"), row.names = FALSE)

sha <- tryCatch(
  system("git -C /tmp/gllvmTMB rev-parse HEAD", intern = TRUE),
  error = function(e) NA_character_
)
prov <- c(
  "PROVENANCE",
  "fixture: miss_screen / screen_gllvmTMB binomial v1 tables",
  paste("generated:", format(Sys.time(), "%Y-%m-%d %H:%M:%S %Z")),
  paste("R:", R.version.string),
  paste("gllvmTMB:", as.character(packageVersion("gllvmTMB"))),
  paste("gllvmTMB_git:", paste(sha, collapse = "")),
  "locale: LC_ALL=C",
  "threads: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TMB::openmp(1)",
  "command: Rscript test/parity/fixtures/miss_screen/generate_miss_screen_fixture.R",
  "seed: none; every scenario is constructed, not sampled",
  "contents: generated response values are inside the R script; this directory holds screen-table cells only",
  paste("n_cells:", nrow(cells)),
  paste("scenarios:", paste(names(scenarios), collapse = " "))
)
writeLines(prov, file.path(out_dir, "PROVENANCE"))
cat("wrote", nrow(cells), "cells for", length(scenarios), "scenarios\n")
