# Generate block_V numeric fixtures from gllvmTMB.
#
# PROVENANCE: this script calls gllvmTMB::block_V (R/two-stage.R). It does
# not reimplement the matrix. Successful paths need the cli package because
# block_V reports errors with cli::cli_abort.
#
# Usage (from the repo root):
#   export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
#   export R_LIBS_USER="${R_LIBS_USER:-$HOME/R/library}"
#   # Installed package, or a checkout of itchyshin/gllvmTMB:
#   #   GLLVM_TMB_ROOT=/path/to/gllvmTMB
#   Rscript test/fixtures/parity_miss_meta_V/generate_block_V_fixture.R
#
# Writes block_V_fixture.toml next to this script.

args_env <- function() {
  root <- Sys.getenv("GLLVM_TMB_ROOT", unset = "")
  if (requireNamespace("gllvmTMB", quietly = TRUE)) {
    message("using installed gllvmTMB ", as.character(utils::packageVersion("gllvmTMB")))
    return(gllvmTMB::block_V)
  }
  if (!nzchar(root)) {
    stop("gllvmTMB is not installed. Set GLLVM_TMB_ROOT to a checkout and install the cli package.", call. = FALSE)
  }
  src <- file.path(root, "R", "two-stage.R")
  if (!file.exists(src)) {
    stop("No R/two-stage.R under GLLVM_TMB_ROOT=", root, call. = FALSE)
  }
  if (!requireNamespace("cli", quietly = TRUE)) {
    stop("Install the R package cli before sourcing block_V.", call. = FALSE)
  }
  env <- new.env(parent = globalenv())
  sys.source(src, envir = env)
  message("sourced block_V from ", src)
  env$block_V
}

toml_string <- function(x) {
  paste0('"', gsub("\\\\", "\\\\\\\\", gsub("\"", "\\\\\"", x, fixed = TRUE), fixed = TRUE), '"')
}

toml_num <- function(x) {
  if (is.na(x)) return("nan")
  sprintf("%.17g", x)
}

toml_array_string <- function(xs) {
  paste0("[", paste(vapply(xs, toml_string, character(1)), collapse = ", "), "]")
}

toml_array_num <- function(xs) {
  paste0("[", paste(vapply(xs, toml_num, character(1)), collapse = ", "), "]")
}

write_case <- function(con, id, study, sampling_var, V, rho_kind, rho_names, rho_values, study_type) {
  cat("[[case]]\n", file = con)
  cat("id = ", toml_string(id), "\n", sep = "", file = con)
  cat("study_type = ", toml_string(study_type), "\n", sep = "", file = con)
  if (identical(study_type, "integer")) {
    cat("study = ", toml_array_num(as.numeric(study)), "\n", sep = "", file = con)
  } else {
    cat("study = ", toml_array_string(as.character(study)), "\n", sep = "", file = con)
  }
  cat("sampling_var = ", toml_array_num(as.numeric(sampling_var)), "\n", sep = "", file = con)
  cat("rho_kind = ", toml_string(rho_kind), "\n", sep = "", file = con)
  cat("rho_names = ", toml_array_string(rho_names), "\n", sep = "", file = con)
  cat("rho_values = ", toml_array_num(rho_values), "\n", sep = "", file = con)
  cat("n = ", nrow(V), "\n", sep = "", file = con)
  # Column-major, matching R's as.vector and Julia's vec.
  cat("V = ", toml_array_num(as.vector(V)), "\n\n", sep = "", file = con)
}

block_V <- args_env()
sha <- tryCatch(
  system(paste("git -C", shQuote(Sys.getenv("GLLVM_TMB_ROOT", unset = getwd())), "rev-parse HEAD"), intern = TRUE),
  error = function(e) NA_character_
)

out_path <- file.path(
  dirname(normalizePath(sub("--file=", "", grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE), fixed = TRUE))),
  "block_V_fixture.toml"
)
# dirname of this script is more reliable:
cmd_file <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
script_dir <- dirname(normalizePath(sub("^--file=", "", cmd_file)))
out_path <- file.path(script_dir, "block_V_fixture.toml")

cases <- list()

study <- factor(rep(c("s1", "s2", "s3"), each = 2))
var <- c(0.04, 0.05, 0.06, 0.04, 0.05, 0.07)
cases[[length(cases) + 1L]] <- list(
  id = "rho0", study = as.character(study), var = var,
  V = block_V(study, var, rho_within = 0),
  rho_kind = "scalar", rho_names = character(), rho_values = 0,
  study_type = "string"
)

study <- factor(rep(c("s1", "s2"), each = 2))
var <- c(0.04, 0.04, 0.09, 0.09)
cases[[length(cases) + 1L]] <- list(
  id = "rho05", study = as.character(study), var = var,
  V = block_V(study, var, rho_within = 0.5),
  rho_kind = "scalar", rho_names = character(), rho_values = 0.5,
  study_type = "string"
)

cases[[length(cases) + 1L]] <- list(
  id = "named", study = as.character(study), var = var,
  V = block_V(study, var, rho_within = c(s1 = 0.2, s2 = 0.8)),
  rho_kind = "named", rho_names = c("s1", "s2"), rho_values = c(0.2, 0.8),
  study_type = "string"
)

study_u <- c("b", "a", "b", "a")
var_u <- c(0.04, 0.09, 0.01, 0.16)
cases[[length(cases) + 1L]] <- list(
  id = "unsorted", study = study_u, var = var_u,
  V = block_V(study_u, var_u, rho_within = 0.3),
  rho_kind = "scalar", rho_names = character(), rho_values = 0.3,
  study_type = "string"
)

study_i <- c(2L, 1L, 2L, 1L)
var_i <- c(0.04, 0.09, 0.01, 0.16)
cases[[length(cases) + 1L]] <- list(
  id = "integer_ids", study = study_i, var = var_i,
  V = block_V(study_i, var_i, rho_within = c("1" = 0.25, "2" = 0.5)),
  rho_kind = "named", rho_names = c("1", "2"), rho_values = c(0.25, 0.5),
  study_type = "integer"
)

sv3 <- c(0.04, 0.05, 0.06)
cases[[length(cases) + 1L]] <- list(
  id = "near_pd_bound", study = rep("s1", 3), var = sv3,
  V = block_V(rep("s1", 3), sv3, rho_within = -0.499),
  rho_kind = "scalar", rho_names = character(), rho_values = -0.499,
  study_type = "string"
)

cases[[length(cases) + 1L]] <- list(
  id = "zero_variance", study = c("s1", "s1", "s2"), var = c(0, 0.04, 0.09),
  V = block_V(c("s1", "s1", "s2"), c(0, 0.04, 0.09), rho_within = 0.5),
  rho_kind = "scalar", rho_names = character(), rho_values = 0.5,
  study_type = "string"
)

doc_study <- c("s1", "s1", "s2", "s2")
doc_var <- c(0.04, 0.04, 0.09, 0.09)
cases[[length(cases) + 1L]] <- list(
  id = "default_rho", study = doc_study, var = doc_var,
  V = block_V(doc_study, doc_var),
  rho_kind = "default", rho_names = character(), rho_values = numeric(),
  study_type = "string"
)

cases[[length(cases) + 1L]] <- list(
  id = "singletons", study = c("a", "b", "c"), var = c(0.02, 0.03, 0.04),
  V = block_V(c("a", "b", "c"), c(0.02, 0.03, 0.04), rho_within = 0.7),
  rho_kind = "scalar", rho_names = character(), rho_values = 0.7,
  study_type = "string"
)

sv4 <- rep(0.05, 4)
cases[[length(cases) + 1L]] <- list(
  id = "four_row_negative_rho", study = rep("s1", 4), var = sv4,
  V = block_V(rep("s1", 4), sv4, rho_within = -0.3),
  rho_kind = "scalar", rho_names = character(), rho_values = -0.3,
  study_type = "string"
)

con <- file(out_path, open = "wt")
on.exit(close(con), add = TRUE)
cat(
  "# Generated by generate_block_V_fixture.R. Do not edit by hand.\n",
  "# gllvmTMB SHA: ", if (length(sha) == 1L && !is.na(sha)) sha else "see PROVENANCE.md", "\n",
  "comparator = \"abs(a-b) <= 1e-6 + 1e-4*max(abs(a), abs(b))\"\n\n",
  sep = "", file = con
)
for (case in cases) {
  write_case(
    con, case$id, case$study, case$var, case$V,
    case$rho_kind, case$rho_names, case$rho_values, case$study_type
  )
  message(case$id, " n=", nrow(case$V), " V11=", sprintf("%.17g", case$V[1, 1]))
}
message("wrote ", out_path)
