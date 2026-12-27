# Unit-tier and cluster-slot scalar / unique variants (cursor 1207 follow-up).
# Numeric outputs only. Reads the seed-1206 kernel data written by generate.R
# (Y_kernel.csv, K.csv, groups_kernel.csv); does not rewrite them.
#
# Environment: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1, TMB::openmp(1).
# Run from this directory:
#   Rscript generate_unit_cluster.R

Sys.setenv(OPENBLAS_NUM_THREADS = "1", OMP_NUM_THREADS = "1")
if (nzchar(Sys.getenv("R_LIBS_USER"))) {
  .libPaths(c(Sys.getenv("R_LIBS_USER"), .libPaths()))
}
suppressPackageStartupMessages(library(gllvmTMB))
TMB::openmp(1)
options(lifecycle_verbosity = "quiet")

if (!file.exists("generate.R")) {
  stop("run Rscript from test/fixtures/parity_new_rows_cursor_1206")
}

write_named <- function(path, values) {
  con <- file(path, "w")
  on.exit(close(con), add = TRUE)
  for (nm in names(values)) {
    writeLines(sprintf("%s,%.16g", nm, values[[nm]]), con)
  }
}

vech_names <- function(prefix, S) {
  out <- numeric()
  nms <- character()
  k <- 0L
  for (j in seq_len(ncol(S))) {
    for (i in seq_len(j)) {
      k <- k + 1L
      nms[k] <- sprintf("%s_%d_%d", prefix, i, j)
      out[k] <- S[i, j]
    }
  }
  stats::setNames(out, nms)
}

sigma_eps_of <- function(fit) {
  p <- fit$opt$par
  exp(unname(p[names(p) == "log_sigma_eps"][[1]]))
}

betas_of <- function(fit) {
  p <- fit$opt$par
  unname(p[names(p) == "b_fix"])
}

Y <- as.matrix(utils::read.table("Y_kernel.csv", sep = ",", header = FALSE))
K <- as.matrix(utils::read.table("K.csv", sep = ",", header = FALSE))
groups <- scan("groups_kernel.csv", sep = ",", quiet = TRUE)
storage.mode(Y) <- "double"
p <- nrow(Y)
n <- ncol(Y)
n_unit <- max(groups)
unit_levels <- paste0("u", seq_len(n_unit))
rownames(K) <- colnames(K) <- unit_levels
long <- data.frame(
  unit = factor(unit_levels[rep(groups, each = p)], levels = unit_levels),
  obs = factor(rep(paste0("o", seq_len(n)), each = p), levels = paste0("o", seq_len(n))),
  trait = factor(rep(paste0("t", seq_len(p)), times = n), levels = paste0("t", seq_len(p))),
  value = as.vector(Y),
  stringsAsFactors = FALSE
)

status <- character()

# unit tier: unit = "unit", replicates share (unit, trait)
fit_unit_tier <- function(label, formula) {
  fit <- tryCatch(
    suppressWarnings(gllvmTMB(
      formula, data = long, trait = "trait", unit = "unit",
      family = gaussian(), control = gllvmTMBcontrol(se = FALSE)
    )),
    error = function(e) {
      status <<- c(status, paste(label, "ERROR:", conditionMessage(e)))
      NULL
    }
  )
  if (is.null(fit)) return(invisible(NULL))
  S <- extract_Sigma(fit, level = "unit", part = "total")$Sigma
  storage.mode(S) <- "double"
  nm <- names(fit$opt$par)
  write_named(paste0("unitcl_", label, ".csv"), c(
    loglik = as.numeric(stats::logLik(fit)),
    stats::setNames(betas_of(fit), paste0("beta_", seq_len(p))),
    sigma_eps = sigma_eps_of(fit),
    n_theta_diag_B = sum(nm == "theta_diag_B"),
    vech_names("S", S)
  ))
  status <<- c(status, paste(label, "conv:", fit$opt$convergence,
                              "n_theta_diag_B:", sum(nm == "theta_diag_B")))
  invisible(fit)
}

fit_unit_tier("indep", value ~ 0 + trait + indep(0 + trait | unit))
fit_unit_tier("indep_common", value ~ 0 + trait + indep(0 + trait | unit, common = TRUE))
fit_unit_tier("scalar", value ~ 0 + trait + scalar(0 + trait | unit))
fit_unit_tier("unique", value ~ 0 + trait + unique(0 + trait | unit))
fit_unit_tier("unique_common", value ~ 0 + trait + unique(0 + trait | unit, common = TRUE))

# cluster slot: unit = "obs", cluster = "unit"
fit_cluster_slot <- function(label, formula) {
  fit <- tryCatch(
    suppressWarnings(gllvmTMB(
      formula, data = long, trait = "trait", unit = "obs", cluster = "unit",
      family = gaussian(), control = gllvmTMBcontrol(se = FALSE)
    )),
    error = function(e) {
      status <<- c(status, paste(label, "ERROR:", conditionMessage(e)))
      NULL
    }
  )
  if (is.null(fit)) return(invisible(NULL))
  S <- extract_Sigma(fit, level = "cluster", part = "total")$Sigma
  storage.mode(S) <- "double"
  nm <- names(fit$opt$par)
  write_named(paste0("clslot_", label, ".csv"), c(
    loglik = as.numeric(stats::logLik(fit)),
    stats::setNames(betas_of(fit), paste0("beta_", seq_len(p))),
    sigma_eps = sigma_eps_of(fit),
    n_theta_diag_species = sum(nm == "theta_diag_species"),
    vech_names("S", S)
  ))
  status <<- c(status, paste("clslot", label, "conv:", fit$opt$convergence,
                              "n_theta_diag_species:", sum(nm == "theta_diag_species")))
  invisible(fit)
}

fit_cluster_slot("indep", value ~ 0 + trait + indep(0 + trait | unit))
fit_cluster_slot("indep_common", value ~ 0 + trait + indep(0 + trait | unit, common = TRUE))
fit_cluster_slot("scalar", value ~ 0 + trait + scalar(0 + trait | unit))
fit_cluster_slot("unique", value ~ 0 + trait + unique(0 + trait | unit))
fit_cluster_slot("unique_common", value ~ 0 + trait + unique(0 + trait | unit, common = TRUE))

# standalone *_unique spellings on the fixed kernel (soft-deprecated indep aliases)
fit_source_unique <- function(label, formula, extra = list()) {
  args <- c(
    list(
      formula = formula, data = long, trait = "trait", unit = "obs",
      family = gaussian(), control = gllvmTMBcontrol(se = FALSE)
    ),
    extra
  )
  fit <- tryCatch(
    suppressWarnings(do.call(gllvmTMB, args)),
    error = function(e) {
      status <<- c(status, paste(label, "ERROR:", conditionMessage(e)))
      NULL
    }
  )
  if (is.null(fit)) return(invisible(NULL))
  S <- tryCatch(extract_Sigma(fit, level = "phy", part = "total")$Sigma,
                error = function(e) NULL)
  if (is.null(S)) {
    S <- tryCatch(extract_Sigma(fit, level = "known", part = "total")$Sigma,
                  error = function(e) NULL)
  }
  vals <- c(
    loglik = as.numeric(stats::logLik(fit)),
    stats::setNames(betas_of(fit), paste0("beta_", seq_len(p))),
    sigma_eps = sigma_eps_of(fit)
  )
  if (!is.null(S)) {
    storage.mode(S) <- "double"
    vals <- c(vals, vech_names("S", S))
  }
  write_named(paste0("srcuniq_", label, ".csv"), vals)
  status <<- c(status, paste("srcuniq", label, "conv:", fit$opt$convergence,
                              "has_S:", !is.null(S)))
  invisible(fit)
}

fit_source_unique("kernel_unique",
  value ~ 0 + trait + kernel_unique(unit, K = K, name = "known"))
fit_source_unique("animal_unique",
  value ~ 0 + trait + animal_unique(0 + trait | unit, A = K), list(cluster = "unit"))
fit_source_unique("phylo_unique",
  value ~ 0 + trait + phylo_unique(0 + trait | unit, vcv = K), list(cluster = "unit"))

prov <- c(
  "PROVENANCE (unit-cluster follow-up, 2026-12-07)",
  "tool: Rscript generate_unit_cluster.R",
  paste("R:", R.version.string),
  paste("gllvmTMB:", as.character(utils::packageVersion("gllvmTMB"))),
  paste("TMB:", as.character(utils::packageVersion("TMB"))),
  "gllvmTMB git: 79f276a56ed3c2c48fadc38c96e6e0feb514a668 (main)",
  "data: Y_kernel.csv, K.csv, groups_kernel.csv from generate.R (seed 1206)",
  "threads: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TMB::openmp(1)",
  "no gllvmTMB source copied",
  status,
  paste("generated_utc:", format(Sys.time(), tz = "UTC", usetz = TRUE))
)
writeLines(prov, "PROVENANCE_unit_cluster.txt")
cat(paste(prov, collapse = "\n"), "\n")
