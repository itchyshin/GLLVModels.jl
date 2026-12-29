# Loaded by spatial_simulation.R when COVARIANCE_DIR is supplied.
write_spatial_covariance_oracle <- function(fit, mode, directory) {
  dir.create(directory, recursive = TRUE, showWarnings = FALSE)
  write_result <- function(x, name) {
    write.table(x, file.path(directory, paste0(mode, "-", name, ".tsv")),
                sep = "\t", row.names = FALSE, quote = FALSE)
  }
  named_matrix <- function(matrix, name) {
    write_result(data.frame(response = rownames(matrix), matrix, check.names = FALSE), name)
  }
  failed <- function(expr, message) {
    response <- tryCatch({ force(expr); NULL }, error = conditionMessage)
    stopifnot(is.character(response), grepl(message, gsub("[[:space:]]+", " ", response), fixed = TRUE))
  }
  stopifnot(is.null(extract_Sigma(fit)), is.null(extract_Sigma(fit, level = "unit_obs")))
  failed(extract_Omega(fit), "No covariance tiers available")
  failed(sigma(fit), "not defined for")
  residual <- extract_residual_split(fit)
  stopifnot(all(residual$sigma2_total == 0), all(residual$sigma2_e == 0), all(residual$sigma2_d == 0))
  write_result(residual, "residual-split")
  table_dir <- Sys.getenv("GLLVM_SPATIAL_TABLE_ORACLE")
  if (nzchar(table_dir)) write_spatial_table_oracle(fit, mode, table_dir)

  if (mode %in% c("scalar", "indep")) {
    for (part in c("total", "shared", "unique")) {
      failed(extract_Sigma(fit, level = "spatial", part = part), "nothing to extract")
    }
    failed(extract_Omega(fit, tiers = "spatial"), "nothing to extract")
    cat(mode, "spatial covariance and Omega refusals passed\n")
    return(invisible(NULL))
  }

  total <- suppressMessages(extract_Sigma(fit, level = "spatial"))
  without <- suppressMessages(extract_Sigma(fit, level = "spatial", link_residual = "none"))
  shared <- suppressMessages(extract_Sigma(fit, level = "spatial", part = "shared"))
  unique <- suppressMessages(extract_Sigma(fit, level = "spatial", part = "unique"))
  psi <- suppressMessages(extract_Sigma(fit, level = "spatial", part = "psi"))
  alias <- suppressWarnings(suppressMessages(extract_Sigma(fit, level = "spde")))
  stopifnot(identical(names(total), c("Sigma", "R", "level", "part", "note")),
            identical(names(shared), c("Sigma", "level", "part", "note")),
            identical(names(unique), c("s", "level", "part", "note")),
            identical(alias, total), identical(psi, unique), identical(total, without),
            total$level == "spatial", total$part == "total", unique$part == "unique")

  L <- fit$report$Lambda_spde
  theta <- fit$tmb_obj$env$parList(fit$opt$par)
  diagonal <- if (mode == "unique") exp(-2 * theta$log_tau_spde) else rep(0, nrow(L))
  covariance <- tcrossprod(L) + diag(diagonal)
  stopifnot(max(abs(covariance - total$Sigma)) < 1e-12,
            max(abs(tcrossprod(L) - shared$Sigma)) < 1e-12,
            max(abs(diagonal - unique$s)) < 1e-12,
            all(fit$report$sigma_eps > 0))
  named_matrix(total$Sigma, "total")
  named_matrix(total$R, "correlation")
  named_matrix(shared$Sigma, "shared")
  write_result(data.frame(response = names(unique$s), value = as.numeric(unique$s)), "unique")

  # Select locations before comparing the coefficient covariance with their
  # projected observation covariance. The latter separately adds Gaussian noise.
  td <- fit$tmb_data
  kappa <- fit$report$kappa
  Q <- as.matrix(kappa^4 * td$spde_M0 + 2 * kappa^2 * td$spde_M1 + td$spde_M2)
  rows <- c(1L, 2L, nrow(td$A_proj))
  A <- as.matrix(td$A_proj[rows, , drop = FALSE])
  K <- A %*% solve(Q, t(A))
  id <- td$trait_id[rows] + 1L
  projected <- K * covariance[id, id, drop = FALSE] +
    diag(fit$report$sigma_eps[[1L]]^2, length(rows))
  write_result(expand.grid(row = rows, column = rows), "projection-keys")
  write_result(as.data.frame(projected), "projection")

  omega <- extract_Omega(fit, tiers = "spatial")
  repeated <- extract_Omega(fit, tiers = c("unit", "spatial", "spatial", "unit_obs"),
                            link_residual = "none")
  empty <- extract_Omega(fit, tiers = c("unit", "unit_obs"), link_residual = "none")
  stopifnot(identical(omega$Omega, total$Sigma), identical(omega$R_Omega, total$R),
            identical(omega$residual_split, residual), all(empty$Omega == 0),
            all(is.na(empty$R_Omega)), length(empty$tiers_used) == 0L,
            identical(repeated$tiers_used, rep("spatial", 2L)), identical(names(repeated), names(empty)))
  named_matrix(repeated$Omega, "omega-repeated")
  cat(mode, "named spatial loading covariance, observed projection and Omega checks passed\n")
  invisible(NULL)
}

# The optional reporting fixture reuses the same pinned fitted coordinates.
write_spatial_table_oracle <- function(fit, mode, directory) {
  dir.create(directory, recursive = TRUE, showWarnings = FALSE)
  write_rows <- function(x, name) {
    write.table(x, file.path(directory, paste0(mode, "-", name, ".tsv")),
                sep = "\t", row.names = FALSE, quote = FALSE)
  }
  table <- function(...) suppressMessages(extract_Sigma_table(fit, ...))
  cor <- function(...) suppressMessages(extract_correlations(fit, ...))
  refused <- function(expr, text) {
    result <- tryCatch(force(expr), error = conditionMessage)
    stopifnot(is.character(result),
              grepl(text, gsub("[[:space:]]+", " ", result), fixed = TRUE))
  }

  if (mode %in% c("scalar", "indep")) {
    refused(table(level = "spatial"), "No covariance levels")
    refused(cor(), "No covariance tiers")
    return(invisible(NULL))
  }

  refused(table(), "None of the requested covariance levels")
  refused(table(level = "spatial", part = "unique", measure = "correlation"), "only available")
  refused(cor(tier = "unit"), "None of the requested tiers")
  refused(cor(pair = c("t1", "t2"), entries = "all"), "can only be combined")
  refused(cor(pair = c("t1", "t1")), "distinct")
  refused(cor(n_eff = 3), "at least 4")
  refused(cor(method = "profile"), "Nonlinear profile intervals")
  for (entries in c("unique", "all", "upper", "lower", "offdiag", "diag")) {
    rows <- table(level = "spatial", entries = entries)
    write_rows(rows, paste0("covariance-", entries))
  }
  stopifnot(identical(table(level = "all"), table(level = "spatial")),
            identical(table(level = c("unit", "spatial", "spatial")), table(level = "spatial")))
  write_rows(table(level = "spatial", part = "shared", link_residual = "none"), "shared")
  write_rows(table(level = "spatial", part = "unique", entries = "upper"), "unique")
  write_rows(table(level = "spatial", measure = "correlation", entries = "offdiag"), "correlation-table")

  truth <- suppressMessages(extract_Sigma(fit, level = "spatial"))$Sigma
  diag(truth) <- diag(truth) + 0.25
  order <- rev(seq_len(nrow(truth)))
  write_rows(suppressMessages(compare_Sigma_table(fit, truth[order, order], level = "spatial")),
             "comparison")

  write_rows(cor(), "point")
  write_rows(cor(entries = "all"), "point-all")
  write_rows(cor(entries = "offdiag"), "point-offdiag")
  write_rows(cor(pair = c("t4", "t1")), "pair")
  write_rows(cor(pair = c(4L, 1L)), "pair-position")
  write_rows(cor(method = "fisher-z", n_eff = 80L, level = 0.9, entries = "all"), "fisher")
  wald <- cor(method = "wald")
  boot <- cor(method = "bootstrap", nsim = 20L, seed = 584L)
  stopifnot(identical(wald$lower, boot$lower), identical(wald$upper, boot$upper),
            all(boot$method == "wald"), all(boot$interval_status == "target_specific_uncalibrated"))
  write_rows(wald, "wald")
  write_rows(boot, "bootstrap")
  write_rows(cor(method = "bootstrap", nsim = 20L, seed = 584L, entries = "all"), "bootstrap-all")
  small <- fit
  small$n_sites <- 3L
  sparse_count <- suppressWarnings(suppressMessages(extract_correlations(small, method = "fisher-z")))
  stopifnot(all(is.na(sparse_count$lower)), all(sparse_count$method == "(unavailable)"))
  write_rows(sparse_count, "small-count")
  cat(mode, "spatial point tables and Fisher-z method labels verified\n")
}
