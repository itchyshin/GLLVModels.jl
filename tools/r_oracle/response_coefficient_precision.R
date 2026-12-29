library(gllvmTMB)
stopifnot(as.character(packageVersion("gllvmTMB")) == "0.9.3")
out <- commandArgs(TRUE)[[1L]]
data <- read.csv(file.path(out, "training.csv"))
read_matrix <- function(name) {
  matrix <- as.matrix(read.csv(file.path(out, name), check.names = FALSE))
  rownames(matrix) <- colnames(matrix)
  matrix
}
K <- read_matrix("kernel.csv")
A <- read_matrix("relationship-animal-matrix.csv")
labels <- colnames(K)
data$trait <- factor(data$trait, levels = labels)
dense_Q <- solve(A)
cross <- 0.2 * A[, 1L]
augmented <- rbind(cbind(A, extra = cross), extra = c(cross, 1.5))
sparse_Q <- Matrix::Matrix(solve(augmented), sparse = TRUE)
phylo_Q <- Matrix::Matrix(solve(K), sparse = TRUE)
set.seed(4819)
tree <- ape::rcoal(length(labels) + 1L)
tree$tip.label <- c(labels, "unused-tip")
tree_K <- stats::cov2cor(ape::vcv.phylo(tree))[labels, labels]
ped <- data.frame(id = c("founder-a", "founder-b", labels),
                  sire = c(NA, NA, rep(c("founder-a", NA), length.out = length(labels))),
                  dam = c(NA, NA, rep(c(NA, "founder-b"), length.out = length(labels))))
ped_Q <- pedigree_to_Ainv_sparse(ped)
ped_A <- as.matrix(solve(ped_Q))[labels, labels]
cases <- list(
  animal_dense_inverse = list(value ~ 1 + x + animal_coef(1 + x | trait, Ainv = dense_Q, rho = 0.58), A, 0),
  animal_sparse_inverse = list(value ~ 1 + x + animal_coef(1 + x | trait, Ainv = sparse_Q, rho = 0.58), A, 0),
  animal_dense_endpoint = list(y_slope ~ 1 + x + animal_coef(0 + x | trait, Ainv = dense_Q), A, 1e-8),
  animal_sparse_endpoint = list(y_slope ~ 1 + x + animal_coef(0 + x | trait, Ainv = sparse_Q), A, 0),
  animal_pedigree = list(value ~ 1 + x + animal_coef(1 + x | trait, pedigree = ped, rho = 0.58), ped_A, 0),
  animal_pedigree_endpoint = list(y_slope ~ 1 + x + animal_coef(0 + x | trait, pedigree = ped), ped_A, 0),
  phylo_sparse_inverse = list(value ~ 1 + x + phylo_coef(1 + x | trait, vcv = phylo_Q, rho = 0.58), K, 0),
  phylo_sparse_estimated = list(value ~ 1 + x + phylo_coef(1 + x | trait, vcv = phylo_Q), K, 0),
  phylo_sparse_endpoint = list(y_slope ~ 1 + x + phylo_coef(0 + x | trait, vcv = phylo_Q, rho = 1), K, 0),
  phylo_tree = list(value ~ 1 + x + phylo_coef(1 + x | trait, tree = tree, rho = 0.58), tree_K, 0),
  phylo_tree_endpoint = list(y_slope ~ 1 + x + phylo_coef(0 + x | trait, tree = tree, rho = 1), tree_K, 0)
)
run <- function(formula) {
  gllvmTMB(formula, data, unit = "unit", trait = "trait", control = gllvmTMBcontrol(se = FALSE), silent = TRUE)
}
inference_cases <- c("animal_dense_inverse", "animal_sparse_inverse", "animal_pedigree",
                     "phylo_sparse_estimated", "phylo_tree")
for (key in names(cases)) {
  case <- cases[[key]]
  fit <- run(case[[1L]])
  result <- extract_Sigma(fit, level = "column_coef")
  expected <- result$rho * case[[2L]] + (1 - result$rho) * diag(diag(case[[2L]]))
  expected <- expected + diag(case[[3L]], nrow(expected))
  error <- max(abs(result$K_rho - expected))
  stopifnot(fit$opt$convergence == 0L, error < 1e-10)
  write <- function(value, suffix) {
    write.csv(value, file.path(out, paste0("precision-", key, "-", suffix, ".csv")), row.names = FALSE)
  }
  write(result$K_rho, "source")
  write(result$Sigma, "coefficient")
  write(data.frame(loglik = as.numeric(logLik(fit)), rho = result$rho,
                   sigma = fit$report$sigma_eps[[1L]], type = result$source$type,
                   rho_status = result$rho_status, part = result$part, nobs = nobs(fit)), "summary")
  write(predict(fit), "prediction")
  cat(key, "kernel error", error, "likelihood", as.numeric(logLik(fit)), "\n")
  if (key %in% inference_cases) {
    fit_se <- gllvmTMB(case[[1L]], data, unit = "unit", trait = "trait",
                       control = gllvmTMBcontrol(se = TRUE), silent = TRUE)
    V <- vcov(fit_se)
    correlation <- vcov(fit_se, corr = TRUE)
    fixed <- tidy(fit_se, effects = "fixed")
    idx <- which(rownames(fit_se$sd_report$cov.fixed) == "b_fix")
    expected_V <- fit_se$sd_report$cov.fixed[idx, idx, drop = FALSE]
    skipped <- tryCatch(vcov(fit), error = identity)
    stopifnot(isTRUE(fit_se$sd_report$pdHess),
              max(abs(V - expected_V)) < 1e-12,
              max(abs(correlation - cov2cor(expected_V))) < 1e-12,
              identical(rownames(V), colnames(V)), identical(rownames(V), fixed$term),
              max(abs(sqrt(diag(V)) - fixed$std.error)) < 1e-12,
              inherits(skipped, "gllvmTMB_confint_no_sdreport"))
    write(V, "vcov")
    write(correlation, "vcov-corr")
    write(fixed, "fixed")
    if (key == "phylo_tree") {
      fit_se$sd_report$pdHess <- FALSE
      unavailable <- suppressWarnings(vcov(fit_se))
      stopifnot(all(is.na(unavailable)), identical(dimnames(unavailable), dimnames(V)))
    }
  }
}

must_refuse <- function(formula, phrase) {
  err <- tryCatch(run(formula), error = identity)
  stopifnot(inherits(err, "error"), grepl(phrase, conditionMessage(err), fixed = TRUE))
}
wrong_Q <- sparse_Q
dimnames(wrong_Q) <- list(paste0("x", seq_len(nrow(wrong_Q))), paste0("x", seq_len(ncol(wrong_Q))))
must_refuse(value ~ 1 + x + animal_coef(1 + x | trait, Ainv = wrong_Q, rho = 0.58), "do not cover all")
must_refuse(value ~ 1 + x + animal_coef(1 + x | trait, A = A, Ainv = dense_Q), "exactly one")

write.csv(as.matrix(sparse_Q), file.path(out, "precision-animal-augmented.csv"), row.names = FALSE)
write.csv(ped, file.path(out, "precision-pedigree.csv"), row.names = FALSE)
ape::write.tree(tree, file.path(out, "precision-tree.nwk"), digits = 17)
write.csv(pedigree_to_A(ped), file.path(out, "precision-pedigree-covariance.csv"), row.names = FALSE)
write.csv(as.matrix(ped_Q), file.path(out, "precision-pedigree-inverse.csv"), row.names = FALSE)
