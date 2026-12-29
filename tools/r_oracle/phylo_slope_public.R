library(gllvmTMB)
arguments <- commandArgs(TRUE)
runtime <- arguments[1L]
out <- arguments[2L]
stopifnot(identical(packageVersion("gllvmTMB"), package_version("0.9.3")),
          identical(normalizePath(dirname(find.package("gllvmTMB"))),
                    normalizePath(file.path(runtime, "R-4.5"))))
test_file <- file.path(runtime, "gllvmTMB-pin", "tests", "testthat",
                       "test-phylo-latent-slope-gaussian.R")
for (expr in parse(test_file)) {
  if (is.call(expr) && identical(expr[[1L]], as.name("<-")) &&
      as.character(expr[[2L]]) %in% c("make_platent_slope_fixture", "fit_platent_slope")) {
    eval(expr)
  }
}
write_numeric <- function(x, filename) {
  lines <- apply(as.matrix(x), 1L, function(row) {
    paste(sprintf("%.17g", row), collapse = "\t")
  })
  writeLines(lines, file.path(out, filename))
}
fx <- make_platent_slope_fixture(seed = 909L, ntip = 30L, reps = 8L)
fit <- fit_platent_slope(fx$df, fx$tree)
obj <- fit$tmb_obj
dat <- obj$env$data
p <- suppressWarnings(obj$env$parList(obj$env$last.par.best))
es <- extract_Sigma(fit, level = "phy_slope")
stopifnot(fit$opt$convergence == 0L, dat$n_traits == 3L,
          dat$n_lhs_cols_lat == 2L, dat$d_phy_slope == 1L,
          length(dat$y) == 720L, dat$n_aug_phy == 58L,
          identical(dimnames(es$intercept), dimnames(es$slope)),
          identical(rownames(es$slope), c("t1", "t2", "t3")))
stopifnot(max(abs(tcrossprod(es$Lambda_intercept) - es$intercept)) < 1e-14,
          max(abs(tcrossprod(es$Lambda_slope) - es$slope)) < 1e-14)
p_inv <- as.matrix(dat$Ainv_phy_rr)
A <- chol2inv(chol(p_inv))
ids <- dat$species_aug_id + 1L
species <- rownames(p_inv)[ids]
tip_kernel <- ape::vcv(fx$tree, corr = TRUE)[fx$tree$tip.label, fx$tree$tip.label]
delta_tree <- max(abs(A[ids, ids] - tip_kernel[species, species]))
cat("Tree delta", format(delta_tree, digits = 17), "tip diag", range(diag(A)[match(fx$tree$tip.label, rownames(p_inv))]), "\n")
stopifnot(delta_tree < 1e-8)
theta <- c(p$b_fix, p$theta_rr_phy_slope, p$log_sigma_eps)
stopifnot(length(theta) == 10L, all(dat$Z_phy_lat[,1L] == 1))
slope_x <- as.numeric(dat$Z_phy_lat[,2L])
trait_ids <- dat$trait_id + 1L
reference_cov <- A[ids, ids] * (es$intercept[trait_ids, trait_ids] +
  tcrossprod(slope_x) * es$slope[trait_ids, trait_ids])
diag(reference_cov) <- diag(reference_cov) + exp(2 * p$log_sigma_eps)
U <- chol(reference_cov)
residual <- dat$y - as.vector(dat$X_fix %*% p$b_fix)
ll_direct <- -0.5 * (length(dat$y) * log(2*pi) + 2 * sum(log(diag(U))) +
  sum(forwardsolve(t(U), residual)^2))
stopifnot(abs(ll_direct - as.numeric(logLik(fit))) < 1e-8)
write_numeric(tip_kernel, "kernel.tsv")
write_numeric(cbind(dat$y, trait_ids, match(species, fx$tree$tip.label), slope_x),
              "observations.tsv")
write_numeric(dat$X_fix, "mean-design.tsv")
write_numeric(theta, "theta.tsv")
write_numeric(es$intercept, "sigma-intercept.tsv")
write_numeric(es$slope, "sigma-slope.tsv")
write_numeric(as.numeric(logLik(fit)), "loglik.tsv")
writeLines(rownames(es$intercept), file.path(out, "response-labels.txt"))
writeLines(fx$tree$tip.label, file.path(out, "tip-labels.txt"))
writeLines(capture.output(print(es)), file.path(out, "fitted-print.txt"))
saveRDS(fit, file.path(out, "fitted-r.rds"))
cat(sprintf("R logLik %.17g, direct %.17g, R gradient %.9g; max tip covariance delta %.3g; n_obs %d, n_aug %d\n",
            logLik(fit), ll_direct, max(abs(obj$gr(fit$opt$par))), delta_tree,
            length(dat$y), dat$n_aug_phy))

writeLines(ape::write.tree(fx$tree, digits = 17), file.path(out, "tree.nwk"))
values <- with(fx$df, cbind(sprintf("%.17g", value), as.character(trait),
                            as.character(species), sprintf("%.17g", x), rep))
write.table(values, file.path(out, "input.tsv"), sep = "\t", quote = FALSE,
            row.names = FALSE, col.names = FALSE)
