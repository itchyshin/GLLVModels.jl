library(gllvmTMB)
out <- commandArgs(TRUE)[1L]
grid <- expand.grid(full = c(-102, -100, -99.4, -95), n_boundary = c(1L, 2L, 5L))
values <- Map(function(ll, q) variance_lrt(ll, -100, n_boundary = q), grid$full, grid$n_boundary)
grid$reduced <- -100
grid$LRT <- vapply(values, `[[`, numeric(1), "LRT")
grid$p <- vapply(values, `[[`, numeric(1), "pvalue")
stopifnot(inherits(tryCatch(variance_lrt(-100, NaN), error = identity), "error"),
          inherits(tryCatch(variance_lrt(-95, -100, n_boundary = 0L), error = identity), "error"))
write.csv(grid, file.path(out, "variance-lrt.csv"), row.names = FALSE)

A <- matrix(c(.7, -.3, .4, .9, -.2, .6, .8, -.5), 4L, 2L)
for (item in list(list(name = "rotated", B = A %*% matrix(c(.8, .6, -.6, .8), 2L)),
                  list(name = "reflected", B = A %*% diag(c(-1, 1))),
                  list(name = "perturbed", B = A %*% matrix(c(.8, .6, -.6, .8), 2L) +
                         matrix(c(.1, -.03, .02, -.04, -.02, .06, -.08, .04), 4L)))) {
  B <- item$B
  result <- compare_loadings(A, B)
  write.csv(cbind(A, B, result$Lambda_a_rot), file.path(out, paste0(item$name, "-values.csv")), row.names = FALSE)
  write.csv(result$R, file.path(out, paste0(item$name, "-rotation.csv")), row.names = FALSE)
  write.csv(data.frame(distance = result$frobenius, alignment = result$cor_per_factor),
            file.path(out, paste0(item$name, "-agreement.csv")), row.names = FALSE)
}
stopifnot(inherits(tryCatch(compare_loadings(A, A[, 1L, drop = FALSE]), error = identity), "error"))
