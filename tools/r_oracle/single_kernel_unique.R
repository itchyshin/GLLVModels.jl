library(gllvmTMB)
stopifnot(as.character(packageVersion("gllvmTMB")) == "0.9.3")
out <- commandArgs(TRUE)[[1L]]
K <- as.matrix(read.csv(file.path(out, "kernel.csv"), check.names = FALSE))
rownames(K) <- colnames(K)
m <- nrow(K)
labels <- rownames(K)
effective <- 0.72 * K
diag(effective) <- diag(K)
loading <- c(0.8, 0.55, -0.45, 0.6)
diagonal <- c(0.25, 0.30, 0.35, 0.40)
target <- tcrossprod(loading) + diag(diagonal)
Z <- sapply(c(1L, 2L, 4L, 8L), function(bit) 1 - 2 * (bitwAnd(0:(m-1L), bit) != 0L))
effect <- t(chol(effective)) %*% Z %*% chol(target)
pattern <- cbind(c(1, -1, 1, -1), c(1, 1, -1, -1), c(1, -1, -1, 1))
error <- do.call(rbind, lapply(seq_len(m), function(i)
  0.22 * cbind(pattern, (-1)^i * pattern[, 1])))
Y <- sweep(effect[rep(seq_len(m), each = 4L), ] + error, 2L, c(0.2, -0.1, 0.4, 0.7), "+")
d <- data.frame(unit = rep(seq_len(nrow(Y)), each = 4L),
                cluster = rep(labels, each = 16L),
                trait = rep(letters[1:4], nrow(Y)), value = as.vector(t(Y)))
write.csv(d, file.path(out, "latent-unique-data.csv"), row.names = FALSE)
control <- gllvmTMBcontrol(optArgs = list(control = list(rel.tol = 1e-12, sing.tol = 1e-12,
  x.tol = 1e-12, eval.max = 4000L, iter.max = 3000L)))
fit <- gllvmTMB(value ~ 0 + trait + kernel_latent(cluster, K, name = "cross",
                                                     unique = TRUE, rho = 0.72),
                 d, unit = "unit", trait = "trait", control = control)
stopifnot(fit$opt$convergence == 0L, isTRUE(fit$sd_report$pdHess),
          fit$fit_health$convergence_status == "converged")
covariance <- suppressMessages(extract_Sigma(fit, level = "cross", part = "total",
                                             link_residual = "none"))$Sigma
cut <- suppressMessages(extract_Sigma(fit, level = "cross", part = "shared", link_residual = "none"))$Sigma
stopifnot(ncol(covariance) == 4L, all(diag(covariance - cut) > 1e-3))
write.csv(covariance, file.path(out, "latent-unique-cov.csv"), row.names = FALSE)
write.csv(data.frame(loglik = as.numeric(logLik(fit)), sigma = fit$report$sigma_eps[[1L]]),
          file.path(out, "latent-unique-stats.csv"), row.names = FALSE)
cat("Pinned attenuated latent-plus-diagonal fit converged with a positive-definite Hessian.\n")
