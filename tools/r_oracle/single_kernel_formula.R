library(gllvmTMB)
stopifnot(as.character(packageVersion("gllvmTMB")) == "0.9.3")
out <- commandArgs(TRUE)[[1L]]
m <- 16L
labels <- paste0("g", sprintf("%02d", seq_len(m)))
K <- outer(seq_len(m), seq_len(m), function(i, j) exp(-abs(i-j)/2.5))
dimnames(K) <- list(labels, labels)
group <- rep(labels, each = 4L)
trait <- letters[1:4]
x <- rep(c(-1.5, -0.5, 0.5, 1.5), times = m)
Z <- sapply(c(1L, 2L, 4L, 8L), function(bit) 1 - 2 * (bitwAnd(0:(m-1L), bit) != 0L))
B <- matrix(c(1.0, 0, 0, 0, 0.35, 0.8, 0, 0, -0.3, 0.1, 0.75, 0, 0.2, -0.1, 0.15, 0.65),
            nrow = 4L, byrow = TRUE)
effects <- Z %*% t(B)
effects <- t(chol(K)) %*% effects
pattern <- cbind(c(1, -1, 1, -1), c(1, 1, -1, -1), c(1, -1, -1, 1))
noise <- do.call(rbind, lapply(seq_len(m), function(i) {
  columns <- (0:3 + i) %% 3 + 1L
  signs <- rep(1, 4)
  signs[4] <- (-1) ^ ((i - 1L) %/% 3L)
  sweep(pattern[, columns], 2L, signs * 0.22, "*")
}))
Y <- sweep(effects[rep(seq_len(m), each = 4L), ] + noise, 2L,
           c(-0.3, 0.1, 0.4, -0.1), "+") + outer(x, rep(0.35, 4L))
colnames(Y) <- trait
wide <- data.frame(unit = seq_along(group), cluster = group, x = x, Y)
long <- data.frame(unit = rep(wide$unit, each = 4L),
                   cluster = rep(wide$cluster, each = 4L),
                   x = rep(wide$x, each = 4L),
                   trait = rep(trait, times = nrow(wide)),
                   value = as.vector(t(Y)))
write.csv(wide, file.path(out, "wide.csv"), row.names = FALSE)
write.csv(long, file.path(out, "long.csv"), row.names = FALSE)
write.csv(K, file.path(out, "kernel.csv"), row.names = FALSE)
ctl <- gllvmTMBcontrol(optArgs = list(control = list(rel.tol = 1e-12, sing.tol = 1e-12,
                        x.tol = 1e-12, eval.max = 4000L, iter.max = 3000L)))
formulas <- list(
  latent = value ~ 0 + trait + x + kernel_latent(cluster, K = K, d = 2L, name = "cross"),
  dependent = value ~ 0 + trait + x + kernel_dep(cluster, K = K, name = "cross"),
  independent = value ~ 0 + trait + x + kernel_indep(cluster, K = K, name = "cross", rho = 0.55),
  common = value ~ 0 + trait + x + kernel_indep(cluster, K = K, name = "cross", common = TRUE),
  scalar = value ~ 0 + trait + x + kernel_scalar(cluster, K = K, name = "cross"),
  unique = value ~ 0 + trait + x + kernel_unique(cluster, K = K, name = "cross")
)
for (kind in names(formulas)) {
  fit <- suppressWarnings(gllvmTMB(formulas[[kind]], long, trait = "trait", unit = "unit", control = ctl))
  cat(kind, "logLik", as.numeric(logLik(fit)), "convergence", fit$opt$convergence,
      "Hessian", fit$sd_report$pdHess, "\n")
  stopifnot(fit$opt$convergence == 0L, isTRUE(fit$sd_report$pdHess))
  S <- suppressMessages(extract_Sigma(fit, level = "cross", part = "total", link_residual = "none"))$Sigma
  write.csv(S, file.path(out, paste0(kind, "-cov.csv")), row.names = FALSE)
  fixed <- fit$tmb_obj$env$parList(fit$opt$par)$b_fix
  write.csv(data.frame(loglik = as.numeric(logLik(fit)), sigma = fit$report$sigma_eps[[1L]],
                       slope = tail(fixed, 1L)),
            file.path(out, paste0(kind, "-stats.csv")), row.names = FALSE)
  if (kind == "independent") {
    write.csv(fit$kernel_matrices[["cross"]], file.path(out, "reported-attenuated-kernel.csv"), row.names = FALSE)
  }
}

fit_specific <- gllvmTMB(
  traits(a, b, c, d) ~ 1 + x + kernel_indep(cluster, K, name = "cross", rho = 0.55),
  data = wide, unit = "unit", control = ctl
)
fixed <- fit_specific$tmb_obj$env$parList(fit_specific$opt$par)$b_fix
stopifnot(fit_specific$opt$convergence == 0L, isTRUE(fit_specific$sd_report$pdHess),
          length(fixed) == 8L)
write.csv(data.frame(loglik = as.numeric(logLik(fit_specific)),
                     sigma = fit_specific$report$sigma_eps[[1L]], fixed_count = length(fixed)),
          file.path(out, "wide-specific-stats.csv"), row.names = FALSE)
