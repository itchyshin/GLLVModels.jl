library(gllvmTMB)
stopifnot(as.character(packageVersion("gllvmTMB")) == "0.9.3")
out <- commandArgs(TRUE)[[1L]]
set.seed(1419)
p <- 18L
n <- 16L
labels <- sprintf("r%02d", seq_len(p))
K <- outer(seq(0.75, 1.35, length.out = p), seq(0.75, 1.35, length.out = p)) *
  0.76^abs(outer(seq_len(p), seq_len(p), "-"))
dimnames(K) <- list(labels, labels)
attenuate <- function(rho) rho * K + (1 - rho) * diag(diag(K))
x <- as.numeric(scale(seq_len(n)))
z <- as.numeric(scale(sin(seq_len(n) * 1.5)))
dat <- data.frame(unit = rep(seq_len(n), times = p),
                  trait = factor(rep(labels, each = n), levels = labels),
                  x = rep(x, times = p), z = rep(z, times = p))
Z <- cbind(x, z)
Zint <- cbind(1, x)
B <- t(chol(K)) %*% matrix(rnorm(p * 2L), p, 2L) %*% chol(matrix(c(0.8, 0.3, 0.3, 0.65), 2))
C <- t(chol(attenuate(0.58))) %*% matrix(rnorm(p * 2L), p, 2L) %*% chol(matrix(c(0.6, -0.24, -0.24, 1.1), 2))
ys <- as.vector(Z %*% t(B)) + rep(seq(-0.2, 0.4, length.out = p), each = n) + rnorm(n * p, sd = 0.2)
yc <- 0.45 + 0.2 * dat$x + as.vector(Zint %*% t(C)) + rnorm(n * p, sd = 0.2)

ctl <- gllvmTMBcontrol(se = FALSE, optArgs = list(control = list(rel.tol = 1e-11,
                       eval.max = 2500L, iter.max = 1500L)))
cases <- list(
  slope = list(value ~ 0 + trait + kernel_slope(x + z | trait, K = K, name = "env"), ys, Z, model.matrix(~ 0 + trait, dat), "column_slope"),
  slope_as_coef = list(value ~ 0 + trait + kernel_coef(0 + x + z | trait, K = K, name = "env", rho = 1), ys, Z, model.matrix(~ 0 + trait, dat), "column_coef"),
  fixed_coef = list(value ~ 1 + x + kernel_coef(1 + x | trait, K = K, name = "env", rho = 0.58), yc, Zint, model.matrix(~ x, dat), "column_coef"),
  diagonal_coef = list(value ~ 1 + x + kernel_coef(1 + x || trait, K = K, name = "env", rho = 0.58), yc, Zint, model.matrix(~ x, dat), "column_coef"),
  estimated_coef = list(value ~ 1 + x + kernel_coef(1 + x | trait, K = K, name = "env"), yc, Zint, model.matrix(~ x, dat), "column_coef")
)
results <- list()
for (nm in names(cases)) {
  cell <- cases[[nm]]
  dat$value <- cell[[2L]]
  fit <- gllvmTMB(cell[[1L]], data = dat, trait = "trait", unit = "unit",
                  control = ctl, silent = TRUE)
  covariance <- suppressMessages(extract_Sigma(fit, level = cell[[5L]]))
  source_K <- if (nm == "slope") K else covariance$K_rho
  sigma <- fit$report$sigma_eps[[1L]]
  V <- kronecker(source_K, cell[[3L]] %*% covariance$Sigma %*% t(cell[[3L]]))
  factor <- chol(V + diag(sigma^2, n * p))
  yw <- forwardsolve(t(factor), dat$value)
  xw <- forwardsolve(t(factor), cell[[4L]])
  fixed <- qr.coef(qr(xw), yw)
  remainder <- yw - drop(xw %*% fixed)
  direct <- -0.5 * (n * p * log(2 * pi) + 2 * sum(log(diag(factor))) + sum(remainder^2))
  observed <- as.numeric(logLik(fit))
  beta <- fit$tmb_obj$env$parList(fit$opt$par)$b_fix
  stopifnot(fit$opt$convergence == 0L, abs(observed - direct) < 2e-6,
            max(abs(fixed - beta)) < 1e-4,
            identical(dim(covariance$Sigma), c(2L, 2L)))
  rho <- if (nm == "slope") 1 else covariance$rho
  stopifnot(max(abs(source_K - attenuate(rho))) < 1e-10)
  if (nm == "diagonal_coef") stopifnot(covariance$Sigma[1L, 2L] == 0)
  if (nm == "estimated_coef") stopifnot(rho > 0.01, rho < 0.99)
  results[[nm]] <- observed
  cat(nm, "logLik", format(observed, digits = 14), "direct delta", observed - direct,
      "fixed delta", max(abs(beta - fixed)), "rho", rho, "sigma", sigma, "\n")
  write.csv(covariance$Sigma, file.path(out, paste0(nm, "-basis-covariance.csv")), row.names = FALSE)
  write.csv(data.frame(loglik = observed, sigma = sigma, rho = rho, fixed_count = length(beta)),
            file.path(out, paste0(nm, "-fit.csv")), row.names = FALSE)
}
stopifnot(identical(results$slope, results$slope_as_coef))
dat$y_slope <- ys
dat$value <- yc
write.csv(dat, file.path(out, "training.csv"), row.names = FALSE)
write.csv(K, file.path(out, "kernel.csv"), row.names = FALSE)
cat("Raw kernel slope and no-intercept rho=1 coefficient likelihoods are exactly equal.\n")

expect_refusal <- function(formula, data, message) {
  failure <- tryCatch(gllvmTMB(formula, data, trait = "trait", unit = "unit",
                              control = ctl, silent = TRUE), error = identity)
  stopifnot(inherits(failure, "error"), grepl(message, conditionMessage(failure)))
}
expect_refusal(value ~ 1 + kernel_slope(x | trait, K), dat, "requires a named")
logical_data <- transform(dat, x = x > 0)
expect_refusal(value ~ 1 + kernel_coef(0 + x | trait, K = K, rho = 1), logical_data,
               "must be numeric")
constant_data <- transform(dat, x = 1)
expect_refusal(value ~ 0 + trait + kernel_coef(0 + x | trait, K = K, rho = 1),
               constant_data, "already span")
cat("Three pinned R admission guards reject the same invalid models.\n")
