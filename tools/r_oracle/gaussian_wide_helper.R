library(gllvmTMB)

args <- commandArgs(TRUE)
out <- args[[1L]]
candidate <- "--candidate-names" %in% args
dir.create(out, recursive = TRUE, showWarnings = FALSE)
set.seed(9264)
n <- 72L
units <- sprintf("u%03d", seq_len(n))
loadings <- c(0.95, -0.67, 0.71, 0.43)
alpha <- c(1.2, -0.6, 0.4, 2.3)
noise <- sweep(matrix(rnorm(4L * n), n), 2L, c(0.38, 0.46, 0.31, 0.40), "*")
Y <- sweep(tcrossprod(rnorm(n), loadings) + noise, 2L, alpha, "+")
dimnames(Y) <- list(units, c("a", "b", "c", "d"))
wide <- data.frame(unit = units, Y)
control <- gllvmTMBcontrol(se = FALSE)
options(lifecycle_verbosity = "warning", digits = 17)
warned <- FALSE
legacy <- withCallingHandlers(
  gllvmTMB_wide(Y, d = 1L, control = control),
  warning = function(w) {
    if (grepl("gllvmTMB_wide()", conditionMessage(w), fixed = TRUE)) warned <<- TRUE
    invokeRestart("muffleWarning")
  }
)
formula <- traits(a, b, c, d) ~ 1 + latent(0 + trait | unit, d = 1L)
if (candidate) formula[[2L]][[1L]] <- quote(responses)
modern <- suppressWarnings(gllvmTMB(formula, wide, unit = "unit", control = control))
covariance <- function(fit) {
  extract_Sigma(fit, level = "unit", part = "total", link_residual = "none")$Sigma
}
stopifnot(warned, legacy$opt$convergence == 0L, modern$opt$convergence == 0L,
          nobs(legacy) == nrow(Y) * ncol(Y), nobs(legacy) == nobs(modern),
          abs(as.numeric(logLik(legacy) - logLik(modern))) < 1e-9,
          max(abs(coef(legacy) - coef(modern))) < 1e-8,
          max(abs(covariance(legacy) - covariance(modern))) < 1e-8)
write.table(wide, file.path(out, "data.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
write.table(data.frame(response = colnames(Y), estimate = unname(coef(legacy))),
            file.path(out, "coef.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
write.table(covariance(legacy), file.path(out, "covariance.tsv"),
            sep = "\t", quote = FALSE, row.names = FALSE)
write.table(data.frame(nobs = nobs(legacy), loglik = as.numeric(logLik(legacy)),
                       sd = legacy$report$sigma_eps),
            file.path(out, "fit.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
cat("The deprecated wide helper and the ordinary R formula agree.\n")
