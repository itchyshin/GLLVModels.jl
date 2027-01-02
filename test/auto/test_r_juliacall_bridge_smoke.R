# R half of test_r_juliacall_bridge_smoke.jl (refs #1649, row ext_gllvm_julia_bridge).
# Run by the Julia test, never on its own: the Julia side sets JULIA_HOME,
# JULIA_PROJECT (one resolved environment holding GLLVModels, RCall and Suppressor)
# and, on Linux, LD_PRELOAD (Julia's own libunwind).
#
# Usage: Rscript test_r_juliacall_bridge_smoke.R <outdir>
# Writes <outdir>/Y.txt (traits x units, one row per trait) and <outdir>/result.txt
# ("key value value ..." lines, %.17g). Prints "SKIP: <reason>" and exits 0 when
# JuliaCall or a gllvmTMB with gllvm_julia_fit() is not installed.
outdir <- commandArgs(trailingOnly = TRUE)[1]
skip <- function(why) { cat("SKIP:", why, "\n"); quit(save = "no", status = 0) }
if (!requireNamespace("JuliaCall", quietly = TRUE)) skip("R package JuliaCall is not installed")
if (!requireNamespace("gllvmTMB", quietly = TRUE)) skip("R package gllvmTMB is not installed")
if (!exists("gllvm_julia_fit", envir = asNamespace("gllvmTMB"), inherits = FALSE)) {
  skip("installed gllvmTMB has no gllvm_julia_fit()")
}
suppressMessages(library(gllvmTMB))
jl_path <- Sys.getenv("JULIA_PROJECT")
stopifnot(nzchar(jl_path))
# JULIA_PROJECT is the resolved environment, not a GLLVModels checkout. A gllvmTMB that knows
# option gllvmTMB.julia_project (0.9.3 does) starts Julia in it as it is; without that option it
# would try to build its own environment from jl.path and fail. An older gllvmTMB activates jl.path.
options(gllvmTMB.GLLVModels.jl.path = jl_path, gllvmTMB.julia_project = jl_path)

set.seed(20261221)
p <- 5L; n <- 150L
lam <- c(0.9, 0.7, -0.5, 0.4, 0.2); alpha <- c(1, -0.5, 0.3, 2, 0)
Y <- alpha + outer(lam, rnorm(n)) + matrix(rnorm(p * n, sd = 0.6), p, n)   # traits x units
rownames(Y) <- paste0("t", seq_len(p)); colnames(Y) <- paste0("s", seq_len(n))
num <- function(x) paste(sprintf("%.17g", as.numeric(x)), collapse = " ")
writeLines(apply(Y, 1, num), file.path(outdir, "Y.txt"))

# 1. matrix front door
fj <- gllvm_julia_fit(Y, family = "gaussian", num.lv = 1L)
# 2. formula front door, same model
df <- data.frame(value = as.vector(Y),
                 trait = factor(rep(rownames(Y), times = n), levels = rownames(Y)),
                 site = factor(rep(colnames(Y), each = p), levels = colnames(Y)))
form <- value ~ 0 + trait + latent(0 + trait | site, d = 1, unique = FALSE)
fd <- gllvmTMB(form, data = df, unit = "site", trait = "trait", family = gaussian(), engine = "julia")
# 3. gllvmTMB's own engine, same model
ft <- suppressMessages(gllvmTMB(form, data = df, unit = "site", trait = "trait", family = gaussian(), engine = "tmb"))

jl_info <- JuliaCall::julia_eval("string(VERSION, ' ', pkgversion(GLLVModels), ' ', pathof(GLLVModels))")
out <- c(
  paste("info_gllvmTMB", as.character(utils::packageVersion("gllvmTMB"))),
  paste("info_JuliaCall", as.character(utils::packageVersion("JuliaCall"))),
  paste("info_julia", jl_info),
  paste("fit_class", paste(class(fj), collapse = ",")),
  paste("fd_class", paste(class(fd), collapse = ",")),
  paste("fit_model", fj$model),
  paste("fit_trait_names", paste(fj$trait_names, collapse = ",")),
  paste("fit_n_units", fj$n_units),
  paste("fit_converged", as.integer(isTRUE(fj$converged))),
  paste("fit_loglik", num(fj$loglik)),
  paste("fit_alpha", num(fj$alpha)),
  paste("fit_S", num(tcrossprod(as.matrix(fj$loadings)))),
  paste("fit_sigma_eps", num(fj$sigma_eps)),
  paste("fd_loglik", num(logLik(fd))),
  paste("fd_alpha", num(fd$alpha)),
  paste("fd_S", num(tcrossprod(as.matrix(fd$loadings)))),
  paste("fd_sigma_eps", num(fd$sigma_eps)),
  paste("tmb_convergence", ft$opt$convergence),
  paste("tmb_loglik", num(logLik(ft))),
  paste("tmb_alpha", num(coef(ft)[paste0("trait", rownames(Y))])),
  paste("tmb_S", num(extract_Sigma(ft, level = "unit", part = "shared")$Sigma)),
  paste("tmb_sigma_eps", num(ft$report$sigma_eps))
)
writeLines(out, file.path(outdir, "result.txt"))
cat("OK\n")
