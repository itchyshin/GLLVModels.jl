# Live test (real Julia fits, no mocks) for the row-effect dispersion bridge
# (GLLVModels.jl #1315). Run from the repository root: Rscript r/test_row_dispersion_live.R
# Needs JuliaConnectoR and a Julia environment with GLLVModels instantiated.
library(JuliaConnectoR)
JuliaConnectoR::juliaEval("import Pkg; Pkg.activate(\".\"); using GLLVModels, Random, Distributions")
G <- juliaImport("GLLVModels")
.jl_value <- function(x) x
src <- readLines("r/gllvmtmb_julia.R")
s <- grep("^\\.disp_field <- function", src)
e <- grep("^# The gllvmTMB-style front door", src) - 2
eval(parse(text = src[s:e]))

invisible(juliaEval("Random.seed!(1315)"))
p <- 6; n <- 40
Yb <- juliaEval(sprintf("Float64.(clamp.(rand(Beta(4, 2), %d, %d), 0.02, 0.98))", p, n))
Yn <- juliaEval(sprintf("Int.(rand.(Poisson.(rand(Gamma(2, 1.5), %d, %d))))", p, n))
bfam <- juliaEval("Beta()")
nfam <- juliaEval("NegativeBinomial()")

fits <- list(
  beta_fixed  = list(G$fit_roweffect_gllvm(Yb, family = bfam, K = 1L),   "beta", FALSE),
  beta_random = list(G$fit_row_random_gllvm(Yb, family = bfam, K = 1L),  "beta", FALSE),
  nb2_fixed   = list(G$fit_roweffect_gllvm(Yn, family = nfam, K = 1L),   "nb2", TRUE),   # default disp.formula => grouped = TRUE
  nb2_random  = list(G$fit_row_random_gllvm(Yn, family = nfam, K = 1L),  "nb2", TRUE))
for (nm in names(fits)) {
  f <- fits[[nm]][[1]]; kind <- fits[[nm]][[2]]; grp <- fits[[nm]][[3]]
  d <- as.numeric(f[["dispersion"]])
  out <- .convert_dispersion(kind, f, grp)$value
  want <- if (kind == "nb2") 1 / d else d
  stopifnot(length(out) == 1, is.finite(out), isTRUE(all.equal(out, want)))
  cat("ok", nm, out, "\n")
}
cat("ok all\n")
