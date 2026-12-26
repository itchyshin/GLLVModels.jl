# REFERENCE-FORMULA code for the gengamma parity pins (scorecard row
# miss_family_gengamma). No exported fitter uses it, so it lives with the
# tests that call it, not in src/. gllvmTMB has no density for these
# constructors (FAM-19), and fit_gllvm still refuses gengamma().
#
# Every name below is bound to the same object the package itself uses, so
# the moved formulas evaluate exactly as they did inside GLLVModels.
module GenGammaReference

using GLLVModels
using GLLVModels: _NLL_SENTINEL, _fit_objective_verdict, _gengamma_per_trait,
    _GENGAMMA_Q0, gengamma_logpdf, Optim, ForwardDiff,
    Gamma, LogNormal, NegativeBinomial, logpdf, loggamma
using LinearAlgebra: I, Symmetric, cholesky, diag, dot, eigen, issuccess, logdet
using Statistics: mean

include("gengamma_extensions.jl")
include("gengamma_delta_variants.jl")
include("gengamma_latent.jl")

end # module GenGammaReference
