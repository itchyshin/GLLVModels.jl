# Population-level `predict(fit, design)` without responses is implemented only on a
# narrow set of fit records (latent held at prior mean or deterministic in X).
# The covariate fit types listed here refuse the call and name the conditional one instead.

const _PopulationPredictUnsupportedCovFit = Union{
    NBGroupedCovFit, NB1GroupedCovFit,
    ZIPCovFit, ZINBCovFit, ZIBCovFit,
    GllvmSpeciesCovFit,
    BetaBinomialGroupedCovFit,
    ConstrainedOrdinationFit,
    FourthCornerFit,
}

# The conditional call to name differs by type: GllvmFit and GaussianPerVarFit take the design
# as the keyword X, FourthCornerFit takes site covariates and traits, and the zero-inflated
# and NB1 grouped covariate fits have no `predict` method at all.
_conditional_predict_hint(::Any) =
    "For conditional in-sample predictions at the Laplace mode, use predict(fit, Y, design). "
_conditional_predict_hint(::Union{GllvmFit, GaussianPerVarFit}) =
    "For conditional in-sample predictions, use predict(fit, Y; X = design). "
_conditional_predict_hint(::FourthCornerFit) =
    "For conditional in-sample predictions at the Laplace mode, use predict(fit, Y, Xenv, TR). "
_conditional_predict_hint(::Union{ZIPCovFit, ZINBCovFit, ZIBCovFit, NB1GroupedCovFit}) =
    "There is no conditional predict method for this type either. "

function _throw_population_predict_unsupported(fit)
    T = nameof(typeof(fit))
    throw(ArgumentError(
        "population-level predict(fit, design) is not implemented for $T " *
        "(unseen sites have no estimable latent score). " *
        _conditional_predict_hint(fit) *
        "New-site prediction from the design alone is supported for GllvmCovFit " *
        "(trait-major p×n×q array), BetaGroupedCovFit, GammaGroupedCovFit, " *
        "OrdinalPerTraitCovFit, RRRFit (n×q site matrix), GroupedGaussianFit, " *
        "PrecisionMultivariateFit, GroupedNonGaussianFit, and JointPhyloGroupedGaussianFit " *
        "(predict(fit[, design]); random effects at mean zero). Spatial latent fits use predict_spatial."))
end

function predict(fit::_PopulationPredictUnsupportedCovFit,
    design::Union{AbstractArray{<:Real, 3}, AbstractMatrix{<:Real}};
    kwargs...)
    _throw_population_predict_unsupported(fit)
end

# Only the 3-d design: a matrix second argument is the response `Y` for these two types.
function predict(fit::Union{GllvmFit, GaussianPerVarFit}, design::AbstractArray{<:Real, 3}; kwargs...)
    _throw_population_predict_unsupported(fit)
end
