# Julia twin of gllvmTMB's `fixed_effect_priors()` (R/fixed-effect-priors.R, c6a2bce).
# Builds independent link-aware normal fixed-effect priors as a prior table that
# `priors =` accepts directly. It does not fit, rescale data or change any default.

"""
    FixedEffectPriors

Row table returned by [`fixed_effect_priors`](@ref). It is a vector of
`(prior, class, coef)` rows (a Tables.jl table accepted by `priors =`) that also
carries the `calibration` metadata and the numeric `mean`/`sd` of each row.
"""
struct FixedEffectPriors <: AbstractVector{NamedTuple{(:prior, :class, :coef), Tuple{String, String, String}}}
    rows::Vector{NamedTuple{(:prior, :class, :coef), Tuple{String, String, String}}}
    mean::Vector{Float64}
    sd::Vector{Float64}
    calibration::NamedTuple
end
Base.size(p::FixedEffectPriors) = size(p.rows)
Base.getindex(p::FixedEffectPriors, i::Int) = p.rows[i]
Base.IndexStyle(::Type{<:FixedEffectPriors}) = IndexLinear()

_fep_positive_scalar(x) = x isa Real && !(x isa Bool) && isfinite(x) && x > 0

"""
    fixed_effect_priors(link; intercepts = String[], slopes = String[],
                        standardized = false, intercept_scale = 1,
                        slope_scale = 1, additional_variance = 0)

Explicit link-aware independent normal priors on named fixed coefficients, the
twin of gllvmTMB's `fixed_effect_priors()`. The result is accepted directly by
`priors =` (for example in [`fit_gllvm_cov`](@ref)); it adds no default prior.

- `link`: `"logit"` or `"probit"` (String or Symbol).
- `intercepts`, `slopes`: distinct, nonempty coefficient names exactly as the
  fitting route resolves them (`"<response>::(Intercept)"` for response intercepts
  and the covariate names given in `coefficient_names`). No role is inferred.
- `standardized`: must be `true`; predictors are assumed already centred and
  scaled (SD 0.5 for continuous, 0/1 for binary). Data are never rescaled.
- `intercept_scale`, `slope_scale`: positive scalar multipliers of the latent SD.
- `additional_variance`: nonnegative scalar variance fixed before fitting.

Each prior is `Normal(0, sd)` with `sd = scale * sqrt(v + additional_variance)`,
`v = pi^2/3` (logit) or `1` (probit): about 1.814 and 1 with unit multipliers.
These are latent-variance reference normals, not calibrated or equivalent across
links. The returned object has fields `mean`, `sd` and `calibration`.

```julia
pri = fixed_effect_priors("logit"; intercepts = ["a::(Intercept)", "b::(Intercept)"],
                          slopes = ["x1"], standardized = true, intercept_scale = 2)
fit = fit_gllvm_cov(Y; family = Binomial(), X = X, K = 1, priors = pri,
                    coefficient_names = ["x1"], response_names = ["a", "b"])
```
"""
function fixed_effect_priors(link; intercepts = String[], slopes = String[],
        standardized = false, intercept_scale = 1, slope_scale = 1,
        additional_variance = 0)
    link_name = link isa Symbol ? String(link) : link
    (link_name isa AbstractString && link_name in ("logit", "probit")) || throw(ArgumentError(
        "`link` must be \"logit\" or \"probit\"; choose link = \"logit\" or link = \"probit\""))
    standardized === true || throw(ArgumentError(
        "Confirm already standardized predictors with standardized = true; no data rescaling is performed"))
    (intercepts isa AbstractVector{<:AbstractString} || intercepts isa Tuple{Vararg{AbstractString}}) &&
        (slopes isa AbstractVector{<:AbstractString} || slopes isa Tuple{Vararg{AbstractString}}) ||
        throw(ArgumentError(
            "`intercepts` and `slopes` must contain distinct, nonempty coefficient names"))
    coefficients = String[String.(collect(intercepts)); String.(collect(slopes))]
    (!isempty(coefficients) && all(!isempty, coefficients) &&
        length(unique(coefficients)) == length(coefficients)) || throw(ArgumentError(
        "`intercepts` and `slopes` must contain distinct, nonempty coefficient names"))
    (_fep_positive_scalar(intercept_scale) && _fep_positive_scalar(slope_scale)) ||
        throw(ArgumentError("Intercept and slope scales must be finite positive scalars"))
    (additional_variance isa Real && !(additional_variance isa Bool) &&
        isfinite(additional_variance) && additional_variance >= 0) || throw(ArgumentError(
        "Additional variance must be a finite nonnegative scalar"))
    residual = link_name == "logit" ? pi^2 / 3 : 1.0
    multiplier = Float64[fill(Float64(intercept_scale), length(intercepts));
                         fill(Float64(slope_scale), length(slopes))]
    sd = multiplier .* sqrt(residual + Float64(additional_variance))
    all(isfinite, sd) && all(>(0), sd) || throw(ArgumentError(
        "The chosen scales overflow the generated SD; use smaller finite scales"))
    rows = [(; prior = string("normal(0, ", repr(s), ")"), class = "fixef", coef = c)
            for (c, s) in zip(coefficients, sd)]
    calibration = (; convention = "latent_variance_reference_normal", link = link_name,
        residual_variance = residual, additional_variance = Float64(additional_variance),
        intercept_scale = Float64(intercept_scale), slope_scale = Float64(slope_scale),
        continuous_predictor_sd = 0.5, predictors_rescaled = false)
    return FixedEffectPriors(rows, zeros(length(sd)), sd, calibration)
end
