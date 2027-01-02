# Predict / fitted for grouped-dispersion covariate fits where getLV
# already exists: BetaGroupedCovFit, GammaGroupedCovFit, OrdinalPerTraitCovFit
# (issue #1529). In-sample predict(fit, Y, X) mirrors NBGroupedCovFit.
# Keyword X matches GllvmCovFit (#1439 / #1457). New-site predict(fit, X)
# is population-level at the latent prior mean z = 0, as for GllvmCovFit.

const _GROUPED_COV_NEED_X =
    "this fit estimated fixed effects β; provide the same X, as in getLV(fit, Y, X), " *
    "predict(fit, Y, X) or fitted(fit, Y, X)"

function _grouped_cov_check_predict_type(type::Symbol)
    type in (:response, :mean, :link) ||
        throw(ArgumentError("type must be :response, :mean, or :link; got :$type"))
    return nothing
end

function _grouped_cov_check_ordinal_predict_type(type::Symbol)
    type in (:link, :prob, :class, :response) ||
        throw(ArgumentError("type must be :link, :prob, :class, or :response; got :$type"))
    return nothing
end

function _grouped_cov_require_X(X)
    X === nothing && throw(ArgumentError(_GROUPED_COV_NEED_X))
    return X
end

function _ordinal_cov_from_eta(fit::OrdinalPerTraitCovFit, η::AbstractMatrix;
                               type::Symbol, mask = nothing)
    type === :link && return η
    p, n = size(η)
    Cmax = maximum(fit.C)
    if type === :prob
        P = zeros(Float64, p, n, Cmax)
        @inbounds for s in 1:n, t in 1:p
            mask !== nothing && !mask[t, s] && continue
            τt = _trait_cutpoints(fit.τ, fit.C, t)
            for c in 1:fit.C[t]
                P[t, s, c] = _ord_prob(c, η[t, s], τt, fit.link)
            end
        end
        return P
    end
    # Masked cells stay 0 (not a category). Do not allocate this with `undef`.
    M = zeros(Int, p, n)
    @inbounds for s in 1:n, t in 1:p
        if mask !== nothing && !mask[t, s]
            M[t, s] = 0
            continue
        end
        τt = _trait_cutpoints(fit.τ, fit.C, t)
        best = 1
        bestp = -1.0
        for c in 1:fit.C[t]
            pc = _ord_prob(c, η[t, s], τt, fit.link)
            pc > bestp && (bestp = pc; best = c)
        end
        M[t, s] = best
    end
    return M
end

# ---------------------------------------------------------------------------
# BetaGroupedCovFit
# ---------------------------------------------------------------------------

"""
    predict(fit::BetaGroupedCovFit, Y, X; type=:response, mask=nothing) -> p×n matrix

In-sample fitted values at the Laplace mode with covariate offset: `type=:link` returns
`η = β + Xγ + Λẑ`; `type=:response` (= `:mean`) the mean `μ = linkinv(link, η)`.

`Y` may hold `missing`, as given to the fitter; the mask is derived from it (combined with
an explicit `mask`), as in [`getLV`](@ref).
"""
function predict(fit::BetaGroupedCovFit, Y::AbstractMatrix{<:Union{Missing, Real}},
                 X::AbstractArray{<:Real, 3};
                 type::Symbol = :response, mask = nothing)
    _grouped_cov_check_predict_type(type)
    Y, mask = _postfit_observed(Y, mask, 0.5)
    Z = getLV(fit, Y, X; rotate = false, mask = mask)
    O = _build_offset(X, fit.γ)
    η = fit.β .+ O .+ fit.Λ * Z'
    type === :link && return η
    return linkinv.(Ref(fit.link), _clamp_eta.(η))
end

"""
    predict(fit::BetaGroupedCovFit, Y; X = nothing, kwargs...) -> p×n matrix

Keyword form of [`predict(fit, Y, X)`](@ref). Omitting `X` (or passing
`X = nothing`) throws `ArgumentError`: this fit estimated fixed effects β;
provide the same `X`, as in `getLV(fit, Y, X)`, `predict(fit, Y, X)` or
`fitted(fit, Y, X)`.
"""
function predict(fit::BetaGroupedCovFit, Y::AbstractMatrix{<:Union{Missing, Real}}; X = nothing, kwargs...)
    return predict(fit, Y, _grouped_cov_require_X(X); kwargs...)
end

"""
    predict(fit::BetaGroupedCovFit, X; type=:response) -> p×n matrix

Population-level (new-site) prediction at a covariate design `X` (`(p, n, q)`) with
the latent at its prior mean `z = 0`. `:link` returns `η = β + Xγ`; `:response`
(= `:mean`) the mean `μ = linkinv(link, η)`. For in-sample conditional predictions
at the fitted sites, use [`predict(fit, Y, X)`](@ref).
"""
function predict(fit::BetaGroupedCovFit, X::AbstractArray{<:Real, 3}; type::Symbol = :response)
    _grouped_cov_check_predict_type(type)
    O = _build_offset(X, fit.γ)
    η = fit.β .+ O
    type === :link && return η
    return linkinv.(Ref(fit.link), _clamp_eta.(η))
end

fitted(fit::BetaGroupedCovFit, Y::AbstractMatrix{<:Union{Missing, Real}}, X::AbstractArray{<:Real, 3};
       mask = nothing) = predict(fit, Y, X; type = :response, mask = mask)

# ---------------------------------------------------------------------------
# GammaGroupedCovFit
# ---------------------------------------------------------------------------

"""
    predict(fit::GammaGroupedCovFit, Y, X; type=:response, mask=nothing) -> p×n matrix

In-sample fitted values at the Laplace mode with covariate offset: `type=:link` returns
`η = β + Xγ + Λẑ`; `type=:response` (= `:mean`) the mean `μ = linkinv(link, η)`.

`Y` may hold `missing`, as given to the fitter; the mask is derived from it (combined with
an explicit `mask`), as in [`getLV`](@ref).
"""
function predict(fit::GammaGroupedCovFit, Y::AbstractMatrix{<:Union{Missing, Real}},
                 X::AbstractArray{<:Real, 3};
                 type::Symbol = :response, mask = nothing)
    _grouped_cov_check_predict_type(type)
    Y, mask = _postfit_observed(Y, mask, 1.0)
    Z = getLV(fit, Y, X; rotate = false, mask = mask)
    O = _build_offset(X, fit.γ)
    η = fit.β .+ O .+ fit.Λ * Z'
    type === :link && return η
    return linkinv.(Ref(fit.link), _clamp_eta.(η))
end

"""
    predict(fit::GammaGroupedCovFit, X; type=:response) -> p×n matrix

Population-level (new-site) prediction at a covariate design `X` (`(p, n, q)`) with
the latent at its prior mean `z = 0`. `:link` returns `η = β + Xγ`; `:response`
(= `:mean`) the mean `μ = linkinv(link, η)`. For in-sample conditional predictions
at the fitted sites, use [`predict(fit, Y, X)`](@ref).
"""
function predict(fit::GammaGroupedCovFit, X::AbstractArray{<:Real, 3}; type::Symbol = :response)
    _grouped_cov_check_predict_type(type)
    O = _build_offset(X, fit.γ)
    η = fit.β .+ O
    type === :link && return η
    return linkinv.(Ref(fit.link), _clamp_eta.(η))
end

fitted(fit::GammaGroupedCovFit, Y::AbstractMatrix{<:Union{Missing, Real}}, X::AbstractArray{<:Real, 3};
       mask = nothing) = predict(fit, Y, X; type = :response, mask = mask)

# ---------------------------------------------------------------------------
# OrdinalPerTraitCovFit
# ---------------------------------------------------------------------------

"""
    predict(fit::OrdinalPerTraitCovFit, Y, X; type=:class, mask=nothing) -> matrix

In-sample predictions at `η = β + Xγ + Λẑ`. `type=:link` returns `η` (p×n);
`type=:prob` category probabilities (p×n×Cₘₐₓ); `type=:class` / `:response` the
modal category (p×n integers). `Y` may have the element types the fitter takes:
integers, whole-valued floats, or either with `missing`. A `missing` cell, or one
with `mask[t, s] == false`, is `0` (not a category; categories are `1:C`), the same
fill the probability array leaves in a masked slot.
"""
function predict(fit::OrdinalPerTraitCovFit, Y::AbstractMatrix,
                 X::AbstractArray{<:Real, 3};
                 type::Symbol = :class, mask = nothing)
    Y, mask = _ordinal_prepare_postfit_y(Y, mask, "predict")
    _grouped_cov_check_ordinal_predict_type(type)
    Z = getLV(fit, Y, X; rotate = false, mask = mask)
    O = _build_offset(X, fit.γ)
    η = fit.β .+ O .+ fit.Λ * Z'
    return _ordinal_cov_from_eta(fit, η; type = type, mask = mask)
end

"""
    predict(fit::OrdinalPerTraitCovFit, Y; X = nothing, kwargs...) -> matrix

Keyword form of [`predict(fit, Y, X)`](@ref). Omitting `X` (or passing
`X = nothing`) throws `ArgumentError`: this fit estimated fixed effects β;
provide the same `X`, as in `getLV(fit, Y, X)`, `predict(fit, Y, X)` or
`fitted(fit, Y, X)`.
"""
function predict(fit::OrdinalPerTraitCovFit, Y::AbstractMatrix; X = nothing, kwargs...)
    return predict(fit, Y, _grouped_cov_require_X(X); kwargs...)
end

"""
    predict(fit::OrdinalPerTraitCovFit, X; type=:class) -> matrix

Population-level (new-site) prediction at a covariate design `X` (`(p, n, q)`) with
the latent at its prior mean `z = 0`. `type=:link` returns `η = β + Xγ`;
`type=:prob` category probabilities; `type=:class` / `:response` the modal
category. The default `type=:class` matches in-sample [`predict`](@ref) on this
fit. For in-sample conditional predictions at the fitted sites, use
`predict(fit, Y, X)`.
"""
function predict(fit::OrdinalPerTraitCovFit, X::AbstractArray{<:Real, 3}; type::Symbol = :class)
    _grouped_cov_check_ordinal_predict_type(type)
    O = _build_offset(X, fit.γ)
    η = fit.β .+ O
    return _ordinal_cov_from_eta(fit, η; type = type, mask = nothing)
end

fitted(fit::OrdinalPerTraitCovFit, Y::AbstractMatrix,
       X::AbstractArray{<:Real, 3}; mask = nothing) =
    predict(fit, Y, X; type = :response, mask = mask)
