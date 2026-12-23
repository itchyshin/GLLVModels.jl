# In-sample predict / fitted for grouped-dispersion covariate fits where getLV
# already exists: BetaGroupedCovFit, GammaGroupedCovFit, OrdinalPerTraitCovFit
# (issue #1529). Mirrors NBGroupedCovFit (nb_grouped_postfit.jl); new-site
# predict(fit, X) is tracked separately (#1192).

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
    p, n = size(Y)
    Cmax = maximum(fit.C)
    Z = getLV(fit, Y, X; rotate = false, mask = mask)
    O = _build_offset(X, fit.γ)
    η = fit.β .+ O .+ fit.Λ * Z'
    type === :link && return η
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

fitted(fit::OrdinalPerTraitCovFit, Y::AbstractMatrix,
       X::AbstractArray{<:Real, 3}; mask = nothing) =
    predict(fit, Y, X; type = :response, mask = mask)