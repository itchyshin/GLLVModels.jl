struct _VAOrdinalSetup
    offsets::Vector{Int}
end

function _wide_va_response_data(::OrdinalProbit, specs, data, group, unit)
    Y, _, mask, units = _wide_va_response_data(Poisson(), specs, data, group, unit)
    _check_ordinal_levels(Y, mask; caller = "Ordinal probit variational fitting")
    return Y, nothing, mask, units
end

function _va_fit_family(::OrdinalProbit, Y, mask)
    counts = maximum(Y; dims = 2)
    all(>=(2), counts) || throw(ArgumentError(
        "Ordinal probit variational fitting requires category codes 1..K with K at least two per response."))
    return _VAOrdinalSetup(vcat(0, cumsum(vec(counts) .- 2)))
end

function _va_ordinal_interval(lower, upper)
    if lower == -Inf
        mass = logcdf(Normal(), upper)
        high_density = exp(logpdf(Normal(), upper) - mass)
        return mass, -high_density, high_density
    elseif upper == Inf
        mass = logcdf(Normal(), -lower)
        low_density = exp(logpdf(Normal(), lower) - mass)
        return mass, low_density, zero(low_density)
    end
    lo, hi = lower + upper > 0 ? (-upper, -lower) : (lower, upper)
    leading, other = logcdf(Normal(), hi), logcdf(Normal(), lo)
    mass = leading + log(-expm1(other - leading))
    isfinite(mass) || return -Inf, zero(lower), zero(upper)
    low_density = exp(logpdf(Normal(), lower) - mass)
    high_density = exp(logpdf(Normal(), upper) - mass)
    # Factor the difference of endpoint densities when the cuts are close.
    ratio = -(upper - lower) * (upper + lower) / 2
    slope = ratio > 0 ? high_density * expm1(-ratio) : -low_density * expm1(ratio)
    # The slope in the model location is density(lower) - density(upper).
    return mass, slope, high_density
end

function _va_ordinal_cell(logspacings, y::Int, μ, v, nodes, weights)
    spacings = exp.(logspacings)
    cuts = vcat(0.0, cumsum(spacings))
    score = zeros(length(spacings))
    all(isfinite, cuts) && all(>(0), spacings) || return (-Inf, 0.0, 0.0, score)
    scale = sqrt(2max(v, 1e-12))
    value = dμ = dv = dupper = 0.0
    for (x, weight) in zip(nodes, weights)
        η = μ + scale * x
        lower = y == 1 ? -Inf : cuts[y-1] - η
        upper = y > length(cuts) ? Inf : cuts[y] - η
        mass, slope, upper_density = _va_ordinal_interval(lower, upper)
        value += weight * mass
        dμ += weight * slope
        dv += weight * slope * x
        dupper += weight * upper_density
    end
    factor = inv(sqrt(π))
    for k in eachindex(score)
        # Earlier spacings shift both finite cuts, or just the last lower cut.
        score[k] = (k <= y - 2 ? -dμ : k == y - 1 ? dupper : 0.0) * factor * spacings[k]
    end
    return value * factor, dμ * factor, v > 1e-12 ? dv * factor / scale : 0.0, score
end

function _fit_va_model(family::_VAOrdinalSetup, Y, N; rank, mask, gh_nodes)
    empirical = Y .- 1.6
    mask === nothing || (empirical[.!mask] .= 0)
    nodes, weights = _gauss_hermite(gh_nodes)
    cell(spacings, y, μ, v) = _va_ordinal_cell(spacings, y, μ, v, nodes, weights)
    return _fit_response_profile_va(cell, "Ordinal probit", Y, empirical, zeros(last(family.offsets));
                                    rank, mask, shape_offsets = family.offsets)
end

_va_family_link(::_VAOrdinalSetup) = "ordinal_probit", "probit"
_va_elbo(::_VAOrdinalSetup, fit::_ProfiledWideVAState, Y) = fit.elbo
_va_scale_parameters(::_VAOrdinalSetup, fit::_ProfiledWideVAState) =
    fill("ordinal_log_increments", length(fit.logshape)), copy(fit.logshape)
