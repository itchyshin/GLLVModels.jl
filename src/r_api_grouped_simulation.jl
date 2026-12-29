const _BridgeGroupedNBFit = Union{NB1GroupedFit,NBGroupedFit}
const _BridgeGroupedFit = Union{_BridgeGroupedNBFit,GammaGroupedFit,BetaGroupedFit}

_bridge_grouped_family(::NB1GroupedFit) = "nb1"
_bridge_grouped_family(::NBGroupedFit) = "negbinomial"
_bridge_grouped_family(::GammaGroupedFit) = "gamma"
_bridge_grouped_family(::BetaGroupedFit) = "beta"

function _bridge_grouped_values(::_BridgeGroupedNBFit, y, observed)
    _check_response_support(:count, y, observed; caller = "R Julia-engine negative-binomial view")
    return Int.(_sanitize_unobserved(y, observed, 0))
end

function _bridge_grouped_values(::GammaGroupedFit, y, observed)
    _check_response_support(:positive, y, observed; caller = "R Julia-engine Gamma view")
    return _sanitize_unobserved(y, observed, 1.0)
end

function _bridge_grouped_values(::BetaGroupedFit, y, observed)
    _check_response_support(:beta, y, observed; caller = "R Julia-engine Beta view")
    return _sanitize_unobserved(y, observed, 0.5)
end

_bridge_grouped_link(::BetaGroupedFit) = LogitLink
_bridge_grouped_link(::_BridgeGroupedFit) = LogLink

function _bridge_grouped_observed(fit, y, mask)
    expected_link = _bridge_grouped_link(fit)
    fit.offset === nothing && fit.link isa expected_link ||
        throw(ArgumentError("This R Julia-engine view requires $(expected_link) and no offset."))
    observed = _resolve_obs_mask_cells(mask, y)
    return _bridge_grouped_values(fit, y, observed), observed
end

function _bridge_grouped_training(fit::_BridgeGroupedFit, y, mask; type = :response)
    values, observed = _bridge_grouped_observed(fit, y, mask)
    return predict(fit, values; type, mask = observed), observed
end

"""
    predict(fit::Union{NB1GroupedFit,NBGroupedFit,GammaGroupedFit,BetaGroupedFit}; y,
            type = :response, format = :native, response_names = nothing,
            unit_names = nothing, mask = nothing, newdata = nothing)

Read conditional predictions on the supplied training response grid.
Use `type = :link, format = :r_table` for the R Julia-engine link table.
Supplying any `newdata` other than `nothing` throws an `ArgumentError`.
"""
function predict(fit::_BridgeGroupedFit; y::AbstractMatrix, type = :response,
                 format = :native, response_names = nothing, unit_names = nothing,
                 mask = nothing, newdata = nothing)
    scale = _bridge_prediction_scale(type, newdata)
    values, _ = _bridge_grouped_training(fit, y, mask; type = scale)
    format === :native && return values
    responses = _bridge_prediction_names(response_names, size(values, 1), "trait")
    units = _bridge_prediction_names(unit_names, size(values, 2), "unit")
    return _bridge_prediction_view(values, format, responses, units)
end

"""
    fitted(fit::Union{NB1GroupedFit,NBGroupedFit,GammaGroupedFit,BetaGroupedFit}; y, type = :response,
           format = :native, response_names = nothing, unit_names = nothing, mask = nothing)

Read conditional training means from a grouped NB1, NB2, Gamma or Beta fit. Use
`format = :r_matrix` for the matrix with response and unit labels.
"""
function fitted(fit::_BridgeGroupedFit; y::AbstractMatrix, type = :response,
                format = :native, response_names = nothing, unit_names = nothing, mask = nothing)
    return predict(fit; y, type, format, response_names, unit_names, mask)
end

_bridge_grouped_dispersion(fit::NB1GroupedFit) = fit.φ[fit.group]
_bridge_grouped_dispersion(fit::NBGroupedFit) = fit.r_group[fit.group]
_bridge_grouped_dispersion(fit::GammaGroupedFit) = fit.α[fit.group]
_bridge_grouped_dispersion(fit::BetaGroupedFit) = fit.φ[fit.group]
_bridge_nb_size(::NB1GroupedFit, mean, dispersion) = mean / dispersion
_bridge_nb_size(::NBGroupedFit, mean, dispersion) = dispersion
_bridge_grouped_variance(::NB1GroupedFit, means, dispersion) = means .* (1 .+ dispersion)
_bridge_grouped_variance(::NBGroupedFit, means, dispersion) = means .+ means.^2 ./ dispersion
_bridge_grouped_variance(::GammaGroupedFit, means, shape) = means.^2 ./ shape
_bridge_grouped_variance(::BetaGroupedFit, means, precision) = means .* (1 .- means) ./ (1 .+ precision)

function _bridge_grouped_draw(fit::_BridgeGroupedNBFit, rng, stream, mean, dispersion)
    size = _bridge_nb_size(fit, mean, dispersion)
    iszero(mean) && return iszero(size) ? NaN : 0.0
    stream === nothing || return _r_negative_binomial!(stream, mean, size)
    rate = rand(rng, Gamma(size, mean / size))
    return rand(rng, Poisson(rate))
end

function _bridge_grouped_draw(::GammaGroupedFit, rng, stream, mean, shape)
    iszero(mean) && return 0.0
    scale = mean / shape
    return stream === nothing ? rand(rng, Gamma(shape, scale)) : _r_gamma!(stream, shape, scale)
end

function _bridge_grouped_draw(::BetaGroupedFit, rng, stream, mean, precision)
    bound = sqrt(eps(Float64))
    probability = clamp(mean, bound, 1 - bound)
    a = probability * precision
    b = (1 - probability) * precision
    return stream === nothing ? rand(rng, Beta(a, b)) : _r_beta!(stream, a, b)
end

"""
    simulate(fit::Union{NB1GroupedFit,NBGroupedFit,GammaGroupedFit,BetaGroupedFit};
             y, rule, nsim = 1, seed = nothing,
             rng = nothing, condition_on_RE = true, format = :r_matrix,
             newdata = nothing, mask = nothing, response_names = nothing, unit_names = nothing)

Use `rule = :gllvmtmb_julia` to draw conditional NB1, NB2, Gamma or Beta responses at
the fitted training units. Pass the original response matrix and any
fitting mask. The labeled simulation matrix retains unmeasured cells as
`missing`. An explicit seed selects the matching R stream for each family.

This training view requires `condition_on_RE = true` and `newdata = nothing`.
Supply a Julia `rng` instead of `seed` to use that generator.
Use `format = :matrix` for an unlabeled cell-by-draw matrix or
`format = :array` for response by unit by draw.
"""
function simulate(fit::_BridgeGroupedFit; y::AbstractMatrix, rule, nsim = 1, seed = nothing,
                  rng::Union{Nothing,AbstractRNG} = nothing, condition_on_RE::Bool = true,
                  format::Symbol = :r_matrix, newdata = nothing, mask = nothing,
                  response_names = nothing, unit_names = nothing)
    replicates, r_seed = _bridge_count_simulation_options(
        rule, nsim, seed, rng, condition_on_RE, format, newdata)
    means, observed = _bridge_grouped_training(fit, y, mask)
    p, n = size(means)
    responses = _bridge_prediction_names(response_names, p, "trait")
    units = _bridge_prediction_names(unit_names, n, "unit")
    dispersion = _bridge_grouped_dispersion(fit)
    all(x -> isfinite(x) && x > 0, dispersion) ||
        throw(ArgumentError("The fitted dispersion or shape must be positive and finite."))
    draws = Array{Float64}(undef, p, n, replicates)
    generator = something(rng, default_rng())
    stream = r_seed === nothing ? nothing : _RUniformStream(r_seed)
    for draw in axes(draws, 3), response in 1:p, unit in 1:n
        draws[response, unit, draw] =
            _bridge_grouped_draw(fit, generator, stream, means[response, unit], dispersion[response])
    end
    if observed !== nothing && !all(observed)
        draws = ifelse.(observed, draws, missing)
    end
    return _bridge_simulation_view(draws, format, responses, units)
end

function residuals(fit::_BridgeGroupedFit; y::AbstractMatrix, rule, type = :response,
                   mask = nothing, response_names = nothing, unit_names = nothing,
                   nsim = nothing, ndraws = nothing, seed = nothing, scale = :normal,
                   response = nothing, trait = nothing, condition_on_RE = nothing)
    if type !== nothing && Symbol(type) === :simulation_rank
        rank_scale, selector = _gaussian_rq_options(scale, seed, response, trait)
        simulations = simulate(fit; y, rule, nsim = something(nsim, ndraws, 250),
                               seed, condition_on_RE = something(condition_on_RE, true),
                               format = :matrix, mask)
        p, n = size(y)
        responses = _bridge_prediction_names(response_names, p, "trait")
        units = _bridge_prediction_names(unit_names, n, "unit")
        observed = _bridge_simulation_observed(y, mask)
        return _bridge_simulation_rank(fit, simulations, y, observed, responses, units,
                                       _bridge_grouped_family(fit); scale = rank_scale, seed, selector)
    end
    kind = _bridge_residual_type(rule, type)
    all(isnothing, (nsim, ndraws, seed, response, trait, condition_on_RE)) && scale === :normal ||
        throw(ArgumentError("These arguments require type = :simulation_rank."))
    means, observed = _bridge_grouped_training(fit, y, mask)
    values = if kind === :pearson
        variance = _bridge_grouped_variance(fit, means, _bridge_grouped_dispersion(fit))
        valid = isfinite.(variance) .& (variance .> 0)
        any(valid) || throw(ArgumentError("No finite positive conditional variance is available."))
        divisor = sqrt.(ifelse.(valid, variance, missing))
        _bridge_observed_residuals(y, means, divisor, observed)
    else
        _bridge_observed_residuals(y, means, 1.0, observed)
    end
    responses = _bridge_prediction_names(response_names, size(y, 1), "trait")
    units = _bridge_prediction_names(unit_names, size(y, 2), "unit")
    return _bridge_prediction_view(values, :r_matrix, responses, units)
end

function _bridge_beta_residual_matrix(fit, y, mask, level, format, response_names, report)
    if level in (:B, "B", :W, "W")
        replacement = level in (:B, "B") ? :unit : :unit_obs
        @warn "Covariance level $level is deprecated. Use $replacement." maxlog = 1
        level = replacement
    end
    level in (:unit_obs, "unit_obs") && return nothing
    level in (:unit, "unit") || throw(ArgumentError("Use level = :unit or :unit_obs."))
    format in (:native, :r_matrix) || throw(ArgumentError("Use format = :native or :r_matrix."))
    values, observed = _bridge_grouped_observed(fit, y, mask)
    matrix = report(fit, values; mask = observed)
    format === :native && return matrix
    labels = _bridge_prediction_names(response_names, size(matrix, 1), "trait")
    return _bridge_prediction_view(matrix, format, labels, labels)
end

"""
    extract_residual_cov(fit::BetaGroupedFit; y, mask = nothing, level = :unit,
                         format = :native, response_names = nothing)

Return the unit-level covariance with the Beta link-residual diagonal. Supply
the original response-by-unit training matrix as `y`. Use `format = :r_matrix`
to label both response axes. A single-tier fit returns `nothing` at `:unit_obs`.
"""
function extract_residual_cov(fit::BetaGroupedFit; y::AbstractMatrix, mask = nothing,
                              level = :unit, format = :native, response_names = nothing)
    return _bridge_beta_residual_matrix(fit, y, mask, level, format, response_names, sigma_y_site)
end

"""
    extract_residual_cor(fit::BetaGroupedFit; y, mask = nothing, level = :unit,
                         format = :native, response_names = nothing)

Standardize the Beta unit-level covariance from [`extract_residual_cov`](@ref)
to a correlation matrix, with the same input and labeling options.
"""
function extract_residual_cor(fit::BetaGroupedFit; y::AbstractMatrix, mask = nothing,
                              level = :unit, format = :native, response_names = nothing)
    return _bridge_beta_residual_matrix(fit, y, mask, level, format, response_names, correlation)
end

"""
    getResidualCov(fit::BetaGroupedFit; y, kwargs...)

Compatibility spelling for [`extract_residual_cov`](@ref).
"""
getResidualCov(fit::BetaGroupedFit; y::AbstractMatrix, kwargs...) =
    extract_residual_cov(fit; y, kwargs...)

"""
    getResidualCor(fit::BetaGroupedFit; y, kwargs...)

Compatibility spelling for [`extract_residual_cor`](@ref).
"""
getResidualCor(fit::BetaGroupedFit; y::AbstractMatrix, kwargs...) =
    extract_residual_cor(fit; y, kwargs...)
