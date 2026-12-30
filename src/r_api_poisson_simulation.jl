"""
    simulate(fit::PoissonFit; y = nothing, rule = :gllvmtmb, nsim = 1,
             seed = nothing, rng = nothing, condition_on_RE = (rule === :gllvmtmb_julia),
             format = (rule === :gllvmtmb_julia ? :r_matrix : :matrix),
             newdata = nothing, mask = nothing, response_names = nothing,
             unit_names = nothing, row_order = nothing, level_order = nothing,
             loading_signs = nothing)

Simulate responses from a saved Poisson quadrature fit. Marginal draws
redraw the unit scores. Set `condition_on_RE = true` to use the fitted
scores. The simulation draws at all fitted positions before masking
unmeasured responses. A seed uses the R statistical stream.

Use `format = :array` for response by unit by draw or `:r_matrix` for
a labelled cell-by-draw matrix. `row_order` sets the draw order by
permuting the fitted grid's linear indices. For marginal simulation,
`level_order` sets the order of unit draws and `loading_signs` aligns
latent axes to a reference fit. Supply a Julia `rng` instead of `seed`
to use that generator.

For the conditional Julia-engine report, supply `rule = :gllvmtmb_julia`
and the original response matrix as `y`, with its optional `mask`.
This rule defaults to `condition_on_RE = true` and `format = :r_matrix`.
Both rules simulate training responses.
"""
function simulate(fit::PoissonFit; y::Union{Nothing,AbstractMatrix} = nothing,
                  rule = :gllvmtmb, nsim = 1, seed = nothing,
                  rng::Union{Nothing,AbstractRNG} = nothing,
                  condition_on_RE::Bool = rule === :gllvmtmb_julia,
                  format::Symbol = rule === :gllvmtmb_julia ? :r_matrix : :matrix,
                  newdata = nothing, mask = nothing, response_names = nothing,
                  unit_names = nothing, row_order = nothing, level_order = nothing,
                  loading_signs = nothing)
    if rule === :gllvmtmb
        _is_poisson_aghq(fit) || throw(ArgumentError(
            "This simulation rule requires a saved Poisson quadrature fit."))
        y === nothing && mask === nothing && newdata === nothing || throw(ArgumentError(
            "Saved Poisson quadrature simulation uses its fitted training grid."))
        return _simulate_saved_poisson_aghq(fit; nsim, seed, rng, condition_on_RE,
                                            format, response_names, unit_names,
                                            row_order, level_order, loading_signs)
    end
    y === nothing && throw(ArgumentError("Supply the original response matrix as y."))
    row_order === nothing && level_order === nothing && loading_signs === nothing ||
        throw(ArgumentError("Draw ordering and loading signs require rule = :gllvmtmb."))
    replicates, r_seed = _bridge_count_simulation_options(
        rule, nsim, seed, rng, condition_on_RE, format, newdata)
    rates = predict(fit; y, mask)
    p, n = size(rates)
    responses = _bridge_prediction_names(response_names, p, "trait")
    units = _bridge_prediction_names(unit_names, n, "unit")
    observed = _bridge_simulation_observed(y, mask)
    draws = _bridge_poisson_draws(rates, replicates, r_seed, something(rng, default_rng()))
    if !all(observed)
        draws = ifelse.(observed, draws, missing)
    end
    return _bridge_simulation_view(draws, format, responses, units)
end

function _simulate_saved_poisson_aghq(fit; nsim, seed, rng, condition_on_RE,
                                       format, response_names, unit_names,
                                       row_order, level_order, loading_signs)
    format in (:matrix, :array, :r_matrix) ||
        throw(ArgumentError("Simulation format must be :matrix, :array or :r_matrix."))
    data = fit.integration.data
    saved = all(data.mask) ? data.responses : ifelse.(data.mask, data.responses, missing)
    p, n = size(saved)
    responses = _bridge_prediction_names(response_names, p, "trait")
    units = _bridge_prediction_names(unit_names, n, "unit")
    order = 1:length(saved)
    source_order = nothing
    if row_order !== nothing
        row_order isa AbstractVector{<:Integer} && !(eltype(row_order) <: Bool) &&
            length(row_order) == length(saved) && isperm(row_order) ||
            throw(ArgumentError("row_order must permute all fitted response positions."))
        order = collect(Int, row_order)
        source_order = invperm(order)
    end
    object = _RetainedResponseFit(fit, saved, units, responses, :unit, :response,
                                  source_order, true, nothing)
    draws = simulate(object; nsim, seed, rng, condition_on_RE, loading_signs, level_order)
    if format === :array
        ordered_draws = source_order === nothing ? draws : draws[source_order, :]
        return reshape(ordered_draws, p, n, size(draws, 2))
    elseif format === :r_matrix
        names = vec([string(response, ':', unit) for response in responses, unit in units])
        return _GaussianNamedMatrix(draws, names[order],
                                    Tuple("sim_$j" for j in axes(draws, 2)))
    end
    return draws
end

function _bridge_poisson_draws(rates, nsim, seed, rng)
    p, n = size(rates)
    draws = Array{Float64}(undef, p, n, nsim)
    if seed === nothing
        for j in 1:nsim, response in 1:p, unit in 1:n
            draws[response, unit, j] = rand(rng, Poisson(rates[response, unit]))
        end
    else
        stream = _RUniformStream(seed)
        for j in 1:nsim, response in 1:p, unit in 1:n
            draws[response, unit, j] = _r_poisson!(stream, rates[response, unit])
        end
    end
    return draws
end

function _bridge_poisson_rank(fit, y; nsim, ndraws, seed, scale, response, trait,
                              condition_on_RE, mask, response_names, unit_names)
    rank_scale, selector = _gaussian_rq_options(scale, seed, response, trait)
    draws = something(nsim, ndraws, 250)
    simulations = simulate(fit; y, nsim = draws, seed, rule = :gllvmtmb_julia,
                           condition_on_RE, format = :matrix, mask)
    responses = _bridge_prediction_names(response_names, size(y, 1), "trait")
    units = _bridge_prediction_names(unit_names, size(y, 2), "unit")
    observed = _bridge_simulation_observed(y, mask)
    return _bridge_simulation_rank(fit, simulations, y, observed, responses, units, "poisson";
                                   scale = rank_scale, seed, selector)
end
