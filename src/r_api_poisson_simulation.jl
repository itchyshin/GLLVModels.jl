"""
    simulate(fit::PoissonFit; y, rule, nsim = 1, seed = nothing,
             rng = nothing, condition_on_RE = true, format = :r_matrix,
             newdata = nothing, mask = nothing, response_names = nothing, unit_names = nothing)

Use `rule = :gllvmtmb_julia` to simulate the checked conditional
Poisson Julia-engine fit. Pass the original count matrix and its
training mask. A seed uses the R statistical stream with response-wise
draws and the R cell-by-draw layout. The labeled matrix retains
unmeasured positions as `missing`. Use `format = :matrix` for an
unlabeled matrix or `format = :array` for response by unit by draw.

This training view requires `condition_on_RE = true` and `newdata = nothing`.
Supply a Julia `rng` instead of `seed` to use that generator.
"""
function simulate(fit::PoissonFit; y::AbstractMatrix, rule, nsim = 1, seed = nothing,
                  rng::Union{Nothing,AbstractRNG} = nothing, condition_on_RE::Bool = true,
                  format::Symbol = :r_matrix, newdata = nothing, mask = nothing,
                  response_names = nothing, unit_names = nothing)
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
