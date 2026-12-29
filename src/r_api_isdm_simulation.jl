"""
    simulate(fit::IsdmFit; nsim = 1, seed = nothing, newdata = nothing,
             condition_on_RE = false, rng = nothing)

Simulate Poisson counts and Bernoulli detections from an integrated-source fit.
Return a matrix with one row per retained observation or fresh row and one
column per draw. Training simulations redraw the unit scores and unique
effects by default. Set `condition_on_RE = true` to hold the fitted effects
fixed. Fresh rows always use conditional predictions for known units and
the fixed predictor for unseen units.

An explicit `seed` uses the pinned R statistical stream. Supply a Julia
`rng` instead to use that generator. Marginal draws use this fit’s
loading orientation and fitted unit order. Equivalent loading orientations
can generate different individual draws for the same seed.
"""
function simulate(fit::IsdmFit; nsim = 1, seed = nothing, newdata = nothing,
                  condition_on_RE::Bool = false,
                  rng::Union{Nothing,AbstractRNG} = nothing, kwargs...)
    haskey(kwargs, :n) && throw(ArgumentError("use nsim for the number of simulations"))
    isempty(kwargs) || @warn "simulate ignored unsupported arguments" arguments = keys(kwargs)
    nsim isa Real && !(nsim isa Bool) && isinteger(nsim) && 1 <= nsim <= typemax(Int32) ||
        throw(ArgumentError("nsim must be a positive integer in R's signed integer range"))
    seed !== nothing && rng !== nothing && throw(ArgumentError("specify either seed or rng"))
    rseed = _coefficient_seed(seed)
    stream = rseed === nothing ? nothing : _RUniformStream(rseed)
    native_rng = something(rng, default_rng())
    tab = fit.table
    marginal = newdata === nothing && !condition_on_RE

    if newdata === nothing
        eta = marginal ? tab.X * fit.b_fix .+ tab.offset : fit.eta
        families = tab.fid
        trials = tab.n_trials
    else
        prediction = predict(fit; newdata)
        eta = prediction.est
        by_source = Dict(zip(String.(tab.sources.names), tab.sources.fid))
        families = [by_source[label] for label in prediction.isdm_source]
        trials = ones(Int, length(eta))
    end

    result = Matrix{Float64}(undef, length(eta), Int(nsim))
    for draw in axes(result, 2)
        predictor = marginal ? _isdm_redrawn_predictor(fit, eta, stream, native_rng) : eta
        for i in eachindex(predictor)
            result[i, draw] = _isdm_observation_draw(families[i], trials[i],
                                                    predictor[i], stream, native_rng)
        end
    end
    any(isnan, result) && @warn "Nonfinite predictors produced unavailable integrated-source draws."
    return result
end

function _isdm_redrawn_predictor(fit, fixed, stream, rng)
    tab = fit.table
    rank = size(fit.Λ, 2)
    n_units = length(tab.unit_levels)
    normal() = stream === nothing ? randn(rng) : _r_normal!(stream)
    eta = copy(fixed)
    if rank > 0
        scores = [normal() for j in 1:rank, unit in 1:n_units]
        for i in eachindex(eta)
            eta[i] += dot(view(fit.Λ, tab.trait_id[i], :), view(scores, :, tab.unit_id[i]))
        end
    end
    if fit.unique
        sds = exp.(fit.theta_diag_B)
        effects = [normal() * sds[response] for response in eachindex(sds), unit in 1:n_units]
        for i in eachindex(eta)
            eta[i] += effects[tab.trait_id[i], tab.unit_id[i]]
        end
    end
    return eta
end

function _isdm_observation_draw(family, trials, eta, stream, rng)
    if family == 1
        p = -expm1(-exp(eta))
        isfinite(p) || return NaN
        return stream === nothing ? rand(rng, Binomial(trials, p)) :
            _r_binomial!(stream, trials, p)
    end
    mu = exp(eta)
    isfinite(mu) || return NaN
    return stream === nothing ? rand(rng, Poisson(mu)) : _r_poisson!(stream, mu)
end
