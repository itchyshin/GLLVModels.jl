"""
    simulate(fit::BinomialFit; y, N, rule, nsim = 1, seed = nothing,
             rng = nothing, condition_on_RE = true, format = :r_matrix,
             newdata = nothing, mask = nothing, response_names = nothing, unit_names = nothing)

Use `rule = :gllvmtmb_julia` to draw successful counts at the fitted
conditional probabilities for wide training data. Pass the original
success matrix `y` and trial matrix `N`, or `N = nothing` for one trial
per cell. Pass the fitting `mask` when unmeasured responses are stored
as zeros. A missing or zero trial count at a masked cell consumes no
draw and the cell is returned as `missing`. An explicit seed uses the
R 4.5.3 draw stream.
The default result has a row per response-unit cell and a column per draw.

This training view requires `condition_on_RE = true` and `newdata = nothing`.
Supply a Julia `rng` instead of `seed` to use that generator.
Use `format = :matrix` for an unlabeled cell-by-draw matrix or
`format = :array` for response by unit by draw.
"""
function simulate(fit::BinomialFit; y::AbstractMatrix,
                  N::Union{Nothing,AbstractMatrix{<:Union{Missing,Integer}}}, rule,
                  nsim = 1, seed = nothing, rng::Union{Nothing,AbstractRNG} = nothing,
                  condition_on_RE::Bool = true, format::Symbol = :r_matrix,
                  newdata = nothing, response_names = nothing, unit_names = nothing, mask = nothing)
    replicates, r_seed = _bridge_count_simulation_options(
        rule, nsim, seed, rng, condition_on_RE, format, newdata)
    N === nothing || size(N) == size(y) ||
        throw(DimensionMismatch("N must match the success matrix"))
    observed = _resolve_obs_mask_cells(mask, y)
    p, n = size(y)
    trials = _bridge_require_integer_trials(N, p, n, "binomial"; mask = observed)
    all(<=(typemax(Int32)), trials) ||
        throw(ArgumentError("The R Julia-engine Binomial simulation supports at most $(typemax(Int32)) trials per cell."))
    fit.offset === nothing && fit.alpha_lv === nothing && !_is_binomial_aghq(fit) ||
        throw(ArgumentError("The R Julia-engine Binomial simulation uses a Laplace fit without offsets or latent predictors."))
    fit.link isa Union{LogitLink,ProbitLink,CLogLogLink} ||
        throw(ArgumentError("The R Julia-engine Binomial simulation requires a logit, probit or complementary log-log link."))
    # The conditional mode solver expects an integer response grid.
    counts = _sanitize_unobserved(y, observed, 0)
    probabilities = predict(fit, counts; N = trials, mask = observed)
    responses = _bridge_prediction_names(response_names, p, "trait")
    units = _bridge_prediction_names(unit_names, n, "unit")
    draws = Array{Float64}(undef, p, n, replicates)
    rng = something(rng, default_rng())
    stream = r_seed === nothing ? nothing : _RUniformStream(r_seed)
    for j in axes(draws, 3), response in 1:p, unit in 1:n
        total = trials[response, unit]
        probability = probabilities[response, unit]
        draws[response, unit, j] = if iszero(total)
            0.0
        elseif stream === nothing
            rand(rng, Binomial(total, probability))
        else
            _r_binomial!(stream, total, probability)
        end
    end
    if observed !== nothing && !all(observed)
        draws = ifelse.(observed, draws, missing)
    end
    return _bridge_simulation_view(draws, format, responses, units)
end

function residuals(fit::BinomialFit; y::AbstractMatrix,
                   N::Union{Nothing,AbstractMatrix{<:Union{Missing,Integer}}}, rule, type = :simulation_rank,
                   nsim = nothing, ndraws = nothing, seed = nothing, scale = :normal,
                   condition_on_RE::Bool = true, response = nothing, trait = nothing,
                   response_names = nothing, unit_names = nothing, mask = nothing)
    Symbol(type) === :simulation_rank ||
        throw(ArgumentError("Use type = :simulation_rank for this training view."))
    rank_scale, selector = _gaussian_rq_options(scale, seed, response, trait)
    simulations = simulate(fit; y, N, rule, nsim = something(nsim, ndraws, 250),
                           seed, condition_on_RE, format = :matrix, mask)
    p, n = size(y)
    responses = _bridge_prediction_names(response_names, p, "trait")
    units = _bridge_prediction_names(unit_names, n, "unit")
    family = fit.link isa ProbitLink ? "binomial_probit" :
             fit.link isa CLogLogLink ? "binomial_cloglog" : "binomial"
    observed = _bridge_simulation_observed(y, mask)
    return _bridge_simulation_rank(fit, simulations, y, observed,
                                   responses, units, family; scale = rank_scale, seed, selector)
end
