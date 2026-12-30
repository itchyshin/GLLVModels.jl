# The native wide simulation and the R Julia-engine view share fitted means,
# but the R engine consumes its random stream one response at a time.
function _bridge_simulation_observed(y, mask)
    observed = .!ismissing.(y)
    if mask !== nothing
        size(mask) == size(observed) || throw(DimensionMismatch("mask must match the response matrix"))
        observed .&= mask
    end
    return observed
end

function _bridge_gaussian_simulate(object; nsim, seed, rng, condition_on_RE, format, newdata, mask)
    newdata === nothing || throw(ArgumentError("The R Julia-engine simulation uses the training units."))
    condition_on_RE === true || throw(ArgumentError(
        "The R Julia-engine simulation requires condition_on_RE = true."))
    format in (:array, :matrix, :r_matrix) ||
        throw(ArgumentError("Use format = :array, :matrix, or :r_matrix."))
    seed === nothing || rng === nothing || throw(ArgumentError("Supply either seed or rng."))
    p, n = size(object.responses)
    observed = _bridge_simulation_observed(object.responses, mask)
    raw = _coefficient_r_normals(_coefficient_seed(seed), Base.checked_mul(p * n, nsim),
                                something(rng, default_rng()))
    noise = permutedims(reshape(raw, n, p, nsim), (2, 1, 3))
    draws = predict(object) .+ object.fit.pars.σ_eps .* noise
    if !all(observed)
        draws = ifelse.(observed, draws, missing)
    end
    return _bridge_simulation_view(draws, format, object.traits, object.units)
end

function _bridge_count_simulation_options(rule, nsim, seed, rng, condition_on_RE, format, newdata)
    rule === :gllvmtmb_julia || throw(ArgumentError("Use rule = :gllvmtmb_julia for this training view."))
    nsim isa Integer && !(nsim isa Bool) && 1 <= nsim <= typemax(Int) ||
        throw(ArgumentError("nsim must be a positive integer"))
    newdata === nothing || throw(ArgumentError("The R Julia-engine simulation uses the training units."))
    condition_on_RE || throw(ArgumentError("The R Julia-engine simulation requires condition_on_RE = true."))
    format in (:array, :matrix, :r_matrix) ||
        throw(ArgumentError("Use format = :array, :matrix, or :r_matrix."))
    seed === nothing || rng === nothing || throw(ArgumentError("Supply either seed or rng."))
    return Int(nsim), _coefficient_seed(seed)
end

function _bridge_simulation_view(draws, format, responses, units)
    format === :array && return draws
    p, n, nsim = size(draws)
    simulations = reshape(draws, p * n, nsim)
    format === :matrix && return simulations
    labels = vec([string(response, ':', unit) for response in responses, unit in units])
    return _GaussianNamedMatrix(simulations, labels, Tuple("sim_$j" for j in 1:nsim))
end

function _bridge_gaussian_rank(object; nsim = nothing, ndraws = nothing, seed = nothing,
                               scale = :normal, response = nothing, trait = nothing,
                               condition_on_RE = true, mask = nothing)
    format_scale, selector = _gaussian_rq_options(scale, seed, response, trait)
    draws = something(nsim, ndraws, 250)
    simulations = simulate(object; nsim = draws, seed, rule = :gllvmtmb_julia,
                           condition_on_RE, format = :matrix, mask)
    observed = _bridge_simulation_observed(object.responses, mask)
    return _bridge_simulation_rank(object, simulations, object.responses, observed,
                                   object.traits, string.(object.units), "gaussian";
                                   scale = format_scale, seed, selector)
end

function _bridge_simulation_rank(fit, simulations, y, observed_cells, responses, units, family;
                                 scale, seed, selector)
    draws = size(simulations, 2)
    measured = vec(y)
    rows = findall(vec(observed_cells))
    observed = Float64.(measured[rows])
    status = fill("ok", length(rows))
    uniforms = Vector{Union{Missing,Float64}}(missing, length(rows))
    values = copy(uniforms)
    valid = Int[]
    for (i, row) in enumerate(rows)
        if !isfinite(observed[i])
            status[i] = "nonfinite_observed"
        elseif !all(isfinite, view(simulations, row, :))
            status[i] = "nonfinite_simulation"
        else
            push!(valid, i)
        end
    end
    random = if seed === nothing
        rand(default_rng(), length(valid))
    else
        next_seed = _coefficient_seed(_coefficient_seed(seed) + 1)
        _coefficient_r_uniforms(next_seed, length(valid))
    end
    for (i, u) in zip(valid, random)
        sample = view(simulations, rows[i], :)
        y = observed[i]
        rank = count(<(y), sample) + u * (count(==(y), sample) + 1)
        u = clamp(rank / (draws + 1), eps(Float64), 1 - eps(Float64))
        uniforms[i] = u
        values[i] = scale === :uniform ? u : quantile(Normal(), u)
    end
    p = length(responses)
    selected = _diagnostic_response_ids(selector, responses)
    response_ids = mod1.(rows, p)
    unit_ids = cld.(rows, p)
    keep = findall(in(selected), response_ids)
    n = length(keep)
    table = (; var".row" = rows[keep], trait = responses[response_ids[keep]],
             unit = units[unit_ids[keep]], family = fill(family, n),
             observed = observed[keep], u = uniforms[keep], residual = values[keep],
             status = status[keep], scale = fill(string(scale), n),
             method = fill("simulation_rank_residuals", n), nsim = fill(draws, n),
             seed = fill(isnothing(seed) ? missing : seed, n), condition_on_RE = trues(n))
    return _DiagnosticResidualReport(table, fit)
end


function _ordinary_gaussian_draw_data(object)
    data = _diagnostic_training(object)
    fit = data.fit
    _ordinary_gaussian_prediction_check(fit, :all)
    units, keep_masked = if object isa WideGaussianFit
        object.units, object.report_missing
    else
        info = fit.pars.training_frame.comparison
        info.units, info.report_missing
    end
    mask = _training_gaussian_mask(fit, data.Y)
    mask === nothing && (mask = .!ismissing.(data.Y))
    cells = keep_masked ? collect(data.order) : filter(i -> mask[i], data.order)
    return (; data..., units, mask, cells)
end

function _ordinary_gaussian_draw_stream(nsim, seed, rng)
    nsim isa Integer && !(nsim isa Bool) && 1 <= nsim <= typemax(Int) ||
        throw(ArgumentError("nsim must be a positive integer"))
    seed === nothing || rng === nothing || throw(ArgumentError("Supply either seed or rng."))
    r_seed = _coefficient_seed(seed)
    stream = r_seed === nothing ? nothing : _RUniformStream(r_seed)
    generator = something(rng, default_rng())
    return stream === nothing ? () -> randn(generator) : () -> _r_normal!(stream)
end

function _ordinary_gaussian_fresh_draws(object, fit, newdata, nsim, seed, rng, level_order, loading_signs)
    level_order === nothing && loading_signs === nothing ||
        throw(ArgumentError("Level order and loading signs apply to marginal training draws."))
    normal = _ordinary_gaussian_draw_stream(nsim, seed, rng)
    means = predict(object; newdata, format=:r_table).est
    sigma = fit.pars.σ_eps
    return [mu + (iszero(sigma) ? 0.0 : sigma * normal()) for mu in means, _ in 1:Int(nsim)]
end

function _ordinary_gaussian_simulations(data, nsim, seed, rng, conditional, level_order, loading_signs)
    normal = _ordinary_gaussian_draw_stream(nsim, seed, rng)
    fit, cells = data.fit, data.cells
    center = conditional ? predict(fit, data.Y; X=data.X) : _fitted_mean(fit, data.Y, data.X)
    sigma = fit.pars.σ_eps
    rank = fit.model.K
    levels = nothing
    factor = nothing
    if !conditional && rank > 0
        levels, nlevels = _twolevel_sim_order(data.units, level_order, :level_order)
        factor = _twolevel_sim_factor(fit.pars.Λ, loading_signs)
    elseif !(level_order === nothing && loading_signs === nothing)
        throw(ArgumentError("Level order and loading signs apply to marginal draws with a fitted latent tier."))
    end
    draws = Matrix{Float64}(undef, length(cells), Int(nsim))
    for j in axes(draws, 2)
        means = if levels === nothing
            center
        else
            scores = [normal() for _ in 1:rank, _ in 1:nlevels]
            center + factor * scores[:, levels]
        end
        for (row, cell) in pairs(cells)
            draws[row, j] = means[cell] + (iszero(sigma) ? 0.0 : sigma * normal())
        end
    end
    observed = data.mask[cells]
    return all(observed) ? draws : ifelse.(observed, draws, missing)
end

"""
    simulate(fit::GllvmFit; nsim=1, seed=nothing, condition_on_RE=false,
             rng=nothing, level_order=nothing, loading_signs=nothing,
             rule=:gllvmtmb, newdata=nothing)

Draw fitted rows of a retained ordinary long Gaussian formula fit. The native
R rule uses one matrix column per draw and stores masked responses as
`missing`. Set `condition_on_RE = true` to keep the fitted modes. For a
marginal replay, `level_order` can supply the fitted R factor order and
`loading_signs` can align the fitted loadings to the reference axis signs.
Fresh long rows draw around their conditional predictions in input order.
The native positional matrix method remains available.
"""
function simulate(fit::GllvmFit; nsim=1, seed=nothing, condition_on_RE::Bool=false,
                  rng=nothing, level_order=nothing, loading_signs=nothing, rule=:gllvmtmb,
                  newdata=nothing)
    rule === :gllvmtmb || throw(ArgumentError("Use rule = :gllvmtmb for this retained simulation."))
    newdata === nothing || return _ordinary_gaussian_fresh_draws(fit, fit, newdata,
                                                nsim, seed, rng, level_order, loading_signs)
    data = _ordinary_gaussian_draw_data(fit)
    return _ordinary_gaussian_simulations(data, nsim, seed, rng, condition_on_RE,
                                           level_order, loading_signs)
end

function _ordinary_gaussian_rank(fit; nsim=nothing, ndraws=nothing, seed=nothing,
                                  scale=:normal, response=nothing, trait=nothing,
                                  condition_on_RE::Bool=true,
                                  level_order=nothing, loading_signs=nothing)
    scale, selector = _gaussian_rq_options(scale, seed, response, trait)
    draws = _diagnostic_draw_count(nsim, ndraws)
    data = _ordinary_gaussian_draw_data(fit)
    ids = mod1.(data.cells, length(data.labels))
    selected = _diagnostic_response_ids(selector, data.labels)
    rows = findall(in(selected), ids)
    cells = data.cells[rows]
    measured = ifelse.(data.mask[cells], data.Y[cells], missing)
    simulations = _ordinary_gaussian_simulations(data, draws, seed, nothing, condition_on_RE,
                                                  level_order, loading_signs)
    rank_seed = seed === nothing ? nothing : _coefficient_seed(_coefficient_seed(seed) + 1)
    return _gaussian_rank_report(fit, rows, data.labels, ids[rows], measured, simulations;
                                 scale, seed, rank_seed, condition_on_RE)
end
