"""
    residuals(fit::_ResponseKernelFit; type=:randomized_quantile, scale=:normal,
              response=nothing, trait=nothing, seed=nothing, nsim=nothing,
              ndraws=nothing, condition_on_RE=true)

Exact Gaussian CDF residual report for response-column coefficients fitted
through `gllvm`. Conditional training means determine the residuals.
`diagnostic_table(report)` retains the fitted row numbers and marks missing
measurements with `missing_response`. Use `scale=:uniform` for CDF-scale
residuals and `response` to select response columns. For simulation-rank
residuals, set `type=:simulation_rank` and pass `nsim` and `seed`.
They use the same masked draws as [`simulate`](@ref).
"""
function StatsAPI.residuals(fit::_ResponseKernelFit; type = :randomized_quantile,
                            scale = :normal, response = nothing, trait = nothing,
                            seed = nothing, nsim = nothing, ndraws = nothing,
                            condition_on_RE = true)
    mode = Symbol(type)
    mode in (:randomized_quantile, :simulation_rank) ||
        throw(ArgumentError("type must be :randomized_quantile or :simulation_rank"))
    scale, selector = _gaussian_rq_options(scale, seed, response, trait)
    training = fit.training
    training === nothing && throw(ArgumentError("fit with gllvm to retain diagnostic data"))
    by_label = Dict(label => i for (i, label) in enumerate(fit.labels))
    ids = [by_label[label] for label in training.columns[Symbol(fit.term.group)]]
    selected = _diagnostic_response_ids(selector, fit.labels)
    rows = findall(in(selected), ids)
    measured = training.columns[training.measured][rows]
    if mode === :simulation_rank
        return _coefficient_rank_report(fit, rows, ids[rows], measured;
                                        scale, seed, nsim, ndraws, condition_on_RE)
    end
    mask = .!ismissing.(measured)
    z = [(measured[i] - training.fitted[row]) / fit.sigma_eps for (i, row) in enumerate(rows)]
    return _gaussian_rq_report(fit, rows, fit.labels, ids[rows], measured, mask, z; scale, seed)
end

_diagnostic_health(fit::_ResponseKernelFit) = _point_diagnostic_health(fit)

function predictive_check(fit::_ResponseKernelFit; type = :rq_qq,
                          residual_type = :randomized_quantile,
                          response = nothing, trait = nothing, seed = nothing,
                          nsim = nothing, ndraws = nothing, condition_on_RE = true)
    Symbol(type) === :rq_qq ||
        throw(ArgumentError("Gaussian response coefficients support type = :rq_qq"))
    draws = _diagnostic_draw_count(nsim, ndraws)
    report = residuals(fit; type = residual_type, response, trait, seed, nsim = draws, condition_on_RE)
    return _diagnostic_qq(report)
end

function _coefficient_rank_report(fit, rows, ids, measured; scale, seed, nsim, ndraws, condition_on_RE)
    draws = _diagnostic_draw_count(nsim, ndraws)
    simulations = simulate(fit; nsim = draws, seed, condition_on_RE)
    rank_seed = seed === nothing ? nothing : _coefficient_seed(_coefficient_seed(seed) + 1)
    return _gaussian_rank_report(fit, rows, fit.labels, ids, measured, simulations;
                                 scale, seed, rank_seed, condition_on_RE)
end

function _gaussian_rank_report(fit, rows, labels, ids, measured, simulations;
                               scale, seed, rank_seed, condition_on_RE,
                               response_family=(0, "gaussian"))
    n = length(rows)
    draws = size(simulations, 2)
    normal = Normal()
    status = fill("ok", n)
    observed = zeros(n)
    uniforms = Vector{Union{Missing,Float64}}(missing, n)
    values = similar(uniforms)
    fill!(values, missing)
    # R restarts the seeded stream at seed + 1 for rank randomization. Only
    # selected, measured rows with finite draws consume a rank uniform.
    eligible = Int[]
    for (i, row) in enumerate(rows)
        if ismissing(measured[i])
            status[i] = "missing_response"
        else
            observed[i] = measured[i]
            if isfinite(sum(view(simulations, row, :)))
                push!(eligible, i)
            else
                status[i] = "nonfinite_simulation"
            end
        end
    end
    random = rank_seed === nothing ? rand(default_rng(), length(eligible)) :
        _coefficient_r_uniforms(rank_seed, length(eligible))
    for (i, r) in zip(eligible, random)
        sample = view(simulations, rows[i], :)
        y = observed[i]
        less = count(<(y), sample)
        ties = count(==(y), sample)
        u = clamp((less + r * (ties + 1)) / (draws + 1), eps(Float64), 1 - eps(Float64))
        uniforms[i] = u
        values[i] = scale === :uniform ? u : quantile(normal, u)
    end
    data = (; var".row" = rows, trait = labels[ids], trait_id = ids,
            family_id = fill(first(response_family), n), family = fill(last(response_family), n),
            link_id = zeros(Int, n),
            observed, cdf_lower = fill(missing, n), cdf_upper = fill(missing, n), u = uniforms,
            residual = values, status, scale = fill(string(scale), n),
            method = fill("simulation_rank_residuals", n), nsim = fill(draws, n),
            seed = fill(isnothing(seed) ? missing : seed, n),
            condition_on_RE = fill(condition_on_RE, n))
    return _DiagnosticResidualReport(data, fit)
end
