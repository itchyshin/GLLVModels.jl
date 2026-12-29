_spatial_observation_sd(fit::SPDELatentFit) = sqrt(fit.dispersion)
_spatial_observation_sd(fit::Union{SPDEIndepFit,_SpatialGaussianUniqueFit}) = sqrt(fit.σ2)

_spatial_simulation_fields(fit::SPDEIndepFit) =
    (inv.(fit.τ), zeros(length(fit.β), 0), fit.α)
_spatial_simulation_fields(fit::SPDELatentFit) =
    (Float64[], fit.Λ ./ fit.τ, fit.α)
_spatial_simulation_fields(fit::_SpatialGaussianUniqueFit) =
    (sqrt.(fit.ψ), fit.Λ, 2)

function _spatial_marginal_draws(object, draws, normal)
    fit = object.fit
    A = spde_projector(fit.nodes, fit.tris, object.locations)
    Cdiag, G = spde_fem(fit.nodes, fit.tris)
    diagonal, loadings, α = _spatial_simulation_fields(fit)
    Q = spde_precision(Cdiag, G, fit.κ, 1.0; α)
    nmesh = size(Q, 1)
    # A fill-reducing permutation changes which mesh node gets each seeded
    # innovation. Use the same unpermuted upper Cholesky solve as gllvmTMB.
    factor = cholesky(Symmetric(Q); perm=collect(1:nmesh))
    U = UpperTriangular(sparse(factor.L)')
    σ = _spatial_observation_sd(fit)
    rows = object.row_order
    result = Matrix{Float64}(undef, length(rows), draws)
    means = similar(object.y)
    for j in axes(result, 2)
        means .= fit.β
        for i in eachindex(diagonal)
            means[i, :] .+= diagonal[i] .* (A * (U \ normal(nmesh)))
        end
        for k in axes(loadings, 2)
            field = A * (U \ normal(nmesh))
            means .+= view(loadings, :, k) * field'
        end
        result[:, j] .= view(vec(means), rows) .+ σ .* normal(length(rows))
    end
    return result
end

"""
    simulate(fit::_SpatialGaussianFormulaFit, count = nothing; nsim = nothing, seed = nothing,
             newdata = nothing, condition_on_RE = false, rng = nothing)

Draw one column per replicate from a quoted Gaussian spatial fit. Training
draws redraw the spatial fields by default. Use `condition_on_RE=true` to
hold fitted spatial modes fixed. With long-format `newdata`, both settings
draw around the conditional predictions. Rows follow the input order used
by [`predict`](@ref). Supply a seed to use the R stream or a Julia `rng`.

Supply the replicate count as `count` or `nsim`. Omitting both draws
one replicate.
"""
function simulate(fit::_SpatialGaussianFormulaFit, count=nothing; nsim=nothing, seed=nothing,
                  newdata=nothing, condition_on_RE::Bool=false, rng=nothing, kwargs...)
    haskey(kwargs, :n) && throw(ArgumentError("use nsim for the number of simulations"))
    isempty(kwargs) || @warn "simulate ignored unsupported arguments" arguments=keys(kwargs)
    count !== nothing && nsim !== nothing &&
        throw(ArgumentError("supply the simulation count once, positionally or as nsim"))
    draws = something(nsim, count, 1)
    draws isa Real && !(draws isa Bool) && isinteger(draws) && 1 <= draws <= typemax(Int) ||
        throw(ArgumentError("nsim must be a positive integer"))
    seed !== nothing && rng !== nothing && throw(ArgumentError("specify either seed or rng"))
    rng === nothing || rng isa AbstractRNG ||
        throw(ArgumentError("rng must be a Julia random number generator"))
    r_seed = _coefficient_seed(seed)
    stream = r_seed === nothing ? nothing : _RUniformStream(r_seed)
    generator = something(rng, default_rng())
    normal(n) = stream === nothing ? randn(generator, n) : [_r_normal!(stream) for _ in 1:n]
    if newdata === nothing && !condition_on_RE
        return _spatial_marginal_draws(fit, Int(draws), normal)
    end
    means = newdata === nothing ? fitted(fit) : predict(fit; newdata).est
    n = length(means)
    noise = reshape(normal(Base.checked_mul(n, Int(draws))), n, Int(draws))
    return means .+ _spatial_observation_sd(fit.fit) .* noise
end

"""
    residuals(fit::_SpatialGaussianFormulaFit; type=:randomized_quantile,
              scale=:normal, response=nothing, trait=nothing, nsim=nothing,
              ndraws=nothing, seed=nothing, condition_on_RE=true)

Gaussian residual report for a quoted spatial fit. The default uses the
conditional Gaussian CDF and fitted observation SD. Use `type=:simulation_rank`
with `nsim` and `seed` for seeded rank residuals. Those draws hold fitted
spatial modes fixed unless `condition_on_RE=false`. Select responses before
the independent rank randomization. Extract the rows with
[`diagnostic_table`](@ref).
"""
function StatsAPI.residuals(fit::_SpatialGaussianFormulaFit; type=:randomized_quantile,
                            scale=:normal, response=nothing, trait=nothing,
                            nsim=nothing, ndraws=nothing, seed=nothing,
                            condition_on_RE::Bool=true)
    mode = Symbol(type)
    mode in (:randomized_quantile, :simulation_rank) ||
        throw(ArgumentError("type must be :randomized_quantile or :simulation_rank"))
    scale, selector = _gaussian_rq_options(scale, seed, response, trait)
    labels = fit.response_labels
    response_ids = mod1.(fit.row_order, length(labels))
    selected = _diagnostic_response_ids(selector, labels)
    rows = findall(in(selected), response_ids)
    ids = response_ids[rows]
    measured = vec(fit.y)[fit.row_order[rows]]
    if mode === :simulation_rank
        draws = _diagnostic_draw_count(nsim, ndraws)
        r_seed = _coefficient_seed(seed)
        rank_seed = r_seed === nothing ? nothing : _coefficient_seed(r_seed + 1)
        simulations = simulate(fit; nsim=draws, seed, condition_on_RE)
        return _gaussian_rank_report(fit, rows, labels, ids, measured, simulations;
                                     scale, seed, rank_seed, condition_on_RE)
    end
    z = (measured .- fitted(fit)[rows]) ./ _spatial_observation_sd(fit.fit)
    return _gaussian_rq_report(fit, rows, labels, ids, measured, trues(length(rows)), z;
                               scale, seed)
end

_diagnostic_health(fit::_SpatialGaussianFormulaFit) = _point_diagnostic_health(fit.fit)
_diagnostic_qq_columns(::_SpatialGaussianFormulaFit, panels) = min(2, panels)

"""
    predictive_check(fit; type=:rq_qq, response=nothing, nsim=nothing, seed=nothing)

Draw a predictive diagnostic for a quoted Gaussian spatial fit. The default
is a normal Q–Q plot of conditional Gaussian residuals. Use
`residual_type=:simulation_rank` for a Q–Q plot based on fitted-model draws.

Choose `type=:stat_grouped` to compare the observed statistic with the
simulated median and central 95% simulation interval. The default grouping
is by response. The choices for `stat` are `:mean`, `:median`, and
`:zero_fraction`. Choose `type=:dens_overlay` to compare observed and
simulated densities. All simulation diagnostics hold the fitted fields
fixed by default. Set `condition_on_RE=false` to redraw the spatial fields.

Read the plotted data with [`diagnostic_table`](@ref).
"""
function predictive_check(fit::_SpatialGaussianFormulaFit; type=:rq_qq,
                          residual_type=:randomized_quantile, response=nothing,
                          trait=nothing, seed=nothing, nsim=nothing, ndraws=nothing,
                          condition_on_RE::Bool=true, group=nothing, stat=:mean,
                          max_count=nothing)
    kind = Symbol(type)
    kind in (:rq_qq, :rootogram, :stat_grouped, :dens_overlay) ||
        throw(ArgumentError("Use type = :rq_qq, :rootogram, :stat_grouped or :dens_overlay."))
    residual_kind = Symbol(residual_type)
    residual_kind in (:randomized_quantile, :simulation_rank) ||
        throw(ArgumentError("Use residual_type = :randomized_quantile or :simulation_rank."))
    statistic = Symbol(stat)
    statistic in (:mean, :median, :zero_fraction) ||
        throw(ArgumentError("Use stat = :mean, :median or :zero_fraction."))
    draws = _diagnostic_draw_count(nsim, ndraws)
    kind === :rootogram && throw(ArgumentError("A rootogram requires fitted count responses."))

    _, selector = _gaussian_rq_options(:normal, seed, response, trait)
    labels = fit.response_labels
    ids = mod1.(fit.row_order, length(labels))
    selected = _diagnostic_response_ids(selector, labels)
    rows = findall(in(selected), ids)
    isempty(rows) && throw(ArgumentError("No rows matched the requested response filter."))
    if kind === :rq_qq
        report = residuals(fit; type=residual_kind, response=selector, seed,
                           nsim=draws, condition_on_RE)
        return _diagnostic_qq(report; by_family=true)
    end

    ids = ids[rows]
    n = length(rows)
    observed = vec(fit.y)[fit.row_order[rows]]
    metadata = (; var".row"=rows, trait=labels[ids], trait_id=ids,
                  family_id=zeros(Int, n), family=fill("gaussian", n),
                  link_id=zeros(Int, n), observed)
    simulation = simulate(fit; nsim=draws, seed, condition_on_RE)[rows, :]
    kind === :stat_grouped && return _isdm_grouped_plot(fit, metadata, simulation, group, statistic)
    return _isdm_density_plot(fit, metadata, simulation)
end
