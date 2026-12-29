function _twolevel_fresh_positions(levels, requested)
    exact = Dict(key => i for (i,key) in pairs(levels))
    text = Dict{String,Int}()
    for (i,key) in pairs(levels)
        label = _known_scale_dep_unit_key(key)
        text[label] = haskey(text,label) ? 0 : i
    end
    return map(requested) do key
        ismissing(key) && return 0
        index = get(exact,key,0)
        !iszero(index) && return index
        label = _known_scale_dep_unit_key(key)
        index = get(text,label,-1)
        iszero(index) && throw(ArgumentError("newdata has an ambiguous textual grouping label."))
        return index
    end
end

function _twolevel_predict_fresh(fit, frame, fixed, r_rule)
    selectors = (fit.response_key, :response, :trait)
    selector = findfirst(key -> haskey(frame,key), selectors)
    selector === nothing && throw(ArgumentError("newdata must contain the response label column."))
    lookup = Dict(label => i for (i,label) in enumerate(fit.response_names))
    ids = [get(lookup,string(label),0) for label in frame[selectors[selector]]]
    all(!iszero, ids) || throw(ArgumentError("newdata contains an unknown response label."))
    values = fit.means[ids]
    fixed && !r_rule && return values
    if haskey(frame,fit.record_key)
        # One input row identifies a record's fitted column and original parent.
        row_by_record = Dict(key => i for (i,key) in pairs(fit.frame[fit.record_key]))
        record_levels = collect(keys(row_by_record))
        records = _twolevel_fresh_positions(record_levels,frame[fit.record_key])
        any(<(0), records) && throw(ArgumentError("newdata contains an unseen observation-record level."))
    else
        records = zeros(Int,length(ids))
    end
    fixed && return values
    haskey(frame,fit.unit_key) || throw(ArgumentError(
        "newdata must contain the unit column for conditional prediction. Use re_form = :zero for fixed means."))
    unit_levels = collect(keys(fit.between_modes))
    units = _twolevel_fresh_positions(unit_levels,frame[fit.unit_key])
    if !haskey(frame,fit.record_key)
        @warn "predict cannot re-add within-unit effects on newdata without its observation-record column."
    end
    p = length(fit.means)
    for (i,id) in pairs(ids)
        unit = units[i]
        effect = unit <= 0 ? 0.0 : fit.between_modes[unit_levels[unit]][id]
        record = records[i]
        if iszero(record)
            values[i] += effect
        else
            row = row_by_record[record_levels[record]]
            original_unit = fit.frame[fit.unit_key][row]
            cell = (cld(fit.cells[row],p)-1)*p + id
            values[i] = fit.conditional[cell] + (effect - fit.between_modes[original_unit][id])
        end
    end
    return values
end

function _twolevel_sim_order(values, declared, keyword)
    keys = _known_scale_dep_unit_key.(values)
    levels = if declared === nothing
        _known_scale_dep_unit_key.(sort!(unique(values)))
    else
        declared isa Union{Tuple,AbstractVector} && all(!ismissing,declared) ||
            throw(ArgumentError("$keyword must list fitted levels in factor order."))
        collect(_known_scale_dep_unit_key.(declared))
    end
    allunique(levels) && Set(levels) == Set(keys) ||
        throw(ArgumentError("$keyword must list each fitted level once."))
    positions = Dict(key => i for (i,key) in pairs(levels))
    return [positions[key] for key in keys], length(levels)
end

function _twolevel_sim_factor(loadings, requested)
    k = size(loadings, 2)
    if requested !== nothing
        requested isa Union{Tuple,AbstractVector} && length(requested) == k &&
            all(s -> s isa Real && !(s isa Bool) && abs(s) == 1, requested) ||
            throw(ArgumentError("Supply one +1 or -1 loading sign per fitted axis."))
    end
    factor = copy(loadings)
    for j in axes(factor,2)
        orientation = signbit(factor[j,j]) ? -1 : 1
        requested === nothing || (orientation *= requested[j])
        view(factor,:,j) .*= orientation
    end
    return factor
end

function _twolevel_marginal_simulate!(result, fit, normal, unit_levels, unit_obs_levels, loading_signs)
    p = length(fit.means)
    ids = mod1.(fit.cells, p)
    units, nunit = _twolevel_sim_order(fit.frame[fit.unit_key],unit_levels,:unit_levels)
    records, nrecord = _twolevel_sim_order(fit.frame[fit.record_key],unit_obs_levels,:unit_obs_levels)
    loading_signs isa NamedTuple &&
        all(key -> key in (:unit,:unit_obs), keys(loading_signs)) ||
        throw(ArgumentError("Supply loading_signs as a named tuple with unit or unit_obs axes."))
    core = fit.fit
    B = _twolevel_sim_factor(core.Λ_B,get(loading_signs,:unit,nothing))
    W = _twolevel_sim_factor(core.Λ_W,get(loading_signs,:unit_obs,nothing))
    sd_B = sqrt.(core.σ²_B)
    sd_W = sqrt.(core.σ²_W .- fit.observation_variance)
    sd = sqrt(fit.observation_variance)
    noise() = iszero(sd) ? 0.0 : sd * normal()
    normals(rows, columns) = [normal() for row in 1:rows, col in 1:columns]
    for j in axes(result,2)
        # R consumes complete component streams in this order for each draw.
        b = B * normals(size(B,2),nunit)
        b .+= sd_B .* normals(p,nunit)
        w = W * normals(size(W,2),nrecord)
        w .+= sd_W .* normals(p,nrecord)
        for i in eachindex(ids)
            id = ids[i]
            result[i,j] = ((fit.means[id] + b[id,units[i]]) + w[id,records[i]]) + noise()
        end
    end
    return result
end

"""
    simulate(fit::_FormulaTwoLevelFit, count = nothing; nsim = nothing, seed = nothing,
             newdata = nothing, condition_on_RE = false, rng = nothing,
             unit_levels = nothing, unit_obs_levels = nothing,
             loading_signs = nothing)

Return one column per Gaussian draw in input row order. Training draws
redraw both latent tiers by default. Set `condition_on_RE = true` to keep
the fitted effects, or supply fresh rows for draws around their predictions.

A supplied seed uses R's normal stream. For marginal training draws,
`unit_levels` and `unit_obs_levels` specify factor order when it differs
from sorted labels. Julia uses positive loading anchors. Supply
`loading_signs = (unit = [...], unit_obs = [...])` for a signed reference factor.

Supply the replicate count as `count` or `nsim`. Omitting both draws
one replicate.
Supply either `seed` for the R stream or a Julia `rng`.
"""
function simulate(fit::_FormulaTwoLevelFit, count=nothing;
                  nsim=nothing, seed=nothing, newdata=nothing, condition_on_RE=false,
                  rng=nothing, unit_levels=nothing, unit_obs_levels=nothing, loading_signs=nothing)
    count !== nothing && nsim !== nothing &&
        throw(ArgumentError("Supply the simulation count once, positionally or as nsim."))
    draws = something(nsim,count,1)
    draws isa Real && !(draws isa Bool) && isinteger(draws) && 1 <= draws <= typemax(Int) ||
        throw(ArgumentError("nsim must be a positive integer."))
    seed !== nothing && rng !== nothing && throw(ArgumentError("Supply either seed or rng."))
    rng === nothing || rng isa AbstractRNG ||
        throw(ArgumentError("rng must be a Julia random number generator."))
    rng = something(rng,default_rng())
    rseed = _coefficient_seed(seed)
    stream = rseed === nothing ? nothing : _RUniformStream(rseed)
    normal() = stream === nothing ? randn(rng) : _r_normal!(stream)
    if newdata === nothing && condition_on_RE !== true
        result = Matrix{Float64}(undef,nobs(fit),Int(draws))
        return _twolevel_marginal_simulate!(result,fit,normal,unit_levels,unit_obs_levels,
                                          something(loading_signs,NamedTuple()))
    end
    all(isnothing,(unit_levels,unit_obs_levels,loading_signs)) ||
        throw(ArgumentError("Level and loading options apply to marginal training draws."))
    means = predict(fit; newdata)
    sd = sqrt(fit.observation_variance)
    iszero(sd) && return repeat(means,1,Int(draws))
    return [mean + sd*normal() for mean in means, draw in 1:Int(draws)]
end

"""
    residuals(fit::_FormulaTwoLevelFit; type=:randomized_quantile, scale=:normal,
              response=nothing, trait=nothing, seed=nothing, nsim=nothing,
              ndraws=nothing, condition_on_RE=true, unit_levels=nothing,
              unit_obs_levels=nothing, loading_signs=nothing)

Report exact conditional Gaussian CDF residuals or simulation ranks.
`diagnostic_table(report)` returns fitted-row keys. The exact CDF requires
a positive known observation SD and warns that an observation-record
diagonal can absorb cell-level error. Use `type = :simulation_rank` with
`condition_on_RE = false` to check marginal draws. With a seed, the rank
stream starts at seed plus one after selecting the requested responses.
Use `unit_levels`, `unit_obs_levels` and `loading_signs` only for marginal
simulation ranks.
"""
function residuals(fit::_FormulaTwoLevelFit;
                   type=:randomized_quantile, scale=:normal, response=nothing, trait=nothing,
                   seed=nothing, nsim=nothing, ndraws=nothing, condition_on_RE=true,
                   unit_levels=nothing, unit_obs_levels=nothing, loading_signs=nothing)
    kind = _twolevel_residual_option(type,("randomized_quantile","simulation_rank"),"type")
    scale = _twolevel_residual_option(scale,("normal","uniform"),"scale")
    scale, selector = _gaussian_rq_options(scale,_coefficient_seed(seed),response,trait)
    ids = mod1.(fit.cells,length(fit.means))
    selected = if selector === nothing
        eachindex(ids)
    else
        keys = selector isa Union{AbstractString,Symbol,Real} || ismissing(selector) ?
            (selector,) : selector
        names = Set(string(key) for key in keys if !ismissing(key))
        findall(id -> fit.response_names[id] in names, ids)
    end
    isempty(selected) && throw(ArgumentError("No fitted rows matched the requested response names."))
    rows = collect(selected)
    y = fit.frame[fit.measured_key][rows]
    if kind == "randomized_quantile"
        fit.observation_variance > 0 || throw(ArgumentError(
            "Exact CDF residuals require positive known_sigma_eps. Use marginal simulation ranks for a combined-diagonal fit."))
        all(isnothing,(unit_levels,unit_obs_levels,loading_signs)) ||
            throw(ArgumentError("Level and loading options apply to marginal simulation ranks."))
        @warn "Exact conditional residuals are not informative when a diagonal random effect is indexed at the observed response-cell resolution. Use marginal simulation ranks to inspect fitted-model draws."
        z = (y .- fit.conditional[fit.cells[rows]]) ./ sqrt(fit.observation_variance)
        report = _gaussian_rq_report(fit,rows,fit.response_names,ids[rows],y,trues(length(rows)),z;scale,seed)
    else
        draws = _known_scale_dep_diagnostic_draw_count(nsim,ndraws)
        conditional = condition_on_RE === true
        rank_seed = seed === nothing ? nothing : _coefficient_seed(_coefficient_seed(seed)+1)
        sims = simulate(fit; nsim=draws,seed,condition_on_RE=conditional,
                        unit_levels,unit_obs_levels,loading_signs)
        report = _gaussian_rank_report(fit,rows,fit.response_names,ids[rows],y,sims;
                                       scale,seed,rank_seed,condition_on_RE=conditional)
    end
    keys = (fit.unit_key,fit.record_key)
    any(key -> haskey(report.rows,key),keys) &&
        throw(ArgumentError("A grouping key conflicts with a diagnostic output column."))
    key_columns = map(key -> fit.frame[key][rows], keys)
    return _DiagnosticResidualReport(merge(report.rows,NamedTuple{keys}(key_columns)),fit)
end

function _twolevel_residual_option(value, choices, name)
    value isa Union{AbstractString,Symbol} && !isempty(string(value)) ||
        throw(ArgumentError("Choose $name from $(join(choices, ", "))."))
    selected = findfirst(choice -> startswith(choice,string(value)),choices)
    selected === nothing && throw(ArgumentError("Choose $name from $(join(choices, ", "))."))
    return choices[selected]
end
