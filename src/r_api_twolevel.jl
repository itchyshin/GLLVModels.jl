struct _FormulaTwoLevelFit{D,F,U}
    fit::TwoLevelFit
    formula::F
    frame::D
    response_names::Vector{String}
    unit_key::Symbol
    record_key::Symbol
    response_key::Symbol
    measured_key::Symbol
    cells::Vector{Int}
    means::Vector{Float64}
    conditional::Vector{Float64}
    between_modes::Dict{U,Vector{Float64}}
    observation_variance::Float64
end

_is_twolevel_latent(term) =
    Meta.isexpr(term, :call) && !isempty(term.args) && first(term.args) === :latent

function _is_quoted_twolevel(formula)
    Meta.isexpr(formula, :call, 3) && first(formula.args) === :~ ||
        return false
    return count(_is_twolevel_latent, _flatten_plus(formula.args[3])) == 2
end

function _twolevel_formula_terms(rhs, wide, response_key, p)
    fixed = Any[]
    ranks = Dict{Symbol,Int}()
    for term in _flatten_plus(rhs)
        if !_is_twolevel_latent(term)
            push!(fixed, term)
            continue
        end
        args = term.args[2:end]
        options = if !isempty(args) && Meta.isexpr(first(args), :parameters)
            popfirst!(args).args
        else
            ()
        end
        isempty(args) && throw(ArgumentError("A latent term must name a grouping column."))
        bar = popfirst!(args)
        Meta.isexpr(bar, :call, 3) && bar.args[1] === :| && bar.args[3] isa Symbol ||
            throw(ArgumentError("A latent term must use | with a grouping column."))
        lhs = _flatten_plus(bar.args[2])
        (wide ? lhs == [1] : length(lhs) == 2 && 0 in lhs && response_key in lhs) ||
            throw(ArgumentError("Use latent(1 | group) in wide data or latent(0 + response | group) in long data."))
        rank = 1
        seen = Set{Symbol}()
        for option in Iterators.flatten((options, args))
            Meta.isexpr(option, :kw, 2) && option.args[1] in (:d, :unique) ||
                throw(ArgumentError("Replicated Gaussian latent terms take d and unique."))
            key, value = option.args
            key in seen && throw(ArgumentError("A latent term repeats the $key argument."))
            push!(seen, key)
            if key === :d
                value isa Real && !(value isa Bool) && isinteger(value) && 1 <= value <= p ||
                    throw(ArgumentError("Each replicated Gaussian latent rank must be an integer from 1 to $p."))
                rank = Int(value)
            else
                value === true || throw(ArgumentError("Both replicated Gaussian tiers require unique = true."))
            end
        end
        _ledermann_pervar_k_admissible(p, rank) ||
            throw(ArgumentError("The replicated Gaussian rank and diagonal do not satisfy the Ledermann bound."))
        group = bar.args[3]
        haskey(ranks, group) && throw(ArgumentError("Use one latent term per grouping column."))
        ranks[group] = rank
    end
    (wide ? fixed == [1] : length(fixed) == 2 && 0 in fixed && response_key in fixed) ||
        throw(ArgumentError("The replicated Gaussian formula requires per-response intercepts."))
    return ranks
end

function _twolevel_formula_cells(frame, measured, unit_key, record_key, response_key, labels)
    haskey(frame, unit_key) || throw(ArgumentError("The unit column is absent."))
    all(!ismissing, frame[unit_key]) || throw(ArgumentError("Unit labels must be nonmissing."))
    values = frame[measured]
    all(v -> v isa Real && isfinite(v), values) ||
        throw(ArgumentError("The replicated Gaussian formula requires complete finite responses."))
    records = sort(unique(frame[record_key]))
    record_index = Dict(record => i for (i, record) in enumerate(records))
    response_index = Dict(label => i for (i, label) in enumerate(labels))
    p, n = length(labels), length(records)
    p*n == length(values) ||
        throw(ArgumentError("Supply every response exactly once per observation record."))
    Y = Matrix{Float64}(undef, p, n)
    cells = Vector{Int}(undef, length(values))
    unit_type = eltype(frame[unit_key])
    parents = Dict{Int,unit_type}()
    for row in eachindex(values)
        j = record_index[frame[record_key][row]]
        i = response_index[frame[response_key][row]]
        parent = frame[unit_key][row]
        isequal(get!(parents, j, parent), parent) ||
            throw(ArgumentError("Each observation record must belong to one unit."))
        Y[i,j] = values[row]
        cells[row] = LinearIndices(Y)[i,j]
    end
    allunique(cells) || throw(ArgumentError("Supply every response exactly once per observation record."))
    units = [parents[j] for j in eachindex(records)]
    codes, _ = _code_grouping(units)
    groups = [findall(==(code), codes) for code in 1:maximum(codes)]
    any(idx -> length(idx) > 1, groups) ||
        throw(ArgumentError("Replicate at least one unit to separate between- and within-unit covariance."))
    return Y, units, groups, cells
end

function _twolevel_formula_means(Y, units, groups, fit, observation_variance)
    p = size(Y, 1)
    information = zeros(p, p)
    score = zeros(p)
    B, V = fit.Σ_B, fit.Σ_W
    group_factors = Dict(m => cholesky(Symmetric(B + V/m)) for m in unique(length.(groups)))
    eye = Matrix{Float64}(I, p, p)
    for idx in groups
        factor = group_factors[length(idx)]
        information .+= factor \ eye
        score .+= factor \ vec(mean(view(Y,:,idx); dims=2))
    end
    means = cholesky(Symmetric(information)) \ score
    conditional = copy(Y)
    observation_factor = cholesky(Symmetric(V))
    between_modes = Dict{eltype(units),Vector{Float64}}()
    for idx in groups
        residuals = view(Y,:,idx) .- means
        between = B * (group_factors[length(idx)] \ vec(mean(residuals; dims=2)))
        between_modes[units[first(idx)]] = between
        # The conditional mean is y minus the posterior observation error.
        # At zero observation variance, the stored measurement is an exact tie.
        iszero(observation_variance) ||
            (conditional[:,idx] .-= observation_variance .* (observation_factor \ (residuals .- between)))
    end
    return means, conditional, between_modes
end

function _fit_quoted_twolevel(formula, data; unit, unit_obs, response, trait=nothing,
                              known_sigma_eps=nothing, REML=false, estimator=:ml,
                              integration=:laplace)
    Meta.isexpr(formula, :call, 3) && first(formula.args) === :~ ||
        throw(ArgumentError("Supply a quoted replicated Gaussian formula."))
    REML === false && estimator in (:ml, "ml") && integration in (:laplace, "laplace") ||
        throw(ArgumentError("The replicated Gaussian formula uses unpenalized Laplace ML."))
    unit = something(unit, :unit)
    unit isa Union{Symbol,AbstractString} && unit_obs isa Union{Symbol,AbstractString} ||
        throw(ArgumentError("Use unit and unit_obs to name the two grouping columns."))
    unit_key, record_key = Symbol(unit), Symbol(unit_obs)
    unit_key !== record_key || throw(ArgumentError("Use distinct unit and unit_obs columns."))
    _, lhs, rhs = formula.args
    frame, measured, response_key, _, wide = _known_sampling_frame(lhs,data,record_key,response,trait)
    allunique((unit_key, record_key, measured, response_key)) ||
        throw(ArgumentError("The grouping, response and value columns must be distinct."))
    labels = wide ? unique(frame[response_key]) : sort(unique(frame[response_key]))
    ranks = _twolevel_formula_terms(rhs,wide,response_key,length(labels))
    Set(keys(ranks)) == Set((unit_key,record_key)) ||
        throw(ArgumentError("Supply one latent term for unit and one for unit_obs."))
    sd = something(known_sigma_eps, 0.0)
    if known_sigma_eps !== nothing
        sd isa Real && !(sd isa Bool) && sd > 0 && 0 < Float64(sd)^2 < Inf ||
            throw(ArgumentError("Supply a finite positive known_sigma_eps for ordinary replicated latent tiers."))
    end
    observation_variance = Float64(sd)^2
    Y, units, groups, cells = _twolevel_formula_cells(frame,measured,unit_key,record_key,response_key,labels)
    K_B, K_W = ranks[unit_key], ranks[record_key]
    fit = fit_twolevel_gaussian(Y,units; K_B, K_W)
    if any(<(observation_variance), fit.σ²_W)
        fit = fit_twolevel_gaussian(Y,units; K_B, K_W, _within_variance_floor=observation_variance)
    end
    means, conditional, between_modes = _twolevel_formula_means(Y,units,groups,fit,observation_variance)
    return _FormulaTwoLevelFit(fit,deepcopy(formula),frame,labels,unit_key,record_key,
                               response_key,measured,cells,means,vec(conditional),between_modes,observation_variance)
end

modelframe(fit::_FormulaTwoLevelFit) = map(copy, fit.frame)
function modelmatrix(fit::_FormulaTwoLevelFit)
    p = length(fit.means)
    rows = mod1.(fit.cells, p)
    return Float64.(rows .== (1:p)')
end
function Base.show(io::IO, fit::_FormulaTwoLevelFit)
    print(io, "Replicated Gaussian gllvm (", nobs(fit), " measurements, ",
          fit.fit.nindiv, " units, log likelihood ", round(loglikelihood(fit); digits=4), ")")
end
Base.show(io::IO, ::MIME"text/plain", fit::_FormulaTwoLevelFit) = show(io, fit)

terms(fit::_FormulaTwoLevelFit) = deepcopy(fit.formula)
StatsAPI.coefnames(fit::_FormulaTwoLevelFit) = string.(fit.response_key, fit.response_names)
coef(fit::_FormulaTwoLevelFit) = _GaussianNamedVector(copy(fit.means), coefnames(fit))
fixef(fit::_FormulaTwoLevelFit) = coef(fit)
loglikelihood(fit::_FormulaTwoLevelFit) = fit.fit.loglik
nobs(fit::_FormulaTwoLevelFit) = length(fit.cells)
dof(fit::_FormulaTwoLevelFit) = 3 * length(fit.means) +
    rr_theta_len(size(fit.fit.Λ_B)...) + rr_theta_len(size(fit.fit.Λ_W)...)
dof_residual(fit::_FormulaTwoLevelFit) = nobs(fit) - dof(fit)
aic(fit::_FormulaTwoLevelFit) = -2loglikelihood(fit) + 2dof(fit)
bic(fit::_FormulaTwoLevelFit) = -2loglikelihood(fit) + log(nobs(fit))*dof(fit)

"""
    predict(fit::_FormulaTwoLevelFit, [newdata]; type=:link, re_form=:all, format=:native)

Return the fitted Gaussian conditional means in input order. Fresh rows
use fitted unit and observation-record effects where applicable. Use
`re_form = :zero` for response intercepts, including on fresh rows.
Use `format = :table` to carry unit, observation record and response keys.
For fixed-only fresh rows, `rule = :gllvmtmb` also validates any supplied
observation-record levels.
"""
function predict(fit::_FormulaTwoLevelFit, data=nothing; newdata=nothing,
                 type=:link, re_form=:all, format=:native, rule=:native)
    rule in (:native,:gllvmtmb) || throw(ArgumentError("Use rule = :native or :gllvmtmb."))
    _sigma_choice(type,"type",("link","response"))
    format in (:native,:table) || throw(ArgumentError("Use format = :native or :table."))
    data === nothing || newdata === nothing ||
        throw(ArgumentError("Supply newdata once, positionally or by keyword."))
    fixed = _response_predict_fixed_only(re_form)
    fresh = data === nothing ? newdata : data
    if fresh !== nothing
        frame = Tables.columntable(fresh)
        values = _twolevel_predict_fresh(fit, frame, fixed, rule === :gllvmtmb)
        format === :native && return values
        haskey(frame,:est) && throw(ArgumentError("newdata already contains the output column est."))
        return merge(map(collect,frame),(;est=values))
    end
    p = length(fit.means)
    values = fixed ? fit.means[mod1.(fit.cells,p)] : fit.conditional[fit.cells]
    format === :native && return values
    keys = (fit.unit_key,fit.record_key,fit.response_key)
    :est in keys && throw(ArgumentError("A prediction key cannot use the output name est."))
    columns = map(key -> copy(fit.frame[key]), keys)
    return merge(NamedTuple{keys}(columns),(;est=values))
end

fitted(fit::_FormulaTwoLevelFit; type=:response) = predict(fit; type)

"""
    extract_Sigma(fit::_FormulaTwoLevelFit; level=:unit, part=:total, include_observation=false)

Report between-unit (`:unit`) or within-unit (`:unit_obs`) covariance.
A supplied observation variance is separate from the within-unit covariance.
Use `include_observation = true` with `:unit_obs` to include it in the
total covariance or diagonal variance report.
"""
function extract_Sigma(fit::_FormulaTwoLevelFit; level=:unit, part=:total,
                       link_residual=:auto, include_observation::Bool=false)
    tier = _sigma_tier(level)
    tier in ("unit","unit_obs") || throw(ArgumentError("Use level = :unit or :unit_obs."))
    component = _sigma_choice(part,"part",("total","shared","unique","psi"))
    component == "psi" && (component = "unique")
    _sigma_choice(link_residual,"link_residual",("auto","none"))
    include_observation && (tier != "unit_obs" || component == "shared") &&
        throw(ArgumentError("Include observation variance in the within-unit total or unique part."))
    core = extract_Sigma(fit.fit; level=Symbol(tier), part=Symbol(component))
    labels = fit.response_names
    p = length(labels)
    shift = tier == "unit_obs" && !include_observation ? fit.observation_variance : 0.0
    meta = (; level=tier, part=component, note=String[])
    if component == "unique"
        return (; s=_GaussianNamedVector(core.s .- shift,copy(labels)),meta...)
    end
    Σ = component == "total" ? core.Sigma - shift*I : core.Sigma
    named = _GaussianNamedMatrix(Σ,copy(labels),Tuple(labels))
    component == "shared" && return (; Sigma=named,meta...)
    R = _GaussianNamedMatrix(_cov2cor(Σ),copy(labels),Tuple(labels))
    return (; Sigma=named,R,meta...)
end

include("r_api_twolevel_diagnostics.jl")
include("r_api_twolevel_scores.jl")
include("r_api_twolevel_variance.jl")
include("r_api_twolevel_ordiplot.jl")
