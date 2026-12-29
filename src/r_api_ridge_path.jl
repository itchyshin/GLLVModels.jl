function _ridge_long_grid(formula, columns, unit_key, response, trait)
    _, value, rhs = formula.args
    fallback = hasproperty(columns, :response) ? :response : :trait
    label = _long_column_selector(response, trait, fallback, :response, :trait)
    terms = _flatten_plus(rhs)
    islatent(term) = Meta.isexpr(term, :call) && first(term.args) === :latent
    latent = filter(islatent, terms)
    fixed = filter(!islatent, terms)
    length(latent) == 1 && length(fixed) == 2 && 0 in fixed && label in fixed ||
        throw(ArgumentError("Use 0 + response and one latent term in a long ridge formula."))
    options = _quoted_kernel_options(only(latent), (:formula, :d, :unique))
    bar = get(options, :formula, nothing)
    Meta.isexpr(bar, :call, 3) && first(bar.args) === :| &&
        bar.args[2] == Expr(:call, :+, 0, label) && bar.args[3] === unit_key ||
        throw(ArgumentError("Use latent(0 + response | unit, ..., unique = false) on the selected columns."))

    Y, sorted_labels, _, _ = _gaussian_unit_covariance_long(columns, value, label, unit_key, :ridge_path)
    observed = Set(sorted_labels)
    labels = filter(in(observed), string.(StatsModels.levels(columns[label])))
    length(labels) == length(sorted_labels) && allunique(labels) ||
        throw(ArgumentError("Each fitted response requires a distinct label."))
    order = Dict(name => i for (i, name) in enumerate(sorted_labels))
    normalized = Expr(:call, :latent, Expr(:call, :|, 1, unit_key))
    for key in (:d, :unique)
        haskey(options, key) && push!(normalized.args, Expr(:kw, key, options[key]))
    end
    wide = Expr(:call, :~, Expr(:call, :responses, Symbol.(labels)...),
                Expr(:call, :+, 1, normalized))
    _, _, rank, unique_variance = _wide_latent_terms(wide, Normal())
    return Y[[order[name] for name in labels], :], labels, rank, unique_variance
end

"""
    ridge_path(formula::Expr, data; family=Normal(), tau=[0.5, 1, 2, 4, 8, Inf],
               unit=nothing, response=nothing, trait=nothing, weights=nothing,
               missing=miss_control(), fit_kw...)

Sweep loading-ridge scales on a complete Gaussian formula with a separate
intercept for each response and a unit-level latent term with
`unique = false`. Supply wide data using `responses(...)`, or use
`0 + response` and `latent(0 + response | unit, ..., unique = false)`
in a long formula. The long label column is selected by `response`;
`trait` is a compatibility spelling.

Each scale fits independently. Positive `Inf` requests the ML fit.
`logLik_at_map` reports the unpenalized likelihood at the fitted point.
The sweep retains repeated scales in ascending order. Complete grids
with unit weights or without supplied weights are supported. Pass native
optimizer controls such as `iterations` and `g_tol` as keywords.
"""
function ridge_path(formula::Expr, data; family=Normal(),
        tau=[0.5, 1, 2, 4, 8, Inf], unit=nothing, response=nothing, trait=nothing,
        weights=nothing, missing=miss_control(), fit_kw...)
    scales = tau isa Real ? (tau,) : tau
    scales isa Union{AbstractVector,Tuple} &&
        all(t -> t isa Real && !(t isa Bool), scales) ||
        throw(ArgumentError("tau must contain positive numbers or Inf."))
    scales = _validate_ridge_tau(Float64.(collect(scales)))
    family isa Normal || throw(ArgumentError("Formula ridge paths require a Gaussian family."))
    missing isa MissControl && missing.response in ("drop", "include") &&
        missing.predictor == "fail" && missing.engine == "laplace" ||
        throw(ArgumentError("Use a complete Gaussian response grid and the drop or include missing policy."))
    all(key -> key in (:iterations, :optimizer, :g_tol, :x_tol, :f_tol), keys(fit_kw)) ||
        throw(ArgumentError("Use the formula to specify the model and pass only native optimizer controls."))
    Meta.isexpr(formula, :call, 3) && first(formula.args) === :~ ||
        throw(ArgumentError("Supply a quoted ridge formula."))

    columns = Tables.columntable(data)
    unit isa Union{Nothing,Symbol,AbstractString} ||
        throw(ArgumentError("unit must name a column."))
    response isa Union{Nothing,Symbol,AbstractString} &&
        trait isa Union{Nothing,Symbol,AbstractString} ||
        throw(ArgumentError("response and trait must name columns."))
    unit_key = unit === nothing ? (hasproperty(columns, :unit) ? :unit : :site) : Symbol(unit)
    Y, labels, rank, unique_variance = if formula.args[2] isa Symbol
        _ridge_long_grid(formula, columns, unit_key, response, trait === nothing ? nothing : Symbol(trait))
    else
        response === nothing && trait === nothing ||
            throw(ArgumentError("Use responses(...) to select the wide measurement columns."))
        specs, group, rank, unique_variance = _wide_latent_terms(formula, family)
        columns_requested = [spec.label for spec in specs]
        outcomes, _ = _wide_response_columns(columns, columns_requested, group, unit_key)
        _wide_gaussian_responses(outcomes), string.(columns_requested), rank, unique_variance
    end
    1 <= rank < size(Y, 1) && !unique_variance && size(Y, 2) >= 2 ||
        throw(ArgumentError("Formula ridge paths require at least two units and a positive latent rank with unique = false."))
    if weights isa Union{AbstractString,Symbol}
        key = Symbol(weights)
        hasproperty(columns, key) || throw(ArgumentError("The weights column `$key` was not found."))
        weights = columns[key]
    end
    weights === nothing || (weights isa AbstractVector && length(weights) == length(first(columns)) &&
        all(w -> w isa Real && !(w isa Bool) && isone(w), weights)) ||
        throw(ArgumentError("Formula ridge paths require one unit weight per input row."))

    # Common covariance across complete units makes the GLS intercept
    # for each response its sample mean, independently of the penalty.
    centered = Y .- mean(Y; dims=2)
    return ridge_path(centered; K=rank, tau=scales, trait_names=labels, fit_kw...)
end

ridge_path(formula::Expr, data, family; kwargs...) = ridge_path(formula, data; family, kwargs...)
