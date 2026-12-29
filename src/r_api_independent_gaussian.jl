_is_gaussian_unit_covariance_term(expr, kind) =
    Meta.isexpr(expr, :call) && !isempty(expr.args) &&
    (first(expr.args) === kind || (kind === :indep && first(expr.args) === :scalar))

function _has_gaussian_unit_covariance_formula(formula, kind)
    Meta.isexpr(formula, :call, 3) && first(formula.args) === :~ || return false
    return any(term -> _is_gaussian_unit_covariance_term(term, kind), _flatten_plus(formula.args[3]))
end

function _gaussian_unit_covariance_group(expr, response_key, kind)
    args = expr.args[2:end]
    keywords = Any[]
    if !isempty(args) && Meta.isexpr(first(args), :parameters)
        append!(keywords, popfirst!(args).args)
    end
    isempty(args) && throw(ArgumentError("$kind requires a grouping formula."))
    bar = popfirst!(args)
    Meta.isexpr(bar, :call, 3) && first(bar.args) === :| && last(bar.args) isa Symbol ||
        throw(ArgumentError("Use a grouping column on the right of the $kind bar."))
    left = bar.args[2]
    expected = response_key === nothing ? 1 : Expr(:call, :+, 0, response_key)
    left == expected ||
        throw(ArgumentError("Use 1 | unit for wide $kind or 0 + response | unit for long $kind."))
    marker = first(expr.args)
    marker === :scalar && response_key === nothing &&
        throw(ArgumentError("Use indep(1 | unit, common = true) for a shared variance in wide data."))
    spec = _build_source_term_spec(marker, last(bar.args),
                                   _structured_call_kwargs(vcat(keywords, args)))
    return spec.group, spec.common
end

function _gaussian_unit_covariance_long(columns, value_key, response_key, group, kind)
    for key in (value_key, response_key, group)
        haskey(columns, key) || throw(ArgumentError("Column `$key` was not found."))
    end
    values, responses, units = getproperty.(Ref(columns), (value_key, response_key, group))
    length(values) == length(responses) == length(units) ||
        throw(DimensionMismatch("The value, response and unit columns must have equal lengths."))
    isempty(values) && throw(ArgumentError("The Gaussian $kind formula needs measured responses."))
    if any(ismissing, responses) || any(ismissing, units)
        throw(ArgumentError("Response and unit labels must be measured."))
    end
    labels, levels = sort(unique(responses)), sort(unique(units))
    response_index = Dict(label => i for (i, label) in enumerate(labels))
    unit_index = Dict(level => j for (j, level) in enumerate(levels))
    Y = fill(NaN, length(labels), length(levels))
    order = kind === :dep ? Vector{Int}(undef, length(values)) : nothing
    grid = LinearIndices(Y)
    for i in eachindex(values)
        y = values[i]
        y isa Real && isfinite(Float64(y)) ||
            throw(ArgumentError("The Gaussian $kind formula needs finite, complete responses."))
        r, u = response_index[responses[i]], unit_index[units[i]]
        isnan(Y[r,u]) ||
            throw(ArgumentError("Supply exactly one measurement per response and unit."))
        Y[r,u] = Float64(y)
        order === nothing || (order[i] = grid[r,u])
    end
    all(isfinite, Y) ||
        throw(ArgumentError("Supply a measured value for every response and unit."))
    return Y, string.(labels), levels, order
end

function _gaussian_unit_covariance_grid(formula, data, kind; unit, response, trait)
    _, lhs, rhs = formula.args
    terms = _flatten_plus(rhs)
    covariance = filter(term -> _is_gaussian_unit_covariance_term(term, kind), terms)
    length(covariance) == 1 || throw(ArgumentError("Supply one $kind unit term."))
    fixed = filter(term -> !_is_gaussian_unit_covariance_term(term, kind), terms)
    columns = Tables.columntable(data)
    wide = Meta.isexpr(lhs, :call) && first(lhs.args) in (:responses, :traits)
    label_key = if wide
        response === nothing && trait === nothing ||
            throw(ArgumentError("Use responses(...) to select wide response columns."))
        (isempty(fixed) || fixed == [1]) ||
            throw(ArgumentError("Use one intercept per response in the wide $kind formula."))
        nothing
    else
        lhs isa Symbol || throw(ArgumentError("Use the measured value column on the left of the long formula."))
        key = _long_column_selector(response, isnothing(trait) ? nothing : Symbol(trait),
                                    haskey(columns, :response) ? :response : :trait, :response, :trait)
        length(fixed) == 2 && 0 in fixed && key in fixed ||
            throw(ArgumentError("Use 0 + response for the fixed terms in the long $kind formula."))
        key
    end
    group, common = _gaussian_unit_covariance_group(only(covariance), label_key, kind)
    isnothing(unit) || Symbol(unit) == group ||
        throw(ArgumentError("unit must name the $kind grouping column."))
    Y, labels, units, order = if wide
        names = lhs.args[2:end]
        length(names) >= 2 && all(x -> x isa Symbol, names) && allunique(names) && !(group in names) ||
            throw(ArgumentError("Supply at least two distinct response columns in responses(...)."))
        responses, units = _wide_response_columns(data, names, group, group)
        _wide_gaussian_responses(responses), string.(names), collect(units), nothing
    else
        _gaussian_unit_covariance_long(columns, lhs, label_key, group, kind)
    end
    size(Y, 1) >= 2 || throw(ArgumentError("The Gaussian $kind formula needs at least two responses."))
    size(Y, 2) >= 2 || throw(ArgumentError("The Gaussian $kind formula needs at least two units."))
    return Y, labels, units, group, common, label_key, order
end

function _fit_independent_gaussian_formula(formula, data; unit, response, trait)
    Y, labels, units, group, common = _gaussian_unit_covariance_grid(
        formula, data, :indep; unit, response, trait)
    residual_sd = max(1e-3 * std(vec(Y)), 1e-6)
    b = vec(mean(Y; dims = 2))
    centered = Y .- b
    sample_variances = vec(mean(abs2, centered; dims = 2))
    fitted_variances = common ? fill(mean(sample_variances), length(b)) : sample_variances
    eps² = abs2(residual_sd)
    unique_variances = max.(fitted_variances .- eps², 0.0)
    total = unique_variances .+ eps²
    all(v -> isfinite(v) && v > 0, total) ||
        throw(ArgumentError("Fitted Gaussian variances must be finite and positive."))
    loading = zeros(length(b), 0)
    loglik = -size(Y, 2) / 2 * (length(b) * log(2π) + sum(log, total) +
                               sum(sample_variances ./ total))
    fit = GaussianPerVarFit(b, loading, total, loglik, true, 0, unique_variances, residual_sd)
    return WideGaussianFit(fit, Y, nothing, labels, units, group, true, common)
end

function _wide_gaussian_cluster_terms(formula)
    _, lhs, rhs = formula.args
    Meta.isexpr(lhs, :call) && !isempty(lhs.args) && first(lhs.args) in (:responses, :traits) ||
        return nothing
    fixed = Any[]
    latent = Any[]
    clusters = Any[]
    for term in _flatten_plus(rhs)
        if _is_gaussian_unit_covariance_term(term, :latent)
            push!(latent, term)
        elseif Meta.isexpr(term, :call) && !isempty(term.args) && first(term.args) === :indep
            push!(clusters, term)
        else
            push!(fixed, term)
        end
    end
    fixed == [1] && length(latent) == 1 && length(clusters) in (1, 2) || return nothing
    return (; latent = only(latent), clusters)
end

function _fit_wide_gaussian_clusters(lhs, terms, data; unit, cluster = nothing, cluster2 = nothing)
    function column_selector(value, name)
        value isa Union{Symbol,AbstractString} ||
            throw(ArgumentError("$name must name a grouping column in the wide data."))
        return Symbol(value)
    end
    unit_key = column_selector(unit, :unit)
    cluster_key = column_selector(cluster, :cluster)
    second_key = length(terms.clusters) == 2 ? column_selector(cluster2, :cluster2) : nothing
    second_key === nothing && cluster2 !== nothing &&
        throw(ArgumentError("Supply a second indep(...) term to use cluster2."))
    cluster_keys = second_key === nothing ? [cluster_key] : [cluster_key, second_key]
    allunique([unit_key; cluster_keys]) ||
        throw(ArgumentError("Unit and cluster selectors must name distinct columns."))

    unit_formula = Expr(:call, :~, lhs, Expr(:call, :+, 1, terms.latent))
    specs, group, rank, with_unique = _wide_latent_terms(unit_formula, Normal())
    rank == 1 && !with_unique ||
        throw(ArgumentError("This wide Gaussian unit and cluster formula requires latent(..., d = 1, unique = false)."))
    names = Symbol[spec.success for spec in specs]
    all(key -> !(key in names), cluster_keys) ||
        throw(ArgumentError("A cluster column cannot also be a response column."))
    all(term -> Meta.isexpr(term, :call, 2), terms.clusters) ||
        throw(ArgumentError("Use indep(1 | column) without additional arguments for cluster terms."))
    formula_clusters = [first(_gaussian_unit_covariance_group(term, nothing, :indep))
                        for term in terms.clusters]
    sort(formula_clusters) == sort(cluster_keys) ||
        throw(ArgumentError("The cluster selectors must match the distinct indep(...) grouping columns."))

    cols = Tables.columntable(data)
    all(key -> haskey(cols, key), cluster_keys) ||
        throw(ArgumentError("The wide data is missing a selected cluster column."))
    responses, _ = _wide_response_columns(cols, names, group, unit_key)
    Y = _wide_gaussian_responses(responses)
    grouping = [GroupingTerm(:unit; mode = :latent, rank, unique = with_unique),
                GroupingTerm(:cluster; mode = :indep)]
    if second_key !== nothing
        push!(grouping, GroupingTerm(:cluster2; mode = :indep))
    end
    return gllvm(@formula(value ~ 1), Y, cols; grouping, unit = unit_key,
                 cluster = cluster_key, cluster2 = second_key)
end
