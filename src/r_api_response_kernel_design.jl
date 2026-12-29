# Keep input row order for public outputs. The likelihood projects observed
# data within each response, independently of the input order.
function _response_kernel_frame(lhs, data, unit, response, group)
    cols = Tables.columntable(data)
    if lhs isa Symbol
        response_key = _long_column_selector(response, nothing,
            haskey(cols, :response) ? :response : group, :response, :species)
        unit_key = _long_column_selector(unit, nothing,
            haskey(cols, :unit) ? :unit : :site, :unit, :site)
        group === response_key ||
            throw(ArgumentError("the bar must group by the selected response column"))
        for name in (lhs, response_key, unit_key)
            haskey(cols, name) || throw(ArgumentError("column `$name` is absent"))
        end
        groups, units, values = cols[response_key], cols[unit_key], cols[lhs]
        all(!ismissing, groups) && all(!ismissing, units) ||
            throw(ArgumentError("response and unit labels must be nonmissing"))
        all(y -> ismissing(y) || (y isa Real && isfinite(y)), values) ||
            throw(ArgumentError("use finite measurements or missing"))
        levels = sort(unique(groups))
        labels = string.(levels)
        allunique(labels) || throw(ArgumentError("response labels must have distinct names"))
        p, n = length(labels), length(unique(units))
        n >= 2 && p >= 2 || throw(ArgumentError("use at least two responses and two units"))
        allunique(zip(groups, units)) || throw(ArgumentError("duplicate response and unit pair"))
        frame = merge(map(collect, cols), NamedTuple{(response_key,)}((string.(groups),)))
        return labels, frame, lhs, false
    end
    response === nothing ||
        throw(ArgumentError("use responses(...) to select measurement columns in wide data"))
    group in (:response, :trait) ||
        throw(ArgumentError("the wide coefficient bar must group by response"))
    parsed, _, _, _ = _wide_latent_terms(Expr(:call, :~, lhs, 1), Normal())
    response_names = [column.label for column in parsed]
    unit_key = unit === nothing && haskey(cols, :unit) ? :unit : unit
    values, units = _wide_response_columns(cols, response_names, nothing, unit_key; allow_missing = true)
    haskey(cols, group) &&
        throw(ArgumentError("the wide table cannot already contain its generated `$group` column"))
    labels = string.(response_names)
    keys_used = filter(key -> !(key in response_names), keys(cols))
    aligned = NamedTuple{keys_used}(Tuple(repeat(cols[key]; inner = length(labels)) for key in keys_used))
    measured = haskey(aligned, :value) ? Symbol(".y_wide_") : :value
    haskey(aligned, measured) && throw(ArgumentError("the wide table already contains `$measured`"))
    stack = vec(permutedims(hcat(values...)))
    frame = merge(aligned, NamedTuple{(group, measured)}((repeat(labels, length(units)), stack)))
    return labels, frame, measured, true
end

function _response_kernel_metadata(frame, column_data, group, labels)
    column_data === nothing && return frame, ()
    metadata = Tables.columntable(column_data)
    haskey(metadata, group) || throw(ArgumentError("column_data requires the key column `$group`"))
    keys_used = filter(!=(group), keys(metadata))
    duplicate_names = intersect(keys_used, keys(frame))
    isempty(duplicate_names) ||
        throw(ArgumentError("column_data repeats table columns: $(join(duplicate_names, ", "))"))
    ids = metadata[group]
    all(id -> !ismissing(id) && !isempty(string(id)), ids) ||
        throw(ArgumentError("column_data response keys must be nonempty and nonmissing"))
    key_strings = string.(ids)
    length(key_strings) == length(labels) && Set(key_strings) == Set(labels) ||
        throw(ArgumentError("column_data must contain exactly one row per response"))
    lookup = Dict(id => i for (i, id) in enumerate(key_strings))
    order = [lookup[label] for label in frame[group]]
    added = NamedTuple{keys_used}(Tuple(metadata[key][order] for key in keys_used))
    return merge(frame, added), keys_used
end

function _response_kernel_symbols(term)
    term isa Symbol && return Symbol[term]
    if Meta.isexpr(term, :call, 3) && first(term.args) in (:&, :(:))
        return [_response_kernel_symbols(term.args[2]); _response_kernel_symbols(term.args[3])]
    end
    throw(ArgumentError("use fixed column names or interactions with : or &"))
end

function _response_kernel_design(fixed, frame, metadata, group, wide; contrasts)
    controls = filter(term -> term == 0 || term == 1, fixed)
    length(controls) <= 1 || throw(ArgumentError("use one fixed intercept control"))
    has_intercept = isempty(controls) || only(controls) == 1
    terms = filter(term -> !(term in controls), fixed)
    if wide && has_intercept
        pushfirst!(terms, group)
        has_intercept = false
    end
    main_effects = filter(term -> term isa Symbol, terms)
    allunique(main_effects) || throw(ArgumentError("fixed predictors must be distinct"))
    priority = Dict{Symbol,Int}(key => i for (i, key) in enumerate(main_effects))
    wide && (priority[group] = 0)
    converted = map(terms) do term
        shared = Meta.isexpr(term, :call, 2) && first(term.args) === :shared
        keys_used = _response_kernel_symbols(shared ? term.args[2] : term)
        if shared && (group in keys_used || !isempty(intersect(keys_used, metadata)))
            throw(ArgumentError("shared(...) accepts unit-level predictors, not response metadata"))
        end
        if wide && !shared && !(group in keys_used) && isempty(intersect(keys_used, metadata))
            pushfirst!(keys_used, group)
        end
        sort!(keys_used; by = key -> get(priority, key, typemax(Int)), alg = Base.Sort.MergeSort)
        allunique(keys_used) || throw(ArgumentError("a fixed interaction cannot repeat a column"))
        for key in keys_used
            haskey(frame, key) || throw(ArgumentError("fixed predictor `$key` is absent"))
            all(v -> !ismissing(v) && !(v isa Real && !isfinite(v)), frame[key]) ||
                throw(ArgumentError("fixed predictor `$key` must be complete and finite"))
        end
        return reduce(&, StatsModels.Term.(keys_used))
    end
    if isempty(converted) && !has_intercept
        return zeros(length(frame[group]), 0), String[], nothing
    end
    rhs = foldl(+, converted; init = StatsModels.ConstantTerm(Int(has_intercept)))
    formula = StatsModels.FormulaTerm(StatsModels.ConstantTerm(0), rhs)
    cols = _widen_narrow_integer_columns(frame)
    schema = StatsModels.schema(formula, cols, contrasts)
    applied = StatsModels.apply_schema(formula, schema, StatsModels.StatisticalModel)
    X = Matrix{Float64}(StatsModels.modelmatrix(applied.rhs, cols))
    names = _response_kernel_coefnames(applied.rhs)
    return X, names, applied.rhs
end

_response_kernel_coefnames(term::StatsModels.MatrixTerm) =
    reduce(vcat, _response_kernel_coefnames.(term.terms); init = String[])
_response_kernel_coefnames(term::StatsModels.InteractionTerm) =
    vec([join(names, ":") for names in Iterators.product(_response_kernel_coefnames.(term.terms)...)])
_response_kernel_coefnames(term::StatsModels.CategoricalTerm) =
    [string(term.sym, name) for name in term.contrasts.coefnames]
function _response_kernel_coefnames(term)
    names = StatsModels.coefnames(term)
    return names isa AbstractString ? [String(names)] : string.(names)
end

function _response_kernel_basis(term, frame)
    cols = map(term.predictors) do name
        key = Symbol(name)
        haskey(frame, key) || throw(ArgumentError("coefficient predictor `$key` is absent"))
        raw = frame[key]
        all(x -> x isa Real && !(x isa Bool) && isfinite(x), raw) ||
            throw(ArgumentError("coefficient predictor `$key` must be finite and numeric"))
        return Float64.(raw)
    end
    n = length(frame[Symbol(term.group)])
    return hcat((term.intercept ? ones(n, 1) : zeros(n, 0)), cols...)
end

function _response_kernel_model_frame(frame, measured, fixed, metadata, group, wide, observed)
    columns = Symbol[measured]
    for term in fixed
        (term == 0 || term == 1) && continue
        shared = Meta.isexpr(term, :call, 2) && first(term.args) === :shared
        keys_used = _response_kernel_symbols(shared ? term.args[2] : term)
        wide && !shared && isempty(intersect(keys_used, metadata)) && push!(columns, group)
        append!(columns, keys_used)
    end
    wide && !(0 in fixed) && push!(columns, group)
    keys_used = Tuple(unique(columns))
    return NamedTuple{keys_used}(Tuple(frame[name][observed] for name in keys_used))
end
