function _screen_fixed_term(expr)
    expr isa Symbol && return Term(expr)
    expr isa Integer && !(expr isa Bool) && expr in (-1, 0, 1) && return ConstantTerm(expr)
    if Meta.isexpr(expr, :call, 3)
        operator, left, right = expr.args
        operator in (:&, :(:)) && return _screen_fixed_term(left) & _screen_fixed_term(right)
        operator === :* && return _screen_fixed_term(left) * _screen_fixed_term(right)
    end
    throw(ArgumentError("Screen fixed terms must be column names, intercept controls or interactions."))
end

function _screen_formula_parts(formula)
    Meta.isexpr(formula, :call, 3) && first(formula.args) === :~ ||
        throw(ArgumentError("Pass a quoted screen formula of the form :(response_value ~ 1)."))
    _, lhs, rhs = formula.args
    fixed = Any[]
    groups = Symbol[]
    ranks = Float64[]
    for expr in _flatten_plus(rhs)
        if !(Meta.isexpr(expr, :call) && first(expr.args) === :latent)
            push!(fixed, _screen_fixed_term(expr))
            continue
        end
        args = expr.args[2:end]
        keywords = Any[]
        if !isempty(args) && Meta.isexpr(first(args), :parameters)
            append!(keywords, popfirst!(args).args)
        end
        isempty(args) && throw(ArgumentError("latent needs a grouping formula."))
        bar = popfirst!(args)
        Meta.isexpr(bar, :call, 3) && first(bar.args) === :| && last(bar.args) isa Symbol ||
            throw(ArgumentError("latent must use a grouping column on the right of |."))
        left = bar.args[2]
        (left === 1 || (Meta.isexpr(left, :call, 3) && left.args[1:2] == [:+, 0] && last(left.args) isa Symbol)) ||
            throw(ArgumentError("Use 1 or 0 + response on the left of the latent group bar."))
        options = _structured_call_kwargs(vcat(keywords, args))
        _reject_unknown_kwargs(options, (:d, :unique), :latent)
        _read_optional_flag(options, :unique, true)
        rank = get(options, :d, 1)
        rank isa Real && !(rank isa Bool) && isinteger(rank) && 1 <= rank < typemax(Int) ||
            throw(ArgumentError("The formula screen needs a fixed positive whole latent rank."))
        push!(ranks, Float64(rank))
        push!(groups, last(bar.args))
    end
    return lhs, isempty(fixed) ? ConstantTerm(1) : reduce(+, fixed), groups, ranks
end

function _screen_formula_column(columns, key)
    key isa Union{Symbol,AbstractString} ||
        throw(ArgumentError("A screen column must be specified by name."))
    name = Symbol(key)
    haskey(columns, name) || throw(ArgumentError("Screen column `$name` was not found."))
    return getproperty(columns, name)
end

function _screen_formula_design(rhs, columns, n, contrasts)
    if rhs isa ConstantTerm
        return rhs.n == 1 ? ones(n, 1) : zeros(n, 0), rhs.n == 1
    end
    fixed = FormulaTerm(ConstantTerm(0), rhs)
    columns = _widen_narrow_integer_columns(columns)
    for name in _extract_formula_symbols(rhs)
        _screen_formula_column(columns, name)
    end
    schema = StatsModels.schema(fixed, columns, contrasts)
    applied = StatsModels.apply_schema(fixed, schema, StatsModels.StatisticalModel)
    return Matrix{Float64}(StatsModels.modelmatrix(applied.rhs, columns)),
           !StatsModels.omitsintercept(rhs)
end

function _screen_formula_counts(spec, columns)
    y = _screen_formula_column(columns, spec.success)
    isnothing(spec.other) && return y, nothing
    other = _screen_formula_column(columns, spec.other)
    return y, spec.total ? other .- y : other
end

"""
    screen_gllvmTMB(formula, data; family, unit = nothing, response = nothing,
                   weights = nothing, missing = miss_control(), control = screen_control())

Screen a table before fitting. Use a quoted `responses(...)` formula for
wide data and a measured value formula with `response` for long data.
Fixed formulas support intercepts, columns and interactions. The screen
reports the formula's fixed-design rank and the rank of each `latent`
term. It does not fit a model.

For binomial data, use `cbind(successes, failures)` or a trial-weight
column. The formula screen drops missing responses. The established
matrix and vector calls are also available as `screen_gllvmtmb`.
"""
function screen_gllvmtmb(formula::Expr, data; family, unit = nothing, response = nothing,
                        trait = nothing, weights = nothing, missing = miss_control(),
                        control::ScreenControl = screen_control(), link = LogitLink(),
                        contrasts::AbstractDict = Dict{Symbol,Any}(),
                        known_groups = nothing, Xcoef_fixed = nothing)
    missing isa MissControl && missing.response == "drop" && missing.predictor == "fail" ||
        throw(ArgumentError("The formula screen uses miss_control(response = \"drop\", predictor = \"fail\")."))
    lhs, rhs, groups, latent_rank = _screen_formula_parts(formula)
    columns = Tables.columntable(data)
    for group in groups
        _screen_formula_column(columns, group)
    end
    default_unit = isempty(groups) ? (haskey(columns, :unit) ? :unit :
                                      haskey(columns, :site) ? :site : nothing) : first(groups)
    unit_key = something(unit, default_unit, Some(nothing))
    units = unit_key === nothing ? nothing : _screen_formula_column(columns, unit_key)
    units === nothing || !any(ismissing, units) ||
        throw(ArgumentError("Screen unit labels must be measured."))
    input_weights = weights isa Union{Symbol,AbstractString} ?
                    _screen_formula_column(columns, weights) : weights
    n = length(Tables.rows(columns))
    input_weights === nothing || (input_weights isa AbstractVector && length(input_weights) == n) ||
        throw(ArgumentError("Supply one trial weight per input row."))
    X, intercept = _screen_formula_design(rhs, columns, n, contrasts)
    options = (; family, link, unit = units, control, latent_rank, known_groups, Xcoef_fixed)
    if Meta.isexpr(lhs, :call) && first(lhs.args) in (:responses, :traits)
        specs = [_wide_response_term(arg, family) for arg in lhs.args[2:end]]
        !isempty(specs) || throw(ArgumentError("responses(...) must name at least one response."))
        labels = [spec.label for spec in specs]
        counts = [_screen_formula_counts(spec, columns) for spec in specs]
        paired = any(x -> x[2] !== nothing, counts)
        paired && any(x -> x[2] === nothing, counts) &&
            throw(ArgumentError("Supply cbind(successes, failures) for every response in a paired screen."))
        y = stack(first.(counts); dims = 1)
        failures = paired ? stack(last.(counts); dims = 1) : nothing
        trial_weights = input_weights === nothing ? nothing :
                        repeat(reshape(input_weights, 1, :), length(labels), 1)
        predictors = intercept ? view(X, :, 2:size(X, 2)) : X
        return screen_gllvmtmb(y; trait_names = labels, intercept, X = predictors,
                               weights = trial_weights, failure = failures, options...)
    end
    response_key = _long_column_selector(response, trait === nothing ? nothing : Symbol(trait),
                                         haskey(columns, :response) ? :response : :trait, :response, :trait)
    labels = _screen_formula_column(columns, response_key)
    any(ismissing, labels) && throw(ArgumentError("Screen response labels must be measured."))
    y, failures = _screen_formula_counts(_wide_response_term(lhs, family), columns)
    return screen_gllvmtmb(y, labels; intercept = false, X, weights = input_weights,
                           failure = failures, options...)
end
