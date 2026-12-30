# Formula and reporting surfaces for the ordinary diagonal Gaussian slope fit.
# R reference: slope-sd-ci.R at 217a2e6b3408e050da44018af4387ef4a8a3dc96.

struct _FormulaPerTraitSlopeFit
    fit::PerTraitRandomSlopeFit
    se::Bool
end

StatsAPI.loglikelihood(fit::_FormulaPerTraitSlopeFit) = fit.fit.loglik
StatsAPI.nobs(fit::_FormulaPerTraitSlopeFit) = length(fit.fit.Y)
Base.show(io::IO, fit::_FormulaPerTraitSlopeFit) = show(io, fit.fit)

function _quoted_per_trait_slope_terms(formula)
    Meta.isexpr(formula, :call, 3) && first(formula.args) === :~ || return nothing
    rhs = _flatten_plus(formula.args[3])
    terms = filter(rhs) do term
        Meta.isexpr(term, :call, 2) && first(term.args) in (:indep, :unique) || return false
        bar = term.args[2]
        Meta.isexpr(bar, :call, 3) && first(bar.args) === :| || return false
        basis = _flatten_plus(bar.args[2])
        return (length(basis) == 2 && first(basis) === 1 && last(basis) isa Symbol) ||
               (length(basis) == 3 && first(basis) === 0 && basis[2] isa Symbol &&
                _per_trait_slope_interaction(last(basis), basis[2]) !== nothing)
    end
    isempty(terms) && return nothing
    length(terms) == 1 || throw(ArgumentError("Use one diagonal random-slope term."))
    bar = only(terms).args[2]
    group = last(bar.args)
    group isa Symbol || throw(ArgumentError("Name a grouping column on the right of the unique bar."))
    return (; lhs=formula.args[2], group, random=_flatten_plus(bar.args[2]),
            fixed=filter(!=(only(terms)), rhs))
end

function _per_trait_slope_interaction(expr, response)
    Meta.isexpr(expr, :call, 3) && first(expr.args) in (:(:), :&) || return nothing
    left, right = expr.args[2:3]
    basis = _flatten_plus(left)
    if left === response || (length(basis) == 2 && first(basis) === 0 && last(basis) === response)
        return right isa Symbol ? right : nothing
    end
    return nothing
end

function _per_trait_slope_design_terms(spec, response)
    random = spec.random
    slope = if length(random) == 2 && first(random) === 1 && last(random) isa Symbol
        last(random)
    elseif response !== nothing && length(random) == 3 && first(random) === 0 && random[2] === response
        _per_trait_slope_interaction(last(random), response)
    else
        nothing
    end
    slope === nothing && throw(ArgumentError("Use indep(1 + x | unit) for a diagonal slope."))
    expected = response === nothing ? (1,) : (0, response)
    fixed = spec.fixed
    length(fixed) >= length(expected) && Tuple(fixed[1:length(expected)]) == expected ||
        throw(ArgumentError("Use a fixed intercept for each response in the diagonal-slope formula."))
    predictors = map(fixed[(length(expected) + 1):end]) do expr
        predictor = response === nothing ? expr : _per_trait_slope_interaction(expr, response)
        predictor isa Symbol || throw(ArgumentError("Use numeric predictor columns with one coefficient per response."))
        return predictor
    end
    allunique(predictors) || throw(ArgumentError("Fixed predictor names must be distinct."))
    return slope, Symbol[predictors...]
end

function _per_trait_slope_column(cols, key)
    hasproperty(cols, key) || throw(ArgumentError("The diagonal-slope table needs a $key column."))
    values = getproperty(cols, key)
    any(ismissing, values) && throw(ArgumentError("Column $key must not contain missing values."))
    return values
end

function _per_trait_slope_numbers(cols, key)
    values = _per_trait_slope_column(cols, key)
    all(x -> x isa Real && !(x isa Bool) && isfinite(x), values) ||
        throw(ArgumentError("Column $key must contain finite numeric values."))
    return Float64.(values)
end

function _per_trait_slope_wide(cols, lhs, n)
    Meta.isexpr(lhs, :call) && first(lhs.args) in (:responses, :traits) ||
        throw(ArgumentError("Use responses(a, b, ...) to name the wide response columns."))
    names = lhs.args[2:end]
    length(names) >= 2 && all(x -> x isa Symbol, names) && allunique(names) ||
        throw(ArgumentError("Supply at least two distinct response names."))
    measured = [_per_trait_slope_numbers(cols, key) for key in names]
    return permutedims(hcat(measured...)), 1:n, String.(names)
end

function _per_trait_slope_long(cols, lhs, response, grouping, slope, design, unit_obs)
    lhs isa Symbol || throw(ArgumentError("Name the measured response on the left of the formula."))
    labels = string.(_per_trait_slope_column(cols, response))
    names = sort!(unique(labels))
    length(names) >= 2 || throw(ArgumentError("The long diagonal-slope fit needs at least two responses."))
    values = _per_trait_slope_numbers(cols, lhs)
    records = unit_obs === nothing ? nothing : _per_trait_slope_column(cols, Symbol(unit_obs))
    group_codes, _ = _code_grouping(grouping)
    rowkey(i) = (group_codes[i], records === nothing ? () : (records[i],),
                 slope[i], ntuple(j -> design[i, j], size(design, 2)))
    positions = [sort!(findall(==(name), labels); by=rowkey) for name in names]
    index = first(positions)
    records === nothing || allunique(zip(grouping[index], records[index])) ||
        throw(ArgumentError("Observation labels must be unique within each unit and response."))
    reference = rowkey.(index)
    all(indices -> rowkey.(indices) == reference, positions) ||
        throw(ArgumentError("Each response must use the same grouped observation and predictor design."))
    return permutedims(hcat((values[indices] for indices in positions)...)), index, names
end

function _fit_quoted_per_trait_slope(spec, data; unit, response, trait=nothing, unit_obs=nothing,
                                      se=true, iterations=500, g_tol=1e-6)
    unit === nothing || Symbol(unit) === spec.group ||
        throw(ArgumentError("The unit selector must match the unique grouping column."))
    se isa Bool || throw(ArgumentError("se must be true or false."))
    wide = Meta.isexpr(spec.lhs, :call) && first(spec.lhs.args) in (:responses, :traits)
    wide && (response !== nothing || trait !== nothing) &&
        throw(ArgumentError("Select wide responses in the formula, without a response keyword."))
    wide && unit_obs !== nothing && throw(ArgumentError("Each wide row is already one observation. Omit unit_obs."))
    response_key = wide ? nothing : _long_column_selector(response,
        trait === nothing ? nothing : Symbol(trait), :response, :response, :trait)
    slope_key, predictor_keys = _per_trait_slope_design_terms(spec, response_key)
    cols = Tables.columntable(data)
    grouping = _per_trait_slope_column(cols, spec.group)
    isempty(grouping) && throw(ArgumentError("The diagonal-slope table must contain data."))
    slope = _per_trait_slope_numbers(cols, slope_key)
    X = isempty(predictor_keys) ? zeros(length(slope), 0) :
        hcat((_per_trait_slope_numbers(cols, key) for key in predictor_keys)...)
    Y, index, names = if wide
        _per_trait_slope_wide(cols, spec.lhs, length(grouping))
    else
        _per_trait_slope_long(cols, spec.lhs, response_key, grouping, slope, X, unit_obs)
    end
    model = fit_per_trait_random_slope_gaussian(Y, grouping[index],
        hcat(ones(length(index)), slope[index]); X=X[index, :], terms=["intercept", String(slope_key)],
        trait_names=names, iterations, g_tol)
    return _FormulaPerTraitSlopeFit(model, se)
end

struct _SlopeSDReport{T<:NamedTuple} <: AbstractVector{T}
    rows::Vector{T}
    calibrated::Bool
    level::Float64
    rr_B_slope_present::Bool
end

Base.size(report::_SlopeSDReport) = size(report.rows)
Base.IndexStyle(::Type{<:_SlopeSDReport}) = IndexLinear()
Base.getindex(report::_SlopeSDReport, i::Int) = report.rows[i]
Tables.istable(::Type{<:_SlopeSDReport}) = true
Tables.rowaccess(::Type{<:_SlopeSDReport}) = true
Tables.rows(report::_SlopeSDReport) = report.rows

function Base.show(io::IO, report::_SlopeSDReport)
    if first(report).scale == "variance"
        println(io, "Wald (log-scale) intervals on augmented random-slope")
        println(io, "variances (`total_sd` stays on the SD scale). These are")
        println(io, "recovery-only, UNCALIBRATED intervals --")
    else
        println(io, "Wald (log-SD-scale) intervals on augmented random-slope standard")
        println(io, "deviations. These are recovery-only, UNCALIBRATED intervals --")
    end
    println(io, "repeated-sampling coverage has not been measured for this estimand,")
    println(io, "for any family. Consult the package's current limitations for")
    println(io, "the applicable validation boundary.")
    show(io, _ReportableCovarianceTable(report.rows))
end

Base.show(io::IO, ::MIME"text/plain", report::_SlopeSDReport) = show(io, report)

"""
    slope_sd_ci(fit::_FormulaPerTraitSlopeFit; level = 0.95, scale = :sd)

Report uncalibrated Wald intervals for the diagonal Gaussian slopes from
`gllvm`. One row per response, with bounds on the SD or variance scale.
`total_sd` always reports the slope SD. The report is a table and can be
displayed with `show` or `display`. The fit must have been requested with
`se = true` (the default).
"""
function slope_sd_ci(fit::_FormulaPerTraitSlopeFit; level::Real=0.95, scale=:sd)
    fit.se || throw(ArgumentError("Refit with se = true to report slope intervals."))
    !(level isa Bool) && isfinite(level) && 0 < level < 1 ||
        throw(ArgumentError("slope_sd_ci: level must be a finite number in (0, 1)."))
    selected = _sigma_choice(scale, "scale", ("sd", "variance"))
    raw = slope_sd_ci(fit.fit; level, scale=:log)[2:2:end]
    sds = exp.([row.estimate for row in raw])
    power = selected == "sd" ? 1 : 2
    rows = map(eachindex(raw)) do i
        row = raw[i]
        sd = sds[i]
        others = maximum((sds[j] for j in eachindex(sds) if j != i && isfinite(sds[j])); init=0.0)
        status = if !row.pd_hessian
            "no_pd_hessian"
        elseif !isfinite(row.estimate) || !isfinite(row.se_transformed)
            "se_nonfinite"
        elseif row.se_transformed > 10
            "se_blowup"
        elseif others > 0 && sd / others <= 0.01
            "near_zero_relative"
        else
            "ok"
        end
        lower = status == "ok" ? exp(power * row.lower) : NaN
        upper = status == "ok" ? exp(power * row.upper) : NaN
        return (; row.trait, row.term, estimate=sd^power, lower, upper, component="total",
                 total_sd=sd, total_lower=lower, total_upper=upper, total_status=status,
                 theta=row.estimate, se_theta=row.se_transformed, method="wald_log_scale",
                 interval_status="wald_uncalibrated", status, scale=selected)
    end
    return _SlopeSDReport(rows, false, Float64(level), false)
end
