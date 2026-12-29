struct _GaussianImputedFit{F}
    fit::F
    variable::String
    level::String
    unit_ids::Vector{String}
    observed::BitVector
    std_error::Vector{Float64}
    uncertainty_status::String
end

StatsAPI.loglikelihood(fit::_GaussianImputedFit) = fit.fit.logLik

function _imputed_long_data(cols, value_key, response_key, unit_key, predictor)
    keys = (value_key, response_key, unit_key, predictor)
    allunique(keys) && all(key -> hasproperty(cols, key), keys) ||
        throw(ArgumentError("Measured value, response, unit and predictor must name distinct columns."))
    values, labels, groups, x = getproperty.(Ref(cols), keys)
    !any(ismissing, labels) && !any(ismissing, groups) ||
        throw(ArgumentError("Response and unit labels must be present on every row."))
    all(v -> ismissing(v) || (v isa Real && isfinite(Float64(v))), values) ||
        throw(ArgumentError("Use finite or missing Gaussian response values."))
    responses, units = sort(unique(labels)), sort(unique(groups))
    response_index = Dict(label => i for (i, label) in enumerate(responses))
    unit_index = Dict(label => i for (i, label) in enumerate(units))
    Y = Matrix{Union{Missing,Float64}}(missing, length(responses), length(units))
    X = Vector{eltype(x)}(undef, length(units))
    seen_cell, seen_unit = falses(size(Y)), falses(length(units))
    for row in eachindex(values)
        i, j = response_index[labels[row]], unit_index[groups[row]]
        seen_cell[i, j] && throw(ArgumentError("Each response and unit pair must occur at most once."))
        seen_unit[j] && !isequal(X[j], x[row]) &&
            throw(ArgumentError("The modelled predictor must have a single value per unit."))
        Y[i, j], X[j] = values[row], x[row]
        seen_cell[i, j] = seen_unit[j] = true
    end
    values_for_fit = any(ismissing, Y) ? Y : Float64.(Y)
    return values_for_fit, X, units
end

function _gaussian_imputed_se(fit, y, x, observed, se)
    errors = fill(NaN, length(x))
    se || return errors, "sdreport_skipped"
    p, n = size(y)
    measured = [findall(!ismissing, view(y, :, j)) for j in 1:n]
    values = Float64.(coalesce.(y, 0.0))
    x_complete = zeros(n)
    x_complete[observed] = Float64.(x[observed])
    θ = [fit.a; fit.b_x; fit.μ_x; log(fit.σ_x); log(fit.σ_eps)]
    objective(par) = _mi_fiml_nll(par, values, x_complete, observed, nothing,
                                  p, n, 0, 0, measured)
    H = ForwardDiff.hessian(objective, θ)
    all(isfinite, H) || return errors, "sdreport_nonfinite"
    factor = cholesky(Symmetric(H); check = false)
    issuccess(factor) || return errors, "sdreport_nonfinite"
    for j in findall(!, observed)
        rows = measured[j]
        function mode(par)
            slope, mean_x, log_x, log_y = par[p + 1:p + 4]
            precision_x, precision_y = exp(-2log_x), exp(-2log_y)
            variance = inv(precision_x + length(rows) * slope^2 * precision_y)
            deviations = sum(i -> values[i, j] - par[i], rows; init = zero(slope))
            return variance * (mean_x * precision_x + slope * precision_y * deviations)
        end
        conditional = inv(inv(fit.σ_x^2) + length(rows) * fit.b_x^2 / fit.σ_eps^2)
        gradient = ForwardDiff.gradient(mode, θ)
        errors[j] = sqrt(conditional + dot(gradient, factor \ gradient))
    end
    status = all(isfinite, errors[.!observed]) ? "ok" : "sdreport_nonfinite"
    return errors, status
end

function _fit_quoted_gaussian_imputed(formula, data; unit, response, trait = nothing,
                                      missing = nothing, impute = nothing, se::Bool = true, kwargs...)
    missing isa MissControl && missing.predictor == "model" ||
        throw(ArgumentError("Use miss_control(predictor = \"model\") for a Gaussian mi() fit."))
    isempty(kwargs) || throw(ArgumentError("Unsupported Gaussian mi() options: $(join(keys(kwargs), ", "))."))
    Meta.isexpr(formula, :call, 3) && first(formula.args) === :~ ||
        throw(ArgumentError("Use a quoted Gaussian formula with mi(predictor)."))
    for (name, selector) in ((:response, response), (:trait, trait), (:unit, unit))
        selector isa Union{Nothing,Symbol,AbstractString} ||
            throw(ArgumentError("`$name` must name one column."))
    end
    _, lhs, rhs = formula.args
    terms = _compoisson_formula_terms(rhs)
    mi = findall(t -> Meta.isexpr(t, :call, 2) && t.args[1] === :mi && t.args[2] isa Symbol, terms)
    length(mi) == 1 || throw(ArgumentError("Supply one mi(predictor) term with a column name."))
    predictor = terms[only(mi)].args[2]
    deleteat!(terms, only(mi))
    model = _standardize_impute(impute)
    model !== nothing && model.lhs === predictor ||
        throw(ArgumentError("Supply an impute formula for the column in mi()."))
    if model.family === :gaussian
        model.intercept && isempty(model.rhs) ||
            throw(ArgumentError("Supply an intercept-only impute formula for the column in mi()."))
    end
    cols = Tables.columntable(data)
    unit_key = unit === nothing ? :unit : Symbol(unit)
    if lhs isa Symbol
        legacy = trait === nothing ? nothing : Symbol(trait)
        response_key = _long_column_selector(response, legacy, :response, :response, :trait)
        0 in terms && response_key in terms ||
            throw(ArgumentError("Use value ~ 0 + response + mi(predictor) with the selected response label column."))
        if model.family === :gaussian
            length(terms) == 2 ||
                throw(ArgumentError("Use value ~ 0 + response + mi(predictor) for Gaussian imputation."))
            slopes, shared_slopes = Symbol[], Bool[]
        else
            slopes, shared_slopes = _discrete_impute_response_slopes(terms, response_key)
        end
        y, x, units = _imputed_long_data(cols, lhs, response_key, unit_key, predictor)
    else
        response === nothing && trait === nothing && 1 in terms ||
            throw(ArgumentError("Use responses(a, b) ~ 1 + mi(predictor) for wide data."))
        if model.family === :gaussian
            terms == [1] || throw(ArgumentError("Use responses(a, b) ~ 1 + mi(predictor) for Gaussian imputation."))
            slopes, shared_slopes = Symbol[], Bool[]
        else
            slopes, shared_slopes = _discrete_impute_response_slopes(terms, nothing)
        end
        specs, _, _, _ = _wide_latent_terms(Expr(:call, :~, lhs, 1), Normal())
        names = [spec.label for spec in specs]
        predictor ∉ names && predictor !== unit_key && hasproperty(cols, predictor) ||
            throw(ArgumentError("The modelled predictor must name a separate column."))
        columns, units = _wide_response_columns(cols, names, nothing, unit_key; allow_missing = true)
        order = sortperm(units)
        y = _wide_gaussian_responses(columns)[:, order]
        x, units = getproperty(cols, predictor)[order], units[order]
    end
    if model.family in (:categorical, :cumulative_logit)
        return _fit_discrete_impute(y, x, units, cols, model, unit_key, slopes, shared_slopes, missing)
    end
    native = fit_gaussian_mi_fiml(y, x; K = 0, missing, impute = model)
    keep = native.kept_sites
    x = x[keep]
    observed = BitVector(!ismissing(v) && !isnan(v) for v in x)
    errors, status = _gaussian_imputed_se(native, y[:, keep], x, observed, se)
    return _GaussianImputedFit(native, String(predictor), String(unit_key),
                               string.(units[keep]), observed, errors, status)
end

"""
    imputed(fit; variable = nothing, rows = "missing", se = true)

Report the fitted values of the Gaussian predictor in `mi(predictor)`.
Use `rows = "all"` to include the measured values. The named tuple of
columns follows the fitted unit order. For imputed rows, `std_error`
includes both conditional variance and uncertainty in the fitted
parameters. Set `se = false` to omit the standard errors from the report.
"""
function imputed(fit::_GaussianImputedFit; variable = nothing, rows = "missing", se::Bool = true)
    index = _imputed_row_index(fit.variable, rows, variable, fit.observed)
    n = length(index)
    observed = fit.observed[index]
    return (variable = fill(fit.variable, n), level = fill(fit.level, n),
            level_id = fit.unit_ids[index], original_row = collect(index),
            model_row = collect(index), observed = observed,
            estimate = fit.fit.eblup_x[index], std_error = se ? fit.std_error[index] : fill(NaN, n),
            source = ifelse.(observed, "observed", "conditional_mode"),
            uncertainty_status = fill(fit.uncertainty_status, n))
end

function _imputed_row_index(name, rows, variable, observed)
    (variable === nothing || (variable isa Union{AbstractString,Symbol} &&
                             String(variable) == name)) ||
        throw(ArgumentError("Select the fitted missing predictor $(name)."))
    rows isa Union{AbstractString,Symbol} && Symbol(rows) in (:all, :missing) ||
        throw(ArgumentError("rows must be \"all\" or \"missing\"."))
    return Symbol(rows) === :all ? eachindex(observed) : findall(!, observed)
end

export categorical, cumulative_logit

struct _DiscreteImputeFamily{Family} end

"""
    categorical()

Specify a baseline-category softmax model for one unordered missing
predictor with at least three observed levels. Pass it to
[`impute_model`](@ref) as the predictor family. The first level is the
baseline. The measured response in the fitted formula is Gaussian.
"""
categorical() = _DiscreteImputeFamily{:categorical}()

"""
    cumulative_logit()

Specify an ordered cumulative-logit model for one missing predictor with
at least three observed levels. Pass it to [`impute_model`](@ref) as the
predictor family. Use an ordered categorical column or consecutive integer
scores starting at one. The fitted cutpoints supply the location.
"""
cumulative_logit() = _DiscreteImputeFamily{:cumulative_logit}()

_impute_family(::_DiscreteImputeFamily{Family}) where {Family} = Family

struct _DiscreteImputedFit
    fit::MiDiscreteFit
    variable::String
    level::String
    unit_ids::Vector{String}
    category_codes::Vector{Union{Missing,Int}}
    measured_responses::Int
end

StatsAPI.loglikelihood(fit::_DiscreteImputedFit) = fit.fit.loglik
StatsAPI.nobs(fit::_DiscreteImputedFit) = fit.measured_responses

function _discrete_impute_levels(raw, x, family)
    ordered = _mi_discrete_is_ordered(raw)
    if ordered && family === :categorical
        throw(ArgumentError("Use cumulative_logit() for an ordered missing predictor."))
    end
    observed = filter(v -> !_mi_discrete_ismissing(v), x)
    isempty(observed) && throw(ArgumentError("The missing predictor has no observed categories."))
    if all(v -> v isa Real && !(v isa Bool), observed)
        all(v -> isfinite(v) && 1 <= v <= typemax(Int32) &&
                 abs(v - round(v)) <= sqrt(eps(Float64)), observed) ||
            throw(ArgumentError("Numeric category scores must be finite integers starting at one."))
        categories = sort!(unique(round.(Int, observed)))
        categories == collect(eachindex(categories)) ||
            throw(ArgumentError("Every category score from one through the highest score must occur."))
        values = [_mi_discrete_ismissing(v) ? missing : round(Int, v) for v in x]
        return values, categories
    end
    if family === :cumulative_logit && !ordered
        throw(ArgumentError("Use an ordered categorical column or integer scores for cumulative_logit()."))
    end
    values = [_mi_discrete_ismissing(v) ? missing : string(v) for v in x]
    value_type = parentmodule(typeof(first(observed)))
    factor = isdefined(value_type, :isordered)
    if !factor && !all(v -> v isa AbstractString, observed)
        throw(ArgumentError("Use a categorical column, string labels or integer category scores."))
    end
    categories = factor ? string.(StatsModels.levels(raw)) : sort!(unique(skipmissing(values)))
    return values, categories
end

function _imputed_unit_covariates(cols, names, unit_key, units)
    all(key -> hasproperty(cols, key), names) ||
        throw(ArgumentError("Data is missing a covariate."))
    source = getproperty.(Ref(cols), Tuple(names))
    lookup = Dict(unit => i for (i, unit) in enumerate(units))
    first_rows = zeros(Int, length(units))
    for (row, unit) in enumerate(getproperty(cols, unit_key))
        i = get(lookup, unit, 0)
        iszero(i) && continue
        first_row = first_rows[i]
        if iszero(first_row)
            first_rows[i] = row
        elseif !all(col -> isequal(col[row], col[first_row]), source)
            throw(ArgumentError("Each covariate must be constant within unit."))
        end
    end
    return map(col -> col[first_rows], source)
end

function _discrete_impute_design(cols, model, unit_key, units)
    intercept = model.family === :categorical && model.intercept
    isempty(model.rhs) && return intercept ? ones(length(units), 1) : zeros(length(units), 0)
    model.lhs ∉ model.rhs && allunique(model.rhs) ||
        throw(ArgumentError("Use distinct predictor-model covariates other than the missing predictor."))
    columns = _imputed_unit_covariates(cols, model.rhs, unit_key, units)
    any(col -> any(ismissing, col), columns) &&
        throw(ArgumentError("Predictor-model covariates must be fully observed."))
    data = NamedTuple{Tuple(model.rhs)}(columns)
    terms = (StatsModels.ConstantTerm(Int(intercept)), StatsModels.Term.(model.rhs)...)
    design = StatsModels.FormulaTerm(StatsModels.ConstantTerm(0), terms)
    applied = StatsModels.apply_schema(design, StatsModels.schema(design, data), StatsModels.StatisticalModel)
    matrix = Matrix{Float64}(StatsModels.modelmatrix(applied.rhs, data))
    all(isfinite, matrix) || throw(ArgumentError("Predictor-model covariates must be finite."))
    return matrix
end

function _discrete_impute_response_slopes(terms, response)
    slopes = Symbol[]
    shared = Bool[]
    for term in terms
        term in (0, 1, response) && continue
        if term isa Symbol
            push!(slopes, term)
            push!(shared, response !== nothing)
        elseif Meta.isexpr(term, :call, 3) && term.args[1] === :(:) &&
               _compoisson_formula_terms(term.args[2]) == [0, response] &&
               term.args[3] isa Symbol
            push!(slopes, term.args[3])
            push!(shared, false)
        else
            throw(ArgumentError("Use bare response covariates. In long formulas use (0 + response):covariate for separate slopes."))
        end
    end
    allunique(slopes) || throw(ArgumentError("Supply each response covariate once."))
    return slopes, shared
end

function _fit_discrete_impute(y, x, units, cols, model, unit_key, slopes, shared_slopes, policy)
    policy.engine == "laplace" ||
        throw(ArgumentError("Use engine = \"laplace\" for a missing discrete predictor."))
    policy.response in ("drop", "include") || throw(ArgumentError("Use response = \"drop\" or \"include\"."))
    keep = policy.response == "drop" ? findall(vec(any(!ismissing, y; dims = 1))) : eachindex(units)
    values, categories = _discrete_impute_levels(getproperty(cols, model.lhs), x[keep], model.family)
    fitted_units = units[keep]
    design = _discrete_impute_design(cols, model, unit_key, fitted_units)
    selected = y[:, keep]
    model.lhs ∉ slopes || throw(ArgumentError("Use mi(predictor) for the modelled missing predictor."))
    response_design = if isempty(slopes)
        nothing
    else
        columns = _imputed_unit_covariates(cols, slopes, unit_key, fitted_units)
        all(col -> all(v -> v isa Real && isfinite(v), col), columns) ||
            throw(ArgumentError("Response covariates must be finite numeric values."))
        hcat((Float64.(col) for col in columns)...)
    end
    native = fit_mi_discrete_gllvm(selected, values, response_design, design;
                                   predictor = model.family, levels = categories, shared_slopes)
    lookup = Dict(level => i for (i, level) in enumerate(native.levels))
    codes = Union{Missing,Int}[ismissing(v) ? missing : lookup[v] for v in values]
    return _DiscreteImputedFit(native, String(model.lhs), String(unit_key),
                               string.(fitted_units), codes, count(!ismissing, selected))
end

"""
    imputed(fit::_DiscreteImputedFit; variable = nothing, rows = "missing", se = true)

Report the conditional modal category code for a categorical predictor
or the expected category score for an ordered predictor. Both use 1-based
codes in the fitted level order. Choose `rows = "all"` to include observed
category codes. Standard errors are unavailable for these discrete
summaries.
"""
function imputed(fit::_DiscreteImputedFit; variable = nothing, rows = "missing", se::Bool = true)
    index = _imputed_row_index(fit.variable, rows, variable, .!ismissing.(fit.category_codes))
    codes = fit.category_codes[index]
    observed = .!ismissing.(codes)
    estimate = Float64.(coalesce.(codes, 0))
    native = fit.fit
    is_ordered = native.predictor === :cumulative_logit
    probabilities = native.state_probs
    hits = is_ordered ? probabilities * collect(eachindex(native.levels)) :
        [argmax(row) for row in eachrow(probabilities)]
    estimate[.!observed] = hits
    n = length(index)
    source = is_ordered ? "conditional_expected_score" : "conditional_modal_category"
    return (; variable = fill(fit.variable, n), level = fill(fit.level, n),
            level_id = fit.unit_ids[index], original_row = collect(index),
            model_row = collect(index), observed, estimate, std_error = fill(NaN, n),
            source = ifelse.(observed, "observed", source),
            uncertainty_status = fill("discrete_no_se", n))
end

include("r_api_phylo_imputed.jl")
