# Gaussian link and response predictions coincide. Retain the applied RHS so
# held-out designs use training contrasts even when the baseline is absent.
_response_predict_missing(x) = ismissing(x) || (x isa AbstractFloat && isnan(x))

function _response_predict_fixed_only(re_form)
    (re_form === :zero || ismissing(re_form)) && return true
    (re_form === nothing || re_form === :all) && return false
    re_form isa Real && !(re_form isa Bool) && iszero(re_form) && return true
    if Meta.isexpr(re_form, :call, 2) && first(re_form.args) === :~
        isequal(re_form.args[2], 0) && return true
        re_form.args[2] === Symbol(".") && return false
    end
    @warn "Unsupported re_form for Gaussian response coefficients. Including all random effects."
    return false
end

_response_predict_check_levels(term, cols) = nothing
function _response_predict_check_levels(term::Union{StatsModels.MatrixTerm,StatsModels.InteractionTerm}, cols)
    foreach(t -> _response_predict_check_levels(t, cols), term.terms)
end
function _response_predict_check_levels(term::StatsModels.CategoricalTerm, cols)
    levels = term.contrasts.levels
    unseen = unique(x for x in cols[term.sym] if !_response_predict_missing(x) && !(x in levels))
    isempty(unseen) || throw(ArgumentError(
        "newdata contains unseen levels for `$(term.sym)`: $(join(unseen, ", "))"))
    return nothing
end

function _response_predict_fresh(fit, training, newdata)
    newdata isa AbstractString && throw(ArgumentError("pass type by keyword, or supply a newdata table"))
    cols = Tables.columntable(newdata)
    group = Symbol(fit.term.group)
    if haskey(cols, group)
        unseen = unique(string(label) for label in cols[group]
                        if !_response_predict_missing(label) && !(string(label) in fit.labels))
        isempty(unseen) || throw(ArgumentError(
            "newdata contains unseen response labels in `$group`: $(join(unseen, ", "))"))
    elseif training.wide
        throw(ArgumentError("newdata for a wide fit must be long and contain the `$group` column"))
    end

    rhs = training.rhs
    required = rhs === nothing ? Symbol[] : StatsModels.termvars(rhs)
    for key in required
        haskey(cols, key) || throw(ArgumentError("newdata is missing fixed predictor `$key`"))
    end
    design_cols = if group in required
        labels = map(x -> _response_predict_missing(x) ? missing : string(x), cols[group])
        merge(cols, NamedTuple{(group,)}((labels,)))
    else
        cols
    end
    _response_predict_check_levels(rhs, design_cols)
    n = length(Tables.rows(cols))
    complete = trues(n)
    for key in required
        complete .&= .!_response_predict_missing.(design_cols[key])
    end
    coded = NamedTuple{Tuple(required)}(
        Tuple(collect(skipmissing(design_cols[key][complete])) for key in required))
    values = if !any(complete)
        Float64[]
    elseif rhs === nothing
        zeros(count(complete))
    else
        # Intercept-only designs still need a column that supplies row count.
        X = if isempty(required)
            Matrix{Float64}(StatsModels.modelmatrix(rhs, map(c -> c[complete], design_cols)))
        else
            Matrix{Float64}(StatsModels.modelmatrix(rhs, _widen_narrow_integer_columns(coded)))
        end
        X * fit.beta
    end
    if all(complete)
        return merge(map(collect, cols), (; est = values))
    end
    estimates = Vector{Union{Missing,Float64}}(missing, n)
    estimates[complete] = values
    return merge(map(collect, cols), (; est = estimates))
end

"""
    predict(fit; newdata = nothing, type = :link, re_form = :all, se_fit = false)
    predict(fit, newdata; type = :link, re_form = :all, se_fit = false)

Predictions for Gaussian response-column coefficient fits through
`gllvm`. Training predictions return the stored unit and response columns
with `est`. The default includes conditional coefficient effects. Set
`re_form = :zero` for fixed effects only, corresponding to R's `~0`.

Fresh data is a long table, with the original predictor column names. The
result keeps the supplied columns and adds `est`, calculated with the
fitted fixed design. Requesting all effects on fresh data warns that the
response-column effects are omitted, as in gllvmTMB. Missing fixed
predictors yield missing estimates at the same row positions.
Fit with `se = true` to compute training standard errors. Ask for
`se_fit = true` to add a column of fixed-effect standard errors, holding
the fitted response-column effects fixed. The R spelling `var"se.fit"`
adds the column `se.fit`. Fresh data supports point predictions.
"""
function StatsAPI.predict(fit::_ResponseKernelFit, data = nothing; newdata = nothing,
                          type = :link, re_form = nothing, var"re.form" = nothing,
                          se_fit = nothing, var"se.fit" = nothing)
    data !== nothing && newdata !== nothing &&
        throw(ArgumentError("supply newdata once, positionally or by keyword"))
    re_form !== nothing && var"re.form" !== nothing &&
        throw(ArgumentError("supply only one of re_form and re.form"))
    se_fit !== nothing && var"se.fit" !== nothing &&
        throw(ArgumentError("supply only one of se_fit and se.fit"))
    type isa Union{Symbol,AbstractString} && type in (:response, :link, "response", "link") ||
        throw(ArgumentError("predict type must be response or link for Gaussian coefficients"))
    se = something(se_fit, var"se.fit", false)
    se isa Bool || throw(ArgumentError("se_fit must be a Bool"))
    training = fit.training
    training === nothing && throw(ArgumentError("fit with gllvm to retain prediction data"))
    fixed = _response_predict_fixed_only(re_form === nothing ? var"re.form" : re_form)
    fresh = data === nothing ? newdata : data
    se && fresh !== nothing &&
        throw(ArgumentError("prediction standard errors require training rows"))
    if fresh === nothing
        unit_key, group = training.unit_key, Symbol(fit.term.group)
        values = fixed ? training.fixed : training.fitted
        point = NamedTuple{(unit_key, group, :est)}(
            (copy(training.columns[unit_key]), copy(training.columns[group]), copy(values)))
        se || return point
        errors = get(training, :prediction_se, nothing)
        errors === nothing && throw(ArgumentError("fit with se = true to compute prediction standard errors"))
        key = var"se.fit" === nothing ? :se_fit : Symbol("se.fit")
        haskey(point, key) && throw(ArgumentError("prediction SE column conflicts with a fitted label"))
        any(ismissing, errors) && @warn "Prediction standard errors are unavailable because the fitted information is not positive definite."
        return merge(point, NamedTuple{(key,)}((copy(errors),)))
    end
    out = _response_predict_fresh(fit, training, fresh)
    fixed || @warn "Fresh predictions omit fitted response-column effects. Use re_form = :zero for fixed-effects-only predictions."
    return out
end
