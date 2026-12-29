function _source_prediction_rhs(keys, cols, contrasts)
    isempty(keys) && return nothing
    rhs = foldl(+, StatsModels.Term.(keys); init=StatsModels.ConstantTerm(1))
    formula = StatsModels.FormulaTerm(StatsModels.ConstantTerm(0), rhs)
    named = _widen_narrow_integer_columns(cols)
    schema = StatsModels.schema(formula, named, contrasts)
    return StatsModels.apply_schema(formula, schema, StatsModels.StatisticalModel).rhs
end

function _source_formula_prediction_frame(cols, unit, response, group, units, responses,
                                           groups, order, shared, separate, contrasts;
                                           outcome=:value, wide=false)
    predictors = Tuple([shared; separate])
    columns = map(predictors) do predictor
        column = collect(cols[predictor])
        return wide ? repeat(column; inner=length(responses)) : column
    end
    return (; unit, response, group, units=collect(units), responses=string.(responses),
            groups=collect(groups), order, outcome, wide,
            predictors=NamedTuple{predictors}(columns),
            shared=_source_prediction_rhs(shared, cols, contrasts),
            separate=_source_prediction_rhs(separate, cols, contrasts))
end

function _with_source_prediction_frame(f::GaussianSourcesFit, frame)
    return GaussianSourcesFit(f.beta, f.sigma_eps, f.trait_covariances, f.sources, f.parameters,
        f.loglik, f.converged, f.gradient_norm, f.hessian_min_eigenvalue, f.hessian_positive_definite,
        f.iterations, f.stopping_reason, f.observations, f.residual_fixed, f.mean_design,
        f.response_shape, f.coefficient_names, f.optimizer_info, f.observed_response, frame)
end

function _source_conditional_mean(fit::GaussianSourcesFit, fixed)
    y = fit.observed_response
    y === nothing && throw(ArgumentError("Conditional prediction requires retained Gaussian measurements."))
    fit.sigma_eps == 0 && return copy(y)
    sigma2 = fit.sigma_eps^2
    covariance = diagm(fill(sigma2, length(y)))
    for (source, B) in zip(fit.sources, fit.trait_covariances)
        between_units = source.projection * source.covariance * source.projection'
        covariance .+= kron(between_units, B)
    end
    correction = cholesky(Symmetric(covariance)) \ (y - fixed)
    return y - sigma2 * correction
end

function _source_prediction_site(rhs, cols, rows)
    rhs === nothing && return zeros(count(rows), 0)
    names = StatsModels.termvars(rhs)
    coded = NamedTuple{Tuple(names)}(Tuple(collect(skipmissing(cols[key][rows])) for key in names))
    matrix = StatsModels.modelmatrix(rhs, _widen_narrow_integer_columns(coded))
    coefficients = StatsModels.coefnames(rhs)
    selected = findall(!=("(Intercept)"), coefficients isa AbstractString ? [coefficients] : coefficients)
    return matrix[:, selected]
end

function _source_training_prediction(frame, estimates; r_labels=false)
    frame === nothing && throw(ArgumentError("The table output requires a quoted Gaussian source fit."))
    p = length(frame.responses)
    return map(frame.order) do row
        unit = cld(row, p)
        label = frame.responses[mod1(row, p)]
        response = r_labels ? :trait : frame.response
        table = NamedTuple{(frame.unit,)}((frame.units[unit],))
        groups = NamedTuple{(frame.group,)}((frame.groups[unit],))
        return merge(table, groups, NamedTuple{(response,)}((label,)), (; est=estimates[row]))
    end |> Tables.columntable
end

function _source_fresh_prediction(fit, newdata, fixed, fixed_only, format)
    frame = fit.prediction_frame
    frame === nothing && throw(ArgumentError("Fresh prediction requires a quoted Gaussian source fit."))
    newdata isa AbstractString && throw(ArgumentError("pass type by keyword, or supply a newdata table"))
    cols = Tables.columntable(newdata)
    response = if haskey(cols, frame.response)
        frame.response
    elseif haskey(cols, :response)
        :response
    else
        :trait
    end
    haskey(cols, response) || throw(ArgumentError("Supply newdata in long format with a response column."))
    !fixed_only && !haskey(cols,frame.group) && throw(ArgumentError("Supply the grouping column for conditional prediction."))
    names = Symbol[response]
    for rhs in (frame.shared, frame.separate)
        rhs === nothing && continue
        for name in StatsModels.termvars(rhs)
            haskey(cols, name) || throw(ArgumentError("newdata is missing fixed predictor `$name`"))
            name in names || push!(names,name)
        end
        _response_predict_check_levels(rhs, cols)
    end
    labels = Dict(label=>i for (i,label) in enumerate(frame.responses))
    n = length(cols[response])
    complete = trues(n)
    for name in names
        complete .&= .!_response_predict_missing.(cols[name])
    end
    estimates = Vector{Union{Missing,Float64}}(missing, n)
    if any(complete)
        indices = findall(complete)
        response_ids = [get(labels, string(cols[response][i]), 0) for i in indices]
        all(!iszero, response_ids) || throw(ArgumentError("newdata contains an unseen response label."))
        shared = _source_prediction_site(frame.shared, cols, complete)
        separate = _source_prediction_site(frame.separate, cols, complete)
        p = length(labels)
        n_shared = size(shared, 2)
        values = fit.beta[response_ids] + shared * fit.beta[p+1:p+n_shared]
        for j in axes(separate, 2)
            start = p + n_shared + (j - 1) * p
            values .+= view(separate, :, j) .* fit.beta[start .+ response_ids]
        end
        if !fixed_only
            offset = reshape(_source_conditional_mean(fit, fixed)-fixed, fit.response_shape)
            known = Dict{Any,Int}()
            for (i,group) in enumerate(frame.groups)
                get!(known,group,i)
            end
            for (j,i) in enumerate(indices)
                match = get(known,cols[frame.group][i],0)
                match > 0 && (values[j] += offset[response_ids[j],match])
            end
        end
        estimates[indices] = values
    end
    value = all(complete) ? Float64.(estimates) : estimates
    return format === :native ? value : merge(map(collect,cols),(; est=value))
end

"""
    predict(fit::GaussianSourcesFit; newdata=nothing, type=:link, re_form=nothing,
            var"re.form"=nothing, format=:native, se_fit=nothing, var"se.fit"=nothing)
    predict(fit::GaussianSourcesFit, newdata; kwargs...)

Return point predictions for a complete Gaussian source fit. Link and response
means coincide. Training predictions include the fitted source effects.
For fresh long data, a fitted group keeps its conditional effect. A group
without measurements uses its fixed mean, even if it appears in the source.

Use `re_form=:zero` for fixed means. An ordinary quoted formula fit retains its
predictor coding. Use `format=:table` for its labelled predictions or
`format=:r_table` for the legacy R training column names.
Use either `re_form` or its R spelling `var"re.form"`. Prediction standard
errors are unavailable. Both `se_fit` and `var"se.fit"` accept only `false`
or `nothing`, supplied one at a time.
"""
function predict(fit::GaussianSourcesFit; newdata=nothing, type=:link, re_form=nothing,
                 var"re.form"=nothing, format=:native, se_fit=nothing, var"se.fit"=nothing)
    type in (:link,:response,"link","response") || throw(ArgumentError("Use type=:link or :response."))
    format in (:native,:table,:r_table) || throw(ArgumentError("Use format=:native, :table or :r_table."))
    se_fit !== nothing && var"se.fit" !== nothing && throw(ArgumentError("Specify se_fit only once."))
    something(se_fit, var"se.fit", false) === false ||
        throw(ArgumentError("Standard errors are unavailable for Gaussian source predictions."))
    re_form !== nothing && var"re.form" !== nothing && throw(ArgumentError("Specify re_form only once."))
    fixed_only = _response_predict_fixed_only(re_form === nothing ? var"re.form" : re_form)
    fixed = fit.mean_design * fit.beta
    if newdata !== nothing
        return _source_fresh_prediction(fit, newdata, fixed, fixed_only, format)
    end
    values = fixed_only ? fixed : _source_conditional_mean(fit, fixed)
    frame = fit.prediction_frame
    if format === :native
        return frame === nothing ? values : values[frame.order]
    end
    return _source_training_prediction(frame, values; r_labels=(format === :r_table))
end

predict(fit::GaussianSourcesFit, newdata; kwargs...) = predict(fit; newdata, kwargs...)
"""
    fitted(fit::GaussianSourcesFit; type=:response, re_form=:all)

Return the conditional means on the measured rows. Use `re_form=:zero` for
fixed means. Quoted wide fits use response-within-unit order, and quoted long
fits follow the input row order.
"""
fitted(fit::GaussianSourcesFit; type=:response, kwargs...) = predict(fit; type, kwargs...)
