function _gaussian_fresh_rhs(rhs, data, contrasts)
    terms = rhs isa Tuple ? rhs : (rhs,)
    all(t -> t isa ConstantTerm, terms) && return nothing
    f = FormulaTerm(ConstantTerm(0), rhs)
    schema = StatsModels.schema(f, _widen_narrow_integer_columns(data), contrasts)
    return StatsModels.apply_schema(f, schema, StatsModels.StatisticalModel).rhs
end

function _ordinary_gaussian_prediction_check(fit, re_form)
    re_form in (:all, :zero) || throw(ArgumentError("re_form must be :all or :zero"))
    m = fit.model
    m.K_W == 0 && m.K_phy == 0 && !m.has_diag && !m.has_phy_unique &&
        !_has_lv_predictor(fit) && !_is_gaussian_aghq(fit) ||
        throw(ArgumentError("prediction requires an ordinary Gaussian fit with at most one loadings-only latent tier"))
    if _has_gaussian_record(fit) && any(!iszero, fit.integration.data.offset)
        throw(ArgumentError("prediction without an explicit design for a Gaussian fit with an offset is unavailable"))
    end
    return nothing
end

function _wide_gaussian_fresh(object, newdata, re_form, format)
    fit = object.fit
    _ordinary_gaussian_prediction_check(fit, re_form)
    X = object.design
    if X === nothing
        intercept = _has_intercept_design(fit)
    else
        intercept = X == _trait_intercept_design(size(object.responses)...)
        intercept || throw(ArgumentError("fresh prediction requires a wide Gaussian intercept-only fit"))
    end
    return _gaussian_fresh(fit, _gaussian_report_data(object), object.traits,
        object.units, :response, object.unit_key, (; intercept, rhs = nothing),
        newdata, re_form, format)
end

"""
    predict(fit::GllvmFit; newdata = nothing, type = :response, re_form = :all,
            format = :native, se_fit = nothing, var"se.fit" = nothing)

Predict from an ordinary long Gaussian formula fit made with
`keep_data = true`. With no `newdata`, predictions follow the original
training row order and the fitted response-missingness policy.
The link and response scales coincide.

Supply a fresh long table with the fitted response label, predictor columns,
and unit column. Predictions reuse fitted factor contrasts and preserve the
supplied row order.
`re_form = :all` adds the fitted latent effect for known units. Unseen or
missing unit values receive population predictions. With `re_form = :zero`
the unit column is optional. Missing predictors give missing estimates.

The result contains the fitted key columns and `est`. On fresh data
`format = :r_table` keeps all supplied columns. Use `format = :r_vector`
for estimates only.

Set `se_fit = true` for training-row Wald standard errors from the fixed
predictor covariance, holding any fitted latent effects fixed. Use
`format = :r_vector` to get the estimate and error vectors together.
The R spelling `var"se.fit"` and `format = :r_table` use the column
`se.fit`. Fresh predictions support point estimates.
"""
function predict(fit::GllvmFit; newdata = nothing, type = :response,
                 re_form::Symbol = :all, format = :native,
                 se_fit = nothing, var"se.fit" = nothing)
    scale = _bridge_prediction_scale(type, nothing)
    se, se_key = _gaussian_prediction_se_option(se_fit, var"se.fit", newdata, format)
    _ordinary_gaussian_prediction_check(fit, re_form)
    saved = get(fit.pars, :training_frame, nothing)
    info = saved === nothing ? nothing : get(saved, :comparison, nothing)
    (info !== nothing && info.ordinary) ||
        throw(ArgumentError("prediction requires an ordinary Gaussian formula fit with keep_data = true"))
    training = _gaussian_report_data(fit)
    if newdata === nothing
        fixed_only = re_form === :zero || iszero(fit.model.K)
        values = fixed_only ? _fitted_mean(fit, training.Y, training.X) :
            predict(fit, training.Y; X = training.X, type = scale)
        errors = se ? _ordinary_gaussian_training_se(fit, training.Y, training.X) : nothing
        return _ordinary_gaussian_training_points(fit, saved, info, training.Y, values, format;
                                                   errors, se_key)
    end
    prediction = get(saved, :prediction, nothing)
    prediction === nothing &&
        throw(ArgumentError("refit the retained Gaussian formula to store its fresh prediction design"))
    return _gaussian_fresh(fit, training, info.responses, info.units,
        info.response_key, info.unit_key, prediction, newdata, re_form, format)
end

function _gaussian_prediction_se_option(se_fit, r_se_fit, newdata, format)
    se_fit !== nothing && r_se_fit !== nothing &&
        throw(ArgumentError("supply only one of se_fit and se.fit"))
    se = something(se_fit, r_se_fit, false)
    se isa Bool || throw(ArgumentError("se_fit must be a Bool"))
    se && newdata !== nothing &&
        throw(ArgumentError("prediction standard errors require training rows"))
    key = format === :r_table || r_se_fit !== nothing ? Symbol("se.fit") : :se_fit
    return se, key
end

function _wide_gaussian_training_with_se(object, scale, re_form, format, se_key)
    fit, Y, X = object.fit, object.responses, object.design
    _ordinary_gaussian_prediction_check(fit, re_form)
    format in (:native, :r_matrix, :r_table) ||
        throw(ArgumentError("prediction format must be :native, :r_matrix or :r_table"))
    fixed = re_form === :zero || iszero(fit.model.K)
    points = fixed ? _fitted_mean(fit, Y, X) : predict(fit, Y; X, type = scale)
    errors = _ordinary_gaussian_training_se(fit, Y, X)
    if format === :r_table
        mask = _training_gaussian_mask(fit, Y)
        mask === nothing && (mask = .!ismissing.(Y))
        rows = object.report_missing ? eachindex(Y) : findall(vec(mask))
        indices = CartesianIndices(Y)[rows]
        out = _known_scale_dep_table(object.unit_key, :trait,
            [object.units[i[2]] for i in indices], [object.traits[i[1]] for i in indices],
            vec(points)[rows])
        haskey(out, se_key) &&
            throw(ArgumentError("prediction standard error column conflicts with the fitted unit label"))
        return merge(out, NamedTuple{(se_key,)}((errors[rows],)))
    end
    errors = reshape(errors, size(Y))
    if format === :r_matrix
        units = string.(object.units)
        points = _bridge_prediction_view(points, format, object.traits, units)
        errors = _bridge_prediction_view(errors, format, object.traits, units)
    end
    return merge((; est = points), NamedTuple{(se_key,)}((errors,)))
end

function _ordinary_gaussian_training_se(fit, Y, X)
    q = length(coef(fit))
    free = _free_coeff_indices(_pars_fixed_mask(fit.pars, :β_fixed, q))
    isempty(free) && return zeros(length(Y))
    design = X === nothing ? _trait_intercept_design(size(Y)...) : X
    design_rows = reshape(design, length(Y), :)[:, free]
    covariance = vcov(fit, Y; X)
    fixed = view(covariance, 1:length(free), 1:length(free))
    if !all(isfinite, fixed)
        @warn "Prediction standard errors are unavailable because the fitted information is not positive definite."
        return fill(missing, length(Y))
    end
    return [sqrt(max(0, row_var)) for row_var in
            vec(sum((design_rows * fixed) .* design_rows; dims = 2))]
end

function _ordinary_gaussian_training_points(fit, saved, info, Y, values, format;
                                            errors, se_key)
    format in (:native, :table, :r_table, :r_vector) ||
        throw(ArgumentError("prediction format must be :native, :table, :r_table or :r_vector"))
    rows = sortperm(saved.row_order)
    if !info.report_missing
        mask = _training_gaussian_mask(fit, Y)
        mask === nothing && (mask = .!ismissing.(Y))
        rows = filter(i -> mask[i], rows)
    end
    estimates = vec(values)[rows]
    uncertainty = errors === nothing ? NamedTuple() : NamedTuple{(se_key,)}((errors[rows],))
    if format === :r_vector
        return errors === nothing ? estimates : merge((; est = estimates), uncertainty)
    end
    index = CartesianIndices(Y)[rows]
    units = [info.units[pos[2]] for pos in index]
    responses = [info.responses[pos[1]] for pos in index]
    points = _known_scale_dep_table(info.unit_key, info.response_key, units, responses, estimates)
    errors !== nothing && haskey(points, se_key) &&
        throw(ArgumentError("prediction standard error column conflicts with a fitted label"))
    return merge(points, uncertainty)
end

"""
    fitted(fit::GllvmFit; type = :response, re_form = :all, format = :r_vector,
           se_fit = false)

Return fitted Gaussian means in original row order from a long formula fit
made with `keep_data = true`. Training cells follow the fit's response
missingness policy. Set `re_form = :zero` for population means or
`format = :table` for unit and response labels alongside the estimates.
With `se_fit = true`, the default result contains both the estimates and
the fixed-predictor standard error vector.
"""
fitted(fit::GllvmFit; type = :response, re_form::Symbol = :all, format = :r_vector,
       se_fit = nothing, var"se.fit" = nothing) =
    predict(fit; type, re_form, format, se_fit, var"se.fit" = var"se.fit")

function _gaussian_fresh(fit, training, labels, units, response_key, unit_key,
                         prediction, newdata, re_form, format)
    cols = Tables.columntable(newdata)
    response_name = findfirst(k -> haskey(cols, k), (response_key, :response, :trait))
    response_name === nothing && throw(ArgumentError("newdata must contain the response column `$response_key`"))
    response = cols[(response_key, :response, :trait)[response_name]]
    unit = get(cols, unit_key, nothing)
    use_modes = re_form === :all && size(fit.pars.Λ, 2) > 0
    use_modes && unit === nothing &&
        throw(ArgumentError("conditional prediction requires the unit column `$unit_key`"))

    positions = Dict(string(label) => i for (i, label) in enumerate(labels))
    indices = map(response) do label
        _response_predict_missing(label) && return 0
        pos = get(positions, string(label), 0)
        pos > 0 || throw(ArgumentError("newdata contains an unknown response label: $label"))
        return pos
    end
    rhs = prediction.rhs
    required = rhs === nothing ? Symbol[] : StatsModels.termvars(rhs)
    complete = indices .> 0
    for name in required
        haskey(cols, name) || throw(ArgumentError("newdata is missing fixed predictor `$name`"))
        complete .&= .!_response_predict_missing.(cols[name])
    end
    _response_predict_check_levels(rhs, cols)
    β = coef(fit)
    q0 = prediction.intercept ? length(labels) : 0
    estimates = prediction.intercept ? β[indices[complete]] : zeros(count(complete))
    if rhs !== nothing && any(complete)
        predictors = NamedTuple{Tuple(required)}(Tuple(
            collect(skipmissing(cols[name][complete])) for name in required))
        X = StatsModels.modelmatrix(rhs, _widen_narrow_integer_columns(predictors))
        names = StatsModels.coefnames(rhs)
        slope_cols = findall(!=("(Intercept)"), names isa AbstractString ? [names] : names)
        estimates .+= view(X, :, slope_cols) * view(β, (q0 + 1):length(β))
    end
    if use_modes && any(complete)
        fitted_units = Dict(_known_scale_dep_unit_key(label) => i for (i, label) in enumerate(units))
        modes = getLV(fit, training.Y; X = training.X, rotate = false)
        unseen = false
        for (index, row) in enumerate(findall(complete))
            label = unit[row]
            fitted_index = _response_predict_missing(label) ? 0 :
                get(fitted_units, _known_scale_dep_unit_key(label), 0)
            if fitted_index == 0
                unseen = true
            else
                estimates[index] += dot(view(fit.pars.Λ, indices[row], :), view(modes, fitted_index, :))
            end
        end
        unseen && @info "Using population predictions for missing or unseen units."
    end
    if !all(complete)
        aligned = Vector{Union{Missing,Float64}}(missing, length(response))
        aligned[complete] = estimates
        estimates = aligned
    end
    format === :r_vector && return estimates
    format === :r_table && return merge(map(collect, cols), (; est = estimates))
    format in (:native, :table) ||
        throw(ArgumentError("prediction format must be :native, :table, :r_table or :r_vector"))
    if unit === nothing
        return NamedTuple{(response_key, :est)}((collect(response), estimates))
    end
    return _known_scale_dep_table(unit_key, response_key, collect(unit), collect(response), estimates)
end
