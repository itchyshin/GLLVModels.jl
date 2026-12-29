# Only the explicitly retained formula route needs this record. Matrix fits
# and existing formula fits continue to return their native types.
const _RetainedGroupedFit = Union{NBGroupedFit,NB1GroupedFit,BetaGroupedFit,GammaGroupedFit}
const _RetainedResponseFamily = Union{Poisson,NegativeBinomial,NB1,Binomial,Beta,Gamma}

struct _RetainedBinomialOutcome
    success::Symbol
    other::Symbol
    other_is_total::Bool
end

struct _RetainedResponseFit{F<:Union{PoissonFit,BinomialFit,_RetainedGroupedFit},Y,U,R,S,T} <: StatsAPI.StatisticalModel
    fit::F
    responses::Y
    units::U
    response_labels::R
    unit_key::Symbol
    response_key::Symbol
    source_order::S
    report_missing::Bool
    trials::T
    outcome_key::Union{Symbol,_RetainedBinomialOutcome}
    offset_column::Union{Nothing,Symbol}
end

function _RetainedResponseFit(fit, responses, units, labels, unit_key, response_key,
                              source_order, report_missing, trials, outcome=:value)
    return _RetainedResponseFit(fit, responses, units, labels, unit_key, response_key,
                                source_order, report_missing, trials, outcome, nothing)
end

function _retained_poisson_offset(offset, columns, Y, row_order=nothing)
    name = offset isa Union{Symbol,AbstractString} ? Symbol(offset) : nothing
    if name !== nothing
        haskey(columns, name) || throw(ArgumentError("Column `$name` was not found for the Poisson offset."))
        values = columns[name]
        p, n = size(Y)
        expected = row_order === nothing ? n : length(Y)
        length(values) == expected ||
            throw(DimensionMismatch("The offset column must have one entry per input row."))
        offset = row_order === nothing ? reshape(values, 1, n) : reshape(values[row_order], p, n)
    end
    values = _normalize_offset(offset, size(Y)...; caller="retained Poisson", maskable=false)
    values === nothing || all(isfinite, values) ||
        throw(ArgumentError("Retained Poisson offsets must be finite after conversion to Float64."))
    return values, name
end

function _retained_poisson_weights(weights, columns, Y, row_order)
    p, n = size(Y)
    if weights isa Union{Symbol,AbstractString}
        name = Symbol(weights)
        haskey(columns, name) || throw(ArgumentError("Column `$name` was not found for Poisson weights."))
        weights = columns[name]
        length(weights) == length(row_order) ||
            throw(DimensionMismatch("The weight column must have one entry per input row."))
    end
    if weights isa AbstractVector && length(weights) == length(row_order)
        weights = reshape(weights[row_order], p, n)
    end
    normalized = _normalize_weights(weights, p, n; Y, caller="retained Poisson")
    # Off-mask weights are zero in the fitter. Only measured weights determine
    # whether the user requested ordinary likelihood inference.
    return all(i -> ismissing(Y[i]) || isone(normalized[i]), eachindex(Y)) ? nothing : normalized
end

function _retained_response_policy(policy)
    policy isa MissControl && policy.predictor == "fail" && policy.engine == "laplace" &&
        policy.response in ("drop", "include") || throw(ArgumentError(
            "Use miss_control(response = \"drop\" or \"include\", predictor = \"fail\") for unmeasured responses."))
    return policy.response == "include"
end

function coef(object::_RetainedResponseFit{<:PoissonFit}; format = :native)
    format in (:native, "native") && return coef(object.fit)
    return coef(object.fit; format, response_names = string.(object.response_labels))
end

coef(object::_RetainedResponseFit) = coef(object.fit)

StatsAPI.coefnames(object::_RetainedResponseFit) = string.(object.response_labels)
dof(object::_RetainedResponseFit) = dof(object.fit)
nobs(object::_RetainedResponseFit) = nobs(object.fit, object.responses)
dof_residual(object::_RetainedResponseFit{<:PoissonFit}) = dof_residual(object.fit, object.responses)
dof_residual(object::_RetainedResponseFit) = nobs(object) - dof(object)

function loglikelihood(object::_RetainedResponseFit{<:PoissonFit}; format = :native)
    format in (:native, "native") && return loglikelihood(object.fit)
    return loglikelihood(object.fit; format, y = object.responses)
end

function loglikelihood(object::_RetainedResponseFit; format = :native)
    value = loglikelihood(object.fit)
    format in (:native, "native") && return value
    _check_bridge_loglikelihood_format(format)
    return (; loglikelihood = value, df = dof(object), nobs = nobs(object))
end

function _retained_measured_rows(object::_RetainedResponseFit)
    rows = findall(!ismissing, vec(object.responses))
    if object.source_order !== nothing
        sort!(rows; by = i -> object.source_order[i])
    end
    return rows
end

_retained_training_columns(object::_RetainedResponseFit, format) =
    _retained_training_columns(object.outcome_key, object.response_key, object.source_order === nothing, format)

function _retained_training_columns(outcome, response, is_wide, format)
    format in (:native, :r_table) || throw(ArgumentError("Use format=:native or :r_table."))
    if format === :r_table && is_wide
        outcome = outcome isa Symbol ? Symbol(".y_wide_") :
                  _RetainedBinomialOutcome(Symbol(".succ_wide_"), Symbol(".fail_wide_"), false)
        response = :trait
    end
    columns = outcome isa Symbol ? (outcome,) : (outcome.success, outcome.other)
    allunique((columns..., response)) ||
        throw(ArgumentError("The measurement and response label columns must have different names."))
    return outcome, response
end

function _retained_binomial_term(outcome::_RetainedBinomialOutcome)
    success = Term(outcome.success)
    other = Term(outcome.other)
    rhs = outcome.other
    if outcome.other_is_total
        rhs = Expr(:call, :-, outcome.other, outcome.success)
        other = FunctionTerm(-, [other, success], rhs)
    end
    return FunctionTerm(hcat, [success, other], Expr(:call, :cbind, outcome.success, rhs))
end

"""
    modelframe(fit::_RetainedResponseFit; format=:native, rule=:native)

Return the measured training rows of a retained Poisson, binomial,
NB1, NB2, Beta or Gamma fit with separate response intercepts. Wide rows follow input unit order,
with responses varying within each unit. Long rows follow input order
and keep the measurement and response-label names. Use `keep_data = true`
to retain data on these formulas. Use `rule = :gllvmtmb_julia` to request
the training-data refusal returned by the R Julia engine on these fits.
The rule also applies to `modelmatrix` and `terms`.

For grouped binomial, the native frame returns the success and failure
columns, or success and trial totals when the long formula subtracts
successes from totals. The R table view returns a two-column matrix of
successes and failures in either case.
It uses the fitted long names or the wide names `.succ_wide_`,
`.fail_wide_` and `trait`. A scalar wide response uses `.y_wide_` and
`trait` under `format = :r_table`.
"""
function modelframe(object::_RetainedResponseFit; format=:native, rule=:native)
    _check_training_design_rule(rule)
    outcome, response = _retained_training_columns(object, format)
    rows = _retained_measured_rows(object)
    p = size(object.responses, 1)
    y = collect(skipmissing(vec(object.responses)[rows]))
    labels = object.response_labels[mod1.(rows, p)]
    trials = outcome isa Symbol ? nothing : vec(object.trials)[rows]
    frame = _retained_outcome_frame(outcome, response, y, labels, trials, format)
    name = object.offset_column
    outcome isa Symbol && name !== nothing || return frame
    return merge(frame, NamedTuple{(name,)}((object.fit.offset[rows],)))
end

function _retained_outcome_frame(outcome, response, y, labels, trials, format)
    outcome isa Symbol && return NamedTuple{(outcome, response)}((y, labels))
    failures = trials .- y
    if format === :r_table
        other = outcome.other_is_total ? "$(outcome.other) - $(outcome.success)" : string(outcome.other)
        pair = Symbol("cbind($(outcome.success), $other)")
        return NamedTuple{(pair, response)}((hcat(y, failures), labels))
    end
    other = outcome.other_is_total ? copy(trials) : failures
    return NamedTuple{(outcome.success, outcome.other, response)}((y, other, labels))
end

"""
    modelmatrix(fit::_RetainedResponseFit; rule=:native)

Return the fitted indicator design for the separate response intercepts
of a retained Poisson, binomial, NB1, NB2, Beta or Gamma fit. Rows follow
`modelframe(fit)` and columns follow the response order of `coefnames(fit)`.
"""
function modelmatrix(object::_RetainedResponseFit; rule=:native)
    _check_training_design_rule(rule)
    rows = _retained_measured_rows(object)
    p = size(object.responses, 1)
    design = zeros(length(rows), p)
    for (row, index) in enumerate(rows)
        design[row, mod1(index, p)] = 1
    end
    return design
end

"""
    terms(fit::_RetainedResponseFit; format=:native, rule=:native)

Return the fitted separate response-intercept formula for a retained
Poisson, binomial, NB1, NB2, Beta or Gamma fit. A grouped binomial outcome
retains both count terms in its left-hand side. Names follow the selected model frame view.
"""
function terms(object::_RetainedResponseFit; format=:native, rule=:native)
    _check_training_design_rule(rule)
    outcome, response = _retained_training_columns(object, format)
    return _retained_outcome_terms(outcome, response)
end

function _retained_outcome_terms(outcome, response)
    lhs = outcome isa Symbol ? Term(outcome) : _retained_binomial_term(outcome)
    return lhs ~ (StatsModels.ConstantTerm(0) + Term(response))
end

function _retained_response_data(fit::Union{PoissonFit,NBGroupedFit,NB1GroupedFit,BinomialFit}, Y, trials)
    counts, mask = _laplace_count_postfit(Y)
    options = fit isa BinomialFit ? (; N = trials, mask) : (; mask)
    return Int.(counts), options
end

function _retained_response_data(fit::Union{BetaGroupedFit,GammaGroupedFit}, Y, _)
    return coalesce.(Y, _ci_missing_placeholder(fit)), (; mask = observed_mask(Y))
end

function _retained_dispersion_groups(family, groups, p)
    if ismissing(groups)
        return family isa Gamma ? ones(Int, p) : :species
    elseif groups === nothing
        return family isa NB1 ? :species : ones(Int, p)
    end
    return groups
end

function _retained_training_predict(object::_RetainedResponseFit, scale, format; fixed)
    if fixed
        β = object.fit.β
        values = repeat(β, 1, length(object.units))
        object.fit.offset === nothing || (values .+= object.fit.offset)
        scale === :response && (values = linkinv.(Ref(object.fit.link), values))
    else
        Y, options = _retained_response_data(object.fit, object.responses, object.trials)
        values = predict(object.fit, Y; type = scale, options...)
    end
    format === :native && return values
    return _bridge_prediction_view(values, format, string.(object.response_labels), string.(object.units))
end

function _retained_training_prediction_se(object, scale, format, fixed, se_key)
    fit = object.fit
    _retained_ordinary_laplace(fit) ||
        throw(ArgumentError("Prediction standard errors require an ordinary retained Laplace fit without active weights or penalties."))
    format in (:native, :r_matrix, :r_table) ||
        throw(ArgumentError("Use format = :native, :r_matrix, or :r_table for training standard errors."))
    points = _retained_training_predict(object, scale, :native; fixed)
    intercept_se = map(diag(vcov(object))) do var
        return isfinite(var) && var >= 0 ? sqrt(var) : missing
    end
    any(ismissing, intercept_se) &&
        @warn "Prediction standard errors are unavailable for fixed effects with unusable fitted covariance."
    errors = repeat(intercept_se, 1, length(object.units))
    if scale === :response
        derivative = fit.link isa LogitLink ? points .* (1 .- points) : points
        errors .*= derivative
    end
    if format === :r_table
        rows = _retained_report_rows(object)
        index = CartesianIndices(points)[rows]
        label = object.source_order === nothing ? :trait : object.response_key
        keyed = _known_scale_dep_table(object.unit_key, label,
            [object.units[i[2]] for i in index],
            string.([object.response_labels[i[1]] for i in index]), vec(points)[rows])
        haskey(keyed, se_key) &&
            throw(ArgumentError("Prediction standard error column conflicts with a fitted label."))
        return merge(keyed, NamedTuple{(se_key,)}((vec(errors)[rows],)))
    end
    if format === :r_matrix
        labels, units = string.(object.response_labels), string.(object.units)
        points = _bridge_prediction_view(points, format, labels, units)
        errors = _bridge_prediction_view(errors, format, labels, units)
    end
    return merge((; est = points), NamedTuple{(se_key,)}((errors,)))
end

function _retained_fixed_prediction(re_form)
    (re_form === :zero || ismissing(re_form)) && return true
    (re_form === nothing || re_form === :all) && return false
    re_form isa Real && !(re_form isa Bool) && iszero(re_form) && return true
    if Meta.isexpr(re_form, :call, 2) && first(re_form.args) === :~
        isequal(re_form.args[2], 0) && return true
        re_form.args[2] === Symbol(".") && return false
    end
    @warn "Unsupported re_form. Including the fitted latent effects."
    return false
end

function _retained_fresh_offset(object, columns, offset, n)
    if object.fit.offset === nothing
        offset === nothing || throw(ArgumentError("The fitted model has no offset."))
        return nothing
    end
    name = object.offset_column
    if offset === nothing
        name === nothing && throw(ArgumentError("Supply offset for the fresh rows."))
        offset = get(columns, name, nothing)
        offset === nothing && throw(ArgumentError("Supply the fitted offset column `$name` in newdata."))
    end
    offset isa Real && (offset = fill(offset, n))
    offset isa AbstractVector || throw(ArgumentError("Use a scalar or a vector for fresh offsets."))
    length(offset) == n || throw(DimensionMismatch("Supply one offset per fresh row."))
    all(x -> x isa Real && isfinite(Float64(x)), offset) ||
        throw(ArgumentError("Fresh offsets must be finite numbers."))
    return Float64.(offset)
end

function _retained_fresh_predictions(object, columns, scale, fixed, format; offset=nothing)
    unit_key = object.unit_key
    preferred = object.source_order === nothing && format === :r_table ? :trait :
                object.response_key
    choices = (preferred, :response, :trait)
    selected = findfirst(key -> key !== unit_key && haskey(columns, key), choices)
    selected === nothing && throw(ArgumentError("Supply stacked newdata with response labels."))
    responses = columns[choices[selected]]
    units = get(columns, unit_key, nothing)
    conditional = !fixed && size(_loadings(object.fit), 2) > 0
    conditional && units === nothing && throw(ArgumentError(
        "Conditional newdata prediction needs the fitted grouping column `$unit_key`."))
    units === nothing || length(units) == length(responses) ||
        throw(ArgumentError("The unit and response columns must have the same length."))

    fitted_label = Dict(string(value) => i for (i, value) in enumerate(object.response_labels))
    rows = [ismissing(value) ? 0 : get(fitted_label, string(value), 0) for value in responses]
    unknown = findfirst(i -> rows[i] == 0 && !ismissing(responses[i]), eachindex(rows))
    unknown === nothing || throw(ArgumentError("Unseen response level: $(repr(responses[unknown]))."))
    exposure = _retained_fresh_offset(object, columns, offset, length(rows))
    β = object.fit.β
    estimate = any(iszero, rows) ? [i == 0 ? missing : β[i] for i in rows] : β[rows]

    if conditional
        keys = _known_scale_dep_unit_key.(object.units)
        allunique(keys) || throw(ArgumentError("Fitted unit labels are ambiguous in newdata."))
        index = Dict(key => i for (i, key) in enumerate(keys))
        positions = [ismissing(key) ? 0 : get(index, _known_scale_dep_unit_key(key), 0) for key in units]
        fallback = count(iszero, positions)
        fallback > 0 && @info "Fresh rows with unseen or missing unit labels use fixed effects." count=fallback
        if any(!iszero, positions)
            format === :r_table && @info "Re-added fitted unit latent effects for known units."
            latent = _retained_raw_scores(object)
            Λ = _loadings(object.fit)
            for i in eachindex(positions)
                j, unit = rows[i], positions[i]
                if j != 0 && unit != 0
                    estimate[i] += dot(view(Λ, j, :), view(latent, unit, :))
                end
            end
        end
    end

    exposure === nothing || (estimate .+= exposure)
    if scale === :response
        estimate = map(η -> ismissing(η) ? missing : linkinv(object.fit.link, η), estimate)
    end
    return (; rows, responses, units, estimate)
end

function _retained_fresh_predict(object, fresh, scale, fixed, format; offset=nothing)
    format in (:native, :table, :r_table, :r_vector) || throw(ArgumentError(
        "Use format = :native, :table, :r_table, or :r_vector for newdata."))
    columns = Tables.columntable(fresh)
    (; responses, units, estimate) = _retained_fresh_predictions(
        object, columns, scale, fixed, format; offset)
    format === :r_vector && return estimate
    if format === :r_table
        haskey(columns, :est) && @info "newdata contains est. Replacing it with predicted estimates."
        return merge(map(copy, Base.structdiff(columns, NamedTuple{(:est,)})), (; est = estimate))
    end
    labels = map(x -> ismissing(x) ? missing : string(x), responses)
    units === nothing && return (; response = labels, est = estimate)
    unit_key = object.unit_key
    label = unit_key === :response ? :trait : :response
    return _known_scale_dep_table(unit_key, label, copy(units), labels, estimate)
end

"""
    predict(fit::_RetainedResponseFit, data=nothing; newdata=nothing, type=:response,
            re_form=nothing, format=:native, se_fit=nothing, offset=nothing)

Predict on retained training data or a stacked table of fresh response labels.
A fresh row with a fitted unit uses its fitted latent effect. Unseen or
missing unit labels use the response intercept. Supply `re_form = :zero`
for fixed effects alone. New-data standard errors are unavailable.
For an offset fit, put the original named offset column in fresh data
or supply `offset` as a scalar or row-aligned vector.

The default training result remains a response-by-unit matrix.
For fresh data, `format = :r_table` returns the supplied columns with
an `est` column. Use `format = :r_vector` to return just the estimates.

Request training-row Wald standard errors with `se_fit = true` on an
ordinary retained Laplace fit. The calculation uses the fixed intercept
covariance with the fitted latent effects held fixed. The default
result gives estimate and standard error matrices. Use
`format = :r_table` to obtain the fitted keys, `est` and `se.fit`, following
the fit's missing-response policy.
"""
function predict(object::_RetainedResponseFit, data = nothing;
                 newdata = nothing, type = :response, format = :native,
                 re_form = nothing, var"re.form" = nothing,
                 se_fit = nothing, var"se.fit" = nothing, offset=nothing)
    data === nothing || newdata === nothing ||
        throw(ArgumentError("Supply newdata once, positionally or by keyword."))
    re_form === nothing || var"re.form" === nothing ||
        throw(ArgumentError("Supply only one of re_form and re.form."))
    se_fit === nothing || var"se.fit" === nothing ||
        throw(ArgumentError("Supply only one of se_fit and se.fit."))
    se = something(se_fit, var"se.fit", false)
    se isa Bool || throw(ArgumentError("se_fit must be a Bool."))
    scale = _bridge_prediction_scale(type, nothing)
    fixed = _retained_fixed_prediction(something(re_form, var"re.form", :all))
    fresh = data === nothing ? newdata : data
    se && fresh !== nothing && throw(ArgumentError("Prediction standard errors require training rows."))
    fresh === nothing || return _retained_fresh_predict(object, fresh, scale, fixed, format; offset)
    offset === nothing || throw(ArgumentError("Training prediction uses the fitted offset. Supply newdata to replace it."))
    se_key = format === :r_table || var"se.fit" !== nothing ? Symbol("se.fit") : :se_fit
    se && return _retained_training_prediction_se(object, scale, format, fixed, se_key)
    return _retained_training_predict(object, scale, format; fixed)
end

function fitted(object::_RetainedResponseFit; newdata = nothing, kwargs...)
    newdata === nothing || throw(ArgumentError("Use predict to obtain estimates on newdata."))
    return predict(object; kwargs...)
end

function residuals(object::_RetainedResponseFit{<:PoissonFit}; type=nothing, kwargs...)
    if type !== nothing && Symbol(type) === :randomized_quantile
        return _retained_poisson_cdf_report(object; kwargs...)
    end
    options = type === nothing ? (; kwargs...) : (; type, kwargs...)
    _retained_simulation_rank_requested(options) && return _retained_simulation_rank(object; options...)
    return residuals(object.fit, object.responses; options...)
end
function residuals(object::_RetainedResponseFit{<:Union{BinomialFit,_RetainedGroupedFit}}; type=nothing, kwargs...)
    if type !== nothing && Symbol(type) === :randomized_quantile
        return _retained_grouped_cdf_report(object; kwargs...)
    end
    options = type === nothing ? (; kwargs...) : (; type, kwargs...)
    return _retained_native_residuals(object; options...)
end

"""
    residuals(fit::_RetainedResponseFit; type=:simulation_rank, scale=:normal,
              seed=nothing, nsim=nothing, ndraws=nothing, response=nothing,
              condition_on_RE=true)

Compare retained responses with fitted-model draws. Extract row numbers,
response labels, missing statuses, and residuals with `diagnostic_table`.
For `type = :simulation_rank`, the default is 50 conditional draws. Set
`scale = :uniform` for fractional ranks and `condition_on_RE = false` to
redraw latent effects. Seeded ranks use a second stream after selecting
responses. Unmeasured retained rows have missing ranks. Omitting `type`
returns the native residual matrix. Use `type = :randomized_quantile`
for the exact conditional family CDF. Poisson, binomial, NB1 and NB2
randomize within each CDF interval. Gamma and Beta use a single
CDF value. Grouped binomial uses the trial total at each fitted cell.
"""
residuals(object::_RetainedResponseFit; kwargs...) =
    _retained_native_residuals(object; kwargs...)

function _retained_native_residuals(object; kwargs...)
    _retained_simulation_rank_requested(kwargs) && return _retained_simulation_rank(object; kwargs...)
    Y, options = _retained_response_data(object.fit, object.responses, object.trials)
    result = residuals(object.fit, Y; kwargs..., options...)
    if object.fit isa BinomialFit && options.mask !== nothing
        result[.!options.mask] .= NaN
    end
    return result
end

# `cbind` is formula syntax. Its two columns are read by the same count
# parser that the wide route uses, without evaluating a Julia cbind call.
function _fit_quoted_long_binomial(formula, data; family, response, unit, kwargs...)
    _, lhs, rhs = formula.args
    rhs === 1 || throw(ArgumentError("Use cbind(successes, failures) ~ 1 and specify latent rank with K."))
    spec = _wide_response_term(lhs, family)
    term = _retained_binomial_term(_RetainedBinomialOutcome(spec.success, spec.other, spec.total))
    return gllvm(FormulaTerm(term, StatsModels.ConstantTerm(1)), data; family, response, unit, kwargs...)
end

function predict_missing(object::_RetainedResponseFit; type = :link, se::Bool = false,
                         se_route = :quad, format = :native,
                         n_sim = 2000, sim_seed = nothing,
                         n_boot = 200, boot_seed = nothing, boot_dgp = :ml)
    scale = _bridge_prediction_scale(type, nothing)
    format in (:native, :r_table) || throw(ArgumentError("format must be :native or :r_table."))
    Symbol(se_route) in (:quad, :joint, :joint_load, :sim, :boot) ||
        throw(ArgumentError("Unknown missing-response se_route."))
    Symbol(boot_dgp) in (:ml, :reml) || throw(ArgumentError("boot_dgp must be :ml or :reml."))
    se && throw(ArgumentError("Missing-response standard errors are available only for Gaussian fits."))
    Y = object.responses
    cells = object.report_missing ? findall(ismissing, Y) : CartesianIndex{2}[]
    model = LinearIndices(Y)[cells]
    if object.source_order === nothing
        original = [cell[2] for cell in cells]
        response_key = format === :r_table ? :trait : object.response_key
    else
        source = object.source_order[model]
        order = sortperm(source)
        cells = cells[order]
        original = source[order]
        model = copy(original)
        response_key = object.response_key
    end
    keys = (:original_row, :model_row, object.unit_key, response_key, :est)
    allunique(keys) || throw(ArgumentError("The unit and response labels conflict with the report's column names."))
    units = object.units[[cell[2] for cell in cells]]
    labels = object.response_labels[[cell[1] for cell in cells]]
    estimate = isempty(cells) ? Float64[] : predict(object; type = scale)[cells]
    return NamedTuple{keys}((original, model, units, labels, estimate))
end

function _retained_score_loadings(fit, level, format, loading_signs)
    tier = _replicated_score_tier(level)
    format in (:matrix, :native) || throw(ArgumentError("Use format = :native or :matrix."))
    raw = _loadings(fit.fit)
    rank = size(raw, 2)
    (tier === :unit_obs || rank == 0) && return nothing
    if loading_signs !== nothing
        loading_signs isa Union{Tuple,AbstractVector} && length(loading_signs) == rank &&
            all(s -> s isa Real && !(s isa Bool) && abs(s) == 1, loading_signs) ||
            throw(ArgumentError("Supply one +1 or -1 loading sign per fitted axis."))
    end
    signs = loading_signs === nothing ? ones(Int, rank) : collect(loading_signs)
    return (; Λ = raw .* transpose(signs), signs, axes_names = Tuple("LV$j" for j in 1:rank))
end

_retained_raw_scores(fit::_RetainedResponseFit{<:PoissonFit}) =
    getLV(fit.fit, fit.responses; rotate = false)

function _retained_raw_scores(fit::_RetainedResponseFit)
    Y, options = _retained_response_data(fit.fit, fit.responses, fit.trials)
    return getLV(fit.fit, Y; rotate = false, options...)
end

function _retained_ordination(fit, coordinates, component, level_order)
    indices = if fit.source_order === nothing && !fit.report_missing
        findall(column -> any(!ismissing, column), eachcol(fit.responses))
    else
        eachindex(fit.units)
    end
    positions, _ = _twolevel_sim_order(fit.units[indices], level_order, :level_order)
    order = indices[invperm(positions)]
    score = component == "mean" ? zeros(length(order), length(coordinates.signs)) :
        _retained_raw_scores(fit)[order, :] .* transpose(coordinates.signs)
    row_id = _known_scale_dep_unit_key.(fit.units[order])
    return (; score, row_id, order, coordinates.Λ, coordinates.axes_names)
end

"""
    extract_ordination(fit::_RetainedResponseFit; level=:unit, component=:total,
                       format=:matrix, level_order=nothing, loading_signs=nothing)

Return fitted unit scores, response loadings and unit labels for a retained
Poisson, binomial, NB1, NB2, Beta or Gamma fit. The separate response-intercept
model has zero mean scores. Absent tiers return `nothing`.
"""
function extract_ordination(fit::_RetainedResponseFit; level = :unit, component = :total,
                            format = :matrix, level_order = nothing, loading_signs = nothing)
    component = _sigma_choice(component, "component", ("total", "innovation", "mean"))
    coordinates = _retained_score_loadings(fit, level, format, loading_signs)
    coordinates === nothing && return nothing
    ord = _retained_ordination(fit, coordinates, component, level_order)
    scores = _replicated_score_matrix(ord.score, ord.row_id, ord.axes_names, format)
    loadings = _replicated_score_matrix(ord.Λ, string.(fit.response_labels), ord.axes_names, format)
    return (; scores, loadings, ord.row_id)
end

# Add the propagated fixed-parameter uncertainty to the conditional score
# covariance. The outer information comes from the fitted Laplace objective.
_retained_score_family(::PoissonFit, _) = Poisson()
_retained_score_family(::BinomialFit, _) = Binomial()
_retained_score_family(::NBGroupedFit, logdisp) = NegativeBinomial(exp(logdisp), 0.5)
_retained_score_family(::GammaGroupedFit, logdisp) = Gamma(exp(logdisp), 1.0)
_retained_score_family(::BetaGroupedFit, logdisp) = Beta(exp(logdisp), 1.0)

function _retained_score_loss(fit, point, n, y)
    family = _retained_score_family(fit, point[2])
    η = _clamp_eta(fit.link, point[1])
    μ = _clamp_mu(family, linkinv(fit.link, η))
    return -_glm_logpdf(family, μ, n, y)
end

function _retained_score_loss(fit::NB1GroupedFit, point, _, y)
    η = _clamp_eta(fit.link, point[1])
    μ = max(linkinv(fit.link, η), 1e-12)
    return -_nb2_logpdf_mean(μ, μ / exp(point[2]), Int(y))
end

function _retained_score_information(fit, y, n, mask, z, θ, loading_indices; offset=nothing)
    Λ = fit.Λ
    p, rank = size(Λ)
    dispersion_start = p + length(loading_indices)
    η = fit.β + Λ * z
    offset === nothing || (η .+= offset)
    gradient = zeros(p)
    curvature = zeros(p)
    mixed = zeros(rank, length(θ))
    for j in eachindex(y)
        (mask === nothing || mask[j]) || continue
        dispersion_index = fit isa _RetainedGroupedFit ? dispersion_start + fit.group[j] : 0
        point = [η[j], iszero(dispersion_index) ? 0.0 : θ[dispersion_index]]
        trials = n === nothing ? 1 : n[j]
        loss = x -> _retained_score_loss(fit, x, trials, y[j])
        gradient[j] = ForwardDiff.gradient(loss, point)[1]
        H = ForwardDiff.hessian(loss, point)
        curvature[j] = H[1, 1]
        loading = view(Λ, j, :)
        mixed[:, j] .= curvature[j] .* loading
        if !iszero(dispersion_index)
            view(mixed, :, dispersion_index) .+= H[1, 2] .* loading
        end
    end
    for (column, index) in enumerate(loading_indices)
        j, k = Tuple(index)
        view(mixed, :, p + column) .= z[k] .* view(mixed, :, j)
        mixed[k, p + column] += gradient[j]
    end
    return Symmetric(I + Λ' * (curvature .* Λ)), mixed
end

function _retained_score_se_unavailable(scores)
    @warn "Marginal score standard errors are unavailable because the fitted information is unusable."
    return fill(NaN, size(scores))
end

function _retained_score_se(object, ord, signs)
    fit = object.fit
    Y, options = _retained_inference_data(object, (;))
    adapter = _family_ci(fit, Y; options...)
    H = _family_hessian(adapter)
    all(isfinite, H) || return _retained_score_se_unavailable(ord.score)
    fixed = cholesky(Symmetric(H); check = false)
    issuccess(fixed) || return _retained_score_se_unavailable(ord.score)
    indices = CartesianIndices(fit.Λ)[pack_lambda(LinearIndices(fit.Λ))]
    trials = get(options, :N, nothing)
    errors = similar(ord.score)
    for (position, unit) in enumerate(ord.order)
        z = ord.score[position, :] .* signs
        y = view(Y, :, unit)
        mask = options.mask === nothing ? nothing : view(options.mask, :, unit)
        n = trials === nothing ? nothing : view(trials, :, unit)
        offset = fit.offset === nothing ? nothing : view(fit.offset, :, unit)
        A, mixed = _retained_score_information(fit, y, n, mask, z, adapter.θ, indices; offset)
        (all(isfinite, A) && all(isfinite, mixed)) || return _retained_score_se_unavailable(ord.score)
        conditional = cholesky(A; check = false)
        issuccess(conditional) || return _retained_score_se_unavailable(ord.score)
        jacobian = conditional \ mixed
        propagated = sum(jacobian .* (fixed \ jacobian')'; dims = 2)
        variances = diag(inv(conditional)) + vec(propagated)
        all(v -> isfinite(v) && v >= 0, variances) || return _retained_score_se_unavailable(ord.score)
        errors[position, :] .= sqrt.(variances)
    end
    return errors
end

"""
    getLV(fit::_RetainedResponseFit; level=:unit, rotate=:none, se=false,
          format=:matrix, level_order=nothing, loading_signs=nothing)

Return point scores on the fitted unit tier, optionally using varimax or
promax. Supply `level_order` to reproduce a reference factor order and
`loading_signs` to align signed axes with a reference fit. Use
`se = true` with unrotated scores to return marginal Wald standard
errors, including uncertainty in the fitted parameters.
"""
function getLV(fit::_RetainedResponseFit; level = :unit, rotate = :none, se::Bool = false,
               format = :matrix, level_order = nothing, loading_signs = nothing)
    method = _sigma_choice(rotate, "rotate", ("none", "varimax", "promax"))
    se && method != "none" && throw(ArgumentError("Use rotate = :none for score standard errors."))
    coordinates = _retained_score_loadings(fit, level, format, loading_signs)
    coordinates === nothing && return nothing
    ord = _retained_ordination(fit, coordinates, "total", level_order)
    values = method == "none" ? ord.score : _replicated_rotation(ord, method).scores
    scores = _replicated_score_matrix(values, ord.row_id, ord.axes_names, format)
    se || return scores
    errors = _retained_score_se(fit, ord, coordinates.signs)
    return (; scores, se = _replicated_score_matrix(errors, ord.row_id, ord.axes_names, format))
end

"""
    getLoadings(fit::_RetainedResponseFit; level=:unit, rotate=:none,
                format=:matrix, loading_signs=nothing)

Return response-by-axis loadings in the same orientation as `getLV`.
"""
function getLoadings(fit::_RetainedResponseFit; level = :unit, rotate = :none,
                     format = :matrix, loading_signs = nothing)
    method = _sigma_choice(rotate, "rotate", ("none", "varimax", "promax"))
    coordinates = _retained_score_loadings(fit, level, format, loading_signs)
    coordinates === nothing && return nothing
    (; Λ, axes_names) = coordinates
    ord = (; Λ, score = zeros(0, size(Λ, 2)))
    loadings = method == "none" ? Λ : _replicated_rotation(ord, method).Lambda
    return _replicated_score_matrix(loadings, string.(fit.response_labels), axes_names, format)
end

function extract_latent_scores(fit::_RetainedResponseFit; format = :native, kwargs...)
    ord = extract_ordination(fit; component = :innovation, format, kwargs...)
    return ord === nothing ? nothing : ord.scores
end

extract_loadings(fit::_RetainedResponseFit; kwargs...) = getLoadings(fit; kwargs...)

function _retained_inference_data(object::_RetainedResponseFit, kwargs)
    for key in (:y, :Y, :X, :N, :mask, :offset)
        haskey(kwargs, key) && throw(ArgumentError(
            "This fit uses its stored training data for inference. Omit $key."))
    end
    Y, options = _retained_response_data(object.fit, object.responses, object.trials)
    offset = object.fit.offset
    return Y, offset === nothing ? options : merge(options, (; offset))
end

_retained_fixed_terms(object) = ["beta[$i]" for i in eachindex(object.response_labels)]

"""
    vcov(fit::_RetainedResponseFit; parm=:fixed, corr=false, format=:native, kwargs...)

Estimate the covariance of the retained fit's response intercepts. Use
`parm = nothing` for the full working-scale covariance, or use native
Julia parameter selectors. For the fixed block, `format = :matrix`
labels both axes with the fitted response-intercept design names.
"""
function StatsAPI.vcov(object::_RetainedResponseFit; parm = :fixed, corr::Bool = false,
                       format::Symbol = :native, kwargs...)
    format in (:native, :matrix) || throw(ArgumentError("Use format = :native or :matrix."))
    format === :matrix && parm !== :fixed &&
        throw(ArgumentError("The named covariance matrix requires parm = :fixed."))
    Y, options = _retained_inference_data(object, kwargs)
    selection = parm === :fixed ? _retained_fixed_terms(object) : parm
    covariance = vcov(object.fit, Y; parm = selection, options..., kwargs...)
    if corr
        variances = diag(covariance)
        valid = isfinite.(variances) .& (variances .> 0)
        result = fill(NaN, size(covariance))
        result[valid, valid] = _cov2cor(covariance[valid, valid])
        for i in findall(valid)
            result[i, i] = 1.0
        end
        covariance = result
    end
    format === :native && return covariance
    _, response = _retained_training_columns(object, :r_table)
    labels = string.(response, object.response_labels)
    return _GaussianNamedMatrix(covariance, labels, Tuple(labels))
end

"""
    stderror(fit::_RetainedResponseFit; parm=:fixed, kwargs...)

Return the Wald standard errors of the retained fit's response intercepts.
Use `parm = nothing` for the full working-scale parameter set.
"""
function StatsAPI.stderror(object::_RetainedResponseFit; parm = :fixed, kwargs...)
    _stderror_wald_only(kwargs)
    Y, options = _retained_inference_data(object, kwargs)
    selection = parm === :fixed ? _retained_fixed_terms(object) : parm
    return stderror(object.fit, Y; parm = selection, options..., kwargs...)
end

const _RetainedSummaryFit = Union{PoissonFit,BinomialFit,_RetainedGroupedFit}

"""
    summary(fit::_RetainedResponseFit; rule = :native, se = true)

Use `rule = :gllvmtmb` on retained Laplace fits with separate response
intercepts for log-link Poisson, NB1, NB2 and Gamma, and logit binomial
and Beta. The report contains the fixed-effect table, fitted unit covariance
and communality, and counts missing responses on the original grid.
Grouped binomial Wald standard errors use the fitted trials. For NB1,
NB2, Beta and Gamma, communality uses each response's fitted dispersion group.
Fit a rectangular wide or stacked table with `keep_data = true`.

The fixed-effect table uses the fitted Wald information. Set `se = false`
to skip calculating it for the report. The default `rule = :native` gives
the Julia object summary.
"""
function Base.summary(object::_RetainedResponseFit{<:_RetainedSummaryFit};
                      rule::Symbol = :native, se::Bool = true)
    rule === :native && return invoke(summary, Tuple{Any}, object)
    rule === :gllvmtmb || throw(ArgumentError("Use rule = :native or :gllvmtmb."))
    fit = object.fit
    _retained_ordinary_laplace(fit) || throw(ArgumentError(
        "Use an ordinary Laplace fit without weights, penalties or latent predictors. This report accepts log-link Poisson, NB1, NB2 and Gamma, or logit binomial and Beta."))
    labels = string.(object.response_labels)
    _, response_key = _retained_training_columns(object, :r_table)
    Y, options = _retained_inference_data(object, (;))
    p, rank = size(fit.Λ)
    total = length(Y)
    observed = options.mask === nothing ? total : count(options.mask)
    header = (; n_traits = p, n_sites = length(object.units), nobs = observed,
                use = (; rr_B = rank > 0), estimator = "ML", engine = "Laplace",
                logLik = loglikelihood(object), converged = fit.converged)
    wald = se ? confint(fit, Y; parm = _retained_fixed_terms(object), options...) : nothing
    available = se && wald.pd_hessian && all(isfinite, wald.se)
    reason = !se ? "standard-error calculation skipped for this summary" :
             available ? nothing : "the fitted information did not provide usable Wald standard errors"
    se_status = (; available, reason)
    standard_errors = available ? wald.se : fill(NaN, p)
    fixef = (; term = string.(response_key, labels), Estimate = coef(fit),
              var"Std.Err" = standard_errors, status = fill("estimated", p))
    Sigma_B, communality_B = _retained_summary_covariance(object, Y, options, labels)
    report = (; header, fixef, Sigma_B, communality_B, se_status)
    observed == total && return report
    model_rows = object.report_missing ? total : observed
    row_report = (; response = object.report_missing ? "include" : "drop",
                    counts = (; n_total = total, n_model_rows = model_rows,
                               n_observed = observed, n_missing_response = total - observed,
                               n_dropped = total - model_rows))
    return merge(report, (; missing = row_report))
end

_retained_ordinary_laplace(fit::PoissonFit) =
    fit.link isa LogLink && fit.weights === nothing && fit.integration === nothing && fit.alpha_lv === nothing
_retained_ordinary_laplace(fit::BinomialFit) =
    fit.link isa LogitLink && fit.loading_ridge == Inf && fit.integration === nothing && fit.alpha_lv === nothing
_retained_ordinary_laplace(fit::Union{NB1GroupedFit,NBGroupedFit,GammaGroupedFit}) = fit.link isa LogLink
_retained_ordinary_laplace(fit::BetaGroupedFit) = fit.link isa LogitLink

function _retained_summary_covariance(object, Y, options, labels)
    Λ = object.fit.Λ
    size(Λ, 2) == 0 && return nothing, nothing
    covariance = Λ * Λ'
    columns = Tuple(labels)
    Sigma_B = _GaussianNamedMatrix(covariance, labels, columns)
    R_B = _GaussianNamedMatrix(_latent_correlation(covariance), labels, columns)
    variance = diag(covariance)
    residual = _retained_summary_link_residual(object.fit, Y, options, object.report_missing)
    shares = _safe_ratio.(variance, variance .+ residual)
    return (; Sigma_B, R_B), _GaussianNamedVector(shares, labels)
end

function _retained_summary_means(fit, Y, options, include_missing)
    fitted = predict(fit, Y; type = :response, options...)
    mask = include_missing ? nothing : options.mask
    means = _masked_trait_mean(fitted, mask)
    if mask !== nothing
        means[.!vec(any(mask; dims = 2))] .= NaN
    end
    return means
end

function _retained_summary_link_residual(fit::PoissonFit, Y, options, include_missing)
    means = _retained_summary_means(fit, Y, options, include_missing)
    return _link_residual_one.(Ref(Poisson()), Ref(fit.link), means, nothing)
end

_retained_summary_link_residual(fit::BinomialFit, Y, _options, _include_missing) =
    fill(_binomial_link_variance(fit), size(Y, 1))

function _retained_summary_link_residual(fit::NB1GroupedFit, Y, options, include_missing)
    means = _retained_summary_means(fit, Y, options, include_missing)
    return map(means, fit.group) do μ, group
        isfinite(μ) && μ > 0 ? log1p((1 + fit.φ[group]) / μ) : NaN
    end
end

function _retained_summary_link_residual(fit::NBGroupedFit, _Y, _options, _include_missing)
    family = NegativeBinomial()
    return [_link_residual_one(family, fit.link, 0.0, fit.r_group[group]) for group in fit.group]
end

function _retained_summary_link_residual(fit::GammaGroupedFit, _Y, _options, _include_missing)
    return _link_residual_one.(Ref(_fit_family(fit)), Ref(fit.link), 0.0, _trait_dispersion(fit))
end

function _retained_summary_link_residual(fit::BetaGroupedFit, Y, options, include_missing)
    means = _retained_summary_means(fit, Y, options, include_missing)
    return _link_residual_one.(Ref(_fit_family(fit)), Ref(fit.link), means, _trait_dispersion(fit))
end

"""
    confint(fit::_RetainedResponseFit; parm=nothing, method=:wald, format=:native, kwargs...)
    confint(fit::_RetainedResponseFit, parm; kwargs...)

Compute intervals using the stored responses, mask and binomial trial
totals. For fixed effects, use Julia labels such as `"beta[1]"` or R
labels such as `"b_fix[1]"`. Use `format = :matrix` for the named
two-column interval display. Omission of `method` selects Wald intervals.
"""
confint(object::_RetainedResponseFit; parm = nothing, kwargs...) = confint(object, parm; kwargs...)

function confint(object::_RetainedResponseFit, parm; method = :wald, level::Real = 0.95,
                 format::Symbol = :native, kwargs...)
    haskey(kwargs, :parm) && throw(ArgumentError("Supply parm either positionally or as a keyword."))
    format in (:native, :matrix) || throw(ArgumentError("Use format = :native or :matrix."))
    Y, options = _retained_inference_data(object, kwargs)
    if method isa AbstractString
        method in ("wald", "profile", "bootstrap") ||
            throw(ArgumentError("Use method = :wald, :profile or :bootstrap."))
        method = Symbol(method)
    end
    labels = parm isa AbstractString ? [parm] : parm
    r_labels = labels isa AbstractVector &&
        any(label -> label isa AbstractString && startswith(label, "b_fix["), labels)
    selection = parm
    if r_labels
        all(label -> label isa AbstractString, labels) ||
            throw(ArgumentError("Use only fixed-effect labels of the form b_fix[i]."))
        indices = sort!(unique(_fixed_effect_index.(labels)))
        all(i -> i <= length(object.response_labels), indices) ||
            throw(ArgumentError("A fixed-effect index exceeds the number of fitted response intercepts."))
        selection = ["beta[$i]" for i in indices]
    end
    intervals = confint(object.fit, Y; method, level, parm = selection, options..., kwargs...)
    format === :native && return intervals
    rows = r_labels ? replace.(intervals.term, "beta[" => "b_fix[") : string.(intervals.term)
    return _confidence_matrix(intervals, rows, level)
end

function _retained_report_rows(object::_RetainedResponseFit)
    object.report_missing || return _retained_measured_rows(object)
    return object.source_order === nothing ? (1:length(object.responses)) :
           sortperm(object.source_order)
end

function _retained_simulation_units(object::_RetainedResponseFit, level_order)
    active = if object.source_order === nothing && !object.report_missing
        findall(column -> any(!ismissing, column), eachcol(object.responses))
    else
        eachindex(object.units)
    end
    order, nlevels = _twolevel_sim_order(object.units[active], level_order, :level_order)
    positions = zeros(Int, length(object.units))
    positions[active] = order
    return positions, nlevels
end

function _retained_simulation_draw(::PoissonFit, rng, stream, mean, _trials, _dispersion)
    return stream === nothing ? rand(rng, Poisson(mean)) : _r_poisson!(stream, Float64(mean))
end

function _retained_simulation_draw(::BinomialFit, rng, stream, probability, trials, _dispersion)
    return stream === nothing ? rand(rng, Binomial(trials, probability)) :
           _r_binomial!(stream, trials, Float64(probability))
end

_retained_simulation_draw(fit::_RetainedGroupedFit, rng, stream, mean, _, dispersion) =
    _bridge_grouped_draw(fit, rng, stream, mean, dispersion)

function _retained_fresh_binomial_trials(object, columns, nrows)
    if haskey(columns, :weights)
        trials = columns.weights
        length(trials) == nrows &&
            all(n -> n isa Real && !(n isa Bool) && isinteger(n) &&
                     1 <= n <= typemax(Int), trials) ||
            throw(ArgumentError("Supply one positive whole-number trial total per newdata row in weights."))
        return Int.(trials)
    end
    object.trials === nothing && return fill(1, nrows)
    cells = _retained_report_rows(object)
    # R assigns one trial to included rows whose paired outcome was masked.
    totals = ifelse.(ismissing.(object.responses[cells]), 1, object.trials[cells])
    common = first(totals)
    all(==(common), totals) || throw(ArgumentError(
        "The fitted binomial trials vary. Supply the trial total for each newdata row in weights."))
    return fill(Int(common), nrows)
end

_retained_fresh_draw(fit, rng, stream, mean, trials, dispersion) =
    _retained_simulation_draw(fit, rng, stream, mean, trials, dispersion)

function _retained_fresh_draw(::BetaGroupedFit, rng, stream, mean, _, precision)
    a, b = mean * precision, (1 - mean) * precision
    stream === nothing || return _r_beta!(stream, a, b)
    # At an endpoint the fitted beta law is a point mass, as in R's sampler.
    iszero(a) && return 0.0
    iszero(b) && return 1.0
    return rand(rng, Beta(a, b))
end

function _simulate_retained_fresh(object, data, replicates, seed, rng; offset=nothing)
    fit = object.fit
    columns = Tables.columntable(data)
    prediction = _retained_fresh_predictions(object, columns, :link, false, :r_vector; offset)
    eta = prediction.estimate
    isempty(eta) && throw(ArgumentError("Supply at least one newdata row for simulation."))
    all(value -> !ismissing(value) && isfinite(value), eta) || throw(ArgumentError(
        "Fresh simulation requires a known response label and a finite predictor on every row."))
    means = linkinv.(Ref(fit.link), eta)
    trials = fit isa BinomialFit ? _retained_fresh_binomial_trials(object, columns, length(eta)) : nothing
    dispersion = fit isa _RetainedGroupedFit ? _bridge_grouped_dispersion(fit)[prediction.rows] : nothing
    dispersion === nothing || all(x -> isfinite(x) && x > 0, dispersion) ||
        throw(ArgumentError("Selected response dispersion or shape must be positive and finite."))

    seeded = _coefficient_seed(seed)
    stream = seeded === nothing ? nothing : _RUniformStream(seeded)
    generator = something(rng, default_rng())
    draws = Matrix{Float64}(undef, length(eta), Int(replicates))
    for replicate in axes(draws, 2), row in eachindex(eta)
        total = trials === nothing ? 1 : trials[row]
        parameter = dispersion === nothing ? nothing : dispersion[row]
        draws[row, replicate] = _retained_fresh_draw(fit, generator, stream, means[row], total, parameter)
    end
    # R's replicate simplifies a one-row result to a vector before as.matrix.
    return length(eta) == 1 ? reshape(draws, :, 1) : draws
end

"""
    simulate(fit::_RetainedResponseFit, count=nothing; nsim=nothing, seed=nothing,
             condition_on_RE=false, rng=nothing, newdata=nothing,
             loading_signs=nothing, level_order=nothing, offset=nothing)

Simulate responses in the retained training row order. The result is a
matrix with one column per draw. The default redraws the fitted latent
tier. Set `condition_on_RE = true` to keep the fitted latent scores.
Masked responses on the include route consume draws and return `missing`.
The drop route omits those rows before drawing.

Use `seed` for the R stream or supply a Julia random number generator
with `rng`. Omitting the count draws one replicate. For marginal simulations, use
`level_order` to supply the reference factor order and `loading_signs`
to align the reported loading axes with a reference fit.

Supply stacked `newdata` with known response labels. NB1, NB2, Gamma and
Beta draws use each selected response's fitted dispersion or shape.
Both values of `condition_on_RE` use fitted modes for known units and fixed
effects for unseen or missing unit labels. Fresh grouped binomial rows use
`newdata.weights` for positive whole-number trial totals when the fitted
totals vary. Other families ignore this column. Draws follow the input row order,
including repeats. On offset fits, fresh rows supply the fitted offset
column or an explicit row-aligned `offset`. For one fresh row, the result follows R's single-column
layout with one row per draw.
"""
function simulate(object::_RetainedResponseFit, count=nothing; nsim=nothing, seed=nothing,
                  condition_on_RE::Bool=false, rng=nothing, newdata=nothing,
                  loading_signs=nothing, level_order=nothing, offset=nothing)
    count === nothing || nsim === nothing ||
        throw(ArgumentError("Supply the number of simulations once, either positionally or as nsim."))
    replicates = something(nsim, count, 1)
    replicates isa Real && !(replicates isa Bool) && isinteger(replicates) &&
        1 <= replicates <= typemax(Int) ||
        throw(ArgumentError("nsim must be a positive integer."))
    seed === nothing || rng === nothing || throw(ArgumentError("Supply either seed or rng."))
    rng === nothing || rng isa AbstractRNG ||
        throw(ArgumentError("rng must be a Julia random number generator."))

    if newdata !== nothing
        loading_signs === nothing && level_order === nothing || throw(ArgumentError(
            "Supply loading_signs or level_order only for marginal training simulations."))
        return _simulate_retained_fresh(object, newdata, replicates, seed, rng; offset)
    end
    offset === nothing || throw(ArgumentError("Training simulation uses the fitted offset."))

    fit = object.fit
    p = size(object.responses, 1)
    rank = size(_loadings(fit), 2)
    redraw = !condition_on_RE && rank > 0
    if !redraw && !(loading_signs === nothing && level_order === nothing)
        throw(ArgumentError("Supply loading_signs or level_order when redrawing a fitted latent tier."))
    end
    if redraw
        coordinates = _retained_score_loadings(object, :unit, :native, loading_signs)
        Λ = coordinates.Λ
        slots, nlevels = _retained_simulation_units(object, level_order)
    end

    seeded = _coefficient_seed(seed)
    stream = seeded === nothing ? nothing : _RUniformStream(seeded)
    generator = something(rng, default_rng())
    dispersion = fit isa _RetainedGroupedFit ? _bridge_grouped_dispersion(fit) : nothing
    if dispersion !== nothing
        all(x -> isfinite(x) && x > 0, dispersion) ||
            throw(ArgumentError("Fitted dispersion or shape must be positive and finite."))
    end

    rows = _retained_report_rows(object)
    measured = .!ismissing.(object.responses[rows])
    # R uses one trial for an unmeasured grouped-binomial row and masks
    # the response only after the stream has advanced.
    trials = object.trials === nothing ? nothing : ifelse.(measured, object.trials[rows], 1)
    trials === nothing || all(t -> t isa Integer && t > 0, trials) ||
        throw(ArgumentError("Simulation requires positive integer trial totals on measured rows."))
    response = mod1.(rows, p)
    unit = cld.(rows, p)
    fixed = fit.β[response]
    fit.offset === nothing || (fixed .+= fit.offset[rows])
    conditional = condition_on_RE && rank > 0 ?
        _loadings(fit) * transpose(_retained_raw_scores(object)) : nothing
    draws = Matrix{Float64}(undef, length(rows), Int(replicates))
    for replicate in axes(draws, 2)
        # R draws the complete normal block before any response in the replicate.
        # Columns follow unit levels and the latent axis varies fastest.
        effects = if redraw
            normals = stream === nothing ? randn(generator, rank, nlevels) :
                      [_r_normal!(stream) for axis in 1:rank, level in 1:nlevels]
            Λ * normals
        else
            nothing
        end
        for i in eachindex(rows)
            η = if redraw
                fixed[i] + effects[response[i], slots[unit[i]]]
            elseif conditional !== nothing
                fixed[i] + conditional[response[i], unit[i]]
            else
                fixed[i]
            end
            value = linkinv(fit.link, η)
            total = trials === nothing ? 1 : trials[i]
            parameter = dispersion === nothing ? nothing : dispersion[response[i]]
            draws[i, replicate] = _retained_simulation_draw(
                fit, generator, stream, value, total, parameter)
        end
    end
    return all(measured) ? draws : ifelse.(measured, draws, missing)
end

"""
    update(fit::_RetainedResponseFit; kwargs...)

Refit a retained count, Beta or Gamma model by calling `gllvm` with the original
formula and data. These retained responses do not store a replayable fit
call for `update`.
"""
function update(::_RetainedResponseFit; kwargs...)
    throw(ArgumentError("update requires a temporal or prior-table fit. Refit with gllvm using the original formula and data."))
end

_retained_rank_family(::BinomialFit) = (1, "binomial")
_retained_rank_family(::PoissonFit) = (2, "poisson")
_retained_rank_family(::GammaGroupedFit) = (4, "Gamma")
_retained_rank_family(::BetaGroupedFit) = (7, "Beta")
_retained_rank_family(::NBGroupedFit) = (5, "nbinom2")
_retained_rank_family(::NB1GroupedFit) = (15, "nbinom1")

function _retained_simulation_rank_requested(kwargs)
    type = get(kwargs, :type, nothing)
    return type isa Union{Symbol,AbstractString} &&
           !isempty(string(type)) && startswith("simulation_rank", string(type))
end

function _retained_simulation_rank(object; type, scale=:normal, response=nothing,
                                   trait=nothing, seed=nothing, nsim=nothing, ndraws=nothing,
                                   condition_on_RE::Bool=true, loading_signs=nothing,
                                   level_order=nothing)
    scale = _twolevel_residual_option(scale, ("normal", "uniform"), "scale")
    rank_seed = _coefficient_seed(seed)
    scale, selector = _gaussian_rq_options(scale, rank_seed, response, trait)
    draw_count = _known_scale_dep_diagnostic_draw_count(nsim, ndraws)
    order = _retained_report_rows(object)
    labels = string.(object.response_labels)
    ids = mod1.(order, length(labels))
    rows = collect(eachindex(order))
    if selector !== nothing
        values = selector isa Union{AbstractString,Symbol,Real} || ismissing(selector) ?
                 (selector,) : selector
        selected = Set(string(value) for value in values if !ismissing(value))
        filter!(i -> labels[ids[i]] in selected, rows)
        isempty(rows) && throw(ArgumentError("No fitted rows matched the requested response names."))
    end
    rank_seed = rank_seed === nothing ? nothing : _coefficient_seed(seed + 1)
    simulations = simulate(object; nsim=draw_count, seed, condition_on_RE, loading_signs, level_order)
    return _gaussian_rank_report(object, rows, labels, ids[rows], object.responses[order[rows]],
                                 simulations; scale, seed, rank_seed, condition_on_RE,
                                 response_family=_retained_rank_family(object.fit))
end

_diagnostic_health(object::_RetainedResponseFit) = _point_diagnostic_health(object.fit)

function _retained_rank_qq(report)
    plot = _diagnostic_qq(report; by_family = true)
    rows = report.rows
    keys = collect(zip(rows.trait_id, rows.family))
    labels = Dict(zip(keys, rows.trait))
    panel_keys = sort!(unique(keys))
    order = sortperm(panel_keys; by = key -> (labels[key], key[2]))
    return _DiagnosticQQPlot(plot.report, plot.panels[order])
end

_diagnostic_qq_title(::_RetainedResponseFit) = "Simulation-rank"

function _retained_diagnostic_cells(object, selector)
    order = _retained_report_rows(object)
    labels = string.(object.response_labels)
    ids = mod1.(order, length(labels))
    selected = _diagnostic_response_ids(selector, labels)
    rows = findall(in(selected), ids)
    isempty(rows) && throw(ArgumentError("Select at least one fitted response."))
    trait_id = ids[rows]
    return (; rows, cells=order[rows], trait=labels[trait_id], trait_id)
end

function _retained_poisson_diagnostic_rows(object, selector)
    (; rows, cells, trait, trait_id) = _retained_diagnostic_cells(object, selector)
    n = length(rows)
    metadata = (; var".row" = rows, trait, trait_id,
                family_id=fill(2, n), family=fill("poisson", n), link_id=zeros(Int, n),
                observed=object.responses[cells])
    return metadata, cells
end

function _retained_poisson_cdf_report(object; scale=:normal, seed=nothing,
                                       response=nothing, trait=nothing)
    scale, selector = _gaussian_rq_options(scale, seed, response, trait)
    metadata, cells = _retained_poisson_diagnostic_rows(object, selector)
    data = (; counts=object.responses, observed=observed_mask(object.responses),
             indices=cells, labels=string.(object.response_labels), p=length(object.response_labels))
    r_seed = _coefficient_seed(seed)
    stream = r_seed === nothing ? nothing : _RUniformStream(r_seed)
    uniform = stream === nothing ? () -> rand() : () -> _r_uniform!(stream)
    return _poisson_cdf_report(object.fit, data, predict(object), uniform;
                               scale, seed, row_ids=metadata.var".row")
end

function _retained_cdf_parameters(object::_RetainedResponseFit{<:BinomialFit}, cells, ids)
    return object.trials === nothing ? ones(Int, length(cells)) : object.trials[cells]
end

_retained_cdf_parameters(object::_RetainedResponseFit{<:_RetainedGroupedFit}, cells, ids) =
    _bridge_grouped_dispersion(object.fit)[ids]

function _retained_cdf_bounds(::BinomialFit, y, mean, trials)
    bound = eps(Float64)
    distribution = Binomial(trials, clamp(mean, bound, 1 - bound))
    return cdf(distribution, y - 1), cdf(distribution, y)
end

function _retained_cdf_bounds(fit::Union{NB1GroupedFit,NBGroupedFit}, y, mean, dispersion)
    dispersion > 0 && (isfinite(dispersion) || fit isa NBGroupedFit) || return nothing
    iszero(mean) && return (y == 0 ? 0.0 : 1.0), 1.0
    size = _bridge_nb_size(fit, mean, dispersion)
    distribution = isinf(size) ? Poisson(mean) : NegativeBinomial(size, inv(1 + mean / size))
    return cdf(distribution, y - 1), cdf(distribution, y)
end

function _retained_cdf_bounds(::GammaGroupedFit, y, mean, shape)
    isfinite(shape) && shape > 0 || return nothing
    probability = iszero(mean) ? 1.0 : cdf(Gamma(shape, mean / shape), y)
    return probability, probability
end

function _retained_cdf_bounds(::BetaGroupedFit, y, mean, precision)
    isfinite(precision) && precision > 0 || return nothing
    probability = if iszero(mean)
        1.0
    elseif isone(mean)
        0.0
    else
        cdf(Beta(mean * precision, (1 - mean) * precision), y)
    end
    return probability, probability
end

function _retained_grouped_cdf_report(object; scale=:normal, seed=nothing,
                                      response=nothing, trait=nothing)
    scale, selector = _gaussian_rq_options(scale, seed, response, trait)
    (; rows, cells, trait, trait_id) = _retained_diagnostic_cells(object, selector)
    fit = object.fit
    n = length(rows)
    observed = object.responses[cells]
    parameters = _retained_cdf_parameters(object, cells, trait_id)
    means = predict(object)[cells]
    lower = Vector{Union{Missing,Float64}}(missing, n)
    upper = copy(lower)
    u = copy(lower)
    residual = copy(lower)
    status = fill("missing_response", n)
    r_seed = _coefficient_seed(seed)
    stream = r_seed === nothing ? nothing : _RUniformStream(r_seed)
    uniform = stream === nothing ? () -> rand() : () -> _r_uniform!(stream)
    normal = Normal()
    bound = eps(Float64)
    for i in eachindex(observed)
        y = observed[i]
        ismissing(y) && continue
        mean = means[i]
        if !isfinite(mean)
            status[i] = "nonfinite_residual"
            continue
        end
        limits = _retained_cdf_bounds(fit, y, mean, parameters[i])
        if limits === nothing
            status[i] = "missing_phi"
            continue
        end
        lo, hi = limits
        lower[i], upper[i] = lo, hi
        # A continuous CDF or a zero-width discrete interval consumes no draw.
        prob = clamp(lo == hi ? lo : lo + (hi - lo) * uniform(), bound, 1 - bound)
        u[i] = prob
        residual[i] = scale === :uniform ? prob : quantile(normal, prob)
        status[i] = "ok"
    end
    family_id, family = _retained_rank_family(fit)
    link_id = fit.link isa ProbitLink ? 1 : fit.link isa CLogLogLink ? 2 : 0
    table = (; var".row"=rows, trait, trait_id, family_id=fill(family_id, n),
             family=fill(family, n), link_id=fill(link_id, n), observed=coalesce.(observed, 0),
             cdf_lower=lower, cdf_upper=upper, u, residual, status, scale=fill(string(scale), n),
             method=fill("exact_family_cdf", n), seed=fill(isnothing(seed) ? missing : seed, n))
    return _DiagnosticResidualReport(table, fit)
end

_diagnostic_qq_title(::BinomialFit) = "Binomial"
_diagnostic_qq_title(::Union{NB1GroupedFit,NBGroupedFit}) = "Negative binomial"
_diagnostic_qq_title(::GammaGroupedFit) = "Gamma"
_diagnostic_qq_title(::BetaGroupedFit) = "Beta"

function _retained_poisson_draw_plot(fit, kind, response, trait, draws; seed,
                                      condition_on_RE, loading_signs, level_order,
                                      group, stat, max_count)
    _, selector = _gaussian_rq_options(:normal, seed, response, trait)
    metadata, _ = _retained_poisson_diagnostic_rows(fit, selector)
    simulations = simulate(fit; nsim=draws, seed, condition_on_RE, loading_signs, level_order)
    selected = metadata.var".row"
    kind === :dens_overlay && return _isdm_density_plot(fit, metadata, simulations[selected, :])
    measured = findall(!ismissing, metadata.observed)
    isempty(measured) && throw(ArgumentError("The plot requires measured counts in the selected responses."))
    measured_metadata = map(column -> column[measured], metadata)
    samples = Float64.(simulations[selected[measured], :])
    kind === :rootogram && return _isdm_rootogram(fit, measured_metadata, samples, max_count)
    return _isdm_grouped_plot(fit, measured_metadata, samples, group, Symbol(stat))
end


"""
    predictive_check(fit; type=:rq_qq, residual_type=:randomized_quantile,
                     response=nothing, seed=nothing, nsim=nothing, ndraws=nothing,
                     condition_on_RE=true, group=nothing, stat=:mean, max_count=nothing)

Draw a normal Q–Q plot by response and family. Retained Poisson uses
the conditional randomized-quantile residual by default. Retained
binomial, NB1, NB2, Beta and Gamma use an explicit
`residual_type = :simulation_rank`.

For retained Poisson, choose `type = :rootogram`, `:stat_grouped` or
`:dens_overlay` to compare observations with fitted-model draws. Pass
`max_count` for the rootogram tail cutoff or `group` and `stat` for
grouped summaries. Simulations use 50 draws by default and condition
on the fitted modes. Set `condition_on_RE = false` to draw new modes.

Call `diagnostic_table(plot)` to retrieve the full report, including the rows
with missing responses that were omitted from the plot. The quartile reference
line uses the same definition as gllvmTMB, drawn in Julia's own panel viewport.
"""
function predictive_check(fit::_RetainedResponseFit; type = :rq_qq,
                          residual_type = :randomized_quantile, response = nothing,
                          trait = nothing, seed = nothing, nsim = nothing,
                          ndraws = nothing, condition_on_RE::Bool = true,
                          loading_signs = nothing, level_order = nothing,
                          group=nothing, stat=:mean, max_count=nothing)
    kind = Symbol(type)
    residual_kind = Symbol(residual_type)
    if fit.fit isa PoissonFit
        if kind in (:rootogram, :stat_grouped, :dens_overlay)
            draws = _known_scale_dep_diagnostic_draw_count(nsim, ndraws)
            return _retained_poisson_draw_plot(fit, kind, response, trait, draws; seed,
                condition_on_RE, loading_signs, level_order, group, stat, max_count)
        end
    end
    if kind === :rq_qq && residual_kind === :randomized_quantile
        _known_scale_dep_diagnostic_draw_count(nsim, ndraws)
        return _diagnostic_qq(residuals(fit; type=residual_kind, response, trait, seed))
    end
    kind === :rq_qq || throw(ArgumentError("This retained fit supports type = :rq_qq."))
    residual_kind === :simulation_rank ||
        throw(ArgumentError("set residual_type = :simulation_rank for this retained-response Q–Q plot"))
    report = residuals(fit; type = :simulation_rank, scale = :normal, response, trait,
                       seed, nsim, ndraws, condition_on_RE, loading_signs, level_order)
    return _retained_rank_qq(report)
end
