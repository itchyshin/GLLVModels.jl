# Only the explicitly retained formula route needs this record. Matrix fits
# and existing formula fits continue to return their native types.
const _RetainedGroupedFit = Union{NBGroupedFit,NB1GroupedFit,GammaGroupedFit}
const _RetainedResponseFamily = Union{Poisson,NegativeBinomial,NB1,Binomial,Gamma}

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
end

function _RetainedResponseFit(fit, responses, units, labels, unit_key, response_key,
                              source_order, report_missing, trials)
    return _RetainedResponseFit(fit, responses, units, labels, unit_key, response_key,
                                source_order, report_missing, trials, :value)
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

function _retained_training_columns(object::_RetainedResponseFit, format)
    format in (:native, :r_table) || throw(ArgumentError("Use format=:native or :r_table."))
    outcome = object.outcome_key
    response = object.response_key
    if format === :r_table && object.source_order === nothing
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

function _check_retained_training_design_rule(object::_RetainedResponseFit, rule)
    rule === :native && return nothing
    object.fit isa Union{BinomialFit,PoissonFit} ||
        throw(ArgumentError("Use rule = :native for this retained training design."))
    return _check_training_design_rule(rule)
end

"""
    modelframe(fit::_RetainedResponseFit; format=:native, rule=:native)

Return the measured training rows of a retained Poisson, binomial,
NB1, NB2 or Gamma fit with separate response intercepts. Wide rows follow input unit order,
with responses varying within each unit. Long rows follow input order
and keep the measurement and response-label names. Use `keep_data = true`
to retain data on these formulas. Use `rule = :gllvmtmb_julia` on a retained
Poisson or binomial fit to request the same training-data refusal as the
R Julia engine. The rule also applies to `modelmatrix` and `terms`.

For grouped binomial, the native frame returns the success and failure
columns, or success and trial totals when the long formula subtracts
successes from totals. The R table view returns a two-column matrix of
successes and failures in either case.
It uses the fitted long names or the wide names `.succ_wide_`,
`.fail_wide_` and `trait`. A scalar wide response uses `.y_wide_` and
`trait` under `format = :r_table`.
"""
function modelframe(object::_RetainedResponseFit; format=:native, rule=:native)
    _check_retained_training_design_rule(object, rule)
    outcome, response = _retained_training_columns(object, format)
    rows = _retained_measured_rows(object)
    p = size(object.responses, 1)
    y = collect(skipmissing(vec(object.responses)[rows]))
    labels = object.response_labels[mod1.(rows, p)]
    if outcome isa Symbol
        return NamedTuple{(outcome, response)}((y, labels))
    end

    trials = vec(object.trials)[rows]
    failures = trials .- y
    if format === :r_table
        other = outcome.other_is_total ? "$(outcome.other) - $(outcome.success)" : string(outcome.other)
        pair = Symbol("cbind($(outcome.success), $other)")
        return NamedTuple{(pair, response)}((hcat(y, failures), labels))
    end
    other = outcome.other_is_total ? trials : failures
    return NamedTuple{(outcome.success, outcome.other, response)}((y, other, labels))
end

"""
    modelmatrix(fit::_RetainedResponseFit; rule=:native)

Return the fitted indicator design for the separate response intercepts
of a retained Poisson, binomial, NB1, NB2 or Gamma fit. Rows follow
`modelframe(fit)` and columns follow the response order of `coefnames(fit)`.
"""
function modelmatrix(object::_RetainedResponseFit; rule=:native)
    _check_retained_training_design_rule(object, rule)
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
Poisson, binomial, NB1, NB2 or Gamma fit. A grouped binomial outcome
retains both count terms in its left-hand side. Names follow the selected model frame view.
"""
function terms(object::_RetainedResponseFit; format=:native, rule=:native)
    _check_retained_training_design_rule(object, rule)
    outcome, response = _retained_training_columns(object, format)
    lhs = outcome isa Symbol ? Term(outcome) : _retained_binomial_term(outcome)
    return lhs ~ (StatsModels.ConstantTerm(0) + Term(response))
end

function _retained_response_data(fit::Union{PoissonFit,NBGroupedFit,NB1GroupedFit,BinomialFit}, Y, trials)
    counts, mask = _laplace_count_postfit(Y)
    options = fit isa BinomialFit ? (; N = trials, mask) : (; mask)
    return Int.(counts), options
end

function _retained_response_data(::GammaGroupedFit, Y, _)
    return coalesce.(Y, 1.0), (; mask = observed_mask(Y))
end

function _retained_dispersion_groups(family, groups, p)
    if ismissing(groups)
        return family isa Gamma ? ones(Int, p) : :species
    elseif groups === nothing
        return family isa NB1 ? :species : ones(Int, p)
    end
    return groups
end

function _retained_training_predict(object::_RetainedResponseFit{<:PoissonFit}, scale, format)
    return predict(object.fit; y = object.responses, type = scale, format,
                   response_names = string.(object.response_labels), unit_names = string.(object.units))
end

function _retained_training_predict(object::_RetainedResponseFit, scale, format)
    Y, options = _retained_response_data(object.fit, object.responses, object.trials)
    values = predict(object.fit, Y; type = scale, options...)
    format === :native && return values
    return _bridge_prediction_view(values, format, string.(object.response_labels), string.(object.units))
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

function _retained_fresh_predict(object, fresh, scale, fixed, format)
    format in (:native, :table, :r_table, :r_vector) || throw(ArgumentError(
        "Use format = :native, :table, :r_table, or :r_vector for newdata."))
    columns = Tables.columntable(fresh)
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

    if scale === :response
        estimate = map(η -> ismissing(η) ? missing : linkinv(object.fit.link, η), estimate)
    end
    format === :r_vector && return estimate
    if format === :r_table
        haskey(columns, :est) && @info "newdata contains est. Replacing it with predicted estimates."
        return merge(map(copy, Base.structdiff(columns, NamedTuple{(:est,)})), (; est = estimate))
    end
    labels = map(x -> ismissing(x) ? missing : string(x), responses)
    units === nothing && return (; response = labels, est = estimate)
    label = unit_key === :response ? :trait : :response
    return _known_scale_dep_table(unit_key, label, copy(units), labels, estimate)
end

"""
    predict(fit::_RetainedResponseFit, data=nothing; newdata=nothing, type=:response,
            re_form=nothing, format=:native, se_fit=nothing)

Predict on retained training data or a stacked table of fresh response labels.
A fresh row with a fitted unit uses its fitted latent effect. Unseen or
missing unit labels use the response intercept. Supply `re_form = :zero`
for fixed effects alone. New-data standard errors are unavailable.

The default training result remains a response-by-unit matrix.
For fresh data, `format = :r_table` returns the supplied columns with
an `est` column. Use `format = :r_vector` to return just the estimates.
"""
function predict(object::_RetainedResponseFit, data = nothing;
                 newdata = nothing, type = :response, format = :native,
                 re_form = nothing, var"re.form" = nothing,
                 se_fit = nothing, var"se.fit" = nothing)
    data === nothing || newdata === nothing ||
        throw(ArgumentError("Supply newdata once, positionally or by keyword."))
    re_form === nothing || var"re.form" === nothing ||
        throw(ArgumentError("Supply only one of re_form and re.form."))
    se_fit === nothing || var"se.fit" === nothing ||
        throw(ArgumentError("Supply only one of se_fit and se.fit."))
    se = something(se_fit, var"se.fit", false)
    se isa Bool || throw(ArgumentError("se_fit must be a Bool."))
    se && throw(ArgumentError("Prediction standard errors are unavailable on this retained fit."))
    scale = _bridge_prediction_scale(type, nothing)
    fixed = _retained_fixed_prediction(something(re_form, var"re.form", :all))
    fresh = data === nothing ? newdata : data
    fresh === nothing || return _retained_fresh_predict(object, fresh, scale, fixed, format)
    fixed || return _retained_training_predict(object, scale, format)
    β = object.fit.β
    estimate = scale === :link ? β : linkinv.(Ref(object.fit.link), β)
    values = repeat(estimate, 1, length(object.units))
    format === :native && return values
    return _bridge_prediction_view(values, format, string.(object.response_labels), string.(object.units))
end

function fitted(object::_RetainedResponseFit; newdata = nothing, kwargs...)
    newdata === nothing || throw(ArgumentError("Use predict to obtain estimates on newdata."))
    return predict(object; kwargs...)
end

function residuals(object::_RetainedResponseFit{<:PoissonFit}; kwargs...)
    _retained_simulation_rank_requested(kwargs) && return _retained_simulation_rank(object; kwargs...)
    return residuals(object.fit, object.responses; kwargs...)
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
returns the native residual matrix.
"""
function residuals(object::_RetainedResponseFit; kwargs...)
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
function _fit_quoted_retained_binomial(formula, data; family, response, unit, kwargs...)
    _, lhs, rhs = formula.args
    rhs === 1 || throw(ArgumentError("Use cbind(successes, failures) ~ 1 and specify latent rank with K."))
    spec = _wide_response_term(lhs, family)
    term = StatsModels.FunctionTerm(hcat, [Term(spec.success), Term(spec.other)], lhs)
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
Poisson, binomial, NB1, NB2 or Gamma fit. The separate response-intercept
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

function _retained_score_information(fit, y, n, mask, z, θ, loading_indices)
    Λ = fit.Λ
    p, rank = size(Λ)
    dispersion_start = p + length(loading_indices)
    η = fit.β + Λ * z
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
    Y, options = _retained_response_data(fit, object.responses, object.trials)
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
        A, mixed = _retained_score_information(fit, y, n, mask, z, adapter.θ, indices)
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
    return _retained_response_data(object.fit, object.responses, object.trials)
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

function _retained_simulation_rows(object::_RetainedResponseFit)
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
    cells = _retained_simulation_rows(object)
    # R assigns one trial to included rows whose paired outcome was masked.
    totals = ifelse.(ismissing.(object.responses[cells]), 1, object.trials[cells])
    common = first(totals)
    all(==(common), totals) || throw(ArgumentError(
        "The fitted binomial trials vary. Supply the trial total for each newdata row in weights."))
    return fill(Int(common), nrows)
end

function _simulate_retained_fresh(object, data, replicates, seed, rng)
    fit = object.fit
    fit isa Union{PoissonFit,BinomialFit} || throw(ArgumentError(
        "Fresh simulation on retained fits supports Poisson and binomial. Omit newdata for training simulations."))
    columns = Tables.columntable(data)
    eta = _retained_fresh_predict(object, columns, :link, false, :r_vector)
    isempty(eta) && throw(ArgumentError("Supply at least one newdata row for simulation."))
    all(value -> !ismissing(value) && isfinite(value), eta) || throw(ArgumentError(
        "Fresh simulation requires a known response label and a finite predictor on every row."))
    means = linkinv.(Ref(fit.link), eta)
    trials = fit isa BinomialFit ? _retained_fresh_binomial_trials(object, columns, length(eta)) : nothing

    seeded = _coefficient_seed(seed)
    stream = seeded === nothing ? nothing : _RUniformStream(seeded)
    generator = something(rng, default_rng())
    draws = Matrix{Float64}(undef, length(eta), Int(replicates))
    for replicate in axes(draws, 2), row in eachindex(eta)
        total = trials === nothing ? 1 : trials[row]
        draws[row, replicate] = _retained_simulation_draw(fit, generator, stream, means[row], total, nothing)
    end
    # R's replicate simplifies a one-row result to a vector before as.matrix.
    return length(eta) == 1 ? reshape(draws, :, 1) : draws
end

"""
    simulate(fit::_RetainedResponseFit, count=nothing; nsim=nothing, seed=nothing,
             condition_on_RE=false, rng=nothing, newdata=nothing,
             loading_signs=nothing, level_order=nothing)

Simulate responses in the retained training row order. The result is a
matrix with one column per draw. The default redraws the fitted latent
tier. Set `condition_on_RE = true` to keep the fitted latent scores.
Masked responses on the include route consume draws and return `missing`.
The drop route omits those rows before drawing.

Use `seed` for the R stream or supply a Julia random number generator
with `rng`. Omitting the count draws one replicate. For marginal simulations, use
`level_order` to supply the reference factor order and `loading_signs`
to align the reported loading axes with a reference fit.

Supply stacked `newdata` with known response labels for Poisson and binomial.
Both values of `condition_on_RE` use fitted modes for known units and fixed
effects for unseen or missing unit labels. Fresh grouped binomial rows use
`newdata.weights` for positive whole-number trial totals when the fitted
totals vary. Poisson ignores this column. Draws follow the input row order,
including repeats. For one fresh row, the result follows R's single-column
layout with one row per draw.
"""
function simulate(object::_RetainedResponseFit, count=nothing; nsim=nothing, seed=nothing,
                  condition_on_RE::Bool=false, rng=nothing, newdata=nothing,
                  loading_signs=nothing, level_order=nothing)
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
        return _simulate_retained_fresh(object, newdata, replicates, seed, rng)
    end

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

    rows = _retained_simulation_rows(object)
    measured = .!ismissing.(object.responses[rows])
    # R uses one trial for an unmeasured grouped-binomial row and masks
    # the response only after the stream has advanced.
    trials = object.trials === nothing ? nothing : ifelse.(measured, object.trials[rows], 1)
    trials === nothing || all(t -> t isa Integer && t > 0, trials) ||
        throw(ArgumentError("Simulation requires positive integer trial totals on measured rows."))
    response = mod1.(rows, p)
    unit = cld.(rows, p)
    fixed = fit.β[response]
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

Refit a retained count or Gamma model by calling `gllvm` with the original
formula and data. These retained responses do not store a replayable fit
call for `update`.
"""
function update(::_RetainedResponseFit; kwargs...)
    throw(ArgumentError("update requires a temporal or prior-table fit. Refit with gllvm using the original formula and data."))
end

_retained_rank_family(::BinomialFit) = (1, "binomial")
_retained_rank_family(::PoissonFit) = (2, "poisson")
_retained_rank_family(::GammaGroupedFit) = (4, "Gamma")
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
    order = _retained_simulation_rows(object)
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

"""
    predictive_check(fit; type=:rq_qq, residual_type=:simulation_rank,
                     response=nothing, seed=nothing, nsim=nothing, ndraws=nothing,
                     condition_on_RE=true)

Draw a normal Q–Q plot by response and family for a retained Poisson,
Binomial, NB1, NB2, or Gamma fit. Supply `residual_type = :simulation_rank`
explicitly. This route uses 50 simulations and conditions on fitted modes by
default, as in the gllvmTMB simulation-rank report. gllvmTMB's exact
randomized-quantile default is a different diagnostic.

Call `diagnostic_table(plot)` to retrieve the full report, including the rows
with missing responses that were omitted from the plot. The quartile reference
line uses the same definition as gllvmTMB, drawn in Julia's own panel viewport.
"""
function predictive_check(fit::_RetainedResponseFit; type = :rq_qq,
                          residual_type = :randomized_quantile, response = nothing,
                          trait = nothing, seed = nothing, nsim = nothing,
                          ndraws = nothing, condition_on_RE::Bool = true,
                          loading_signs = nothing, level_order = nothing)
    Symbol(type) === :rq_qq ||
        throw(ArgumentError("retained count and Gamma predictive checks support type = :rq_qq"))
    Symbol(residual_type) === :simulation_rank ||
        throw(ArgumentError("set residual_type = :simulation_rank for this retained-response Q–Q plot"))
    report = residuals(fit; type = :simulation_rank, scale = :normal, response, trait,
                       seed, nsim, ndraws, condition_on_RE, loading_signs, level_order)
    return _retained_rank_qq(report)
end
