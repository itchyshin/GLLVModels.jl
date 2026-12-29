struct _LVFormulaFit{M,F}
    fit::M
    frame::F
    response_matrix::Matrix{Float64}
    design::Matrix{Float64}
    design_mean::Vector{Float64}
    intercept::Vector{Float64}
    predictor_names::Vector{String}
    response_names::Vector{String}
    units::Vector{String}
    order::Vector{Int}
    unit_key::Symbol
    response_key::Symbol
    se::Bool
end

_lv_formula_option(arg) = Meta.isexpr(arg, :kw, 2) && first(arg.args) === :lv

function _has_quoted_lv_predictor(formula)
    Meta.isexpr(formula, :call, 3) && first(formula.args) === :~ || return false
    return any(_flatten_plus(formula.args[3])) do term
        _is_gaussian_unit_covariance_term(term, :latent) || return false
        any(term.args[2:end]) do arg
            _lv_formula_option(arg) ||
                (Meta.isexpr(arg, :parameters) && any(_lv_formula_option, arg.args))
        end
    end
end

function _split_lv_term(term)
    options = Any[]
    args = Any[:latent]
    for arg in term.args[2:end]
        if Meta.isexpr(arg, :parameters)
            append!(options, arg.args)
        elseif Meta.isexpr(arg, :kw)
            push!(options, arg)
        else
            push!(args, arg)
        end
    end
    lv_index = findall(_lv_formula_option, options)
    length(args) == 2 && length(lv_index) == 1 ||
        throw(ArgumentError("Use one grouping formula and one lv = ~ predictor argument."))
    lv = last(options[only(lv_index)].args)
    deleteat!(options, only(lv_index))
    # Julia parses ~x + g as (~x) + g. Accept the same spelling as R
    # as well as the parenthesized Julia form ~(x + g).
    lv_parts = _flatten_plus(lv)
    prefix = first(lv_parts)
    Meta.isexpr(prefix, :call, 2) && first(prefix.args) === :~ ||
        throw(ArgumentError("Specify latent predictors as lv = ~ predictor."))
    lv_terms = vcat(_flatten_plus(last(prefix.args)), lv_parts[2:end])
    bar = last(args)
    Meta.isexpr(bar, :call, 3) && first(bar.args) === :| && last(bar.args) isa Symbol ||
        throw(ArgumentError("The latent term must group by the unit column."))
    return bar, options, lv_terms
end

function _lv_design(fixed, frame, unit_key, response_key, units; contrasts)
    any(term -> response_key in _response_kernel_symbols(term) ||
                unit_key in _response_kernel_symbols(term),
        filter(term -> term != 0 && term != 1, fixed)) &&
        throw(ArgumentError("Use unit-level covariates in lv, excluding response and unit labels."))
    # Generic table readers can put measured numbers in columns of type Any.
    # Present those columns to StatsModels as continuous predictors.
    columns = map(frame) do column
        if eltype(column) === Any && all(v -> v isa Real && !(v isa Bool), column)
            return Float64.(column)
        end
        return column
    end
    X, names, _ = _response_kernel_design(fixed, columns, (), response_key, false; contrasts)
    included = findall(!=("(Intercept)"), names)
    isempty(included) && throw(ArgumentError("Supply at least one predictor in lv."))
    Xrow = X[:, included]
    unit_index = Dict(u => i for (i, u) in enumerate(units))
    rows = [unit_index[u] for u in frame[unit_key]]
    first_rows = [findfirst(==(i), rows)::Int for i in eachindex(units)]
    Xunit = Xrow[first_rows, :]
    maximum(abs, Xrow - Xunit[rows, :]) <= sqrt(eps(Float64)) ||
        throw(ArgumentError("lv predictors must be constant within each unit."))
    rank(hcat(ones(length(units)), Xunit)) == length(included) + 1 ||
        throw(ArgumentError("The latent predictor design is rank deficient or spans an intercept."))
    return Xunit, names[included]
end

function _lv_formula_inputs(formula, data; unit, response, trait, contrasts)
    _, lhs, rhs = formula.args
    terms = _flatten_plus(rhs)
    latent = filter(x -> _is_gaussian_unit_covariance_term(x, :latent), terms)
    length(latent) == 1 || throw(ArgumentError("Use one ordinary unit latent term."))
    bar, options, lv_terms = _split_lv_term(only(latent))
    group = last(bar.args)
    unit === nothing || Symbol(unit) === group ||
        throw(ArgumentError("unit must name the latent grouping column."))
    frame, measured, label_key, unit_key, wide = _known_sampling_frame(lhs, data, group, response, trait)
    fixed = filter(x -> x !== only(latent), terms)
    left = wide ? 1 : Expr(:call, :+, 0, label_key)
    (wide ? fixed == [1] : length(fixed) == 2 && 0 in fixed && label_key in fixed) &&
        bar.args[2] == left || throw(ArgumentError(
            "Use one response intercept per column and latent(1 | unit) in wide data or latent(0 + response | unit) in long data."))
    Y, labels, units, order = _gaussian_unit_covariance_long(frame, measured, label_key, unit_key, :dep)
    if wide
        # The wide formula declares response order. Use it for the fitted
        # triangular loading coordinates and keep table outputs in input order.
        declared = unique(frame[label_key])
        sorted_index = Dict(label => i for (i, label) in enumerate(labels))
        permutation = [sorted_index[label] for label in declared]
        Y = Y[permutation, :]
        inverse = invperm(permutation)
        p = length(labels)
        order = map(order) do cell
            row = mod1(cell, p)
            return cell - row + inverse[row]
        end
        labels = declared
    end
    n = length(units)
    n >= 2 || throw(ArgumentError("The latent predictor formula requires at least two units."))
    unit_names = string.(units)
    allunique(unit_names) || throw(ArgumentError("Use unit labels with distinct text representations."))
    fake_names = [gensym(:response) for _ in labels]
    normalized = Expr(:call, :~, Expr(:call, :responses, fake_names...),
                      Expr(:call, :+, 1, Expr(:call, :latent, Expr(:call, :|, 1, group), options...)))
    _, _, K, with_unique = _wide_latent_terms(normalized, Normal())
    X, names = _lv_design(lv_terms, frame, unit_key, label_key, units; contrasts)
    return (; Y, X, K, with_unique, frame, names, labels, unit_names, order, unit_key, label_key)
end

function _fit_quoted_gaussian_lv(formula, data; unit, response, trait=nothing,
                                 contrasts=Dict{Symbol,Any}(), se::Bool=true,
                                 known_sigma_eps=nothing, iterations::Integer=500, g_tol::Real=1e-6)
    (; Y, X, K, with_unique, frame, names, labels, unit_names, order, unit_key, label_key) =
        _lv_formula_inputs(formula, data; unit, response, trait, contrasts)
    μ, xmean = mean(Y; dims=2), mean(X; dims=1)
    Yc, Xc = Y .- μ, X .- xmean
    if known_sigma_eps !== nothing
        known_sigma_eps isa Real && !(known_sigma_eps isa Bool) &&
            isfinite(known_sigma_eps) && known_sigma_eps > 0 ||
            throw(ArgumentError("known_sigma_eps must be a finite positive SD for the Gaussian lv formula."))
    end
    fit = if with_unique || known_sigma_eps !== nothing
        σ = something(known_sigma_eps, max(std(vec(Y)) / 1000, 1e-6))
        _fit_gaussian_lv_variance(Yc, Xc, K, Float64(σ), with_unique; iterations, g_tol)
    else
        fit_gaussian_gllvm(Yc; K, X_lv=Xc, iterations, g_tol)
    end
    intercept = vec(μ - _lv_loadings(fit) * _lv_coefficients(fit)' * xmean')
    return _LVFormulaFit(fit, frame, Yc, Xc, vec(xmean),
                                  intercept, names, labels, unit_names, order, unit_key, label_key, se)
end

loglikelihood(object::_LVFormulaFit) = loglikelihood(object.fit)
nobs(object::_LVFormulaFit) = length(object.response_matrix)
coef(object::_LVFormulaFit) = copy(object.intercept)
fixef(object::_LVFormulaFit) = coef(object)

function _lv_formula_information(object::_LVFormulaFit{GllvmFit})
    fit = object.fit
    p, K = size(fit.pars.Λ)
    X = object.design
    q = size(X, 2)
    θ = fit.pars.θ_packed
    objective(t) = gaussian_lv_nll_packed(t, object.response_matrix, p, K; X_lv=X, q_lv=q)
    H = ForwardDiff.hessian(objective, θ)
    return H, θ, p, K, q
end

function _lv_formula_information(object::_LVFormulaFit{_GaussianLVVarianceFit})
    fit = object.fit
    p, K = size(fit.loadings)
    X = object.design
    q = size(X, 2)
    θ = fit.packed
    objective(t) = _gaussian_lv_variance_nll(t, object.response_matrix, X, K, fit.observation_variance)
    H = ForwardDiff.hessian(objective, θ)
    return H, θ, p, K, q
end

_lv_axis_extractor(::Union{GllvmFit,_GaussianLVVarianceFit}) = (θ, p, K, q) -> θ[1:q*K]
_lv_response_effect_extractor(::GllvmFit) = _lv_effects_from_packed_gaussian
_lv_response_effect_extractor(::_GaussianLVVarianceFit) = _lv_variance_effects_from_packed

"""
    extract_lv_effects(fit::_LVFormulaFit; level=:unit, type=:axis_effect,
                       conf_level=0.95, method=:wald)

Report predictor effects on each latent axis or, with `type=:trait_effect`,
on each response. Axis effects depend on the fitted loading orientation.
The response effects combine loadings and axis effects and are invariant
to an orthogonal change of basis. Wald bounds use observed likelihood
curvature and are experimental. A fit with `se=false` keeps its point rows.
The R spelling `var"conf.level"` is also accepted.
"""
function extract_lv_effects(object::_LVFormulaFit; level=:unit, type=:axis_effect,
                            conf_level=nothing, var"conf.level"=nothing, method=:wald)
    conf_level !== nothing && var"conf.level" !== nothing && conf_level != var"conf.level" &&
        throw(ArgumentError("conf_level and conf.level must agree when both are supplied."))
    conf_level = something(conf_level, var"conf.level", 0.95)
    _replicated_score_tier(level) === :unit ||
        throw(ArgumentError("Predictor-informed effects are available only for the unit tier."))
    kind = Symbol(_sigma_choice(type, "type", ("axis_effect", "trait_effect")))
    Symbol(method) === :wald || throw(ArgumentError("Use method = :wald for formula-based latent effects."))
    conf_level isa Real && !(conf_level isa Bool) && 0 < conf_level < 1 ||
        throw(ArgumentError("conf_level must be between zero and one."))
    a = _lv_coefficients(object.fit)
    estimate = kind === :axis_effect ? vec(copy(a)) : vec(_lv_loadings(object.fit) * a')
    if object.se
        extractor = kind === :axis_effect ? _lv_axis_extractor(object.fit) : _lv_response_effect_extractor(object.fit)
        H, θ, p, K, q = _lv_formula_information(object)
        wald = _lv_wald_from_hessian(H, θ, p, K, q, conf_level, extractor)
        status = wald.pd_hessian ? "wald_sdreport_no_ci_validation" : "sdreport_non_pd_hessian_no_lv_se"
        sd, lo, hi = map(v -> ifelse.(isfinite.(v), v, missing), (wald.se, wald.lower, wald.upper))
    else
        status = "sdreport_skipped_no_lv_se"
        sd, lo, hi = ntuple(_ -> fill(missing, length(estimate)), 3)
    end
    nn = length(estimate)
    level_column = (; level=fill("unit", nn))
    uncertainty = (; estimate, var"std.error"=sd, lower=lo, upper=hi)
    final = (; uncertainty_status=fill(status, nn))
    names = object.predictor_names
    if kind === :axis_effect
        axis = ["LV$j" for j in axes(a, 2)]
        keys = (; axis=repeat(axis; inner=length(names)), predictor=repeat(names; outer=length(axis)))
        rotation = (; rotation_status=fill("axis_scale_rotation_dependent", nn))
        return merge(level_column, keys, uncertainty, rotation, final)
    end
    labels = object.response_names
    keys = (; trait=repeat(labels; outer=length(names)), predictor=repeat(names; inner=length(labels)))
    return merge(level_column, keys, uncertainty, final)
end

function _lv_formula_scores(object, component)
    which = Symbol(_sigma_choice(component, "component", ("total", "innovation", "mean")))
    X = object.design
    mean_scores = (X .+ object.design_mean') * _lv_coefficients(object.fit)
    which === :mean && return mean_scores
    innovation = _lv_formula_innovation(object.fit, object.response_matrix, X)
    return which === :total ? innovation + mean_scores : innovation
end

"""
    extract_ordination(fit::_LVFormulaFit; level=:unit, component=:total)

Return named scores and loadings from a predictor-informed Gaussian or Poisson formula.
Choose `component=:mean` for predictor-informed scores or
`component=:innovation` for the fitted residual scores.
"""
function extract_ordination(object::_LVFormulaFit; level=:unit, component=:total)
    _replicated_score_tier(level) === :unit ||
        throw(ArgumentError("This latent predictor fit has one unit tier."))
    Λ = _lv_loadings(object.fit)
    names = Tuple("LV$j" for j in axes(Λ, 2))
    scores = _GaussianNamedMatrix(_lv_formula_scores(object, component), copy(object.units), names)
    loadings = _GaussianNamedMatrix(copy(Λ), copy(object.response_names), names)
    return (; scores, loadings, row_id=copy(object.units))
end

getLV(object::_LVFormulaFit; kwargs...) = extract_ordination(object; kwargs...).scores
getLoadings(object::_LVFormulaFit; level=:unit) = extract_ordination(object; level).loadings

function _lv_formula_conditional(object::_LVFormulaFit{GllvmFit})
    return object.intercept .+ _lv_loadings(object.fit) * _lv_formula_scores(object, :total)'
end

function _lv_formula_conditional(object::_LVFormulaFit{_GaussianLVVarianceFit})
    fit = object.fit
    Λ, a = fit.loadings, fit.axis_effects
    X = object.design
    lv_mean = (X .+ object.design_mean') * a
    residual = object.response_matrix - Λ * (X*a)'
    Σ = Λ*Λ'
    isempty(fit.unique_variance) || (Σ += Diagonal(fit.unique_variance))
    conditional = Σ * (cholesky(Symmetric(Σ + fit.observation_variance*I)) \ residual)
    return object.intercept .+ Λ * lv_mean' .+ conditional
end

"""
    predict(fit::_LVFormulaFit; type, newdata=nothing, re_form=:all, format=:table)

Return conditional means for fitted units. As in native R, fresh rows for
known units reuse their fitted effects. Fresh unseen units and `re_form=:zero`
use the fitted response intercept. `format=:native` gives a response-by-unit
matrix for training data, or a vector for fresh rows. Use `format=:r_table`
for R-style response labels. For Poisson formulas, the default is
the link scale. Pass `type=:response` for expected counts.
"""
function predict(object::_LVFormulaFit; type=_lv_predict_type(object.fit), newdata=nothing,
                 re_form=:all, format=:table)
    scale = _bridge_prediction_scale(type, nothing)
    re_form in (:all, :zero) || throw(ArgumentError("Use re_form = :all or :zero."))
    format in (:table, :r_table, :native) ||
        throw(ArgumentError("Use format = :table, :r_table, or :native."))
    α = object.intercept
    linear = re_form === :all ? _lv_formula_conditional(object) :
             repeat(α; outer=(1, length(object.units)))
    values = _lv_prediction_scale(object.fit, linear, scale)
    population = _lv_prediction_scale(object.fit, α, scale)
    if newdata === nothing
        format === :native && return values
        est = vec(values)[object.order]
        unit = string.(object.frame[object.unit_key])
        response = string.(object.frame[object.response_key])
    else
        columns = Tables.columntable(newdata)
        haskey(columns, object.unit_key) || throw(ArgumentError("Supply the fitted unit column."))
        raw_unit = columns[object.unit_key]
        all(!ismissing, raw_unit) || throw(ArgumentError("Supply nonmissing unit labels."))
        if haskey(columns, object.response_key)
            raw_response = columns[object.response_key]
            all(!ismissing, raw_response) || throw(ArgumentError("Supply nonmissing response labels."))
            unit, response = string.(raw_unit), string.(raw_response)
        else
            unit = repeat(string.(raw_unit); inner=length(object.response_names))
            response = repeat(object.response_names; outer=length(raw_unit))
        end
        unit_index = Dict(name => i for (i, name) in enumerate(object.units))
        response_index = Dict(name => i for (i, name) in enumerate(object.response_names))
        all(r -> haskey(response_index, r), response) || throw(ArgumentError("Unknown response label."))
        est = map(unit, response) do u, r
            row = response_index[r]
            col = get(unit_index, u, 0)
            return iszero(col) ? population[row] : values[row,col]
        end
        format === :native && return est
    end
    return format === :r_table ? (; unit, trait=response, est) : (; unit, response, est)
end

_lv_prediction_scale(::Union{GllvmFit,_GaussianLVVarianceFit}, values, scale) = values
_lv_predict_type(::Union{GllvmFit,_GaussianLVVarianceFit}) = :response
fitted(object::_LVFormulaFit) = predict(object; type=:response)

"""
    extract_Sigma(fit::_LVFormulaFit; level=:unit, part=:total,
                  link_residual=:auto, include_observation=false)

Return the named covariance from the fixed-observation-SD Gaussian
latent predictor fit. The unit covariance includes the shared loading
covariance and fitted response diagonals. Use `include_observation=true`
with `part=:total` to include the known observation variance.
"""
function extract_Sigma(object::_LVFormulaFit{_GaussianLVVarianceFit};
                       level=:unit, part=:total, link_residual=:auto,
                       include_observation::Bool=false)
    _replicated_score_tier(level) === :unit ||
        throw(ArgumentError("This Gaussian latent predictor fit has one unit tier."))
    component = _sigma_choice(part, "part", ("total", "shared", "unique", "psi"))
    component == "psi" && (component = "unique")
    _sigma_choice(link_residual, "link_residual", ("auto", "none"))
    include_observation && component != "total" &&
        throw(ArgumentError("Add observation variance to the total covariance only."))
    fit = object.fit
    labels = object.response_names
    d = isempty(fit.unique_variance) ? zeros(length(labels)) : fit.unique_variance
    metadata = (; level="unit", part=component, note=String[])
    component == "unique" && return (; s=_GaussianNamedVector(copy(d), copy(labels)), metadata...)
    Σ = fit.loadings * fit.loadings'
    if component == "total"
        for i in eachindex(d)
            Σ[i,i] += d[i] + (include_observation ? fit.observation_variance : 0)
        end
    end
    named = _GaussianNamedMatrix(Σ, copy(labels), Tuple(labels))
    component == "shared" && return (; Sigma=named, metadata...)
    R = _GaussianNamedMatrix(_cov2cor(Σ), copy(labels), Tuple(labels))
    return (; Sigma=named, R, metadata...)
end

function VP(object::_LVFormulaFit{_GaussianLVVarianceFit})
    fit = object.fit
    shared = vec(sum(abs2, fit.loadings; dims=2))
    residual = fill(fit.observation_variance, length(shared))
    if isempty(fit.unique_variance)
        shares = hcat(shared, residual)
        names = ("rr_B", "residual")
    else
        shares = hcat(shared, fit.unique_variance, residual)
        names = ("rr_B", "diag_B", "residual")
    end
    return _GaussianNamedMatrix(shares ./ sum(shares; dims=2), copy(object.response_names), names)
end
