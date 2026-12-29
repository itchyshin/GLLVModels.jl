export meta

"""
    meta(value, sampling_var)
    meta(value; sampling_var)

Legacy known-sampling-covariance marker for quoted Gaussian and Poisson formulas.
Prefer `meta_V(V)` and supply the matrix to `gllvm(...; known_V=V)`.
As in R, direct calls return `nothing`; the quoted formula reads the marker.
"""
meta(value, sampling_var) = nothing
meta(value; sampling_var) = meta(value, sampling_var)

struct _KnownSamplingFit{M,F,D,T}
    family::M
    fit::F
    frame::D
    design::Matrix{Float64}
    fixed_names::Vector{String}
    values::Vector{Float64}
    covariance::Matrix{Float64}
    unit_key::Symbol
    response_key::Symbol
    rhs::T
end

_is_known_sampling_term(expr) =
    any(name -> _is_gaussian_unit_covariance_term(expr, name),
        (:meta_V, :meta_known_V, :meta))

_has_known_sampling_term(formula) =
    Meta.isexpr(formula, :call, 3) && first(formula.args) === :~ &&
    any(_is_known_sampling_term, _flatten_plus(formula.args[3]))

function _known_sampling_marker(expr)
    name = first(expr.args)
    positional = Any[]
    keywords = Any[]
    for arg in expr.args[2:end]
        if Meta.isexpr(arg, :parameters)
            append!(keywords, arg.args)
        elseif Meta.isexpr(arg, :kw)
            push!(keywords, arg)
        else
            push!(positional, arg)
        end
    end
    options = _structured_call_kwargs(keywords)
    if name === :meta
        _reject_unknown_kwargs(options, (:value, :sampling_var), name)
        length(positional) <= 2 || throw(ArgumentError("meta accepts value and sampling_var."))
        @warn "Use meta_V(V) in new formulas. Supply the sampling covariance as known_V." maxlog=1
        return MetaVTerm("exact")
    end
    _reject_unknown_kwargs(options, (:V, :type), name)
    length(positional) + Int(haskey(options, :V)) == 1 ||
        throw(ArgumentError("Use meta_V(V) with known_V = V on gllvm."))
    type = get(options, :type, "exact")
    type isa AbstractString ||
        throw(ArgumentError("The meta_V type must be a quoted string."))
    name === :meta_known_V &&
        @warn "Use meta_V(V) in new formulas. meta_known_V is a legacy spelling." maxlog=1
    return meta_V(nothing; type)
end

function _known_sampling_frame(lhs, data, unit, response, trait)
    columns = Tables.columntable(data)
    unit_key = Symbol(something(unit, haskey(columns, :unit) ? :unit : :site))
    if lhs isa Symbol
        response_key = _long_column_selector(response, isnothing(trait) ? nothing : Symbol(trait),
            haskey(columns, :response) ? :response : :trait, :response, :trait)
        allunique((lhs, response_key, unit_key)) ||
            throw(ArgumentError("Specify distinct value, response and unit columns."))
        all(key -> haskey(columns, key), (lhs, response_key, unit_key)) ||
            throw(ArgumentError("Supply the measured value, response label and unit columns."))
        labels = columns[response_key]
        all(!ismissing, labels) && all(!ismissing, columns[unit_key]) ||
            throw(ArgumentError("Response and unit labels must be nonmissing."))
        frame = merge(map(collect, columns), NamedTuple{(response_key,)}((string.(labels),)))
        return frame, lhs, response_key, unit_key, false
    end
    response === nothing && trait === nothing ||
        throw(ArgumentError("Select the wide response columns in responses(...)."))
    _, frame, measured, _ = _response_kernel_frame(lhs, columns, unit_key, nothing, :response)
    return frame, measured, :response, unit_key, true
end

function _fit_known_sampling_formula(formula, data; family, unit, response, trait=nothing,
                                     known_V=nothing, contrasts=Dict{Symbol,Any}(),
                                     integration=:laplace, estimator=:ml, REML=false,
                                     missing=nothing)
    (isequal(integration, :laplace) || isequal(integration, "laplace")) &&
        (isequal(estimator, :ml) || isequal(estimator, "ml")) && REML === false ||
        throw(ArgumentError("The known_V formula uses Laplace ML."))
    (missing === nothing || (missing isa MissControl &&
      missing.response == "drop" && missing.predictor == "fail" && missing.engine == "laplace")) ||
        throw(ArgumentError("The known_V formula uses missing = miss_control(response = \"drop\", predictor = \"fail\")."))

    _, lhs, rhs = formula.args
    terms = _flatten_plus(rhs)
    markers = filter(_is_known_sampling_term, terms)
    length(markers) == 1 ||
        throw(ArgumentError("Supply one meta_V(V) term with known_V = V."))
    known_V isa AbstractMatrix{<:Real} ||
        throw(ArgumentError("Pass a real sampling covariance matrix as known_V."))
    marker = _known_sampling_marker(only(markers))
    fixed = filter(term -> !_is_known_sampling_term(term), terms)
    frame, measured, group, unit_key, wide = _known_sampling_frame(lhs, data, unit, response, trait)
    keep = findall(!ismissing, frame[measured])
    n = length(keep)
    n > 0 || throw(ArgumentError("The known_V formula requires measured responses."))
    size(known_V) == (n, n) ||
        throw(ArgumentError("known_V must have one row and column per retained measurement, in fitted row order."))
    frame = map(col -> col[keep], frame)
    values = frame[measured]
    all(y -> y isa Real && isfinite(y), values) ||
        throw(ArgumentError("Use finite measurements or missing."))
    design, names, rhs = _response_kernel_design(fixed, frame, (), group, wide; contrasts)
    y = Float64.(values)
    covariance = Matrix{Float64}(_symmetric_admit(known_V, "known_V"))
    fit = _fit_known_sampling(family, y, design, covariance, marker)
    return _KnownSamplingFit(family, fit, frame, design, names, y, covariance, unit_key, group, rhs)
end

_fit_known_sampling(::Normal, y, design, covariance, marker) =
    _fit_gaussian_known_v(y, design, covariance, marker)
_fit_known_sampling(::Poisson, y, design, covariance, marker) =
    _fit_poisson_known_v(y, design, covariance, marker)

modelframe(fit::_KnownSamplingFit) = map(copy, fit.frame)
modelmatrix(fit::_KnownSamplingFit) = copy(fit.design)
StatsAPI.coefnames(fit::_KnownSamplingFit) = copy(fit.fixed_names)
coef(fit::_KnownSamplingFit) = _GaussianNamedVector(copy(fit.fit.beta), coefnames(fit))
stderror(fit::_KnownSamplingFit) = _GaussianNamedVector(copy(fit.fit.se_beta), coefnames(fit))
loglikelihood(fit::_KnownSamplingFit) = fit.fit.loglik
nobs(fit::_KnownSamplingFit) = length(fit.values)
dof(fit::_KnownSamplingFit) = length(fit.fit.beta) + Int(fit.family isa Normal)
dof_residual(fit::_KnownSamplingFit) = nobs(fit) - dof(fit)
aic(fit::_KnownSamplingFit) = -2loglikelihood(fit) + 2dof(fit)
bic(fit::_KnownSamplingFit) = -2loglikelihood(fit) + log(nobs(fit))*dof(fit)

function _known_sampling_prior(fit::_KnownSamplingFit)
    covariance = copy(fit.covariance)
    covariance[diagind(covariance)] .+= _KNOWN_V_LAPLACE_RIDGE
    return covariance
end

function _known_sampling_fresh(fit::_KnownSamplingFit, newdata, fixed, format, response_scale)
    cols = Tables.columntable(newdata)
    group = fit.response_key
    haskey(cols, group) ||
        throw(ArgumentError("Supply long newdata with the fitted response label column `$group`."))
    required = StatsModels.termvars(fit.rhs)
    for key in union([group], required)
        haskey(cols, key) || throw(ArgumentError("newdata is missing fixed column `$key`."))
        all(value -> !ismissing(value) && !(value isa Real && !isfinite(value)), cols[key]) ||
            throw(ArgumentError("Use complete, finite fixed predictors in newdata."))
    end
    labels = string.(cols[group])
    all(in(Set(fit.frame[group])), labels) ||
        throw(ArgumentError("newdata contains a response label absent from the fitted data."))
    design_cols = merge(cols, NamedTuple{(group,)}((labels,)))
    _response_predict_check_levels(fit.rhs, design_cols)
    X = StatsModels.modelmatrix(fit.rhs, _widen_narrow_integer_columns(design_cols))
    if !fixed
        @warn "Known sampling effects (equalto) are omitted from newdata predictions. Use re_form = :zero to request only fixed effects."
    end
    values = _known_sampling_scale(fit.family, X * fit.fit.beta, response_scale)
    return format === :native ? values : merge(map(collect, cols), (; est=values))
end

_known_sampling_scale(::Normal, values, ::Bool) = values
_known_sampling_scale(::Poisson, values, response_scale::Bool) =
    response_scale ? exp.(values) : values

function _known_sampling_conditional(fit::_KnownSamplingFit{<:Normal}, eta)
    prior = _known_sampling_prior(fit)
    marginal = copy(prior)
    marginal[diagind(marginal)] .+= fit.fit.sigma2
    return eta + prior * (cholesky(Symmetric(marginal)) \ (fit.values - eta))
end

function _known_sampling_conditional(fit::_KnownSamplingFit{<:Poisson}, eta)
    factor = cholesky(Symmetric(_known_sampling_prior(fit)))
    mode, _, _, ok = _poisson_known_v_mode(fit.fit.beta, fit.values, fit.design, Matrix(inv(factor)))
    ok || throw(ArgumentError("The conditional Poisson sampling mode did not converge."))
    return eta + mode
end

"""
    predict(fit::_KnownSamplingFit, [newdata]; type=:link, re_form=:all, format=:native)

Predict the retained Gaussian or Poisson measurements in fitted row order.
The default is the link scale. Use `type = :response` for expected counts.
By default include the conditional modes of the known sampling effects.
Use `re_form = :zero` for fixed means only and `format = :table`
to include the unit and response labels.
For fresh long input, the fitted sampling effects are unavailable and
the prediction uses the fixed means. Request `re_form = :zero` explicitly
to omit the warning, as for the corresponding R call.
"""
function predict(fit::_KnownSamplingFit, data=nothing; newdata=nothing,
                 type=:link, re_form=:all, format=:native)
    response_scale = isequal(type, :response) || isequal(type, "response")
    response_scale || isequal(type, :link) || isequal(type, "link") ||
        throw(ArgumentError("Known-V predictions use response or link scale."))
    format in (:native, :table) ||
        throw(ArgumentError("Use format = :native or :table."))
    data === nothing || newdata === nothing ||
        throw(ArgumentError("Supply newdata once, positionally or by keyword."))
    fixed = _response_predict_fixed_only(re_form)
    fresh = data === nothing ? newdata : data
    fresh === nothing || return _known_sampling_fresh(fit, fresh, fixed, format, response_scale)
    eta = fit.design * fit.fit.beta
    fixed || (eta = _known_sampling_conditional(fit, eta))
    values = _known_sampling_scale(fit.family, eta, response_scale)
    format === :native && return values
    unit, response = fit.unit_key, fit.response_key
    return NamedTuple{(unit, response, :est)}((copy(fit.frame[unit]),
        copy(fit.frame[response]), values))
end

fitted(fit::_KnownSamplingFit; type=:response) = predict(fit; type)

function _known_sampling_information(fit::_KnownSamplingFit{<:Normal})
    covariance = _known_sampling_prior(fit)
    theta = vcat(fit.fit.beta, log(fit.fit.sigma2) / 2)
    return ForwardDiff.hessian(t -> _known_v_joint_nll(t, fit.values, fit.design, covariance), theta)
end

function _known_sampling_information(fit::_KnownSamplingFit{<:Poisson})
    factor = cholesky(Symmetric(_known_sampling_prior(fit)))
    precision, logdet_covariance = Matrix(inv(factor)), logdet(factor)
    objective = beta -> _poisson_known_v_nll(beta, fit.values, fit.design, precision, logdet_covariance)
    return ForwardDiff.hessian(objective, fit.fit.beta)
end

function vcov(fit::_KnownSamplingFit)
    H = _known_sampling_information(fit)
    factor = cholesky(Symmetric(H); check=false)
    q = length(fit.fit.beta)
    values = issuccess(factor) ? inv(factor)[1:q, 1:q] : fill(NaN, q, q)
    names = coefnames(fit)
    return _GaussianNamedMatrix(values, names, Tuple(names))
end
