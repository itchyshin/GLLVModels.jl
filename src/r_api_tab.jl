struct _TabFormulaFit{F,D,T} <: StatsAPI.StatisticalModel
    model::F
    frame::D
    design::Matrix{Float64}
    rhs::T
    fixed_names::Vector{String}
    response_names::Vector{String}
    ids::Vector{Int}
    values::Vector{Union{Missing,Float64}}
    weights::Vector{Float64}
    beta::Vector{Float64}
    precision::Vector{Float64}
    zero_inflation::Vector{Float64}
    covariance::Union{Nothing,Matrix{Float64}}
    loglik::Float64
    weighted_objective::Bool
    converged::Bool
    unit_key::Symbol
    response_key::Symbol
end

function _tab_formula_fit(formula, data; family::_TabFamily, response, unit, weights, offset,
                          trait=nothing, K=0, se::Bool=true, missing=miss_control(),
                          integration=:laplace, estimator=:ml, REML=false,
                          iterations::Integer=500, g_tol::Real=1e-7,
                          optimizer=nothing, contrasts=Dict{Symbol,Any}(), silent::Bool=false)
    family.link === :logit || throw(ArgumentError("The cover families require the logit link."))
    isequal(K, 0) || throw(ArgumentError("The cover formula currently uses fixed effects. Omit latent terms and use K = 0."))
    Symbol(integration) === :laplace && Symbol(estimator) === :ml && REML === false ||
        throw(ArgumentError("Use the ordinary Laplace ML controls for cover fits."))
    offset === nothing || throw(ArgumentError("The fixed-effect cover formula currently requires predictors in the formula without an offset."))
    missing isa MissControl && missing.response in ("drop", "include") &&
        missing.predictor == "fail" && missing.engine == "laplace" ||
        throw(ArgumentError("Use the drop or include response policy and complete fixed predictors."))
    Meta.isexpr(formula, :call, 3) && first(formula.args) === :~ ||
        throw(ArgumentError("Supply a quoted cover formula."))
    _, lhs, rhs = formula.args
    frame, measured, group, unit_key, wide = _known_sampling_frame(lhs, data, unit, response, trait)
    n_input = wide ? length(first(Tables.columntable(data))) : length(frame[measured])
    measured_rows = findall(!ismissing, frame[measured])
    isempty(measured_rows) && throw(ArgumentError("A cover fit requires measured responses."))
    labels = if wide
        unique(frame[group])
    else
        string.(StatsModels.levels(Tables.columntable(data)[group]))
    end
    labels = filter(in(Set(frame[group][measured_rows])), labels)
    allunique(labels) || throw(ArgumentError("Supply distinct response labels."))
    all(in(labels), frame[group]) ||
        throw(ArgumentError("Each cover response requires at least one measurement."))
    if weights === nothing
        row_weights = ones(length(frame[measured]))
    else
        weights isa AbstractVector && length(weights) == n_input ||
            throw(ArgumentError("Supply one prior weight per input row."))
        row_weights = wide ? repeat(collect(weights); inner=length(labels)) : collect(weights)
    end

    include_missing = missing.response == "include"
    kept = include_missing ? eachindex(frame[measured]) : measured_rows
    frame = map(column -> column[kept], frame)
    fitted_values = frame[measured]
    observed = findall(!ismissing, fitted_values)
    raw = fitted_values[observed]
    cutoff = family.delta
    all(y -> y isa Real && isfinite(y) && (iszero(y) || isone(y) || cutoff <= y <= 1 - cutoff), raw) ||
        throw(ArgumentError("Recorded cover must be 0, 1, or within [delta, 1 - delta]."))
    any(w -> !(w isa Real) || w isa Bool || !isfinite(w) || w < 0, row_weights[measured_rows]) &&
        throw(ArgumentError("Supply finite nonnegative weights on measured responses."))
    kept_weights = Float64[ismissing(y) ? 1 : row_weights[i] for (i, y) in zip(kept, fitted_values)]
    response_index = Dict(label => i for (i, label) in enumerate(labels))
    ids = [response_index[label] for label in frame[group]]
    group_weights = [sum(kept_weights[i] for i in observed if ids[i] == j; init=0.0)
                     for j in eachindex(labels)]
    all(>(0), group_weights) || throw(ArgumentError("Each cover response requires positive weight on a measurement."))
    terms = _flatten_plus(rhs)
    all(t -> t isa Symbol || t in (0, 1) || Meta.isexpr(t, :call, 3) && t.args[1] in (:&, :(:)), terms) ||
        throw(ArgumentError("Use fixed columns and fixed interactions on the cover formula."))
    provided = Dict{Symbol,Any}(contrasts)
    length(labels) > 1 && get!(provided, group, StatsModels.DummyCoding(; levels=labels))
    design, names, applied_rhs = _response_kernel_design(terms, frame, (), group, wide; contrasts=provided)

    X = design[observed, :]
    y = Float64.(raw)
    positive = kept_weights[observed] .> 0
    rank(X[positive, :]) == size(X, 2) || throw(ArgumentError("The cover fixed-effect design is rank deficient."))
    # Starting values are on the ordinary fixed-effect coordinates.
    means = [sum(kept_weights[i] * fitted_values[i] for i in observed if ids[i] == j;
                 init=0.0) / group_weights[j] for j in eachindex(labels)]
    initial_eta = linkfun.(Ref(LogitLink()), clamp.(means, 0.01, 0.99))
    root_weights = sqrt.(kept_weights[observed][positive])
    initial_beta = (X[positive, :] .* root_weights) \ (initial_eta[ids[observed][positive]] .* root_weights)
    initial_phi = fill(log(4 / (1 - 4 / 10000)), length(labels))
    initial_zero = _tab_zi(family) ? fill(log(0.2 / 0.8), length(labels)) : Float64[]
    observed_ids = ids[observed]
    observed_weights = kept_weights[observed]
    objective = par -> _tab_nll(par, X, y, observed_ids, observed_weights, family, length(labels))
    method = _optimizer_method(optimizer, Optim.BFGS(); route="cover")
    result = Optim.optimize(objective, (out, x) -> ForwardDiff.gradient!(out, objective, x),
        [initial_beta; initial_phi; initial_zero], method, Optim.Options(; iterations, g_tol))
    par = Optim.minimizer(result)
    beta = par[1:size(X, 2)]
    phi = _tab_precision.(par[size(X, 2) + 1:size(X, 2) + length(labels)])
    zi = _tab_zi(family) ? linkinv.(Ref(LogitLink()), par[size(X, 2) + length(labels) + 1:end]) :
                          zeros(length(labels))
    weighted_objective = any(w -> abs(w - 1) > sqrt(eps(Float64)), observed_weights)
    if weighted_objective && !silent
        @warn "Non-unit cover weights define a weighted objective. Ordinary likelihood and Wald uncertainty are unavailable."
    end
    info = se && !weighted_objective && isfinite(Optim.minimum(result)) ? ForwardDiff.hessian(objective, par) : nothing
    factor = info === nothing || !all(isfinite, info) ? nothing : cholesky(Symmetric(info); check=false)
    covariance = factor === nothing || !issuccess(factor) ? nothing : Matrix(inv(factor))
    ll, converged, _ = _fit_verdict(result)
    converged || silent || @warn "The cover fit did not converge. Inspect its fitted estimates."
    return _TabFormulaFit(family, frame, design, applied_rhs, names, labels, ids,
        Vector{Union{Missing,Float64}}(fitted_values), kept_weights, beta, phi, zi, covariance,
        ll, weighted_objective, converged, unit_key, group)
end

StatsAPI.coefnames(fit::_TabFormulaFit) = copy(fit.fixed_names)
coef(fit::_TabFormulaFit) = _GaussianNamedVector(copy(fit.beta), coefnames(fit))
fixef(fit::_TabFormulaFit) = coef(fit)
function loglikelihood(fit::_TabFormulaFit)
    fit.weighted_objective && throw(ArgumentError("loglikelihood is undefined for a non-unit weighted cover objective."))
    return fit.loglik
end
modelframe(fit::_TabFormulaFit) = map(column -> column[.!ismissing.(fit.values)], fit.frame)
modelmatrix(fit::_TabFormulaFit) = fit.design[.!ismissing.(fit.values), :]
nobs(fit::_TabFormulaFit) = count(!ismissing, fit.values)
dof(fit::_TabFormulaFit) = length(fit.beta) + (1 + Int(_tab_zi(fit.model))) * length(fit.precision)
dof_residual(fit::_TabFormulaFit) = nobs(fit) - dof(fit)
aic(fit::_TabFormulaFit; k::Real=2) = -2loglikelihood(fit) + k * dof(fit)
bic(fit::_TabFormulaFit) = -2loglikelihood(fit) + dof(fit) * log(
    count(i -> !ismissing(fit.values[i]) && fit.weights[i] > 0, eachindex(fit.values)))
is_converged(fit::_TabFormulaFit; include_hessian::Bool=false) =
    fit.converged && (!include_hessian || fit.covariance !== nothing)

function family(fit::_TabFormulaFit)
    return merge(family(fit.model), (; response=copy(fit.response_names),
        precision=copy(fit.precision), zero_inflation=copy(fit.zero_inflation)))
end

function vcov(fit::_TabFormulaFit)
    fit.covariance === nothing && throw(ArgumentError("Fixed-effect covariance is unavailable for this cover fit."))
    fixed = eachindex(fit.beta)
    return fit.covariance[fixed, fixed]
end

stderror(fit::_TabFormulaFit) = _GaussianNamedVector(sqrt.(diag(vcov(fit))), coefnames(fit))

function confint(fit::_TabFormulaFit; level::Real=0.95, method=:wald)
    !isa(level, Bool) && 0 < level < 1 || throw(ArgumentError("level must be between zero and one."))
    Symbol(method) === :wald || throw(ArgumentError("Use method = :wald for cover fixed effects."))
    half_width = quantile(Normal(), (1 + level) / 2) .* sqrt.(diag(vcov(fit)))
    return (; term=coefnames(fit), estimate=copy(fit.beta), lower=fit.beta .- half_width,
              upper=fit.beta .+ half_width)
end

function _tab_prediction(fit, X, ids, type)
    name = Symbol(type)
    name in (:link, :response) || throw(ArgumentError("Cover prediction takes type = :link or :response."))
    eta = X * fit.beta
    name === :link && return eta
    return [_tab_recorded_mean(fit.model.delta, e, fit.precision[g], fit.zero_inflation[g])
            for (e, g) in zip(eta, ids)]
end

fitted(fit::_TabFormulaFit; type=:response) = _tab_prediction(fit, fit.design, fit.ids, type)

function predict(fit::_TabFormulaFit, data=nothing; newdata=nothing, type=:link, format=:native)
    data === nothing || newdata === nothing || throw(ArgumentError("Supply newdata once."))
    fresh = data === nothing ? newdata : data
    if fresh === nothing
        frame, X, ids = fit.frame, fit.design, fit.ids
    else
        frame = Tables.columntable(fresh)
        key = fit.response_key
        haskey(frame, key) || throw(ArgumentError("Supply the fitted response column `$key` in newdata."))
        labels = string.(frame[key])
        lookup = Dict(label=>j for (j, label) in enumerate(fit.response_names))
        all(haskey(lookup, label) for label in labels) ||
            throw(ArgumentError("New data contain an unknown cover response."))
        frame = merge(map(collect, frame), NamedTuple{(key,)}((labels,)))
        ids = [lookup[label] for label in labels]
        if fit.rhs === nothing
            X = zeros(length(labels), 0)
        else
            _response_predict_check_levels(fit.rhs, frame)
            X = StatsModels.modelmatrix(fit.rhs, _widen_narrow_integer_columns(frame))
        end
    end
    values = _tab_prediction(fit, X, ids, type)
    format === :native && return values
    format === :table || throw(ArgumentError("Use format = :native or :table."))
    return merge(frame, (; est=values))
end

function _tab_rng(seed, rng)
    seed === nothing && return rng
    seed isa Integer && !(seed isa Bool) && 0 <= seed <= typemax(Int) ||
        throw(ArgumentError("Supply a nonnegative integer seed."))
    return _RUniformStream(Int(seed))
end

_tab_uniform(rng::AbstractRNG) = rand(rng)
_tab_uniform(rng::_RUniformStream) = _r_uniform!(rng)
_tab_beta_draw(rng::AbstractRNG, a, b) = rand(rng, Beta(a, b))
_tab_beta_draw(rng::_RUniformStream, a, b) = _r_beta!(rng, a, b)

function simulate(fit::_TabFormulaFit; nsim::Integer=1, seed=nothing,
                  rng=Random.default_rng(), newdata=nothing, condition_on_RE::Bool=false)
    nsim > 0 && !(nsim isa Bool) || throw(ArgumentError("nsim must be a positive integer."))
    newdata === nothing || throw(ArgumentError("Cover simulation uses fitted rows only."))
    stream = _tab_rng(seed, rng)
    eta = fitted(fit; type=:link)
    draws = Matrix{Union{Missing,Float64}}(undef, length(eta), nsim)
    for j in axes(draws, 2), i in eachindex(eta)
        g = fit.ids[i]
        value = if _tab_zi(fit.model) && _tab_uniform(stream) < fit.zero_inflation[g]
            0.0
        else
            a, b = _tab_shapes(eta[i], fit.precision[g])
            u = _tab_beta_draw(stream, a, b)
            u < fit.model.delta ? 0.0 : u > 1 - fit.model.delta ? 1.0 : u
        end
        draws[i, j] = ismissing(fit.values[i]) ? missing : value
    end
    return draws
end

function residuals(fit::_TabFormulaFit; type=:quantile, scale=:normal, seed=nothing,
                   rng=Random.default_rng())
    Symbol(type) === :quantile || throw(ArgumentError("Use type = :quantile for the cover CDF residual."))
    Symbol(scale) in (:normal, :uniform) || throw(ArgumentError("Use scale = :normal or :uniform."))
    stream = _tab_rng(seed, rng)
    eta = fitted(fit; type=:link)
    lower = Vector{Union{Missing,Float64}}(missing, length(eta))
    upper = similar(lower)
    values = similar(lower)
    for i in eachindex(eta)
        observed = fit.values[i]
        if ismissing(observed)
            upper[i] = values[i] = missing
            continue
        end
        g = fit.ids[i]
        a, b = _tab_shapes(eta[i], fit.precision[g])
        p = fit.zero_inflation[g]
        delta = fit.model.delta
        if iszero(observed)
            lo, hi = 0.0, p + (1 - p) * exp(_tab_logbeta_lower(delta, a, b))
        elseif isone(observed)
            lo, hi = 1 - (1 - p) * exp(_tab_logbeta_lower(delta, b, a)), 1.0
        else
            lo = hi = p + (1 - p) * exp(_tab_logbeta_lower(observed, a, b))
        end
        lower[i], upper[i] = lo, hi
        u = lo == hi ? lo : lo + (hi - lo) * _tab_uniform(stream)
        values[i] = Symbol(scale) === :uniform ? u : quantile(Normal(), clamp(u, eps(), 1 - eps()))
    end
    return (; residual=values, cdf_lower=lower, cdf_upper=upper)
end
