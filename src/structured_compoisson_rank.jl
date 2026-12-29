# Internal fit for the intercept-only two-source COM-Poisson model.
# Natural parameters are intercepts, then each source's variances and rank-one
# loadings in source order, then log(ν). Optim works on signed SDs instead.
struct _COMPoissonRankSourcesFit <: StatsAPI.StatisticalModel
    beta::Vector{Float64}
    ν::Float64
    trait_covariances::Vector{Matrix{Float64}}
    parameters::Vector{Float64}
    active_variances::Vector{Pair{Symbol,Int}}
    loglik::Float64
    observations::Int
    converged::Bool
    gradient_norm::Float64
    free_information_min::Float64
    optimizer_attempts::Int
    optimizer_diagnostics::Vector{NamedTuple}
end

coef(fit::_COMPoissonRankSourcesFit) = fit.beta
loglikelihood(fit::_COMPoissonRankSourcesFit) = fit.loglik
nobs(fit::_COMPoissonRankSourcesFit) = fit.observations
# Nominal coordinate count for shape and convergence diagnostics.
dof(fit::_COMPoissonRankSourcesFit) = length(fit.parameters)

_compoisson_rank_ic_error(criterion) = throw(ArgumentError(
    "$criterion is unavailable for named COM-Poisson fits. Use criterion=:blocked_cv for named rank selection."))
StatsAPI.aic(::_COMPoissonRankSourcesFit) = _compoisson_rank_ic_error("AIC")
StatsAPI.aicc(::_COMPoissonRankSourcesFit) = _compoisson_rank_ic_error("AICc")
StatsAPI.bic(::_COMPoissonRankSourcesFit) = _compoisson_rank_ic_error("BIC")

const _CMP_RANK_LABEL = "structured COM-Poisson"
const _CMP_RANK_SCORE_TOL = 1e-5
const _CMP_RANK_FD_STEP = 4e-5
const _CMP_RANK_DEFAULT_G_TOL = 2e-6

function _compoisson_rank_sources(sources, site_groups, n, p)
    return _delta_rank_sources(sources, site_groups, n, p; label=_CMP_RANK_LABEL,
                               require_identity=false, require_replication=false)
end

function _compoisson_rank_layout(sources, p)
    length(sources) == 2 && allunique(s.name for s in sources) ||
        throw(ArgumentError("$_CMP_RANK_LABEL requires two distinctly named covariance sources"))
    all(s -> !s.common && (s.mode === :indep || (s.mode === :latent && s.unique && s.rank == 1)), sources) ||
        throw(ArgumentError("$_CMP_RANK_LABEL requires trait-specific variances and source ranks zero or one"))
    all(s -> _source_nparams(s, p) <= p * (p + 1) ÷ 2, sources) ||
        throw(ArgumentError("$_CMP_RANK_LABEL has too few traits for the source rank"))
    coordinates = p
    ranges = map(sources) do source
        variance = coordinates+1:coordinates+p
        coordinates += _source_nparams(source, p)
        loading = last(variance)+1:coordinates
        (; variance, loading)
    end
    return (; p, ranges, npar=coordinates+1, variance=vcat(getproperty.(ranges, :variance)...))
end

function _compoisson_rank_mask(Y, mask)
    mask === nothing || mask isa AbstractMatrix{Bool} ||
        throw(ArgumentError("$_CMP_RANK_LABEL mask must be a Boolean matrix"))
    observed = _resolve_obs_mask_cells(mask, Y)
    return observed === nothing ? trues(size(Y)) : observed
end

function _compoisson_rank_observed(Y, measured)
    _check_response_support(:count, Y, measured; caller=_CMP_RANK_LABEL)
    observed = _delta_rank_observed(Y, measured)
    isempty(observed.y) && throw(ArgumentError("$_CMP_RANK_LABEL requires at least one observed count"))
    all(<=(min(maxintfloat(Float64), typemax(Int))), observed.y) ||
        throw(ArgumentError("$_CMP_RANK_LABEL requires counts exactly representable as Float64"))
    return merge(observed, (; y=Float64.(observed.y)))
end

function _compoisson_rank_data(Y, sources, site_groups, mask; fitting=false)
    p, n = size(Y)
    layout = _compoisson_rank_layout(sources, p)
    geometry = _compoisson_rank_sources(sources, site_groups, n, p)
    measured = _compoisson_rank_mask(Y, mask)
    observed = _compoisson_rank_observed(Y, measured)
    traits, units, values = observed.traits, observed.units, observed.y
    if fitting
        _check_every_trait_observed(measured, Y)
        for trait in 1:p
            any(>(0), view(values, traits .== trait)) ||
                throw(ArgumentError("$_CMP_RANK_LABEL requires a positive observed count in trait $trait"))
        end
        _delta_rank_validate_measured_groups(geometry, (; units, traits), sources, p, _CMP_RANK_LABEL;
                                              require_replication=false)
    end
    slots = (geometry.ids[units] .- 1) .* p .+ traits
    represented = sort!(unique(slots))
    group_ids, represented_traits = cld.(represented, p), mod1.(represented, p)
    position = Dict(slot => i for (i, slot) in pairs(represented))
    rows = [position[slot] for slot in slots]
    kernels = [K[group_ids, group_ids] for K in geometry.projected]
    return (; y=values, traits, represented_traits, rows, kernels, layout)
end

function _compoisson_rank_covariances(θ, layout)
    return map(layout.ranges) do ranges
        variance = θ[ranges.variance]
        all(>=(0), variance) ||
            throw(DomainError(minimum(variance), "$_CMP_RANK_LABEL variances must be nonnegative"))
        loading = θ[ranges.loading]
        block = Matrix(Diagonal(variance))
        isempty(loading) || (block .+= loading * loading')
        block
    end
end

function _compoisson_rank_support(covariance)
    all(isfinite, covariance) || throw(DomainError(nothing, "nonfinite COM-Poisson predictor covariance"))
    values, vectors = eigen(Symmetric(covariance))
    tolerance = 16 * length(values) * eps(Float64) * maximum(abs, values)
    minimum(values) >= -tolerance ||
        throw(DomainError(minimum(values), "COM-Poisson predictor covariance is not positive semidefinite"))
    positive = values .> tolerance
    return vectors[:, positive] .* sqrt.(values[positive])'
end

function _compoisson_rank_series_mode(η, ν)
    isfinite(η) && abs(η) < _ETA_CLAMP ||
        throw(DomainError(η, "COM-Poisson predictor reaches the native clamp"))
    mode = exp(η / ν)
    isfinite(mode) && mode <= 0.8 * _CMP_LOGZ_CAP ||
        throw(DomainError(mode, "COM-Poisson predictor reaches the asymptotic normalizer"))
    return mode
end

# Bound the omitted normalized tail, including moments through order four.
function _compoisson_rank_tail_bound(η, ν)
    mode = _compoisson_rank_series_mode(η, ν)
    cutoff = max(64.0, ceil(mode + 16 * sqrt(mode / ν + 1)))
    cutoff <= 50_000 || throw(DomainError(cutoff, "COM-Poisson support audit exceeds the series limit"))
    log_last = cutoff * η - ν * loggamma(cutoff + 1) - compoisson_logz(η, ν)
    log_ratio = η - ν * log(cutoff + 1) + 4 * log1p(1 / cutoff)
    log_ratio < 0 || throw(DomainError(log_ratio, "COM-Poisson tail is not decreasing"))
    bound = exp(log_last + 4 * log(cutoff) + log_ratio) / -expm1(log_ratio)
    isfinite(bound) && bound <= 1e-11 ||
        throw(DomainError(bound, "COM-Poisson normalizer tail exceeds the audit tolerance"))
    return bound
end

function _compoisson_rank_audit(y, design, β, ν, value)
    k = size(design, 2)
    z = zeros(k)
    if k > 0
        z, ok = _compoisson_mode(y, design, β, ν)
        ok || ((z, ok) = _compoisson_mode(y, design, β, ν; maxiter=2000))
        ok || throw(DomainError(value, "COM-Poisson conditional mode could not be scored"))
    end
    η = β + design * z
    tail_bound = maximum(x -> _compoisson_rank_tail_bound(x, ν), unique(vcat(β, η)))
    terms = _cmp_score_weight.(y, η, ν)
    weights = last.(terms)
    all(>(1e-8), weights) || throw(DomainError(minimum(weights), "COM-Poisson mode hits the native curvature floor"))
    mode_gradient = k == 0 ? 0.0 : norm(design' * first.(terms) - z, Inf)
    mode_gradient <= 1e-6 || throw(DomainError(mode_gradient, "COM-Poisson conditional mode is not stationary"))
    normalized = sum(compoisson_logpdf.(y, η, ν)) - dot(z, z) / 2
    if k > 0
        information = Symmetric(design' * (weights .* design) + I)
        normalized -= logdet(cholesky(information)) / 2
    end
    normalization_gap = abs(normalized - value)
    normalization_gap <= 1e-8 ||
        throw(DomainError(normalization_gap, "COM-Poisson Laplace normalization audit disagrees"))
    return (; mode_gradient, normalization_gap, tail_bound)
end

function _compoisson_rank_value(cells, θ; audit=false)
    length(θ) == cells.layout.npar || throw(DimensionMismatch("wrong COM-Poisson rank parameter count"))
    all(isfinite, θ) || throw(DomainError(nothing, "COM-Poisson rank parameters must be finite"))
    ν = exp(θ[end])
    isfinite(ν) && ν > 0 || throw(DomainError(ν, "COM-Poisson exponent must be finite and positive"))
    β = θ[cells.traits]
    foreach(η -> _compoisson_rank_series_mode(η, ν), unique(β))
    blocks = _compoisson_rank_covariances(θ, cells.layout)
    traits = cells.represented_traits
    covariance = sum(K .* block[traits, traits] for (K, block) in zip(cells.kernels, blocks))
    root = _compoisson_rank_support(covariance)
    design = root[cells.rows, :]
    support_rank = size(root, 2)
    # With no latent variation the Gaussian integral is one, including on a
    # fully zero face. Counts on zero design rows also remain in the likelihood.
    value = if support_rank == 0
        sum(compoisson_logpdf.(cells.y, β, ν))
    else
        compoisson_marginal_loglik_laplace(reshape(cells.y, :, 1), design, β, ν)
    end
    isfinite(value) || throw(DomainError(value, "COM-Poisson conditional mode could not be scored"))
    audit || return value
    diagnostic = _compoisson_rank_audit(cells.y, design, β, ν, value)
    return (; value, measured=length(cells.y), support_rank, represented=length(traits), diagnostic...)
end

function _structured_compoisson_rank_point(Y, sources, parameters; site_groups, mask=nothing)
    cells = _compoisson_rank_data(Y, sources, site_groups, mask)
    return _compoisson_rank_value(cells, parameters; audit=true)
end

function _compoisson_rank_initial(cells, ν_start, variance_start, loading_start)
    layout = cells.layout
    ν_start isa Real && isfinite(ν_start) && ν_start > 0 ||
        throw(ArgumentError("COM-Poisson starting exponent must be finite and positive"))
    variance_start === nothing || length(variance_start) == length(layout.ranges) ||
        throw(DimensionMismatch("supply one COM-Poisson variance start per covariance source"))
    loading_start === nothing || length(loading_start) == length(layout.ranges) ||
        throw(DimensionMismatch("supply one COM-Poisson loading start per covariance source"))
    θ = zeros(layout.npar)
    for trait in 1:layout.p
        observed = view(cells.y, cells.traits .== trait)
        θ[trait] = log((sum(observed) + 0.5) / (length(observed) + 0.5))
    end
    for (j, ranges) in enumerate(layout.ranges)
        v = variance_start === nothing ? fill(0.25, length(ranges.variance)) : variance_start[j]
        λ = loading_start === nothing ? fill(0.15, length(ranges.loading)) : loading_start[j]
        length(v) == length(ranges.variance) && length(λ) == length(ranges.loading) ||
            throw(DimensionMismatch("COM-Poisson starts must match each source's rank and traits"))
        all(x -> isfinite(x) && x > 0, v) && all(isfinite, λ) ||
            throw(ArgumentError("COM-Poisson starts require positive variances and finite loadings"))
        θ[ranges.variance] .= sqrt.(v)
        θ[ranges.loading] .= λ
    end
    θ[end] = log(ν_start)
    all(isfinite, θ) || throw(ArgumentError("COM-Poisson starts exceed Float64 range"))
    return θ
end

function _compoisson_rank_natural(packed, variance)
    natural = copy(packed)
    natural[variance] .= abs2.(packed[variance])
    return natural
end

function _compoisson_rank_gradient!(gradient, loss, θ, bounded, base, step; fourth=false, inward=step)
    trial = copy(θ)
    for j in eachindex(θ)
        x = θ[j]
        h = step * max(1, abs(x))
        if bounded[j] && x < (fourth ? 2h : h)
            trial[j] = x + inward
            d1 = loss(trial) - base
            trial[j] = x + 2inward
            d2 = loss(trial) - base
            gradient[j] = (4d1 - d2) / (2inward)
        else
            trial[j] = x + h
            upper = loss(trial)
            trial[j] = x - h
            lower = loss(trial)
            if fourth
                trial[j] = x + 2h
                upper2 = loss(trial)
                trial[j] = x - 2h
                lower2 = loss(trial)
                gradient[j] = (8 * (upper - lower) - (upper2 - lower2)) / (12h)
            else
                gradient[j] = (upper - lower) / (2h)
            end
        end
        trial[j] = x
    end
    return gradient
end

function _compoisson_rank_information(loss, θ, bounded, free, base)
    steps = [bounded[i] ? min(5e-4, θ[i] / 4) : 5e-4 * max(1, abs(θ[i])) for i in free]
    trial = copy(θ)
    info = zeros(length(free), length(free))
    for (a, i) in enumerate(free)
        h = steps[a]
        trial[i] = θ[i] + h
        hi = loss(trial)
        trial[i] = θ[i] - h
        lo = loss(trial)
        trial[i] = θ[i]
        info[a, a] = ((hi - base) + (lo - base)) / h^2
        for b in 1:a-1
            j = free[b]
            k = steps[b]
            mixed = 0.0
            for si in (-1, 1), sj in (-1, 1)
                trial[i] = θ[i] + si * h
                trial[j] = θ[j] + sj * k
                mixed += si * sj * (loss(trial) - base)
            end
            trial[i] = θ[i]
            trial[j] = θ[j]
            info[b, a] = info[a, b] = mixed / (4h * k)
        end
    end
    all(isfinite, info) || throw(DomainError(nothing, "COM-Poisson free information is nonfinite"))
    return Symmetric(info)
end

function _compoisson_rank_polish!(θ, loss, bounded, active)
    θ[active] .= 0
    free_variances = bounded .& .!active
    θ[free_variances .& iszero.(θ)] .= 1e-6
    free = findall(!, active)
    for iteration in 0:3
        value = loss(θ)
        gradient = _compoisson_rank_gradient!(similar(θ), loss, θ, bounded, value, 2e-4; fourth=true, inward=1e-5)
        alternate = _compoisson_rank_gradient!(similar(θ), loss, θ, bounded, value, 4e-4; fourth=true, inward=2e-5)
        all(isfinite, gradient) && all(isfinite, alternate) ||
            throw(DomainError(nothing, "COM-Poisson face scores are nonfinite"))
        info = _compoisson_rank_information(loss, θ, bounded, free, value)
        curvature = minimum(eigvals(info))
        curvature > 0 || throw(DomainError(curvature, "COM-Poisson free information is not positive definite"))
        free_score = max(norm(gradient[free], Inf), norm(alternate[free], Inf))
        if free_score <= 2e-8 || iteration == 3
            active_score = any(active) ? -min(minimum(gradient[active]), minimum(alternate[active])) : -Inf
            return (; free_score, active_score, curvature, iteration, score=-gradient, alternate_score=-alternate,
                    stencil_gap=norm(gradient - alternate, Inf))
        end
        direction = cholesky(info) \ gradient[free]
        accepted = false
        for halving in 0:18
            proposed = copy(θ)
            proposed[free] .-= direction / 2^halving
            all(>(0), proposed[free_variances]) || continue
            if loss(proposed) <= value + 64eps(Float64) * abs(value)
                θ .= proposed
                accepted = true
                break
            end
        end
        accepted || throw(DomainError(value, "COM-Poisson face refinement did not improve the training loss"))
    end
    error("unreachable COM-Poisson face refinement")
end

# Optim's enum alone can hide a coincident time, call or line-search stop.
# Keep the strict path for older result layouts without independent flags.
function _compoisson_rank_can_refine_stop(code, flags, iterations;
        g_tol, initial_loss, terminal_loss, reported_loss, reported_norm, packed_norm)
    flags isa NamedTuple && iterations > 0 || return false
    prohibited = (:time_limit, :f_limit_reached, :g_limit_reached, :h_limit_reached,
                  :callback, :f_increased, :ls_failed)
    supported = (:x_converged, :f_converged, :g_converged, :iterations, prohibited...)
    length(flags) == length(supported) && all(flag -> get(flags, flag, nothing) isa Bool, supported) ||
        return false
    expected = if code == "NoXChange"
        :x_converged
    elseif code == "NoObjectiveChange"
        :f_converged
    elseif code == "Iterations"
        :iterations
    else
        return false
    end
    flags[expected] && !any(flag -> flags[flag], prohibited) || return false

    # The near-stationarity bound also applies when a caller loosens g_tol.
    cap = 2 * min(g_tol, _CMP_RANK_DEFAULT_G_TOL)
    all(isfinite, (initial_loss, terminal_loss, reported_loss)) || return false
    terminal_loss <= initial_loss + 1e-8 && abs(terminal_loss - reported_loss) <= 1e-8 || return false
    return 0 <= reported_norm <= cap && 0 <= packed_norm <= cap
end

function _compoisson_rank_optimize(cells, packed, bounded; g_tol, iterations, time_limit)
    refused = Dict{String,Int}()
    evaluations = 0
    function loss(θ)
        evaluations += 1
        try
            return -_compoisson_rank_value(cells, θ)
        catch err
            err isa DomainError || rethrow()
            refused[err.msg] = get(refused, err.msg, 0) + 1
            return Inf
        end
    end
    packed_loss(σ) = loss(_compoisson_rank_natural(σ, cells.layout.variance))
    unconstrained = falses(length(packed))
    gradient!(g, σ) = _compoisson_rank_gradient!(g, packed_loss, σ, unconstrained, NaN, _CMP_RANK_FD_STEP)
    method = Optim.BFGS(linesearch=Optim.LineSearches.BackTracking(order=2))
    options = Optim.Options(; iterations, g_tol, time_limit)
    initial = packed_loss(packed)
    result = Optim.optimize(packed_loss, gradient!, packed, method, options)
    raw_packed = Optim.minimizer(result)
    raw = _compoisson_rank_natural(raw_packed, cells.layout.variance)
    θ = copy(raw)
    initial_converged = Optim.g_converged(result)
    code = hasproperty(result, :termination_code) ? string(result.termination_code) :
           initial_converged ? "gradient tolerance" : "gradient tolerance unmet"
    base = loss(raw)
    packed_gradient = gradient!(similar(packed), raw_packed)
    natural_gradient = _compoisson_rank_gradient!(similar(raw), loss, raw, bounded, base, _CMP_RANK_FD_STEP)
    active = bounded .& (raw .<= 1e-7) .& (natural_gradient .> 0)
    completed_iterations = Optim.iterations(result)
    stop_flags = hasproperty(result, :stopped_by) ? result.stopped_by : nothing
    reported_norm = hasproperty(result, :g_residual) ? result.g_residual : NaN
    packed_norm = norm(packed_gradient, Inf)
    gradient_eligible = initial_converged && packed_norm <= g_tol
    alternate_eligible = !gradient_eligible && all(isfinite, natural_gradient) &&
        _compoisson_rank_can_refine_stop(code, stop_flags, completed_iterations; g_tol,
            initial_loss=initial, terminal_loss=base, reported_loss=Optim.minimum(result),
            reported_norm, packed_norm)
    raw_diag = (; parameters=raw, packed=copy(raw_packed), code, stop_flags,
        iterations=completed_iterations, gradient_converged=initial_converged,
        gradient_eligible, alternate_eligible, reported_gradient_norm=reported_norm,
        packed_gradient_norm=packed_norm, natural_score=-natural_gradient, value=-base)
    polished = point = nothing
    message = nothing
    try
        gradient_eligible || alternate_eligible ||
            throw(DomainError(packed_norm, "COM-Poisson Optim gradient tolerance was not met"))
        isfinite(initial) && isfinite(base) && abs(base - Optim.minimum(result)) <= 1e-8 ||
            throw(DomainError(base, "COM-Poisson raw and replayed training losses disagree"))
        all(isfinite, natural_gradient) || throw(DomainError(nothing, "COM-Poisson raw natural score is nonfinite"))
        polished = _compoisson_rank_polish!(θ, loss, bounded, active)
        polished.free_score <= _CMP_RANK_SCORE_TOL && polished.active_score <= _CMP_RANK_SCORE_TOL &&
            polished.stencil_gap <= _CMP_RANK_SCORE_TOL ||
            throw(DomainError(nothing, "COM-Poisson boundary or free score audit failed"))
        all(>=(1e-8), θ[bounded .& .!active]) ||
            throw(DomainError(nothing, "COM-Poisson fit has a nearly zero free variance"))
        all(ranges -> all(x -> abs(x) >= 1e-4, view(θ, ranges.loading)), cells.layout.ranges) &&
            exp(θ[end]) >= 1e-4 ||
            throw(DomainError(nothing, "COM-Poisson loading or dispersion collapsed"))
        checked = _compoisson_rank_value(cells, θ; audit=true)
        checked.value >= max(-initial, -base) - 1e-8 ||
            throw(DomainError(checked.value, "COM-Poisson face refinement reduced the training likelihood"))
        point = checked
    catch err
        err isa DomainError || rethrow()
        message = err.msg
    end
    return (; θ, active, point, polished, initial=-initial, raw=raw_diag, refused, evaluations, message)
end

function _fit_structured_compoisson_rank(Y, sources; site_groups, mask=nothing,
        ν_start=0.85, variance_start=nothing, loading_start=nothing,
        g_tol=_CMP_RANK_DEFAULT_G_TOL, iterations=110, time_limit=160.0)
    isfinite(g_tol) && g_tol > 0 && iterations isa Integer && iterations >= 0 &&
        isfinite(time_limit) && time_limit > 0 ||
        throw(ArgumentError("COM-Poisson optimizer requires a positive tolerance and time limit and nonnegative iterations"))
    cells = _compoisson_rank_data(Y, sources, site_groups, mask; fitting=true)
    bounded = falses(cells.layout.npar)
    bounded[cells.layout.variance] .= true
    packed = _compoisson_rank_initial(cells, ν_start, variance_start, loading_start)
    result = _compoisson_rank_optimize(cells, packed, bounded; g_tol, iterations, time_limit)
    θ = result.θ
    active = [source.name => trait for (source, ranges) in zip(sources, cells.layout.ranges)
              for (trait, index) in enumerate(ranges.variance) if iszero(θ[index])]
    gradient = result.polished === nothing ? Inf : result.polished.free_score
    curvature = result.polished === nothing ? NaN : result.polished.curvature
    ll = result.point === nothing ? -Inf : result.point.value
    diagnostics = (; result.initial, result.raw, inferred_face=result.active, result.polished,
        result.point, result.refused, result.evaluations, result.message)
    return _COMPoissonRankSourcesFit(θ[1:cells.layout.p], exp(θ[end]), _compoisson_rank_covariances(θ, cells.layout),
        θ, active, ll, length(cells.y), result.point !== nothing, gradient, curvature, 1, NamedTuple[diagnostics])
end

function _structured_compoisson_rank_cv_point(Y, sources, training; site_groups, mask=nothing, kwargs...)
    p, n = size(Y)
    _compoisson_rank_layout(sources, p)
    _compoisson_rank_sources(sources, site_groups, n, p)
    training isa AbstractVector{<:Integer} && allunique(training) &&
        all(i -> !(i isa Bool) && 1 <= i <= n, training) ||
        throw(ArgumentError("COM-Poisson training columns must be distinct valid indices"))
    held = setdiff(axes(Y, 2), training)
    isempty(intersect(site_groups[training], site_groups[held])) ||
        throw(ArgumentError("COM-Poisson training and held columns must contain disjoint site groups"))
    measured = _compoisson_rank_mask(Y, mask)
    n_train, n_held = count(view(measured, :, training)), count(view(measured, :, held))
    n_train > 0 && n_held > 0 || throw(ArgumentError("COM-Poisson fold needs measured training and held counts"))
    Y_train = Y[:, training]
    training_sources = _structured_training_sources(sources, training)
    mask_train = measured[:, training]
    groups_train = site_groups[training]
    fit = _fit_structured_compoisson_rank(Y_train, training_sources; site_groups=groups_train, mask=mask_train, kwargs...)
    fit.converged || return (; fit, training_loglik=missing, joint_loglik=missing, held_score=missing, n_train, n_held,
        message=only(fit.optimizer_diagnostics).message)
    train = _structured_compoisson_rank_point(Y_train, training_sources, fit.parameters;
                                              site_groups=groups_train, mask=mask_train)
    joint = _structured_compoisson_rank_point(Y, sources, fit.parameters; site_groups, mask=measured)
    train.measured == nobs(fit) == n_train && joint.measured - train.measured == n_held ||
        error("COM-Poisson blocked score changed the measured counts")
    abs(train.value - loglikelihood(fit)) <= 1e-8 ||
        error("COM-Poisson training fit and replay likelihoods disagree")
    score = joint.value - train.value
    isfinite(score) && score <= 0 || error("COM-Poisson held score is unavailable")
    return (; fit, training_loglik=train.value, joint_loglik=joint.value, held_score=score, n_train, n_held,
        message=nothing)
end

function _select_compoisson_ranks(Y, sources; ranks, criterion, site_groups, folds, mask, tie_atol,
        X, coefficient_names, N, sigma_eps_fixed, g_tol, iterations, optimizer, link,
        predictor, power, power_group)
    criterion === :blocked_cv || throw(ArgumentError(
        "$_CMP_RANK_LABEL rank selection requires criterion=:blocked_cv"))
    X === nothing && coefficient_names === nothing || throw(ArgumentError(
        "$_CMP_RANK_LABEL rank selection uses one intercept per trait"))
    N === nothing && sigma_eps_fixed === nothing || throw(ArgumentError(
        "$_CMP_RANK_LABEL rank selection does not use trial counts or a fixed Gaussian residual scale"))
    (link === nothing || link isa LogLink) && predictor === nothing || throw(ArgumentError(
        "$_CMP_RANK_LABEL rank selection uses a log-rate predictor with LogLink"))
    power === nothing && power_group === nothing || throw(ArgumentError(
        "$_CMP_RANK_LABEL rank selection estimates one shared exponent and does not use Tweedie power controls"))
    optimizer === nothing || throw(ArgumentError(
        "$_CMP_RANK_LABEL rank selection uses its checked boundary optimizer"))
    g_tol isa Real && !(g_tol isa Bool) && isfinite(g_tol) && g_tol > 0 &&
        iterations isa Integer && !(iterations isa Bool) && iterations >= 0 ||
        throw(ArgumentError("invalid COM-Poisson optimizer tolerance or iteration limit"))

    p, n = size(Y)
    selected, grid = _structured_rank_grid(sources, ranks, p)
    all(configuration -> all(<=(1), configuration), grid) ||
        throw(ArgumentError("$_CMP_RANK_LABEL rank selection supports ranks zero or one"))
    first_candidate = _structured_candidate_sources(sources, NamedTuple{Tuple(selected)}(first(grid)))
    _compoisson_rank_layout(first_candidate, p)
    geometry = _compoisson_rank_sources(first_candidate, site_groups, n, p)
    measured = _compoisson_rank_mask(Y, mask)
    observed = _compoisson_rank_observed(Y, measured)
    _check_every_trait_observed(measured, Y)
    _delta_rank_validate_measured_groups(geometry, observed, first_candidate, p, _CMP_RANK_LABEL;
                                          require_replication=false)

    function evaluate(candidate, training)
        point = _structured_compoisson_rank_cv_point(Y, candidate, training;
                                                      site_groups, mask=measured, g_tol, iterations)
        ismissing(point.held_score) && error("$_CMP_RANK_LABEL training fold: $(point.message)")
        dof(point.fit) == p + sum(s -> _source_nparams(s, p), candidate) + 1 ||
            error("$_CMP_RANK_LABEL training fit returned the wrong parameter count")
        return point.held_score
    end
    function refit(candidate)
        fit = _fit_structured_compoisson_rank(Y, candidate; site_groups, mask=measured, g_tol, iterations)
        fit.converged || error("$_CMP_RANK_LABEL full-data refit: $(only(fit.optimizer_diagnostics).message)")
        return fit
    end
    function check_refit(fit, candidate)
        nobs(fit) == length(observed.cells) || return "$_CMP_RANK_LABEL refit returned the wrong observation count"
        dof(fit) == p + sum(s -> _source_nparams(s, p), candidate) + 1 ||
            return "$_CMP_RANK_LABEL refit returned the wrong parameter count"
        return nothing
    end
    counts(training) = _structured_rank_measured_fold_counts(observed, geometry.ids, training, iszero)
    result = _structured_blocked_grid(evaluate, refit, sources, ranks, folds, p, n, tie_atol;
                                      groups=site_groups, check_refit, fold_counts=counts)
    return mask === nothing && all(measured) ? result : merge(result, (; observation_mask=copy(measured)))
end
