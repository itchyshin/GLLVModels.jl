const _DeltaRankFamily = Union{DeltaLogNormal,DeltaGamma}

struct DeltaRankSourcesFit{F<:_DeltaRankFamily} <: StatsAPI.StatisticalModel
    family::F
    beta::Vector{Float64}
    trait_covariances::Vector{Matrix{Float64}}
    dispersion::Vector{Float64}
    parameters::Vector{Float64}
    loglik::Float64
    observations::Int
    converged::Bool
    gradient_norm::Float64
    mode_gradient::Float64
    optimizer_diagnostics::Vector{NamedTuple}
end

coef(fit::DeltaRankSourcesFit) = fit.beta
isconverged(fit::DeltaRankSourcesFit) = fit.converged

function Base.show(io::IO, fit::DeltaRankSourcesFit)
    print(io, "DeltaRankSourcesFit(", nameof(typeof(fit.family)), ", traits=", length(coef(fit)),
          ", nobs=", nobs(fit), ", dof=", dof(fit), ", loglik=", loglikelihood(fit),
          ", converged=", isconverged(fit), ")")
end

loglikelihood(fit::DeltaRankSourcesFit) = fit.loglik
nobs(fit::DeltaRankSourcesFit) = fit.observations
dof(fit::DeltaRankSourcesFit) = length(fit.parameters)

_delta_rank_amount_constants(::DeltaLogNormal, log_sd) = (exp(-2log_sd), -log_sd - log(2π) / 2, 0.0)

function _delta_rank_amount_constants(::DeltaGamma, log_shape)
    shape = exp(log_shape)
    return (shape, shape * (log_shape - 1) - loggamma(shape), log_shape - digamma(shape))
end

function _delta_rank_amount(::DeltaLogNormal, log_y, eta, constants)
    precision, normalizer, _ = constants
    centered = log_y - eta
    score = precision * centered
    square = score * centered
    return (; logdensity=normalizer - log_y - square / 2, score, weight=precision,
             weight_eta=0.0, score_dispersion=-2score, weight_dispersion=-2precision,
             density_dispersion=square - 1)
end

function _delta_rank_amount(::DeltaGamma, log_y, eta, constants)
    shape, normalizer, centered_digamma = constants
    centered = log_y - eta
    scaled_minus_one = expm1(centered)
    score = shape * scaled_minus_one
    weight = shape * exp(centered)
    deviance = centered - scaled_minus_one
    return (; logdensity=normalizer - log_y + shape * deviance, score, weight,
             weight_eta=-weight, score_dispersion=score, weight_dispersion=weight,
             density_dispersion=shape * (centered_digamma + deviance))
end

function _delta_rank_cell(family, log_y, eta, constants)
    tail = exp(-abs(eta))
    left, right = tail / (1 + tail), inv(1 + tail)
    present, absent = eta >= 0 ? (right, left) : (left, right)
    weight = left * right
    weight_eta = weight * (absent - present)
    normalizer = log1p(tail)
    if log_y == -Inf
        return (; logdensity=-max(eta, 0.0) - normalizer, score=-present, weight,
                 weight_eta, score_dispersion=0.0, weight_dispersion=0.0, density_dispersion=0.0)
    end
    amount = _delta_rank_amount(family, log_y, eta, constants)
    return (; logdensity=min(eta, 0.0) - normalizer + amount.logdensity,
             score=absent + amount.score, weight=weight + amount.weight,
             weight_eta=weight_eta + amount.weight_eta, amount.score_dispersion,
             amount.weight_dispersion, amount.density_dispersion)
end

function _delta_rank_mode_value(family, log_Y, loading, beta, log_dispersion; observed=nothing)
    all(isfinite, beta) || return nothing
    # Bounds far outside the fitting diagnostics avoid catastrophic cancellation
    # in the Gamma log normalizer and an overflowing lognormal precision.
    dispersion = exp.(log_dispersion)
    limits = family isa DeltaGamma ? (1e-10, 1e7) : (1e-12, 1e12)
    all(x -> first(limits) < x < last(limits), dispersion) || return nothing
    n = size(log_Y, 2)
    trait_constants = _delta_rank_amount_constants.(Ref(family), log_dispersion)
    constants = observed === nothing ? repeat(trait_constants, n) : trait_constants[observed.traits]
    intercept = observed === nothing ? repeat(beta, n) : beta[observed.traits]
    y = observed === nothing ? vec(log_Y) : observed.y
    function at_mode(z)
        eta = intercept + loading * z
        terms = _delta_rank_cell.(Ref(family), y, eta, constants)
        joint = sum(t -> t.logdensity, terms) - dot(z, z) / 2
        score = getproperty.(terms, :score)
        gradient = loading' * score - z
        return (; terms, joint, score, gradient)
    end

    z = zeros(size(loading, 2))
    at = at_mode(z)
    for _ in 1:100
        isfinite(at.joint) && all(isfinite, at.gradient) || return nothing
        weight = getproperty.(at.terms, :weight)
        all(isfinite, weight) || return nothing
        weighted_loading = weight .* loading
        curvature = cholesky(Symmetric(I + loading' * weighted_loading); check=false)
        isposdef(curvature) || return nothing
        mode_gradient = norm(at.gradient, Inf)
        if mode_gradient <= 1e-10
            value = at.joint - logdet(curvature) / 2
            isfinite(value) || return nothing
            return (; value, at.terms, at.score, weight, loading, weighted_loading, curvature, mode_gradient)
        end
        step = curvature \ at.gradient
        slack = 4eps(Float64) * (1 + abs(at.joint))
        accepted = false
        for backtrack in 0:30
            trial_mode = z + exp2(-backtrack) .* step
            trial = at_mode(trial_mode)
            if trial.joint > at.joint ||
                    (trial.joint >= at.joint - slack && norm(trial.gradient, Inf) < mode_gradient)
                z, at = trial_mode, trial
                accepted = true
                break
            end
        end
        accepted || return nothing
    end
    return nothing
end

function _delta_rank_point(theta, family, log_Y, sources, lift, kernel_factors; observed=nothing)
    p = size(log_Y, 1)
    end_source = length(theta) - p
    coordinates = view(theta, p+1:end_source)
    loading = _rank_source_loading(sources, p, coordinates, kernel_factors, lift)
    loading === nothing && return nothing
    return _delta_rank_mode_value(family, log_Y, loading, view(theta, 1:p),
                                  view(theta, end_source+1:length(theta)); observed)
end

function _delta_rank_fg!(F, gradient, theta, family, log_Y, projected, sources, lift, kernel_factors; observed=nothing)
    p = size(log_Y, 1)
    end_source = length(theta) - p
    point = _delta_rank_point(theta, family, log_Y, sources, lift, kernel_factors; observed)
    if point === nothing
        gradient === nothing || fill!(gradient, NaN)
        return F === nothing ? nothing : Inf
    end
    if gradient !== nothing
        terms = point.terms
        sensitivities = _dispersed_rank_sensitivities(point, lift, getproperty.(terms, :weight_eta),
            getproperty.(terms, :score_dispersion), getproperty.(terms, :weight_dispersion),
            getproperty.(terms, :density_dispersion))
        intercept_gradient = view(gradient, 1:p)
        dispersion_gradient = view(gradient, end_source+1:length(theta))
        if observed === nothing
            intercept_gradient .= -vec(sum(reshape(sensitivities.mean_score, p, :); dims=2))
            dispersion_gradient .= -vec(sum(reshape(sensitivities.log_dispersion_gradient, p, :); dims=2))
        else
            fill!(intercept_gradient, 0)
            fill!(dispersion_gradient, 0)
            for (i, trait) in enumerate(observed.traits)
                intercept_gradient[trait] -= sensitivities.mean_score[i]
                dispersion_gradient[trait] -= sensitivities.log_dispersion_gradient[i]
            end
        end
        covariance_coordinates = view(theta, p+1:end_source)
        _laplace_rank_covariance_gradient!(view(gradient, p+1:end_source), covariance_coordinates,
            sensitivities.covariance_score, projected, sources, p)
    end
    return F === nothing ? nothing : -point.value
end

function _delta_rank_sources(sources, site_groups, n, p; label="structured Delta")
    length(sources) == 2 && count(s -> isone(s.covariance), sources) == 1 ||
        throw(ArgumentError("$label rank selection requires a kernel source and one identity group source"))
    all(s -> !s.common && (s.mode === :indep || (s.mode === :latent && s.unique && s.rank == 1)), sources) ||
        throw(ArgumentError("$label rank selection requires both source trait diagonals and ranks zero or one"))
    site_groups isa AbstractVector && length(site_groups) == n &&
        all(_valid_structured_group_label, site_groups) ||
        throw(ArgumentError("$label rank selection requires one valid site_groups label per measurement column"))
    labels = unique(site_groups)
    sites = length(labels)
    sites >= 2 || throw(ArgumentError("$label rank selection needs at least two distinct site groups"))
    label_index = Dict(label => i for (i, label) in enumerate(labels))
    ids = [label_index[label] for label in site_groups]
    representatives = [findfirst(==(j), ids)::Int for j in 1:sites]
    any(j -> count(==(j), ids) > 1, 1:sites) ||
        throw(ArgumentError("$label rank selection requires replicated site groups"))
    projected = map(sources) do source
        P = source.projection
        size(P, 1) == n || throw(DimensionMismatch("source projection rows must equal Y's unit count"))
        all(x -> iszero(x) || isone(x), P) && all(isone, sum(P; dims=2)) ||
            throw(ArgumentError("$label rank selection requires one-hot source projections matching site_groups"))
        by_group = P[representatives, :]
        all(<=(1), sum(by_group; dims=1)) && P == by_group[ids, :] ||
            throw(ArgumentError("both $label source projections must match site_groups"))
        by_group * source.covariance * by_group'
    end
    return _delta_rank_geometry(projected, ids, p; label)
end

function _delta_rank_geometry(projected, ids, p; label="structured Delta")
    rank(hcat(vec.(projected)...)) == 2 ||
        throw(ArgumentError("$label group covariance sources must be linearly independent"))
    sites = size(first(projected), 1)
    basis = Matrix{Float64}(I, sites, sites)[ids, :]
    lift = kron(basis, Matrix{Float64}(I, p, p))
    kernel_factors = [Matrix(cholesky(Symmetric(K)).L) for K in projected]
    return (; projected, lift, kernel_factors, sites, ids)
end

function _delta_rank_training_geometry(geometry, training, p; label="structured Delta")
    ids = geometry.ids[training]
    groups = unique(ids)
    length(groups) >= 2 ||
        throw(ArgumentError("$label blocked CV requires at least two training groups in each fold"))
    length(ids) > length(groups) ||
        throw(ArgumentError("$label blocked CV requires replicated training groups in each fold"))
    index = Dict(group => j for (j, group) in enumerate(groups))
    return _delta_rank_geometry([K[groups, groups] for K in geometry.projected], [index[g] for g in ids], p; label)
end

function _delta_rank_observed(log_Y, mask)
    mask === nothing && return nothing
    size(mask) == size(log_Y) || throw(DimensionMismatch("structured Delta mask must match Y"))
    p = size(log_Y, 1)
    cells = findall(vec(mask))
    return (; cells, traits=mod1.(cells, p), units=cld.(cells, p), y=vec(log_Y)[cells])
end

_delta_rank_measurement_lift(lift, observed) = observed === nothing ? lift : lift[observed.cells, :]

function _delta_rank_validate_measured_groups(geometry, observed, sources, p, label)
    observed === nothing && return nothing
    ids = geometry.ids[unique(observed.units)]
    groups = unique(ids)
    length(groups) >= 2 || throw(ArgumentError("$label need at least two measured groups"))
    length(ids) > length(groups) || throw(ArgumentError("$label need replicated measured groups"))
    group_observations = (; units=geometry.ids[observed.units], observed.traits)
    _check_masked_canonical_source_diagonals(geometry.projected, sources, group_observations, p, label)
    return nothing
end

_delta_rank_trait_rows(log_Y, observed) = observed === nothing ? eachrow(log_Y) :
    [observed.y[observed.traits .== j] for j in axes(log_Y, 1)]

function _structured_rank_measured_group_means(proxy, rows, observed, ids)
    trait_ids = ids[observed.units]
    overall = [mean(y -> proxy(y, j), row) for (j, row) in enumerate(rows)]
    return hcat(map(unique(trait_ids)) do group
        group_cells = trait_ids .== group
        map(eachindex(rows)) do trait
            values = observed.y[group_cells .& (observed.traits .== trait)]
            isempty(values) ? overall[trait] : mean(y -> proxy(y, trait), values)
        end
    end...)
end

function _structured_rank_measured_fold_counts(observed, ids, training, iszero_response)
    train = in.(observed.units, Ref(BitSet(training)))
    zeros = iszero_response.(observed.y)
    return (; n_train=count(train), n_held=count(!, train),
        groups_train=length(unique(ids[observed.units[train]])),
        groups_held=length(unique(ids[observed.units[.!train]])),
        zeros_train=count(train .& zeros), zeros_held=count(.!train .& zeros))
end

function _delta_rank_validate_fit_support(log_Y, label; observed=nothing)
    for (trait, row) in enumerate(_delta_rank_trait_rows(log_Y, observed))
        if !any(==(-Inf), row) || length(unique(filter(isfinite, row))) < 2
            throw(ArgumentError("$label require zeros and at least two distinct positive amounts in trait row $trait"))
        end
    end
    return nothing
end

function _delta_rank_start(family, log_Y, sources, ids; observed=nothing)
    rows = _delta_rank_trait_rows(log_Y, observed)
    positive = map(row -> filter(isfinite, row), rows)
    positive_mean = mean.(positive)
    proportions = (length.(positive) .+ 0.5) ./ (length.(rows) .+ 1)
    logits = log.(proportions) .- log1p.(-proportions)
    initial = (positive_mean + logits) / 2
    p = size(log_Y, 1)
    # A group-level proxy provides signs for the initial latent loadings.
    proxy(y, j) = isfinite(y) ? y - positive_mean[j] + 1 : -1.0
    by_group = if observed === nothing
        hcat(map(unique(ids)) do group
            cells = findall(==(group), ids)
            [mean(y -> proxy(y, j), view(log_Y, j, cells)) for j in 1:p]
        end...)
    else
        _structured_rank_measured_group_means(proxy, rows, observed, ids)
    end
    direction = eigvecs(Symmetric(cov(by_group; dims=2)))[:, end]
    direction[1] < 0 && (direction .*= -1)
    for source in sources
        source.mode === :latent && append!(initial, 0.4 .* direction)
        append!(initial, fill(log(0.35), p))
    end
    scale = clamp.(std.(positive), 0.15, 3.0)
    append!(initial, family isa DeltaGamma ? -2 .* log.(scale) : log.(scale))
    return initial
end

# A nearly zero SD can suppress its log-SD gradient even when an increase in
# variance improves the likelihood. Test a small release in each source
# diagonal and retry from the best improving point.
function _delta_rank_boundary_start(objective, theta, value, sources, p)
    next = nothing
    offset = p
    release_log_sd = log(0.05)
    for source in sources
        offset += source.mode === :latent ? p : 0
        for j in offset+1:offset+p
            theta[j] < release_log_sd || continue
            trial = copy(theta)
            trial[j] = release_log_sd
            trial_value = objective(trial)
            if trial_value < value - 1e-8
                next, value = trial, trial_value
            end
        end
        offset += p
    end
    return next
end

function _fit_delta_rank_sources(family, log_Y, sources, geometry;
                                 g_tol, iterations, optimizer, observed=nothing, initial_override=nothing)
    (; projected, kernel_factors, ids) = geometry
    lift = _delta_rank_measurement_lift(geometry.lift, observed)
    p = size(log_Y, 1)
    fg!(F, G, theta) =
        _delta_rank_fg!(F, G, theta, family, log_Y, projected, sources, lift, kernel_factors; observed)
    initial = initial_override === nothing ? _delta_rank_start(family, log_Y, sources, ids; observed) :
        initial_override
    length(initial) == 2p + sum(source -> _source_nparams(source, p), sources) ||
        throw(DimensionMismatch("Delta start size"))
    isfinite(fg!(true, nothing, initial)) || throw(ArgumentError("initial Delta Laplace likelihood is unavailable"))
    default = Optim.LBFGS(linesearch=Optim.LineSearches.BackTracking())
    method = _optimizer_method(optimizer, default; route="structured Delta rank")
    controls = Optim.Options(; g_tol, iterations)
    diagnostics = NamedTuple[]
    function attempt(method, start, stage)
        result = Optim.optimize(Optim.only_fg!(fg!), start, method, controls)
        theta = Optim.minimizer(result)
        gradient = similar(theta)
        value = fg!(true, gradient, theta)
        residual = norm(gradient, Inf)
        accepted = Optim.converged(result) && isfinite(value) && residual <= g_tol
        push!(diagnostics, (; stage, optimizer=string(nameof(typeof(method))), iterations=Optim.iterations(result),
                             loglik=-value, gradient=residual, accepted, message=""))
        return (; theta, value, residual, accepted)
    end
    function try_attempt(method, start, stage)
        try
            return attempt(method, start, stage)
        catch err
            err isa InterruptException && rethrow()
            push!(diagnostics, (; stage, optimizer=string(nameof(typeof(method))), iterations=missing,
                                 loglik=missing, gradient=missing, accepted=false, message=sprint(showerror, err)))
            return nothing
        end
    end
    # Near a stationary point, the objective can round to the same value
    # even as the gradient improves. Try a Wolfe line search if the
    # backtracking restart still falls short of the gradient tolerance.
    function polish(best)
        (best.accepted || !isfinite(best.value)) && return best
        for (stage, linesearch) in ((:warm_retry, Optim.LineSearches.BackTracking()),
                                    (:warm_wolfe_retry, Optim.LineSearches.HagerZhang()))
            retry = try_attempt(Optim.BFGS(; linesearch), best.theta, stage)
            if retry !== nothing && retry.value <= best.value + 1e-8 && (retry.accepted || retry.value < best.value)
                best = retry
            end
            best.accepted && break
        end
        return best
    end
    best = attempt(method, initial, :initial)
    retries = optimizer === nothing && iterations > 0
    retries && (best = polish(best))
    objective(theta) = fg!(true, nothing, theta)
    boundary_start(best) = best.accepted ?
        _delta_rank_boundary_start(objective, best.theta, best.value, sources, p) : nothing
    release = boundary_start(best)
    if retries
        for _ in 1:2
            release === nothing && break
            retry = try_attempt(default, release, :variance_release)
            retry === nothing && break
            retry = polish(retry)
            retry.accepted && retry.value < best.value || break
            best = retry
            release = boundary_start(best)
        end
    end
    if release !== nothing
        push!(diagnostics, (; stage=:variance_boundary, optimizer=missing, iterations=missing,
                             loglik=-objective(release), gradient=missing, accepted=false,
                             message="increasing a near-zero source variance improved the likelihood"))
    end
    theta = best.theta
    point = _delta_rank_point(theta, family, log_Y, sources, lift, kernel_factors; observed)
    covariance_end = length(theta) - p
    covariances = _source_trait_covariances(sources, p, view(theta, p+1:covariance_end))
    observations = observed === nothing ? length(log_Y) : length(observed.cells)
    return DeltaRankSourcesFit(family, theta[1:p], covariances, exp.(theta[covariance_end+1:end]),
        theta, -best.value, observations, best.accepted && release === nothing, best.residual,
        point === nothing ? Inf : point.mode_gradient, diagnostics)
end

function _delta_rank_fit_diagnostic(fit, candidate, p, g_tol)
    dof(fit) == 2p + sum(s -> _source_nparams(s, p), candidate) ||
        return "structured Delta fit returned the wrong parameter count"
    isempty(fit.optimizer_diagnostics) && return "structured Delta fit has no optimizer diagnostics"
    last_attempt = last(fit.optimizer_diagnostics)
    last_attempt.stage === :variance_boundary && return last_attempt.message
    if !isconverged(fit) || !isfinite(fit.gradient_norm) || fit.gradient_norm > g_tol
        return "structured Delta optimization did not converge (maximum outer gradient $(fit.gradient_norm), target $g_tol)"
    end
    isfinite(loglikelihood(fit)) && all(isfinite, fit.parameters) &&
        length(coef(fit)) == p && all(isfinite, coef(fit)) ||
        return "structured Delta fit requires finite parameters, trait intercepts and log likelihood"
    # The final p coordinates are log shapes (Gamma) or log SDs (lognormal).
    length(fit.dispersion) == p || return "structured Delta requires one dispersion per trait"
    for j in 1:p
        value = fit.dispersion[j]
        isfinite(value) && value > 0 && isapprox(value, exp(fit.parameters[end-p+j])) ||
            return "structured Delta dispersion must match the fitted value for every trait"
    end
    if fit.family isa DeltaGamma
        all(x -> 1e-6 < x < _GAMMA_SHAPE_UPPER_WARN, fit.dispersion) ||
            return "structured Delta Gamma shape reached a numerical boundary"
    else
        all(x -> isfinite(x) && x > sqrt(eps(Float64)), fit.dispersion) ||
            return "structured Delta lognormal scale reached a numerical boundary"
    end
    return nothing
end

function _delta_rank_held_point(theta, family, log_Y, candidate, geometry, log_training, training_geometry, fit_loglik;
                                mask=nothing, training_mask=nothing)
    observed_training = _delta_rank_observed(log_training, training_mask)
    train_lift = _delta_rank_measurement_lift(training_geometry.lift, observed_training)
    train = _delta_rank_point(theta, family, log_training, candidate, train_lift,
                              training_geometry.kernel_factors; observed=observed_training)
    train !== nothing && isapprox(train.value, fit_loglik; atol=1e-7, rtol=0) ||
        error("structured Delta training fit and predictive likelihood disagree")
    observed = _delta_rank_observed(log_Y, mask)
    joint_lift = _delta_rank_measurement_lift(geometry.lift, observed)
    joint = _delta_rank_point(theta, family, log_Y, candidate, joint_lift, geometry.kernel_factors; observed)
    joint === nothing && error("structured Delta joint Laplace likelihood failed at the training parameters")
    score = joint.value - train.value
    isfinite(score) || error("structured Delta held log score is not finite")
    return (; training_loglik=train.value, joint_loglik=joint.value, held_score=score,
             joint_mode_gradient=joint.mode_gradient)
end

_delta_rank_iterations_valid(n) = n isa Integer && !(n isa Bool) && 0 <= n <= typemax(Int)

# Admission check for `delta_restarts=true`, raised before any fit.
function _check_delta_gamma_restarts(sources, ranks, criterion, mask, Y, optimizer, iterations, folds, site_groups)
    criterion === :blocked_cv && optimizer === nothing &&
        _delta_rank_iterations_valid(iterations) && iterations >= 500 &&
        folds isa AbstractVector && !any(isnothing, folds) ||
        throw(ArgumentError("delta_restarts requires blocked CV, explicit folds, the default optimizer and at least 500 iterations"))
    mask === nothing || mask isa AbstractMatrix{Bool} ||
        throw(ArgumentError("structured Delta mask must be a Boolean matrix"))
    resolved = _derive_obs_mask(mask, Y; caller="structured Delta rank selection")
    resolved !== nothing && !all(resolved) ||
        throw(ArgumentError("delta_restarts requires at least one missing response cell"))
    length(sources) == 2 && !isone(sources[1].covariance) && isone(sources[2].covariance) &&
        all(s -> !s.common, sources) && all(s -> haskey(ranks, s.name) && all(in((0, 1)), ranks[s.name]), sources) ||
        throw(ArgumentError("delta_restarts requires a relatedness source first, an identity source second, and candidate ranks zero or one"))
    return nothing
end

# Training-only restart for the rank-one relatedness, rank-zero ordinary Delta Gamma
# candidate. The native fit competes with two fits started from the lower-rank
# training fits. An attempt wins only if it passes the same diagnostic as the
# native fit and raises the training log likelihood by more than 1e-8. Every
# attempt is recorded in `receipts`.
function _delta_gamma_restart_cell(candidate)
    length(candidate) == 2 || return false
    kernel, ordinary = candidate
    return kernel.mode === :latent && kernel.rank == 1 && kernel.unique && !kernel.common &&
           ordinary.mode === :indep && !ordinary.common &&
           !isone(kernel.covariance) && isone(ordinary.covariance)
end

# A failed lower-rank or retry fit is recorded as skipped and the native fit stays,
# as in the R selector. Programming errors and interrupts are never recorded as
# fit failures: they propagate.
const _DELTA_RESTART_FAULT = Ref{Any}(nothing)  # test hook: called as hook(sources, initial_override)
_delta_restart_programming_error(err) =
    err isa Union{InterruptException,OutOfMemoryError,StackOverflowError,MethodError,UndefVarError,
                  TypeError,BoundsError,AssertionError,DimensionMismatch,KeyError}

_delta_fit_iterations(fit) = sum(d -> ismissing(d.iterations) ? 0 : d.iterations,
                                 fit.optimizer_diagnostics; init=0)

function _delta_gamma_restart_fit(native, family, log_training, candidate, geometry, observed;
                                  g_tol, iterations, fold, receipts)
    p = size(log_training, 1)
    phy, tip = candidate
    record(start, fit, message) = push!(receipts, (; fold, start, budget=iterations,
        iterations=fit === nothing ? 0 : _delta_fit_iterations(fit),
        loglik=fit === nothing ? missing : fit.loglik,
        status=message === nothing ? :eligible : (fit === nothing ? :skipped : :failed), message))
    check(fit, sources) = _delta_rank_fit_diagnostic(fit, sources, p, g_tol)
    native_message = check(native, candidate)
    record(:native, native, native_message)
    low_rank(first, second) = _structured_candidate_sources(candidate,
        NamedTuple{(phy.name, tip.name)}((first, second)))
    function fit_trial(sources; initial_override=nothing)
        try
            hook = _DELTA_RESTART_FAULT[]
            hook === nothing || hook(sources, initial_override)
            fit = _fit_delta_rank_sources(family, log_training, sources, geometry;
                g_tol, iterations, optimizer=nothing, observed, initial_override)
            return check(fit, sources) === nothing ? fit : nothing, nothing
        catch err
            _delta_restart_programming_error(err) && rethrow()
            return nothing, sprint(showerror, err)
        end
    end
    labels = (Symbol("transferred_0.7"), :transferred_1)
    diagonal, diagonal_error = fit_trial(low_rank(0, 0))
    alternate, alternate_error = fit_trial(low_rank(0, 1))
    if diagonal === nothing || alternate === nothing
        reason = something(diagonal_error, alternate_error, "did not converge")
        for label in labels
            record(label, nothing, "a lower-rank training fit failed or did not converge: $reason")
        end
        return native
    end
    tip_cov = alternate.trait_covariances[2]
    tip_factor = alternate.parameters[2p+1:3p]
    kernel_diagonal = mean(diag(geometry.projected[1]))
    best = native
    best_value = native_message === nothing ? native.loglik : -Inf
    for (label, fraction) in zip(labels, (0.7, 1.0))
        loading = fraction .* tip_factor ./ sqrt(kernel_diagonal)
        loading[1] < 0 && (loading .*= -1)
        initial = vcat(alternate.beta, loading,
                       log.(sqrt.(max.(diag(diagonal.trait_covariances[1]), 1e-4))),
                       log.(sqrt.(max.(diag(tip_cov) .- kernel_diagonal .* loading .^ 2, 1e-4))),
                       log.(alternate.dispersion))
        retry, retry_error = fit_trial(candidate; initial_override=initial)
        if retry === nothing
            record(label, nothing, retry_error === nothing ?
                "the restart did not return an eligible training fit" :
                "the restart failed: $retry_error")
            continue
        end
        record(label, retry, nothing)
        if retry.loglik > best_value + 1e-8
            best, best_value = retry, retry.loglik
        end
    end
    return best
end

function _delta_rank_cv_point(family, log_Y, candidate, geometry, training;
                              g_tol, iterations, optimizer, mask=nothing, restart=nothing)
    p = size(log_Y, 1)
    log_training = log_Y[:, training]
    training_mask = mask === nothing ? nothing : mask[:, training]
    observed = _delta_rank_observed(log_training, training_mask)
    observations = observed === nothing ? length(log_training) : length(observed.cells)
    mask === nothing || observations < count(mask) || error("structured Delta fold has no observed held responses")
    label = "structured Delta training responses"
    _delta_rank_validate_fit_support(log_training, label; observed)
    training_geometry = _delta_rank_training_geometry(geometry, training, p)
    _delta_rank_validate_measured_groups(training_geometry, observed, candidate, p, label)
    fit = _fit_delta_rank_sources(family, log_training, candidate, training_geometry;
                                  g_tol, iterations, optimizer, observed)
    if restart !== nothing && _delta_gamma_restart_cell(candidate)
        fit = _delta_gamma_restart_fit(fit, family, log_training, candidate, training_geometry, observed;
                                       g_tol, iterations, restart.fold, restart.receipts)
    end
    diagnostic = _delta_rank_fit_diagnostic(fit, candidate, p, g_tol)
    diagnostic === nothing || error("structured Delta training fold: $diagnostic")
    nobs(fit) == observations || error("structured Delta training fit returned the wrong observation count")
    point = _delta_rank_held_point(fit.parameters, family, log_Y, candidate, geometry, log_training,
                                  training_geometry, loglikelihood(fit); mask, training_mask)
    return (; point..., fit)
end

function _delta_rank_options(; criterion, folds, predictor, link, mask, X, coefficient_names,
                             N, sigma_eps_fixed, g_tol, iterations, site_groups, optimizer)
    criterion === :blocked_cv || folds === nothing ||
        throw(ArgumentError("fold assignments require criterion=:blocked_cv"))
    predictor === nothing || predictor === :shared || isequal(predictor, "shared") ||
        throw(ArgumentError("structured Delta rank selection requires predictor=:shared"))
    link === nothing || link isa LogitLink || link === :logit || isequal(link, "logit") ||
        throw(ArgumentError("structured Delta rank selection uses logit occurrence and the standard log amount link"))
    mask === nothing || mask isa AbstractMatrix{Bool} ||
        throw(ArgumentError("structured Delta mask must be a Boolean matrix"))
    X === nothing && coefficient_names === nothing ||
        throw(ArgumentError("structured Delta rank selection uses one shared intercept per trait"))
    N === nothing && sigma_eps_fixed === nothing ||
        throw(ArgumentError("structured Delta rank selection estimates one positive-part dispersion per trait and uses no trial counts"))
    g_tol isa Real && !(g_tol isa Bool) && isfinite(g_tol) && g_tol > 0 ||
        throw(ArgumentError("structured Delta g_tol must be finite and positive"))
    _delta_rank_iterations_valid(iterations) ||
        throw(ArgumentError("structured Delta iterations must be a nonnegative integer"))
    if site_groups isa AbstractVector
        for group in site_groups
            if ismissing(group) || group === nothing || (group isa Real && !isfinite(group)) ||
               (group isa Union{AbstractString,Symbol} && isempty(strip(string(group))))
                throw(ArgumentError("structured Delta site_groups labels must be finite and nonblank"))
            end
        end
    end
    optimizer = isequal(optimizer, "lbfgs") ? :lbfgs : isequal(optimizer, "bfgs") ? :bfgs : optimizer
    # Reject unknown methods before a candidate loop can record them as failed fits.
    _optimizer_method(optimizer, nothing; route="structured Delta rank")
    return optimizer
end

function _select_delta_ranks(Y, sources, family; ranks, criterion, site_groups, tie_atol, mask,
                             X, coefficient_names, N, sigma_eps_fixed, g_tol, iterations, optimizer,
                             link, predictor, folds, delta_restarts::Bool=false)
    optimizer = _delta_rank_options(; criterion, folds, predictor, link, mask, X, coefficient_names,
                                    N, sigma_eps_fixed, g_tol, iterations, site_groups, optimizer)
    iterations = Int(iterations)
    resolved_mask = _derive_obs_mask(mask, Y; caller="structured Delta rank selection")
    mask = resolved_mask === nothing || all(resolved_mask) ? nothing : resolved_mask
    values = Float64.(mask === nothing ? Y : Y[mask])
    all(y -> isfinite(y) && y >= 0, values) ||
        throw(ArgumentError("structured Delta measured responses must be finite and nonnegative"))
    log_values = log.(values)
    log_Y = if mask === nothing
        log_values
    else
        logs = fill(NaN, size(Y))
        logs[mask] = log_values
        logs
    end
    observed = _delta_rank_observed(log_Y, mask)
    label = "structured Delta responses"
    _delta_rank_validate_fit_support(log_Y, label; observed)
    p, n = size(Y)
    _, grid = _structured_rank_grid(sources, ranks, p)
    all(configuration -> all(<=(1), configuration), grid) ||
        throw(ArgumentError("structured Delta rank selection supports ranks zero or one"))
    geometry = _delta_rank_sources(sources, site_groups, n, p)
    _delta_rank_validate_measured_groups(geometry, observed, sources, p, label)
    restart_attempts = NamedTuple[]
    fit_candidate(candidate) =
        _fit_delta_rank_sources(family, log_Y, candidate, geometry; g_tol, iterations, optimizer, observed)
    check_fit(fit, candidate) = _delta_rank_fit_diagnostic(fit, candidate, p, g_tol)
    result = if criterion === :blocked_cv
        function evaluate(candidate, training)
            restart = delta_restarts ?
                (; fold=folds[first(setdiff(eachindex(folds), training))], receipts=restart_attempts) : nothing
            result = _delta_rank_cv_point(family, log_Y, candidate, geometry, training;
                                          g_tol, iterations, optimizer, mask, restart)
            return result.held_score
        end
        counts(training) = _structured_rank_measured_fold_counts(observed, geometry.ids, training, ==(-Inf))
        _structured_blocked_grid(evaluate, fit_candidate, sources, ranks, folds, p, n, tie_atol;
                                  groups=site_groups, check_refit=check_fit,
                                  fold_counts=observed === nothing ? Returns((;)) : counts)
    else
        cells = observed === nothing ? length(Y) : length(observed.cells)
        sites = observed === nothing ? geometry.sites : length(unique(geometry.ids[observed.units]))
        _select_structured_ranks(fit_candidate, sources, ranks; ntraits=p, cells, sites,
                                 criterion, tie_atol, check_fit)
    end
    result = delta_restarts ? merge(result, (; restart_attempts)) : result
    return mask === nothing ? result : merge(result, (; observation_mask=copy(mask)))
end
