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

function _delta_rank_mode_value(family, log_Y, loading, beta, log_dispersion)
    all(isfinite, beta) || return nothing
    # Bounds far outside the fitting diagnostics avoid catastrophic cancellation
    # in the Gamma log normalizer and an overflowing lognormal precision.
    dispersion = exp.(log_dispersion)
    limits = family isa DeltaGamma ? (1e-10, 1e7) : (1e-12, 1e12)
    all(x -> first(limits) < x < last(limits), dispersion) || return nothing
    p, n = size(log_Y)
    constants = repeat(_delta_rank_amount_constants.(Ref(family), log_dispersion), n)
    intercept = repeat(beta, n)
    function at_mode(z)
        eta = intercept + loading * z
        terms = _delta_rank_cell.(Ref(family), vec(log_Y), eta, constants)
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

function _delta_rank_point(theta, family, log_Y, sources, lift, kernel_factors)
    p = size(log_Y, 1)
    end_source = length(theta) - p
    coordinates = view(theta, p+1:end_source)
    loading = _rank_source_loading(sources, p, coordinates, kernel_factors, lift)
    loading === nothing && return nothing
    return _delta_rank_mode_value(family, log_Y, loading, view(theta, 1:p), view(theta, end_source+1:length(theta)))
end

function _delta_rank_fg!(F, gradient, theta, family, log_Y, projected, sources, lift, kernel_factors)
    p = size(log_Y, 1)
    end_source = length(theta) - p
    point = _delta_rank_point(theta, family, log_Y, sources, lift, kernel_factors)
    if point === nothing
        gradient === nothing || fill!(gradient, NaN)
        return F === nothing ? nothing : Inf
    end
    if gradient !== nothing
        terms = point.terms
        sensitivities = _dispersed_rank_sensitivities(point, lift, getproperty.(terms, :weight_eta),
            getproperty.(terms, :score_dispersion), getproperty.(terms, :weight_dispersion),
            getproperty.(terms, :density_dispersion))
        view(gradient, 1:p) .= -vec(sum(reshape(sensitivities.mean_score, p, :); dims=2))
        view(gradient, end_source+1:length(theta)) .=
            -vec(sum(reshape(sensitivities.log_dispersion_gradient, p, :); dims=2))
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

function _delta_rank_validate_fit_support(log_Y, label)
    for (trait, row) in enumerate(eachrow(log_Y))
        if !any(==(-Inf), row) || length(unique(filter(isfinite, row))) < 2
            throw(ArgumentError("$label require zeros and at least two distinct positive amounts in trait row $trait"))
        end
    end
    return nothing
end

function _delta_rank_start(family, log_Y, sources, ids)
    positive = map(row -> filter(isfinite, row), eachrow(log_Y))
    positive_mean = mean.(positive)
    n = size(log_Y, 2)
    proportions = (length.(positive) .+ 0.5) ./ (n + 1)
    logits = log.(proportions) .- log1p.(-proportions)
    initial = (positive_mean + logits) / 2
    p = size(log_Y, 1)
    # A group-level proxy provides signs for the initial latent loadings.
    groups = unique(ids)
    by_group = hcat(map(groups) do group
        cells = findall(==(group), ids)
        [mean(y -> isfinite(y) ? y - positive_mean[j] + 1 : -1.0,
            view(log_Y, j, cells)) for j in 1:p]
    end...)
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

function _fit_delta_rank_sources(family, log_Y, sources, geometry; g_tol, iterations, optimizer)
    (; projected, lift, kernel_factors, ids) = geometry
    p = size(log_Y, 1)
    fg!(F, G, theta) =
        _delta_rank_fg!(F, G, theta, family, log_Y, projected, sources, lift, kernel_factors)
    initial = _delta_rank_start(family, log_Y, sources, ids)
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
    best = attempt(method, initial, :initial)
    retries = optimizer === nothing && iterations > 0
    if retries && !best.accepted && isfinite(best.value)
        # Near a stationary point, the objective can round to the same value
        # even as the gradient improves. Try a Wolfe line search if the
        # backtracking restart still falls short of the gradient tolerance.
        for (stage, linesearch) in ((:warm_retry, Optim.LineSearches.BackTracking()),
                                    (:warm_wolfe_retry, Optim.LineSearches.HagerZhang()))
            retry = try_attempt(Optim.BFGS(; linesearch), best.theta, stage)
            if retry !== nothing && retry.value <= best.value + 1e-8 && (retry.accepted || retry.value < best.value)
                best = retry
            end
            best.accepted && break
        end
    end
    objective(theta) = fg!(true, nothing, theta)
    boundary_start(best) = best.accepted ?
        _delta_rank_boundary_start(objective, best.theta, best.value, sources, p) : nothing
    release = boundary_start(best)
    if retries
        for _ in 1:2
            release === nothing && break
            retry = try_attempt(default, release, :variance_release)
            retry !== nothing && retry.accepted && retry.value < best.value || break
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
    point = _delta_rank_point(theta, family, log_Y, sources, lift, kernel_factors)
    covariance_end = length(theta) - p
    covariances = _source_trait_covariances(sources, p, view(theta, p+1:covariance_end))
    return DeltaRankSourcesFit(family, theta[1:p], covariances, exp.(theta[covariance_end+1:end]),
        theta, -best.value, length(log_Y), best.accepted && release === nothing, best.residual,
        point === nothing ? Inf : point.mode_gradient, diagnostics)
end

function _delta_rank_fit_diagnostic(fit, candidate, p, g_tol)
    dof(fit) == 2p + sum(s -> _source_nparams(s, p), candidate) ||
        return "structured Delta fit returned the wrong parameter count"
    last_attempt = last(fit.optimizer_diagnostics)
    last_attempt.stage === :variance_boundary && return last_attempt.message
    if !fit.converged
        return "structured Delta optimization did not converge (maximum outer gradient $(fit.gradient_norm), target $g_tol)"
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

function _delta_rank_held_point(theta, family, log_Y, candidate, geometry, log_training, training_geometry, fit_loglik)
    train = _delta_rank_point(theta, family, log_training, candidate, training_geometry.lift,
                              training_geometry.kernel_factors)
    train !== nothing && isapprox(train.value, fit_loglik; atol=1e-7, rtol=0) ||
        error("structured Delta training fit and predictive likelihood disagree")
    joint = _delta_rank_point(theta, family, log_Y, candidate, geometry.lift, geometry.kernel_factors)
    joint === nothing && error("structured Delta joint Laplace likelihood failed at the training parameters")
    score = joint.value - train.value
    isfinite(score) || error("structured Delta held log score is not finite")
    return (; training_loglik=train.value, joint_loglik=joint.value, held_score=score,
             joint_mode_gradient=joint.mode_gradient)
end

function _delta_rank_cv_point(family, log_Y, candidate, geometry, training; g_tol, iterations, optimizer)
    p = size(log_Y, 1)
    log_training = log_Y[:, training]
    _delta_rank_validate_fit_support(log_training, "structured Delta training responses")
    training_geometry = _delta_rank_training_geometry(geometry, training, p)
    fit = _fit_delta_rank_sources(family, log_training, candidate, training_geometry; g_tol, iterations, optimizer)
    diagnostic = _delta_rank_fit_diagnostic(fit, candidate, p, g_tol)
    diagnostic === nothing || error("structured Delta training fold: $diagnostic")
    nobs(fit) == length(log_training) || error("structured Delta training fit returned the wrong observation count")
    point = _delta_rank_held_point(fit.parameters, family, log_Y, candidate, geometry, log_training,
                                  training_geometry, loglikelihood(fit))
    return (; point..., fit)
end

function _select_delta_ranks(Y, sources, family; ranks, criterion, site_groups, tie_atol, mask,
                             X, coefficient_names, N, sigma_eps_fixed, g_tol, iterations, optimizer,
                             link, predictor, folds)
    criterion === :blocked_cv || folds === nothing ||
        throw(ArgumentError("fold assignments require criterion=:blocked_cv"))
    predictor in (nothing, :shared) ||
        throw(ArgumentError("structured Delta rank selection requires predictor=:shared"))
    link === nothing || link isa LogitLink ||
        throw(ArgumentError("structured Delta rank selection uses logit occurrence and the standard log amount link"))
    mask === nothing && !any(ismissing, Y) ||
        throw(ArgumentError("structured Delta rank selection requires complete responses without an observation mask"))
    X === nothing && coefficient_names === nothing ||
        throw(ArgumentError("structured Delta rank selection uses one shared intercept per trait"))
    N === nothing && sigma_eps_fixed === nothing ||
        throw(ArgumentError("structured Delta rank selection estimates one positive-part dispersion per trait and uses no trial counts"))
    g_tol > 0 && isfinite(g_tol) && iterations >= 0 ||
        throw(ArgumentError("invalid optimizer tolerance or iteration limit"))
    Y = Float64.(Y)
    all(y -> isfinite(y) && y >= 0, Y) ||
        throw(ArgumentError("structured Delta responses must be finite and nonnegative"))
    log_Y = log.(Y)
    _delta_rank_validate_fit_support(log_Y, "structured Delta responses")
    p, n = size(Y)
    _, grid = _structured_rank_grid(sources, ranks, p)
    all(configuration -> all(<=(1), configuration), grid) ||
        throw(ArgumentError("structured Delta rank selection supports ranks zero or one"))
    geometry = _delta_rank_sources(sources, site_groups, n, p)
    fit_candidate(candidate) =
        _fit_delta_rank_sources(family, log_Y, candidate, geometry; g_tol, iterations, optimizer)
    check_fit(fit, candidate) = _delta_rank_fit_diagnostic(fit, candidate, p, g_tol)
    if criterion === :blocked_cv
        function evaluate(candidate, training)
            result = _delta_rank_cv_point(family, log_Y, candidate, geometry, training; g_tol, iterations, optimizer)
            return result.held_score
        end
        return _structured_blocked_grid(evaluate, fit_candidate, sources, ranks, folds, p, n, tie_atol;
                                        groups=site_groups, check_refit=check_fit)
    end
    return _select_structured_ranks(fit_candidate, sources, ranks; ntraits=p, cells=length(Y),
                                    geometry.sites, criterion, tie_atol, check_fit)
end
