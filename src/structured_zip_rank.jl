# Complete, intercept-only structured ZIP with one structural-zero logit per trait.
struct ZIPRankSourcesFit <: StatsAPI.StatisticalModel
    beta::Vector{Float64}
    logit_zi::Vector{Float64}
    zi::Vector{Float64}
    trait_covariances::Vector{Matrix{Float64}}
    parameters::Vector{Float64}
    loglik::Float64
    observations::Int
    converged::Bool
    gradient_norm::Float64
    mode_gradient::Float64
    minimum::Float64
    optimizer_attempts::Int
    optimizer_diagnostics::Vector{NamedTuple}
end

coef(fit::ZIPRankSourcesFit) = fit.beta
loglikelihood(fit::ZIPRankSourcesFit) = fit.loglik
nobs(fit::ZIPRankSourcesFit) = fit.observations
dof(fit::ZIPRankSourcesFit) = length(fit.parameters)

const _ZIP_RANK_FIT_FLOOR = 0.11

_zip_rank_softplus(x) = max(x, 0) + log1p(exp(-abs(x)))
_zip_rank_probability(x) = exp(-_zip_rank_softplus(-x))

function _zip_rank_poisson_logmass(y, eta, rate, logfactorial)
    relative = (rate - y) / y
    if y >= 1_000_000 && abs(relative) <= 0.1
        return y * _gp1_log1pmx(relative) - log(2pi * y) / 2 - _stirling_corr(Float64(y))
    end
    return muladd(y, eta, -rate) - logfactorial
end

function _zip_rank_cell(y, eta, zero_logit, logfactorial=loggamma(Float64(y)+1))
    rate = exp(eta)
    log_count = -_zip_rank_softplus(zero_logit)
    log_zero = -_zip_rank_softplus(-zero_logit)
    if !iszero(y)
        logmass = log_count + _zip_rank_poisson_logmass(y, eta, rate, logfactorial)
        return (; logmass, score=y-rate, weight=rate, weight_eta=rate,
                 score_logit=0.0, weight_logit=0.0, density_logit=-exp(log_zero))
    end
    # q is the posterior probability that this zero came from the count
    # distribution. Work in its two log tails before multiplying by the rate.
    posterior_logit = zero_logit + rate
    deficit = -expm1(-rate) * exp(log_count)
    logmass = deficit < 0.5 ? log1p(-deficit) :
        max(log_zero, log_count - rate) + log1p(exp(-abs(posterior_logit)))
    density_logit = -expm1(-rate) * exp(log_zero + log_count - logmass)
    if !isfinite(rate)
        return (; logmass, score=0.0, weight=0.0, weight_eta=0.0,
                 score_logit=0.0, weight_logit=0.0, density_logit)
    end
    logq = -_zip_rank_softplus(posterior_logit)
    logr = -_zip_rank_softplus(-posterior_logit)
    count_rate = exp(logq + eta)
    mixed_rate = exp(logq + logr + eta)
    rate_squared = exp(logq + logr + 2eta)
    # w = q*rate - q*(1-q)*rate^2. Expanding its derivatives
    # on the log scale keeps the signed terms in the saturated tails.
    weight = count_rate - rate_squared
    posterior_difference = exp(logq) - exp(logr)
    weight_eta = count_rate - 3rate_squared - exp(logq + logr + 3eta) * posterior_difference
    weight_logit = -mixed_rate - rate_squared * posterior_difference
    return (; logmass, score=-count_rate, weight, weight_eta,
             score_logit=mixed_rate, weight_logit, density_logit)
end

_zip_rank_failure(message; minimum=NaN, mode_gradient=Inf, raw_value=-Inf) =
    (; message, value=-Inf, minimum, mode_gradient, raw_value)

function _zip_rank_loading_value(y, loading, intercept, zero_logits;
                                  eigmin_floor=ZI_LAPLACE_EIGMIN_FLOOR, reject_positive=true,
                                  logfactorials=loggamma.(Float64.(y) .+ 1), mode_iterations=150)
    all(isfinite, intercept) && all(isfinite, loading) ||
        return _zip_rank_failure("ZIP count predictor or source factor is not finite")
    all(a -> isfinite(a) && 0 < _zip_rank_probability(a) < 1, zero_logits) ||
        return _zip_rank_failure("ZIP structural-zero probabilities must be finite and interior")
    function at_mode(z)
        eta = intercept + loading * z
        all(isfinite, eta) || return nothing
        terms = _zip_rank_cell.(y, eta, zero_logits, logfactorials)
        joint = sum(t -> t.logmass, terms) - dot(z, z) / 2
        score = getproperty.(terms, :score)
        gradient = loading' * score - z
        isfinite(joint) && all(isfinite, gradient) || return nothing
        return (; joint, score, gradient, terms, eta)
    end

    z = zeros(size(loading, 2))
    at = at_mode(z)
    mode_gradient = Inf
    for _ in 1:mode_iterations
        at === nothing && return _zip_rank_failure("ZIP conditional mode has a nonfinite objective or gradient")
        mode_gradient = norm(at.gradient, Inf)
        weight = getproperty.(at.terms, :weight)
        weighted_loading = weight .* loading
        precision = Symmetric(I + loading' * weighted_loading)
        all(isfinite, precision) ||
            return _zip_rank_failure("ZIP conditional precision is not finite"; mode_gradient)
        curvature = cholesky(precision; check=false)
        if mode_gradient <= 1e-10
            minimum = isempty(precision) ? 1.0 : eigmin(precision)
            isposdef(curvature) && isfinite(minimum) && minimum >= eigmin_floor ||
                return _zip_rank_failure("ZIP prior-standardized conditional precision is below the evaluation floor";
                                         minimum, mode_gradient)
            logdet_curvature = logdet(curvature)
            value = at.joint - logdet_curvature / 2
            isfinite(value) || return _zip_rank_failure("ZIP joint Laplace log mass is not finite"; minimum, mode_gradient)
            if reject_positive && value > 0
                return _zip_rank_failure("ZIP joint Laplace log mass is positive";
                                         minimum, mode_gradient, raw_value=value)
            end
            return (; message=nothing, value, raw_value=value, minimum, mode_gradient, logdet_curvature,
                     mode=z, at.eta, at.joint, at.score, at.terms, weight, loading, weighted_loading, curvature)
        end
        # A positive search metric can move through an indefinite region.
        # The Laplace determinant and derivatives always use the signed precision.
        if !isposdef(curvature)
            metric = Symmetric(I + loading' * (abs.(weight) .* loading))
            all(isfinite, metric) ||
                return _zip_rank_failure("ZIP conditional search metric is not finite"; mode_gradient)
            curvature = cholesky(metric; check=false)
            isposdef(curvature) ||
                return _zip_rank_failure("ZIP conditional search metric is not positive definite"; mode_gradient)
        end
        step = curvature \ at.gradient
        slack = 4eps(Float64) * (1 + abs(at.joint))
        accepted = false
        for backtrack in 0:30
            trial_mode = z + exp2(-backtrack) .* step
            trial = at_mode(trial_mode)
            trial === nothing && continue
            if trial.joint > at.joint ||
                    (trial.joint >= at.joint - slack && norm(trial.gradient, Inf) < mode_gradient)
                z, at = trial_mode, trial
                accepted = true
                break
            end
        end
        accepted || return _zip_rank_failure("ZIP conditional mode search could not improve"; mode_gradient)
    end
    return _zip_rank_failure("ZIP conditional mode search did not reach stationarity"; mode_gradient)
end

function _zip_rank_point(theta, y, design, sources, p, logfactorials; lift, kernel_factors)
    covariance_end = length(theta) - p
    coordinates = view(theta, p+1:covariance_end)
    loading = _rank_source_loading(sources, p, coordinates, kernel_factors, lift)
    loading === nothing && return _zip_rank_failure("ZIP covariance source factor could not be verified")
    intercept = design * view(theta, 1:p)
    zero_logits = repeat(view(theta, covariance_end+1:length(theta)); outer=length(y) ÷ p)
    return _zip_rank_loading_value(y, loading, intercept, zero_logits; logfactorials)
end

function _zip_rank_fg!(F, gradient, theta, y, design, projected, sources, p;
                       lift, kernel_factors, logfactorials=loggamma.(Float64.(y) .+ 1),
                       last_failure=nothing)
    result = _zip_rank_point(theta, y, design, sources, p, logfactorials; lift, kernel_factors)
    if result.message !== nothing
        last_failure === nothing || (last_failure[] = result.message)
        gradient === nothing || fill!(gradient, NaN)
        return F === nothing ? nothing : Inf
    end
    if gradient !== nothing
        terms = result.terms
        derivatives = _dispersed_rank_sensitivities(result, lift, getproperty.(terms, :weight_eta),
            getproperty.(terms, :score_logit), getproperty.(terms, :weight_logit),
            getproperty.(terms, :density_logit))
        view(gradient, 1:p) .= -(design' * derivatives.mean_score)
        covariance_end = length(theta) - p
        _laplace_rank_covariance_gradient!(view(gradient, p+1:covariance_end), view(theta, p+1:covariance_end),
                                            derivatives.covariance_score, projected, sources, p)
        view(gradient, covariance_end+1:length(theta)) .=
            -vec(sum(reshape(derivatives.log_dispersion_gradient, p, :); dims=2))
    end
    return F === nothing ? nothing : -result.value
end

function _zip_rank_validate(Y)
    _laplace_rank_trials(Poisson(), Y, nothing; require_positive_trait=false)
    all(any(iszero.(Y); dims=2)) && all(any(Y .> 0; dims=2)) ||
        throw(ArgumentError("structured zero-inflated Poisson rank selection needs zero and positive counts in every trait"))
    return nothing
end

function _fit_zip_rank_sources(Y, sources; g_tol, iterations, optimizer)
    p, n = size(Y)
    isempty(sources) && throw(ArgumentError("supply at least one fitted covariance source"))
    all(s -> (s.mode === :indep || s.mode === :latent && s.unique) &&
             size(s.projection, 1) == n, sources) ||
        throw(ArgumentError("ZIP rank fitting requires source projections over Y and trait diagonals"))
    g_tol > 0 && isfinite(g_tol) && iterations >= 0 ||
        throw(ArgumentError("invalid optimizer tolerance or iteration limit"))
    _zip_rank_validate(Y)
    projected = [s.projection * s.covariance * s.projection' for s in sources]
    rank(hcat(vec.(projected)...)) == length(sources) ||
        throw(ArgumentError("projected covariance sources must be linearly independent"))
    projected, lift = _rank_source_span(sources, projected, p)
    kernel_factors = _rank_kernel_factors(sources, lift, p)
    design = _trait_mean_design(p, n)
    y = vec(Float64.(Y))
    logfactorials = loggamma.(y .+ 1)
    last_failure = Ref{Union{Nothing,String}}(nothing)
    fg!(F, G, theta) = _zip_rank_fg!(F, G, theta, y, design, projected, sources, p;
                                    lift, kernel_factors, logfactorials, last_failure)
    point(theta) = _zip_rank_point(theta, y, design, sources, p, logfactorials; lift, kernel_factors)
    initial = _laplace_rank_start(Y, design, sources)
    beta0, logit0, _, _ = _zi_twin_warmstart(ZiPoisson(), Y, nothing, 0)
    initial[1:p] .= beta0
    append!(initial, logit0)
    start_point = point(initial)
    start_point.message === nothing || throw(ArgumentError(start_point.message))

    default = Optim.LBFGS(linesearch=Optim.LineSearches.BackTracking())
    method = _optimizer_method(optimizer, default; route="structured ZIP rank")
    controls = Optim.Options(; g_tol, iterations)
    diagnostics = NamedTuple[]
    function attempt(method, start, start_kind)
        last_failure[] = nothing
        engine = string(nameof(typeof(method)))
        try
            result = Optim.optimize(Optim.only_fg!(fg!), start, method, controls)
            theta = Optim.minimizer(result)
            gradient = similar(theta)
            value = fg!(true, gradient, theta)
            endpoint = point(theta)
            residual = norm(gradient, Inf)
            converged = Optim.converged(result) && isfinite(value) && isfinite(residual) && residual <= g_tol
            message = endpoint.message
            if message === nothing && endpoint.minimum < _ZIP_RANK_FIT_FLOOR
                message = "ZIP prior-standardized conditional precision is below the 0.11 fit threshold"
            end
            eligible = converged && message === nothing
            termination = isdefined(Optim, :termination_code) ? string(Optim.termination_code(result)) : "unavailable"
            push!(diagnostics, (; start_kind, optimizer=engine, termination, iterations=Optim.iterations(result),
                                 loglik=-value, gradient=residual, accepted=eligible, message,
                                 endpoint.minimum, endpoint.mode_gradient, last_failure=last_failure[]))
            return (; theta, value, gradient=residual, converged, eligible, endpoint)
        catch err
            err isa InterruptException && rethrow()
            push!(diagnostics, (; start_kind, optimizer=engine, termination="Error", iterations=missing,
                                 loglik=missing, gradient=missing, accepted=false, message=sprint(showerror, err),
                                 minimum=missing, mode_gradient=missing, last_failure=last_failure[]))
            return nothing
        end
    end
    best = attempt(method, initial, :initial)
    if optimizer === nothing && (best === nothing || !best.eligible) && iterations > 0
        retry_start = best === nothing || !isfinite(best.value) ? initial : best.theta
        retry = attempt(Optim.BFGS(linesearch=Optim.LineSearches.HagerZhang()), retry_start, :warm)
        if retry !== nothing && (best === nothing || retry.eligible ||
                (!best.eligible && retry.value < best.value))
            best = retry
        end
    end
    best === nothing && error("ZIP optimizer failed: " * join(getproperty.(diagnostics, :message), "; "))
    covariance_end = length(best.theta) - p
    covariances = _source_trait_covariances(sources, p, view(best.theta, p+1:covariance_end))
    zero_logits = best.theta[covariance_end+1:end]
    return ZIPRankSourcesFit(best.theta[1:p], zero_logits, _zip_rank_probability.(zero_logits), covariances,
        best.theta, -best.value, length(y), best.converged, best.gradient, best.endpoint.mode_gradient,
        best.endpoint.minimum, length(diagnostics), diagnostics)
end

function _zip_rank_diagnostic(fit, _)
    all(z -> isfinite(z) && 0 < z < 1, fit.zi) ||
        return "ZIP structural-zero probabilities must be finite and interior"
    isfinite(fit.mode_gradient) && fit.mode_gradient <= 1e-10 ||
        return "ZIP conditional mode did not reach stationarity"
    isfinite(fit.minimum) && fit.minimum >= _ZIP_RANK_FIT_FLOOR ||
        return "ZIP prior-standardized conditional precision is below the 0.11 fit threshold"
    fit.loglik <= 0 || return "ZIP joint Laplace log mass is positive"
    return nothing
end

function _zip_rank_cv_point(Y, sources, theta)
    p, n = size(Y)
    length(theta) == 2p + sum(s -> _source_nparams(s, p), sources) ||
        return _zip_rank_failure("ZIP predictive parameters do not match the covariance source configuration")
    projected = [s.projection * s.covariance * s.projection' for s in sources]
    _, lift = _rank_source_span(sources, projected, p)
    kernel_factors = _rank_kernel_factors(sources, lift, p)
    design = _trait_mean_design(p, n)
    y = vec(Float64.(Y))
    return _zip_rank_point(theta, y, design, sources, p, loggamma.(y .+ 1); lift, kernel_factors)
end

function _structured_zip_cv_score(Y, training, sources, fit_candidate)
    p = size(Y, 1)
    training_data = Y[:, training]
    training_sources = _structured_training_sources(sources, training)
    fit = fit_candidate(training_data, training_sources)
    fit.converged || error("ZIP training fit did not converge: gradient $(fit.gradient_norm)")
    nobs(fit) == length(training_data) || error("ZIP training fit returned the wrong observation count")
    dof(fit) == 2p + sum(s -> _source_nparams(s, p), training_sources) ||
        error("ZIP training fit returned the wrong parameter count")
    diagnostic = _zip_rank_diagnostic(fit, training_sources)
    diagnostic === nothing || error(diagnostic)

    train = _zip_rank_cv_point(training_data, training_sources, fit.parameters)
    train.message === nothing || error("ZIP training Laplace likelihood failed: $(train.message)")
    train.minimum >= _ZIP_RANK_FIT_FLOOR ||
        error("ZIP training precision is below the 0.11 fit threshold")
    isapprox(train.value, loglikelihood(fit); atol=1e-7, rtol=0) ||
        error("ZIP training fit and joint predictive model have different likelihoods")
    joint = _zip_rank_cv_point(Y, sources, fit.parameters)
    joint.message === nothing || error("joint ZIP Laplace likelihood failed: $(joint.message)")
    score = joint.value - train.value
    isfinite(score) && score <= 0 ||
        error("ZIP held log probability must be finite and nonpositive; got $score")
    return score
end
