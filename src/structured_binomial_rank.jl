import SpecialFunctions: erfcx, logbeta

const _NoncanonicalBinomialRankLink = Union{ProbitLink,CLogLogLink}

struct BinomialRankSourcesFit{L<:_NoncanonicalBinomialRankLink,T<:Union{Missing,Float64}} <: StatsAPI.StatisticalModel
    beta::Vector{Float64}
    trait_covariances::Vector{Matrix{Float64}}
    parameters::Vector{Float64}
    loglik::Float64
    observations::Int
    converged::Bool
    gradient_norm::Float64
    optimizer_attempts::Int
    optimizer_diagnostics::Vector{NamedTuple}
    link::L
    successes::Matrix{T}
    trials::Matrix{T}
end

coef(fit::BinomialRankSourcesFit) = fit.beta
loglikelihood(fit::BinomialRankSourcesFit) = fit.loglik
nobs(fit::BinomialRankSourcesFit) = fit.observations
dof(fit::BinomialRankSourcesFit) = length(fit.parameters)
isconverged(fit::BinomialRankSourcesFit) = fit.converged

function Base.show(io::IO, fit::BinomialRankSourcesFit)
    link = fit.link isa ProbitLink ? "probit" : "cloglog"
    print(io, "BinomialRankSourcesFit(link=", link, ", nobs=", nobs(fit),
          ", dof=", dof(fit), ", loglik=", loglikelihood(fit),
          ", converged=", isconverged(fit), ")")
end

# Retain the binomial coefficient, including for very unequal counts.
function _binomial_rank_logchoose(y, trials)
    smaller = min(y, trials - y)
    iszero(smaller) && return 0.0
    isone(smaller) && return log(trials)
    return -log1p(trials) - logbeta(trials - smaller + 1.0, smaller + 1.0)
end

function _binomial_rank_success(eta, ::ProbitLink)
    logmass = logcdf(Normal(), eta)
    if eta <= -32
        # Inverse Mills ratio in powers of 1/(-eta), differentiated
        # termwise. This avoids subtracting nearly equal terms in
        # eta + score and in the third derivative.
        inv_tail = inv(-eta)
        t = inv_tail^2
        score = -eta + inv_tail * evalpoly(t, (1, -2, 10, -74, 706, -8162, 110410))
        weight = 1 + t * evalpoly(t, (-1, 6, -50, 518, -6354, 89782, -1435330))
        weight_eta = inv_tail * t * evalpoly(t, (-2, 24, -300, 4144, -63540, 1077384, -20094620))
    elseif eta < 8
        score = eta < 0 ? sqrt(2 / pi) / erfcx(-eta / sqrt(2)) : exp(logpdf(Normal(), eta) - logmass)
        excess = eta + score
        weight = score * excess
        weight_eta = -score * (excess^2 + weight - 1)
    elseif eta < 40
        logscore = logpdf(Normal(), eta) - logmass
        score = exp(logscore)
        excess = eta + score
        weight = exp(logscore + log(excess))
        weight_eta = -exp(logscore + log(excess^2 + weight - 1))
    else
        score = weight = weight_eta = 0.0
    end
    return (logmass, score, weight, weight_eta)
end

function _binomial_rank_success(eta, ::CLogLogLink)
    rate = exp(eta)
    if rate < 0.01
        # Expansion in exp(eta) also works when exp(eta) underflows.
        logmass = eta + log1p(rate * evalpoly(rate, (-1/2, 1/6, -1/24, 1/120, -1/720, 1/5040)))
        t = rate^2
        score = 1 - rate / 2 + t * evalpoly(t, (1/12, -1/720, 1/30240))
        weight = rate / 2 + t * evalpoly(t, (-1/6, 1/180, -1/5040))
        weight_eta = rate / 2 + t * evalpoly(t, (-1/3, 1/45, -1/840))
    elseif rate < 50
        logmass = rate < log(2) ? log(-expm1(-rate)) : log1p(-exp(-rate))
        score = exp(eta - rate - logmass)
        excess = rate + score - 1
        weight = score * excess
        weight_eta = -score * (excess^2 + weight - rate)
    elseif rate < 800
        logmass = log1p(-exp(-rate))
        logscore = eta - rate - logmass
        score = exp(logscore)
        excess = rate + score - 1
        weight = exp(logscore + log(excess))
        weight_eta = -exp(logscore + log(excess^2 + weight - rate))
    else
        logmass = score = weight = weight_eta = 0.0
    end
    return (logmass, score, weight, weight_eta)
end

function _binomial_rank_failure(eta, link::ProbitLink)
    logmass, score, weight, weight_eta = _binomial_rank_success(-eta, link)
    return (logmass, -score, weight, -weight_eta)
end

function _binomial_rank_failure(eta, ::CLogLogLink)
    rate = exp(eta)
    return (-rate, -rate, rate, rate)
end

function _binomial_rank_cell(y, trials, eta, link, normalizer=_binomial_rank_logchoose(y, trials))
    failures = trials - y
    success = iszero(y) ? (0.0, 0.0, 0.0, 0.0) : y .* _binomial_rank_success(eta, link)
    failure = iszero(failures) ? (0.0, 0.0, 0.0, 0.0) : failures .* _binomial_rank_failure(eta, link)
    logmass, score, weight, weight_eta = success .+ failure
    return (; logmass=normalizer + logmass, score, weight, weight_eta)
end

function _binomial_rank_start_eta(y, trials, link::ProbitLink)
    prob = (min(y, trials - y) + 0.5) / (trials + 1.0)
    lower = quantile(Normal(), prob)
    return y <= trials - y ? lower : -lower
end

function _binomial_rank_start_eta(y, trials, ::CLogLogLink)
    prob = (min(y, trials - y) + 0.5) / (trials + 1.0)
    return log(y <= trials - y ? -log1p(-prob) : -log(prob))
end

function _binomial_rank_loading_value(y, trials, loading, intercept, link::_NoncanonicalBinomialRankLink)
    normalizer = _binomial_rank_logchoose.(y, trials)
    function at_mode(z)
        eta = intercept + loading * z
        all(isfinite, eta) || return nothing
        # Native cloglog caps the failure exponent at 700. A capped
        # predictor is outside the shared likelihood and derivative contract.
        link isa CLogLogLink && any(>(700), eta) && return nothing
        terms = _binomial_rank_cell.(y, trials, eta, Ref(link), normalizer)
        joint = sum(t -> t.logmass, terms) - dot(z, z) / 2
        score = getproperty.(terms, :score)
        gradient = loading' * score - z
        isfinite(joint) && all(isfinite, gradient) || return nothing
        return (; joint, score, gradient, terms, eta)
    end

    z = zeros(size(loading, 2))
    at = at_mode(z)
    for _ in 1:100
        at === nothing && return nothing
        weight = getproperty.(at.terms, :weight)
        weight_eta = getproperty.(at.terms, :weight_eta)
        all(isfinite, weight) && all(isfinite, weight_eta) || return nothing
        weighted_loading = weight .* loading
        precision = Symmetric(I + loading' * weighted_loading)
        all(isfinite, precision) || return nothing
        curvature = cholesky(precision; check=false)
        isposdef(curvature) || return nothing
        mode_gradient = norm(at.gradient, Inf)
        if mode_gradient <= 1e-10
            logdet_curvature = logdet(curvature)
            value = at.joint - logdet_curvature / 2
            isfinite(value) || return nothing
            return (; value, at.eta, mode=z, joint=at.joint, logdet_curvature, mode_gradient,
                     at.score, weight, weight_eta, loading, weighted_loading, curvature)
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
        accepted || return nothing
    end
    return nothing
end

function _binomial_rank_mask(Y, N, mask)
    Y isa AbstractMatrix && !isempty(Y) ||
        throw(ArgumentError("binomial rank fitting requires a nonempty trait-by-unit matrix Y"))
    N === nothing || (N isa AbstractMatrix && size(N) == size(Y)) ||
        throw(ArgumentError("binomial rank fitting requires a matching trial-count matrix N"))
    mask === nothing || mask isa AbstractMatrix{Bool} ||
        throw(ArgumentError("binomial rank mask must be a Boolean matrix"))
    missing_trials = N !== nothing && Missing <: eltype(N) && any(ismissing, N)
    if mask === nothing && missing_trials
        resolved = observed_mask(Y) .& observed_mask(N)
        _check_every_trait_observed(resolved, Y)
        @info "structured binomial rank selection: derived the observation mask from missing successes or trial counts" maxlog=1
        return resolved
    end
    resolved = _derive_obs_mask(mask, Y; caller="structured binomial rank selection")
    if missing_trials && any(ismissing, N[resolved])
        throw(ArgumentError("binomial rank mask marks a missing trial count as observed"))
    end
    return resolved
end

function _binomial_rank_record_observed(Y, cells, values)
    recorded = Matrix{Union{Missing,Float64}}(missing, size(Y))
    recorded[cells] = values
    return recorded
end

function _binomial_rank_source_loading(sources, p, coordinates, kernel_factors, lift, observed)
    loading = _rank_source_loading(sources, p, coordinates, kernel_factors, lift)
    if loading !== nothing && lift === nothing && observed !== nothing
        loading = loading[observed.cells, :]
    end
    return loading
end

function _binomial_rank_cv_point(Y, N, design, sources, fit; observed=nothing)
    p = size(Y, 1)
    projected = [s.projection * s.covariance * s.projection' for s in sources]
    _, lift = _rank_source_span(sources, projected, p)
    kernel_factors = _rank_kernel_factors(sources, lift, p)
    coordinates = view(fit.parameters, length(fit.beta)+1:length(fit.parameters))
    if observed !== nothing && lift !== nothing
        lift = lift[observed.cells, :]
    end
    loading = _binomial_rank_source_loading(sources, p, coordinates, kernel_factors, lift, observed)
    loading === nothing && return nothing
    y, trials, D = observed === nothing ? (vec(Float64.(Y)), vec(Float64.(N)), design) :
        (observed.y, observed.trials, design[observed.cells, :])
    return _binomial_rank_loading_value(y, trials, loading, D * fit.beta, fit.link)
end

function _binomial_rank_training_columns(training, n)
    if training isa AbstractVector{Bool}
        length(training) == n ||
            throw(ArgumentError("binomial training mask must have one entry per unit"))
        training = findall(training)
    end
    training isa AbstractVector && 2 <= length(training) < n ||
        throw(ArgumentError("binomial CV requires at least two training units and one held unit"))
    all(i -> i isa Integer && !(i isa Bool) && 1 <= i <= n, training) && allunique(training) ||
        throw(ArgumentError("binomial training columns must be distinct integer indices in 1:$n"))
    return training
end

function _binomial_rank_cv_inputs(Y, N, design, training, sources, link)
    # This scorer uses complete matrices. Masked CV has a separate joint likelihood.
    _binomial_rank_mask(Y, N, nothing) === nothing ||
        throw(ArgumentError("use masked binomial CV for missing successes or trial counts"))
    N === nothing && (N = ones(Int, size(Y)))
    _laplace_rank_trials(Binomial(), Y, N; require_both_outcomes=false)
    training = _binomial_rank_training_columns(training, size(Y, 2))
    design isa AbstractMatrix && size(design, 1) == length(Y) &&
        all(x -> x isa Real && isfinite(x), design) ||
        throw(ArgumentError("binomial CV requires a finite design matrix with one row per response cell"))
    sources isa Union{AbstractVector,Tuple} && !isempty(sources) &&
        all(s -> s isa SourceCovariance && size(s.projection, 1) == size(Y, 2), sources) ||
        throw(ArgumentError("binomial CV requires source projections with one row per unit"))
    if link isa Union{Symbol,AbstractString}
        name = lowercase(String(link))
        link = name == "probit" ? ProbitLink() : name == "cloglog" ? CLogLogLink() : link
    end
    link isa _NoncanonicalBinomialRankLink ||
        throw(ArgumentError("noncanonical binomial CV requires a probit or cloglog link"))
    return (; N, training, link)
end

function _structured_binomial_cv_score(Y, N, design, training, sources, link, fit_candidate)
    (; N, training, link) = _binomial_rank_cv_inputs(Y, N, design, training, sources, link)
    p = size(Y, 1)
    cells = vec(reshape(1:length(Y), size(Y))[:, training])
    training_data = Y[:, training]
    training_trials = N[:, training]
    training_design = design[cells, :]
    training_sources = _structured_training_sources(sources, training)
    fit = fit_candidate(training_data, training_trials, training_sources, training_design)
    fit.converged || error("binomial training fit did not converge: gradient $(fit.gradient_norm)")
    nobs(fit) == length(training_data) || error("binomial training fit returned the wrong observation count")
    dof(fit) == size(training_design, 2) + sum(s -> _source_nparams(s, p), training_sources) ||
        error("binomial training fit returned the wrong parameter count")
    fit.link isa typeof(link) || error("binomial training fit returned a different link")
    fit.successes == training_data && fit.trials == training_trials ||
        error("binomial training fit returned different successes or trial counts")
    if all(isone, training_trials)
        diagnostic = _bernoulli_rank_diagnostic(fit, training_data, training_sources, training_design)
        diagnostic === nothing || error(diagnostic)
    end
    train = _binomial_rank_cv_point(training_data, training_trials, training_design, training_sources, fit)
    train !== nothing && isapprox(train.value, loglikelihood(fit); atol=1e-7, rtol=0) ||
        error("binomial training fit and joint predictive model have different likelihoods")
    joint = _binomial_rank_cv_point(Y, N, design, sources, fit)
    joint === nothing && error("joint binomial Laplace likelihood failed at the training parameters")
    score = joint.value - train.value
    isfinite(score) && score <= 0 ||
        error("binomial held log probability must be finite and nonpositive; got $score")
    return score
end
