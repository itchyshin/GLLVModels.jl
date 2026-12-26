# Intercept-only structured zero inflation with one logit per trait.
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

struct ZINB2RankSourcesFit <: StatsAPI.StatisticalModel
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
    sizes::Vector{Float64}
end

struct ZIBRankSourcesFit{T<:Union{Missing,Int}} <: StatsAPI.StatisticalModel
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
    family::Symbol
    trials::Matrix{T}
    block_logmasses::Vector{Float64}
end

const _ZIRankSourcesFit = Union{ZIPRankSourcesFit,ZINB2RankSourcesFit,ZIBRankSourcesFit}
const _ZIRankFamily = _ZiTwinFamily

coef(fit::_ZIRankSourcesFit) = fit.beta
loglikelihood(fit::_ZIRankSourcesFit) = fit.loglik
nobs(fit::_ZIRankSourcesFit) = fit.observations
dof(fit::_ZIRankSourcesFit) = length(fit.parameters)
isconverged(fit::_ZIRankSourcesFit) = fit.converged

function Base.show(io::IO, fit::_ZIRankSourcesFit)
    print(io, nameof(typeof(fit)), "(traits=", length(coef(fit)),
          ", sources=", length(fit.trait_covariances), ", nobs=", nobs(fit),
          ", dof=", dof(fit), ", logLik=", loglikelihood(fit),
          ", converged=", isconverged(fit), ")")
end

Base.show(io::IO, ::MIME"text/plain", fit::_ZIRankSourcesFit) = show(io, fit)

const _ZIP_RANK_FIT_FLOOR = 0.11
_zip_rank_name(::ZiPoisson) = "ZIP"
_zip_rank_name(::ZiNbinom2) = "ZINB2"
_zip_rank_name(::ZiBinomial) = "ZIB"
_zip_rank_description(::ZiPoisson) = "zero-inflated Poisson"
_zip_rank_description(::ZiNbinom2) = "zero-inflated NB2"
_zip_rank_description(::ZiBinomial) = "zero-inflated binomial"
_zinb2_rank_size_ok(r) = isfinite(r) && 1e-6 < r < 1e4
const _ZINB2_RANK_SIZE_MESSAGE = "ZINB2 requires a finite size strictly between 1e-6 and 10000 in every trait"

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

function _zinb2_rank_count_constants(y, size)
    iszero(y) && return (; normalizer=0.0, digamma_difference=0.0)
    normalizer = -log(size + y) - logbeta(size, Float64(y) + 1)
    return (; normalizer, digamma_difference=digamma(size + y) - digamma(size))
end

function _zinb2_rank_cell(y, eta, zero_logit, size, constants=_zinb2_rank_count_constants(y, size))
    log_ratio = eta - log(size)
    log_a = -_zip_rank_softplus(-log_ratio)
    log_b = -_zip_rank_softplus(log_ratio)
    a, b = exp(log_a), exp(log_b)
    u = y * b - size * a
    w = (size + y) * a * b
    w_eta = w * (1 - 2a)
    u_size = a * u
    w_size = w * (2a - y / (size + y))
    log_count = -_zip_rank_softplus(zero_logit)
    log_zero = -_zip_rank_softplus(-zero_logit)
    if !iszero(y)
        logmass = log_count + constants.normalizer + size * log_b + y * log_a
        density_size = size * (constants.digamma_difference + log_b) - u
        return (; logmass, score=u, weight=w, weight_eta=w_eta,
                 score_logit=0.0, weight_logit=0.0, density_logit=-exp(log_zero),
                 score_size=u_size, weight_size=w_size, density_size)
    end

    count_logmass = size * log_b
    count_size = size * (a < 0.01 ? _gp1_log1pmx(-a) : log_b + a)
    structural_logit = zero_logit - count_logmass
    logq = -_zip_rank_softplus(structural_logit)
    logr = -_zip_rank_softplus(-structural_logit)
    q, mixing = exp(logq), exp(logq + logr)
    posterior_difference = exp(logr) - q
    deficit = -expm1(count_logmass) * exp(log_count)
    logmass = deficit < 0.5 ? log1p(-deficit) :
        max(log_zero, log_count + count_logmass) + log1p(exp(-abs(structural_logit)))
    return (; logmass, score=q * u, weight=q * w - mixing * u^2,
             weight_eta=q * w_eta + 3mixing * u * w - mixing * posterior_difference * u^3,
             score_logit=-mixing * u, weight_logit=-mixing * (w - posterior_difference * u^2),
             density_logit=-expm1(count_logmass) * exp(log_zero + log_count - logmass),
             score_size=q * u_size + mixing * count_size * u,
             weight_size=q * w_size + mixing * count_size * (w - posterior_difference * u^2) -
                         2mixing * u * u_size,
             density_size=q * count_size)
end

function _zib_rank_cell(y, eta, zero_logit, trials, normalizer=_binomial_rank_logchoose(y, trials))
    log_success = -_zip_rank_softplus(-eta)
    log_failure = -_zip_rank_softplus(eta)
    success, failure = exp(log_success), exp(log_failure)
    failures = trials - y
    u = y * failure - failures * success
    w = trials * success * failure
    w_eta = w * (failure - success)
    log_count = -_zip_rank_softplus(zero_logit)
    log_zero = -_zip_rank_softplus(-zero_logit)
    if !iszero(y)
        logmass = log_count + normalizer + y * log_success + failures * log_failure
        return (; logmass, score=u, weight=w, weight_eta=w_eta,
                 score_logit=0.0, weight_logit=0.0, density_logit=-exp(log_zero))
    end

    count_logmass = trials * log_failure
    structural_logit = zero_logit - count_logmass
    logq = -_zip_rank_softplus(structural_logit)
    logr = -_zip_rank_softplus(-structural_logit)
    q, mixing = exp(logq), exp(logq + logr)
    posterior_difference = exp(logr) - q
    deficit = -expm1(count_logmass) * exp(log_count)
    logmass = deficit < 0.5 ? log1p(-deficit) :
        max(log_zero, log_count + count_logmass) + log1p(exp(-abs(structural_logit)))
    return (; logmass, score=q * u, weight=q * w - mixing * u^2,
             weight_eta=q * w_eta + 3mixing * u * w - mixing * posterior_difference * u^3,
             score_logit=-mixing * u, weight_logit=-mixing * (w - posterior_difference * u^2),
             density_logit=-expm1(count_logmass) * exp(log_zero + log_count - logmass))
end

_zi_rank_normalizers(y, ::Nothing) = loggamma.(Float64.(y) .+ 1)
_zi_rank_normalizers(y, trials) = _binomial_rank_logchoose.(y, trials)

_zip_rank_failure(message; minimum=NaN, mode_gradient=Inf, raw_value=-Inf) =
    (; message, value=-Inf, minimum, mode_gradient, raw_value)

function _zip_rank_loading_value(y, loading, intercept, zero_logits;
                                  eigmin_floor=ZI_LAPLACE_EIGMIN_FLOOR, reject_positive=true,
                                  trials=nothing, logfactorials=_zi_rank_normalizers(y, trials),
                                  mode_iterations=150, sizes=nothing)
    label = trials !== nothing ? "ZIB" : sizes === nothing ? "ZIP" : "ZINB2"
    sizes === nothing || all(_zinb2_rank_size_ok, sizes) || return _zip_rank_failure(_ZINB2_RANK_SIZE_MESSAGE)
    constants = sizes === nothing ? nothing : _zinb2_rank_count_constants.(y, sizes)
    all(isfinite, intercept) && all(isfinite, loading) ||
        return _zip_rank_failure("$label count predictor or source factor is not finite")
    all(a -> isfinite(a) && 0 < _zip_rank_probability(a) < 1, zero_logits) ||
        return _zip_rank_failure("$label structural-zero probabilities must be finite and interior")
    function at_mode(z)
        eta = intercept + loading * z
        all(isfinite, eta) || return nothing
        terms = if trials !== nothing
            _zib_rank_cell.(y, eta, zero_logits, trials, logfactorials)
        elseif sizes !== nothing
            _zinb2_rank_cell.(y, eta, zero_logits, sizes, constants)
        else
            _zip_rank_cell.(y, eta, zero_logits, logfactorials)
        end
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
        at === nothing && return _zip_rank_failure("$label conditional mode has a nonfinite objective or gradient")
        mode_gradient = norm(at.gradient, Inf)
        weight = getproperty.(at.terms, :weight)
        weighted_loading = weight .* loading
        precision = Symmetric(I + loading' * weighted_loading)
        all(isfinite, precision) ||
            return _zip_rank_failure("$label conditional precision is not finite"; mode_gradient)
        curvature = cholesky(precision; check=false)
        if mode_gradient <= 1e-10
            minimum = isempty(precision) ? 1.0 : eigmin(precision)
            isposdef(curvature) && isfinite(minimum) && minimum >= eigmin_floor ||
                return _zip_rank_failure("$label prior-standardized conditional precision is below the evaluation floor";
                                         minimum, mode_gradient)
            logdet_curvature = logdet(curvature)
            value = at.joint - logdet_curvature / 2
            isfinite(value) || return _zip_rank_failure("$label joint Laplace log mass is not finite"; minimum, mode_gradient)
            if reject_positive && value > 0
                return _zip_rank_failure("$label joint Laplace log mass is positive";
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
                return _zip_rank_failure("$label conditional search metric is not finite"; mode_gradient)
            curvature = cholesky(metric; check=false)
            isposdef(curvature) ||
                return _zip_rank_failure("$label conditional search metric is not positive definite"; mode_gradient)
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
        accepted || return _zip_rank_failure("$label conditional mode search could not improve"; mode_gradient)
    end
    return _zip_rank_failure("$label conditional mode search did not reach stationarity"; mode_gradient)
end

function _zip_rank_point(theta, y, design, sources, p, logfactorials; lift, kernel_factors,
                         family::_ZIRankFamily=ZiPoisson(), trials=nothing, observed=nothing)
    (family isa ZiBinomial) == (trials !== nothing) ||
        throw(ArgumentError("structured ZIB points require per-cell trial counts"))
    logit_end = family isa ZiNbinom2 ? length(theta) - p : length(theta)
    covariance_end = logit_end - p
    coordinates = view(theta, p+1:covariance_end)
    loading = _rank_source_loading(sources, p, coordinates, kernel_factors, lift)
    label = _zip_rank_name(family)
    loading === nothing && return _zip_rank_failure("$label covariance source factor could not be verified")
    if observed !== nothing && lift === nothing
        loading = loading[observed.cells, :]
    end
    intercept = design * view(theta, 1:p)
    n = length(y) ÷ p
    logits = view(theta, covariance_end+1:logit_end)
    zero_logits = observed === nothing ? repeat(logits; outer=n) : logits[observed.traits]
    sizes = if family isa ZiNbinom2
        trait_sizes = exp.(view(theta, logit_end+1:length(theta)))
        observed === nothing ? repeat(trait_sizes; outer=n) : trait_sizes[observed.traits]
    else
        nothing
    end
    return _zip_rank_loading_value(y, loading, intercept, zero_logits; logfactorials, sizes, trials)
end

function _zip_rank_fg!(F, gradient, theta, y, design, projected, sources, p;
                       lift, kernel_factors, trials=nothing, logfactorials=_zi_rank_normalizers(y, trials),
                       last_failure=nothing, family::_ZIRankFamily=ZiPoisson(), observed=nothing)
    result = _zip_rank_point(theta, y, design, sources, p, logfactorials;
                             lift, kernel_factors, family, trials, observed)
    if result.message !== nothing
        last_failure === nothing || (last_failure[] = result.message)
        gradient === nothing || fill!(gradient, NaN)
        return F === nothing ? nothing : Inf
    end
    if gradient !== nothing
        terms = result.terms
        # The existing adjoint accepts a second predictor-independent parameter
        # block. For ZINB2 the block contains log sizes.
        size_terms = family isa ZiNbinom2 ?
            (; score=getproperty.(terms, :score_size), weight=getproperty.(terms, :weight_size),
               density=getproperty.(terms, :density_size)) : nothing
        derivatives = _dispersed_rank_sensitivities(result, lift, getproperty.(terms, :weight_eta),
            getproperty.(terms, :score_logit), getproperty.(terms, :weight_logit),
            getproperty.(terms, :density_logit); df_terms=size_terms)
        view(gradient, 1:p) .= -(design' * derivatives.mean_score)
        logit_end = family isa ZiNbinom2 ? length(theta) - p : length(theta)
        covariance_end = logit_end - p
        covariance_cells = lift === nothing ? observed : nothing
        _laplace_rank_covariance_gradient!(view(gradient, p+1:covariance_end), view(theta, p+1:covariance_end),
                                            derivatives.covariance_score, projected, sources, p;
                                            observed=covariance_cells)
        cell_gradient = derivatives.log_dispersion_gradient
        view(gradient, covariance_end+1:logit_end) .= observed === nothing ?
            -vec(sum(reshape(cell_gradient, p, :); dims=2)) : -(design' * cell_gradient)
        if family isa ZiNbinom2
            cell_size_gradient = derivatives.log_df_gradient
            view(gradient, logit_end+1:length(theta)) .= observed === nothing ?
                -vec(sum(reshape(cell_size_gradient, p, :); dims=2)) : -(design' * cell_size_gradient)
        end
    end
    return F === nothing ? nothing : -result.value
end

function _zip_rank_check_matrix(Y, label)
    Y isa AbstractMatrix && !isempty(Y) ||
        throw(ArgumentError("$label requires a nonempty trait-by-unit response matrix"))
end

function _zip_rank_validate(Y; family::_ZIRankFamily=ZiPoisson(), trials=nothing)
    label = _zip_rank_name(family)
    _zip_rank_check_matrix(Y, label)
    all(y -> y isa Real, Y) ||
        throw(ArgumentError("$label requires real counts with no missing values on observed cells"))
    N = if family isa ZiBinomial
        _zib_rank_trials(Y, trials)
    else
        _laplace_rank_trials(Poisson(), Y, trials; require_positive_trait=false)
        nothing
    end
    all(any(iszero.(Y); dims=2)) && all(any(Y .> 0; dims=2)) ||
        throw(ArgumentError("structured $(_zip_rank_description(family)) rank selection needs zero and positive counts in every trait"))
    return N
end

function _zip_rank_observed(Y, mask; family::_ZIRankFamily=ZiPoisson(), trials=nothing,
                            require_both_outcomes=true)
    label = _zip_rank_name(family)
    _zip_rank_check_matrix(Y, label)
    mask isa AbstractMatrix{Bool} || throw(ArgumentError("$label mask must be a Boolean matrix"))
    size(mask) == size(Y) || throw(DimensionMismatch("$label mask must match Y"))
    p = size(Y, 1)
    cells = findall(vec(mask))
    isempty(cells) && throw(ArgumentError("$label mask must include at least one observed count"))
    traits = mod1.(cells, p)
    units = cld.(cells, p)
    values = vec(Y)[cells]
    any(ismissing, values) && throw(ArgumentError("$label mask marks a missing response as observed"))
    _check_response_support(:count, Y, mask; caller="structured $label rank selection")
    all(y -> y <= min(maxintfloat(Float64), typemax(Int)), values) ||
        throw(ArgumentError("$label rank fitting requires measured counts exactly representable as Float64"))
    y = Float64.(values)
    observed_trials = if family isa ZiBinomial
        _check_zib_rank_trials_shape(Y, trials)
        denominators = if trials isa Real
            fill(Int(trials), length(cells))
        else
            counts = vec(trials)[cells]
            any(ismissing, counts) && throw(ArgumentError("ZIB mask marks a missing trial count as observed"))
            _check_zib_rank_trials_values(counts)
            Int.(counts)
        end
        all(y .<= denominators) ||
            throw(ArgumentError("ZIB successes must satisfy 0 <= y <= trials on measured cells"))
        denominators
    else
        trials === nothing || throw(ArgumentError("$label rank fitting does not use trial counts"))
        nothing
    end
    if require_both_outcomes
        for trait in 1:p
            rows = traits .== trait
            counts = y[rows]
            any(iszero, counts) && any(>(0), counts) ||
                throw(ArgumentError("structured $(_zip_rank_description(family)) rank selection needs zero and positive counts in every trait; trait row $trait lacks a measured outcome"))
            if observed_trials !== nothing && !any(>=(2), observed_trials[rows])
                throw(ArgumentError("ZIB single-trial responses do not identify the model. Trait(s) $trait have no observation with trials >= 2 among the measured cells"))
            end
        end
    end
    return (; cells, traits, units, y, trials=observed_trials)
end

function _check_zib_rank_trials_shape(Y, trials)
    if trials isa AbstractMatrix
        size(trials) == size(Y) || throw(DimensionMismatch("ZIB trial counts N must have the same shape as Y"))
    elseif trials isa Real
        _check_zib_rank_trials_values((trials,))
    else
        throw(ArgumentError("ZIB requires trial counts N as a positive integer or a matrix matching Y"))
    end
    return nothing
end

function _check_zib_rank_trials_values(counts)
    all(v -> v isa Real && !(v isa Bool) && isinteger(v) &&
             0 < v <= min(maxintfloat(Float64), typemax(Int)), counts) ||
        throw(ArgumentError("ZIB trial counts N must be positive integers exactly representable as Float64"))
    return nothing
end

function _zib_rank_trials(Y, trials)
    _check_zib_rank_trials_shape(Y, trials)
    trials isa AbstractMatrix && _check_zib_rank_trials_values(trials)
    # Admit each original trait row, before any column-major stacking.
    return _zi_admit(ZiBinomial(), Y, trials)
end

function _zib_rank_mask(Y, trials, mask)
    _check_zib_rank_trials_shape(Y, trials)
    mask === nothing || mask isa AbstractMatrix{Bool} ||
        throw(ArgumentError("ZIB mask must be a Boolean matrix"))
    missing_trials = trials isa AbstractMatrix && Missing <: eltype(trials) && any(ismissing, trials)
    if mask === nothing && missing_trials
        @info "structured ZIB rank selection: derived the observation mask from missing successes or trial counts" maxlog=1
        return observed_mask(Y) .& observed_mask(trials)
    end
    resolved = _derive_obs_mask(mask, Y; caller="structured ZIB rank selection")
    if missing_trials && any(ismissing, trials[resolved])
        throw(ArgumentError("ZIB mask marks a missing trial count as observed"))
    end
    return resolved
end

function _zib_rank_recorded_trials(Y, observed)
    N = Matrix{Union{Missing,Int}}(missing, size(Y))
    N[observed.cells] = observed.trials
    return N
end

function _zib_rank_independent_blocks(sources, p; observed=nothing)
    n = size(first(sources).projection, 1)
    indices = zeros(Int, p, n)
    cells = observed === nothing ? (1:p*n) : observed.cells
    indices[cells] = eachindex(cells)
    parent = collect(eachindex(cells))
    representatives = vec(maximum(indices; dims=1))
    function root(i)
        while i != parent[i]
            parent[i] = parent[parent[i]]
            i = parent[i]
        end
        return i
    end
    join!(i, j) = (parent[root(i)] = root(j))
    for source in sources
        # Use Boolean support before projection so cancellations, underflow,
        # and tiny nonzero entries cannot create false independence.
        projection = map(v -> iszero(v) ? 0.0 : 1.0, source.projection)
        kernel = map(v -> iszero(v) ? 0.0 : 1.0, source.covariance)
        support = projection * kernel * projection'
        for j in 1:n, i in 1:j
            iszero(support[i, j]) && continue
            if source.mode === :latent
                # Every measured trait pair across this supported unit pair
                # can share the latent source, even without a common trait.
                a, b = representatives[i], representatives[j]
                (iszero(a) || iszero(b)) && continue
                for t in 1:p
                    iszero(indices[t, i]) || join!(indices[t, i], b)
                    iszero(indices[t, j]) || join!(a, indices[t, j])
                end
            else
                for t in 1:p
                    a, b = indices[t, i], indices[t, j]
                    (iszero(a) || iszero(b)) || join!(a, b)
                end
            end
        end
    end
    blocks = Dict{Int,Vector{Int}}()
    for i in eachindex(parent)
        push!(get!(Vector{Int}, blocks, root(i)), i)
    end
    return sort!(collect(values(blocks)); by=first)
end

function _zib_rank_block_logmasses(point, blocks)
    point.message === nothing || return Float64[]
    length(blocks) == 1 && return [point.value]
    displacement = point.loading * point.mode
    return map(blocks) do block
        rows = view(point.loading, block, :)
        # Collapse identical predictor rows in the determinant by summing
        # their signed weights. Each observed cell keeps its own log mass.
        representatives = Int[]
        weights = Float64[]
        row_ids = Dict{eltype(eachrow(rows)),Int}()
        for (j, row) in enumerate(eachrow(rows))
            pos = get!(row_ids, row, length(representatives) + 1)
            if pos > length(representatives)
                push!(representatives, j)
                push!(weights, point.weight[block[j]])
            else
                weights[pos] += point.weight[block[j]]
            end
        end
        loading = transpose(qr!(Matrix(transpose(rows[representatives, :]))).R)
        precision = Symmetric(I + loading' * (weights .* loading))
        determinant = logdet(cholesky(precision))
        # At the joint mode, z_b = L_b' score_b for an independent block.
        # Its squared prior norm equals score_b' L_b z at stationarity.
        joint = sum(i -> point.terms[i].logmass - point.score[i] * displacement[i] / 2, block)
        return joint - determinant / 2
    end
end

function _zib_rank_block_diagnostic(logmasses)
    all(isfinite, logmasses) || return "ZIB independent block Laplace log mass is not finite"
    any(>(0), logmasses) && return "ZIB independent block Laplace log mass is positive"
    return nothing
end

function _zip_rank_iterations(g_tol, iterations, label)
    g_tol isa Real && !(g_tol isa Bool) && isfinite(g_tol) && g_tol > 0 ||
        throw(ArgumentError("$label g_tol must be a finite positive number"))
    iterations isa Integer && !(iterations isa Bool) && 0 <= iterations <= typemax(Int) ||
        throw(ArgumentError("$label iterations must be a nonnegative integer in Int range"))
    return Int(iterations)
end

function _fit_zip_rank_sources(Y, sources; g_tol, iterations, optimizer, family::_ZIRankFamily=ZiPoisson(),
                               trials=nothing, mask=nothing, loading=nothing, iteration_limit=nothing)
    label = _zip_rank_name(family)
    _zip_rank_check_matrix(Y, label)
    p, n = size(Y)
    zinb2 = family isa ZiNbinom2
    zib = family isa ZiBinomial
    isempty(sources) && throw(ArgumentError("supply at least one fitted covariance source"))
    all(s -> (s.mode === :indep || s.mode === :latent && s.unique) &&
             size(s.projection, 1) == n, sources) ||
        throw(ArgumentError("$label rank fitting requires source projections over Y and trait diagonals"))
    iterations = _zip_rank_iterations(g_tol, iterations, label)
    observed = mask === nothing ? nothing : _zip_rank_observed(Y, mask; family, trials)
    N = observed === nothing ? _zip_rank_validate(Y; family, trials) : nothing
    flat_trials = observed === nothing ? (zib ? vec(N) : nothing) : observed.trials
    blocks = zib ? _zib_rank_independent_blocks(sources, p; observed) : nothing
    projected = [s.projection * s.covariance * s.projection' for s in sources]
    if observed === nothing
        rank(hcat(vec.(projected)...)) == length(sources) ||
            throw(ArgumentError("projected covariance sources must be linearly independent"))
    else
        _check_masked_canonical_source_diagonals(projected, sources, observed, p, "masked $label")
    end
    projected, lift = _rank_source_span(sources, projected, p)
    kernel_factors = _rank_kernel_factors(sources, lift, p)
    design = _trait_mean_design(p, n)
    if observed !== nothing
        design = design[observed.cells, :]
        lift === nothing || (lift = lift[observed.cells, :])
    end
    y = observed === nothing ? vec(Float64.(Y)) : observed.y
    logfactorials = _zi_rank_normalizers(y, flat_trials)
    last_failure = Ref{Union{Nothing,String}}(nothing)
    fg!(F, G, theta) = _zip_rank_fg!(F, G, theta, y, design, projected, sources, p;
                                    lift, kernel_factors, logfactorials, last_failure, family, trials=flat_trials, observed)
    point(theta) = _zip_rank_point(theta, y, design, sources, p, logfactorials;
                                   lift, kernel_factors, family, trials=flat_trials, observed)
    if observed === nothing
        initial = _laplace_rank_start(Y, design, sources)
        beta0, logit0, _, logsize0 = _zi_twin_warmstart(family, Y, N, 0)
        initial[1:p] .= beta0
        append!(initial, logit0)
        zinb2 && append!(initial, logsize0)
    else
        initial = _laplace_rank_start(Y, design, sources; observed=(; y, trials=nothing))
        # Compute the warm start separately for each measured trait row.
        logit0 = zeros(p)
        logsize0 = zeros(p)
        for trait in 1:p
            rows = observed.traits .== trait
            counts = reshape(y[rows], 1, :)
            denominators = zib ? reshape(flat_trials[rows], 1, :) : nothing
            beta, logit, _, logsize = _zi_twin_warmstart(family, counts, denominators, 0)
            initial[trait] = only(beta)
            logit0[trait] = only(logit)
            logsize0[trait] = only(logsize)
        end
        append!(initial, logit0)
        zinb2 && append!(initial, logsize0)
    end
    if loading !== nothing
        initial[p .+ (1:p)] .= loading
    end
    start_point = point(initial)
    start_point.message === nothing || throw(ArgumentError(start_point.message))

    default = Optim.LBFGS(linesearch=Optim.LineSearches.BackTracking())
    method = _optimizer_method(optimizer, default; route="structured $label rank")
    controls = Optim.Options(; g_tol, iterations)
    diagnostics = NamedTuple[]
    function attempt(method, start, start_kind)
        last_failure[] = nothing
        engine = string(nameof(typeof(method)))
        try
            result = if iteration_limit === nothing
                Optim.optimize(Optim.only_fg!(fg!), start, method, controls)
            else
                iteration_limit[] > 0 || error("count restart iteration budget exhausted")
                cap = iteration_limit[]
                iteration_limit[] = 0
                candidate = Optim.optimize(Optim.only_fg!(fg!), start, method, Optim.Options(; g_tol, iterations=cap))
                iteration_limit[] = cap - Optim.iterations(candidate)
                candidate
            end
            theta = Optim.minimizer(result)
            gradient = similar(theta)
            value = fg!(true, gradient, theta)
            endpoint = point(theta)
            residual = norm(gradient, Inf)
            converged = Optim.converged(result) && isfinite(value) && isfinite(residual) && residual <= g_tol
            message = endpoint.message
            if message === nothing && endpoint.minimum < _ZIP_RANK_FIT_FLOOR
                message = "$label prior-standardized conditional precision is below the 0.11 fit threshold"
            end
            block_logmasses = zib && message === nothing ? _zib_rank_block_logmasses(endpoint, blocks) : Float64[]
            if zib && message === nothing
                message = _zib_rank_block_diagnostic(block_logmasses)
            end
            eligible = converged && message === nothing
            termination = isdefined(Optim, :termination_code) ? string(Optim.termination_code(result)) : "unavailable"
            push!(diagnostics, (; start_kind, optimizer=engine, termination, iterations=Optim.iterations(result),
                                 loglik=-value, gradient=residual, accepted=eligible, message,
                                 endpoint.minimum, endpoint.mode_gradient, last_failure=last_failure[]))
            return (; theta, value, gradient=residual, converged, eligible, endpoint, block_logmasses)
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
    best === nothing && error("$label optimizer failed: " * join(getproperty.(diagnostics, :message), "; "))
    logit_end = zinb2 ? length(best.theta) - p : length(best.theta)
    covariance_end = logit_end - p
    covariances = _source_trait_covariances(sources, p, view(best.theta, p+1:covariance_end))
    zero_logits = best.theta[covariance_end+1:logit_end]
    fit_fields = (best.theta[1:p], zero_logits, _zip_rank_probability.(zero_logits), covariances,
        best.theta, -best.value, length(y), best.converged, best.gradient, best.endpoint.mode_gradient,
        best.endpoint.minimum, length(diagnostics), diagnostics)
    if zib
        recorded_trials = observed === nothing ? N : _zib_rank_recorded_trials(Y, observed)
        return ZIBRankSourcesFit(fit_fields..., Symbol(_zi_rname(family)), recorded_trials, best.block_logmasses)
    end
    return zinb2 ? ZINB2RankSourcesFit(fit_fields..., exp.(best.theta[logit_end+1:end])) :
        ZIPRankSourcesFit(fit_fields...)
end

function _zip_rank_diagnostic(fit, _sources; label="ZIP")
    isfinite(fit.loglik) || return "$label joint Laplace log mass must be finite"
    isempty(fit.zi) && return "$label requires one structural-zero probability per trait"
    if hasproperty(fit, :beta) && length(fit.zi) != length(fit.beta)
        return "$label requires one structural-zero probability per trait"
    end
    all(z -> isfinite(z) && 0 < z < 1, fit.zi) ||
        return "$label structural-zero probabilities must be finite and interior"
    # Lightweight diagnostic points may omit logits. Fitted models always store them.
    if hasproperty(fit, :logit_zi)
        length(fit.logit_zi) == length(fit.zi) && all(isfinite, fit.logit_zi) &&
            all(i -> isapprox(fit.zi[i], _zip_rank_probability(fit.logit_zi[i]);
                              rtol=sqrt(eps(Float64))), eachindex(fit.zi)) ||
            return "$label structural-zero probabilities must match the fitted logits"
    end
    isfinite(fit.mode_gradient) && fit.mode_gradient <= 1e-10 ||
        return "$label conditional mode did not reach stationarity"
    isfinite(fit.minimum) && fit.minimum >= _ZIP_RANK_FIT_FLOOR ||
        return "$label prior-standardized conditional precision is below the 0.11 fit threshold"
    fit.loglik <= 0 || return "$label joint Laplace log mass is positive"
    return nothing
end

function _zinb2_rank_diagnostic(fit, sources)
    length(fit.sizes) == length(fit.beta) && all(_zinb2_rank_size_ok, fit.sizes) ||
        return _ZINB2_RANK_SIZE_MESSAGE
    # The final p coordinates are the per-trait log sizes.
    if hasproperty(fit, :parameters)
        offset = length(fit.parameters) - length(fit.sizes)
        offset >= 0 && all(i -> isapprox(fit.sizes[i], exp(fit.parameters[offset+i]);
                                        rtol=sqrt(eps(Float64))), eachindex(fit.sizes)) ||
            return "ZINB2 sizes must match the fitted log sizes"
    end
    return _zip_rank_diagnostic(fit, sources; label="ZINB2")
end

function _zib_rank_diagnostic(fit, sources)
    diagnostic = _zip_rank_diagnostic(fit, sources; label="ZIB")
    diagnostic === nothing || return diagnostic
    return _zib_rank_block_diagnostic(fit.block_logmasses)
end

function _zip_rank_nparams(family::_ZIRankFamily, sources, p)
    count_parameters = family isa ZiNbinom2 ? 3p : 2p
    return count_parameters + sum(s -> _source_nparams(s, p), sources)
end

function _zip_rank_cv_point(Y, sources, theta; family::_ZIRankFamily=ZiPoisson(), trials=nothing, mask=nothing)
    p, n = size(Y)
    label = _zip_rank_name(family)
    length(theta) == _zip_rank_nparams(family, sources, p) ||
        return _zip_rank_failure("$label predictive parameters do not match the covariance source configuration")
    projected = [s.projection * s.covariance * s.projection' for s in sources]
    _, lift = _rank_source_span(sources, projected, p)
    kernel_factors = _rank_kernel_factors(sources, lift, p)
    design = _trait_mean_design(p, n)
    observed = mask === nothing ? nothing : _zip_rank_observed(Y, mask;
                                                               family, trials, require_both_outcomes=false)
    if observed !== nothing
        design = design[observed.cells, :]
        lift === nothing || (lift = lift[observed.cells, :])
    end
    y = observed === nothing ? vec(Float64.(Y)) : observed.y
    zib = family isa ZiBinomial
    flat_trials = observed === nothing ? (zib ? vec(_zib_rank_trials(Y, trials)) : nothing) : observed.trials
    normalizers = _zi_rank_normalizers(y, flat_trials)
    point = _zip_rank_point(theta, y, design, sources, p, normalizers;
                            lift, kernel_factors, family, trials=flat_trials, observed)
    if zib && point.message === nothing
        blocks = _zib_rank_independent_blocks(sources, p; observed)
        block_logmasses = _zib_rank_block_logmasses(point, blocks)
        diagnostic = _zib_rank_block_diagnostic(block_logmasses)
        diagnostic === nothing ||
            return _zip_rank_failure(diagnostic; point.minimum, point.mode_gradient, point.raw_value)
        return (; point..., block_logmasses)
    end
    return point
end

function _structured_zip_cv_point(Y, training, sources, fit_candidate;
                                  family::_ZIRankFamily=ZiPoisson(), trials=nothing, mask=nothing)
    p = size(Y, 1)
    label = _zip_rank_name(family)
    zib = family isa ZiBinomial
    training_data = Y[:, training]
    training_sources = _structured_training_sources(sources, training)
    training_mask = mask === nothing ? nothing : mask[:, training]
    training_trials = if zib
        subset = trials isa AbstractMatrix ? trials[:, training] : trials
        training_mask === nothing ? _zip_rank_validate(training_data; family, trials=subset) : subset
    else
        nothing
    end
    observations = training_mask === nothing ? length(training_data) : count(training_mask)
    fit = if training_mask !== nothing
        observations < count(mask) || error("$label fold has no observed held responses")
        fit_candidate(training_data, training_sources, training_trials, training_mask)
    elseif zib
        fit_candidate(training_data, training_sources, training_trials)
    else
        fit_candidate(training_data, training_sources)
    end
    fit.converged || error("$label training fit did not converge: gradient $(fit.gradient_norm)")
    nobs(fit) == observations || error("$label training fit returned the wrong observation count")
    dof(fit) == _zip_rank_nparams(family, training_sources, p) ||
        error("$label training fit returned the wrong parameter count")
    if zib
        recorded_trials = if training_mask === nothing
            training_trials
        else
            observed = _zip_rank_observed(training_data, training_mask; family, trials=training_trials)
            _zib_rank_recorded_trials(training_data, observed)
        end
        isequal(fit.trials, recorded_trials) || error("ZIB training fit returned different trial counts")
    end
    diagnostic = zib ? _zib_rank_diagnostic(fit, training_sources) :
        family isa ZiNbinom2 ? _zinb2_rank_diagnostic(fit, training_sources) :
        _zip_rank_diagnostic(fit, training_sources)
    diagnostic === nothing || error(diagnostic)

    train = _zip_rank_cv_point(training_data, training_sources, fit.parameters;
                               family, trials=training_trials, mask=training_mask)
    train.message === nothing || error("$label training Laplace likelihood failed: $(train.message)")
    train.minimum >= _ZIP_RANK_FIT_FLOOR ||
        error("$label training precision is below the 0.11 fit threshold")
    isapprox(train.value, loglikelihood(fit); atol=1e-7, rtol=0) ||
        error("$label training fit and joint predictive model have different likelihoods")
    joint = _zip_rank_cv_point(Y, sources, fit.parameters; family, trials, mask)
    joint.message === nothing || error("joint $label Laplace likelihood failed: $(joint.message)")
    score = joint.value - train.value
    isfinite(score) && score <= 0 ||
        error("$label held log probability must be finite and nonpositive; got $score")
    return (; fit, train, joint, held_score=score)
end

_structured_zip_cv_score(args...; kwargs...) = _structured_zip_cv_point(args...; kwargs...).held_score
