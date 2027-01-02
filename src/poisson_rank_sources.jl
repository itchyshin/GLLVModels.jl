import SpecialFunctions: polygamma

include("structured_binomial_rank.jl")

# Dense Laplace reference fit for complete data with fixed source kernels.
struct LaplaceRankSourcesFit <: StatsAPI.StatisticalModel
    beta::Vector{Float64}
    trait_covariances::Vector{Matrix{Float64}}
    parameters::Vector{Float64}
    loglik::Float64
    observations::Int
    converged::Bool
    gradient_norm::Float64
    optimizer_attempts::Int
    optimizer_diagnostics::Vector{NamedTuple}
    sizes::Vector{Float64}
    shapes::Vector{Float64}
    precisions::Vector{Float64}
    nb1_dispersion::Vector{Float64}
    gaussian_sd::Union{Nothing,Float64}
    scales::Vector{Float64}
    dfs::Vector{Float64}
end

LaplaceRankSourcesFit(beta, covariances, parameters, loglik, observations, converged,
                      gradient, attempts, diagnostics, sizes, shapes, precisions, nb1_dispersion,
                      gaussian_sd, scales) =
    LaplaceRankSourcesFit(beta, covariances, parameters, loglik, observations, converged,
                          gradient, attempts, diagnostics, sizes, shapes, precisions, nb1_dispersion,
                          gaussian_sd, scales, Float64[])

LaplaceRankSourcesFit(beta, covariances, parameters, loglik, observations, converged,
                      gradient, attempts, diagnostics, sizes, shapes, precisions, nb1_dispersion,
                      gaussian_sd) =
    LaplaceRankSourcesFit(beta, covariances, parameters, loglik, observations, converged,
                          gradient, attempts, diagnostics, sizes, shapes, precisions, nb1_dispersion,
                          gaussian_sd, Float64[])

LaplaceRankSourcesFit(beta, covariances, parameters, loglik, observations, converged,
                      gradient, attempts, diagnostics, sizes, shapes, precisions, nb1_dispersion) =
    LaplaceRankSourcesFit(beta, covariances, parameters, loglik, observations, converged,
                          gradient, attempts, diagnostics, sizes, shapes, precisions, nb1_dispersion, nothing)

LaplaceRankSourcesFit(beta, covariances, parameters, loglik, observations, converged,
                      gradient, attempts, diagnostics, sizes, shapes, precisions) =
    LaplaceRankSourcesFit(beta, covariances, parameters, loglik, observations, converged,
                          gradient, attempts, diagnostics, sizes, shapes, precisions, Float64[])

LaplaceRankSourcesFit(beta, covariances, parameters, loglik, observations, converged,
                      gradient, attempts, diagnostics, sizes, shapes) =
    LaplaceRankSourcesFit(beta, covariances, parameters, loglik, observations, converged,
                          gradient, attempts, diagnostics, sizes, shapes, Float64[])

coef(fit::LaplaceRankSourcesFit) = fit.beta
loglikelihood(fit::LaplaceRankSourcesFit) = fit.loglik
nobs(fit::LaplaceRankSourcesFit) = fit.observations
dof(fit::LaplaceRankSourcesFit) = length(fit.parameters)

struct _MixedRankResponse
    gaussian::BitVector
    exponential::BitVector
    bernoulli::BitVector
    gamma::BitVector
    nb2::BitVector
    dispersion_start::Vector{Float64}
end
_MixedRankResponse(gaussian::BitVector, exponential::BitVector, bernoulli::BitVector) =
    _MixedRankResponse(gaussian, exponential, bernoulli, falses(length(gaussian)), falses(length(gaussian)), Float64[])
_MixedRankResponse(gaussian::BitVector) = _MixedRankResponse(gaussian, falses(length(gaussian)))
_MixedRankResponse(gaussian::BitVector, exponential::BitVector) =
    _MixedRankResponse(gaussian, exponential, falses(length(gaussian)))

const _DispersedRankFamily = Union{NegativeBinomial,TruncatedNegBin2,NB1,Gamma,Beta,BetaBinom,StudentTFamily,_MixedRankResponse}
const _LaplaceRankFamily = Union{Poisson,CensoredPoisson,TruncatedPoisson,Binomial,Exponential,_DispersedRankFamily}

_rank_dispersion_count(family, p) = 0
_rank_dispersion_count(::_DispersedRankFamily, p) = p
_rank_dispersion_count(family::_MixedRankResponse, p) = Int(any(family.gaussian)) + length(family.dispersion_start)
_rank_dispersion_count(family::StudentTFamily, p) = family.ν === nothing ? 2p : p

const _STUDENT_RANK_DF_LIMIT = 1000.0
_student_rank_dfs(log_df_minus_one) = 1 .+ exp.(log_df_minus_one)
_student_rank_large_dfs(dfs) = findall(>=(_STUDENT_RANK_DF_LIMIT), dfs)

_rank_initial_dispersion(family::Union{NegativeBinomial,TruncatedNegBin2}) = family.r
_rank_initial_dispersion(::NB1) = 1.0
_rank_initial_dispersion(family::Union{Gamma,Beta}) = Float64(family.α)
_rank_initial_dispersion(family::BetaBinom) = family.φ
_rank_initial_dispersion(family::StudentTFamily) = Float64(family.σ)

_rank_family_link(::Union{Poisson,TruncatedPoisson,CensoredPoisson}) = LogLink()
_rank_family_link(::Binomial) = LogitLink()

function _rank_conditional_terms(::Poisson, y, trials, mean)
    return (; score=y - mean, weight=mean, dweight=mean)
end

function _truncpois_weight_slope(rate, excess, weight)
    if rate < 1e-3
        rate2 = rate^2
        return rate / 2 + rate2 * (1/3 - rate2/45)
    end
    m = 1 + excess
    zero_term = m * exp(-rate)
    return weight * (1 - 2 * zero_term) + rate * (m * zero_term)
end

function _rank_conditional_terms(::TruncatedPoisson, y, trials, rate)
    moments = _truncpois_excess_variance.(rate)
    excess, weight = first.(moments), last.(moments)
    return (; score=(y .- 1) .- excess, weight,
             dweight=_truncpois_weight_slope.(rate, excess, weight))
end

function _censored_rank_cell_terms(y, limit, rate)
    iszero(limit) && return (; score=y - rate, weight=rate, dweight=rate)
    score = _censored_poisson_G(rate, Int(limit))
    excess = score + rate - limit
    # Match the curvature used by the native censored-Poisson likelihood.
    # The exact weight is nonnegative. The native clamp can bind after
    # subtractive rounding in the far tail.
    weight = max(score * excess, zero(rate))
    dweight = weight > 0 ? score * rate - weight * (score + excess) : zero(rate)
    return (; score, weight, dweight)
end

function _rank_conditional_terms(::CensoredPoisson, y, limits, rate)
    cells = _censored_rank_cell_terms.(y, limits, rate)
    return (; score=getproperty.(cells, :score), weight=getproperty.(cells, :weight),
             dweight=getproperty.(cells, :dweight))
end

function _rank_conditional_terms(::Binomial, y, trials, mean)
    weight = trials .* mean .* (1 .- mean)
    return (; score=y - trials .* mean, weight, dweight=weight .* (1 .- 2 .* mean))
end

function _rank_covariance_loading(covariance, allow_roundoff_psd)
    factor = cholesky(Symmetric(covariance); check=false)
    isposdef(factor) && return Matrix(factor.L)
    allow_roundoff_psd || return nothing
    # Source covariances are Gram matrices. At a variance boundary, their
    # dense sum can have a small negative computed eigenvalue from rounding.
    # Keep the limiting latent model without adding observation variance.
    spectrum = eigen(Symmetric(covariance))
    tolerance = length(spectrum.values) * eps(Float64) * maximum(abs, spectrum.values)
    minimum(spectrum.values) >= -tolerance || return nothing
    return spectrum.vectors * Diagonal(sqrt.(max.(spectrum.values, 0.0)))
end

function _laplace_rank_mode_value(family, y, trials, design, covariance, beta;
                                  allow_roundoff_psd=false)
    all(isfinite, covariance) && all(isfinite, beta) || return nothing
    loading = _rank_covariance_loading(covariance, allow_roundoff_psd)
    loading === nothing && return nothing
    intercept = design * beta
    link = _rank_family_link(family)
    mode = _laplace_mode(family, y, trials, loading, intercept, link; tol=1e-10)
    eta = intercept + loading * mode
    all(x -> isfinite(x) && _clamp_eta(x) == x, eta) || return nothing
    mean = linkinv.(Ref(link), eta)
    all(x -> _clamp_mu(family, x) == x, mean) || return nothing
    terms = _rank_conditional_terms(family, y, trials, mean)
    norm(loading' * terms.score - mode, Inf) <= 1e-6 || return nothing
    value = laplace_loglik_site(family, y, trials, loading, intercept, link;
                                z_precomputed=mode)
    return (; value, eta, terms...)
end

function _laplace_rank_point(y, trials, design, covariance, beta; family=Poisson(),
                              allow_roundoff_psd=false)
    result = _laplace_rank_mode_value(family, y, trials, design, covariance, beta; allow_roundoff_psd)
    return result === nothing ? -Inf : result.value
end

function _nb2_observed_rank_mode(y, sizes, loading, intercept)
    z = zeros(size(loading, 2))
    counts = Int.(y)
    function log_joint(candidate)
        eta = intercept + loading * candidate
        all(x -> isfinite(x) && _clamp_eta(x) == x, eta) || return -Inf
        rate = exp.(eta)
        all(>=(1e-12), rate) || return -Inf
        return sum(_nb2_logpdf_mean.(rate, sizes, counts)) - dot(candidate, candidate) / 2
    end
    for _ in 1:100
        current = log_joint(z)
        isfinite(current) || return nothing
        rate = exp.(intercept + loading * z)
        score = (y - rate) ./ (1 .+ rate ./ sizes)
        gradient = loading' * score - z
        norm(gradient, Inf) <= 1e-10 && return z
        weight = _nb2_observed_weight.(rate, sizes, y)
        curvature = cholesky(Symmetric(I + loading' * (weight .* loading)); check=false)
        isposdef(curvature) || return nothing
        direction = curvature \ gradient
        slack = 8eps(Float64) * (1 + abs(current))
        powers = 0:24
        next = findfirst(powers) do power
            trial = z + exp2(-power) * direction
            return log_joint(trial) >= current - slack
        end
        next === nothing && return nothing
        z += exp2(-powers[next]) * direction
    end
    return nothing
end

function _nb2_rank_mode_value(y, trials, design, covariance, beta, log_sizes, lift;
                             predictive=false, traits=nothing)
    all(isfinite, covariance) && all(isfinite, beta) || return nothing
    trait_sizes = exp.(log_sizes)
    sizes = traits === nothing ? repeat(trait_sizes; outer=length(y) ÷ length(trait_sizes)) :
        trait_sizes[traits]
    all(size -> isfinite(size) && size > 0, sizes) || return nothing
    factor = if predictive
        _rank_covariance_loading(covariance, true)
    else
        ordinary = cholesky(Symmetric(covariance); check=false)
        isposdef(ordinary) || return nothing
        ordinary.L
    end
    factor === nothing && return nothing
    loading = lift === nothing ? Matrix(factor) : lift * factor
    intercept = design * beta
    families = [NegativeBinomial(size, 0.5) for size in sizes]
    links = fill(LogLink(), length(y))
    mode = if predictive
        _nb2_observed_rank_mode(y, sizes, loading, intercept)
    else
        first(_mixed_laplace_mode(families, links, y, trials, loading, intercept;
                                  tol=1e-10, maxiter=300))
    end
    mode === nothing && return nothing
    eta = intercept + loading * mode
    all(x -> isfinite(x) && _clamp_eta(x) == x, eta) || return nothing
    mean = exp.(eta)
    all(>=(1e-12), mean) || return nothing
    ratio = mean ./ sizes
    score = (y - mean) ./ (1 .+ ratio)
    norm(loading' * score - mode, Inf) <= 1e-6 || return nothing
    weight = _nb2_observed_weight.(mean, sizes, y)
    weighted_loading = weight .* loading
    curvature = cholesky(Symmetric(I + loading' * weighted_loading); check=false)
    isposdef(curvature) || return nothing
    value = sum(_nb2_logpdf_mean.(mean, sizes, Int.(y))) -
            (dot(mode, mode) + logdet(curvature)) / 2
    isfinite(value) || return nothing
    return (; value, score, weight, loading, weighted_loading, curvature, sizes, mean, families)
end

_dispersed_rank_mode_value(::NegativeBinomial, y, trials, design, covariance, beta, log_sizes, lift) =
    _nb2_rank_mode_value(y, trials, design, covariance, beta, log_sizes, lift)

function _dispersed_rank_mode_value(::TruncatedNegBin2, y, trials, design, covariance, beta, log_sizes, lift)
    all(isfinite, covariance) || return nothing
    factor = _rank_covariance_loading(covariance, false)
    factor === nothing && return nothing
    loading = lift === nothing ? factor : lift * factor
    return _truncnb2_rank_loading_value(y, trials, loading, design * beta, log_sizes)
end

function _truncnb2_rank_loading_value(y, trials, loading, intercept, log_sizes; traits=nothing)
    all(isfinite, intercept) || return nothing
    trait_sizes = exp.(log_sizes)
    all(size -> isfinite(size) && size > 0, trait_sizes) || return nothing
    sizes = traits === nothing ? repeat(trait_sizes; outer=length(y) ÷ length(log_sizes)) : trait_sizes[traits]
    families = TruncatedNegBin2.(sizes)
    link = LogLink()
    mode, _ = _mixed_laplace_mode(families, fill(link, length(y)), y, trials, loading, intercept;
                                   tol=1e-10, maxiter=300)
    eta = intercept + loading * mode
    all(x -> isfinite(x) && _clamp_eta(x) == x, eta) || return nothing
    mean = exp.(eta)
    all(>=(1e-12), mean) || return nothing
    score = _glm_score.(families, mean, trials, mean, y)
    norm(loading' * score - mode, Inf) <= 1e-6 || return nothing
    weight = _truncnb2_observed_weight.(families, mean, y, Ref(link))
    all(isfinite, weight) || return nothing
    weighted_loading = weight .* loading
    conditional_precision = Symmetric(I + loading' * weighted_loading)
    # The native truncated NB2 fitter excludes a nearly singular Laplace
    # posterior. Apply its bound in the structured latent coordinates.
    isposdef(Symmetric(conditional_precision - TRUNCNB2_LAPLACE_EIGMIN_FLOOR * I)) ||
        return nothing
    curvature = cholesky(conditional_precision)
    value = sum(_glm_logpdf.(families, mean, trials, y)) -
            (dot(mode, mode) + logdet(curvature)) / 2
    isfinite(value) || return nothing
    return (; value, score, weight, loading, weighted_loading, curvature, sizes, mean, families)
end

function _dispersed_rank_mode_value(family::StudentTFamily, y, trials, design, covariance,
                                    beta, log_scales, lift)
    all(isfinite, covariance) && all(isfinite, beta) || return nothing
    factor = _rank_covariance_loading(covariance, true)
    factor === nothing && return nothing
    loading = lift === nothing ? factor : lift * factor
    return _student_rank_loading_value(family, y, trials, loading, y - design * beta, log_scales)
end

# A small set of fixed-parameter trials can disprove the retained mode.
# Challenge one standardized outlier of each sign without refitting the model.
function _student_rank_check_predictive_mode(log_joint, mode, joint, residuals, scales, a, loading)
    anchors = zeros(Int, 2)
    magnitudes = zeros(2)
    for i in eachindex(residuals)
        residual = residuals[i]
        abs(residual) > sqrt(a[i]) || continue
        sign_index = residual < 0 ? 1 : 2
        standardized = abs(residual) / scales[i]
        if standardized > magnitudes[sign_index] && any(!iszero, view(loading, i, :))
            anchors[sign_index] = i
            magnitudes[sign_index] = standardized
        end
    end
    tolerance = 64eps(Float64) * max(1.0, abs(joint))
    for i in anchors
        iszero(i) && continue
        row = view(loading, i, :)
        row_norm = norm(row)
        direction = (residuals[i] / row_norm) .* (row ./ row_norm)
        for fraction in (1.0, 0.5)
            proposed = log_joint(mode + fraction .* direction)
            if isfinite(proposed) && proposed > joint + tolerance
                error("Student-t predictive conditional mode check found a higher log joint at a trial anchored on cell $i")
            end
        end
    end
    return nothing
end

function _student_rank_loading_value(family, y, trials, loading, centered, dispersion;
                                     check_predictive_mode=false, traits=nothing)
    all(isfinite, centered) || return nothing
    estimated_df = family.ν === nothing
    p = estimated_df ? length(dispersion) ÷ 2 : length(dispersion)
    traits = traits === nothing ? repeat(1:p; outer=length(y) ÷ p) : traits
    scales = exp.(view(dispersion, 1:p))[traits]
    df_offsets = estimated_df ? exp.(view(dispersion, p+1:length(dispersion))) : nothing
    ν = if estimated_df
        trait_df = 1 .+ df_offsets
        all(df -> isfinite(df) && df > 1, trait_df) || return nothing
        trait_df[traits]
    else
        Float64(family.ν)
    end
    a = ν .* scales.^2
    all(x -> isfinite(x) && x > 0, a) || return nothing
    families = StudentTFamily.(ν, scales)
    ν_plus_one = ν .+ 1
    fisher = ν_plus_one ./ ((ν .+ 3) .* scales.^2)
    fisher_factor = cholesky(Symmetric(I + loading' * (fisher .* loading)); check=false)
    isposdef(fisher_factor) || return nothing

    log_joint(mode, residual) = sum(_glm_logpdf.(families, 0.0, trials, residual)) - dot(mode, mode) / 2
    function point(mode)
        residual = centered - loading * mode
        denominator = a + residual.^2
        score = ν_plus_one .* residual ./ denominator
        weight = ν_plus_one .* (a .- residual.^2) ./ denominator.^2
        gradient = loading' * score - mode
        joint = log_joint(mode, residual)
        return (; residual, denominator, score, weight, gradient, joint)
    end

    mode = zeros(size(loading, 2))
    at = point(mode)
    for _ in 1:160
        isfinite(at.joint) && all(isfinite, at.gradient) && all(isfinite, at.weight) || return nothing
        weighted_loading = at.weight .* loading
        precision = Symmetric(I + loading' * weighted_loading)
        curvature = cholesky(precision; check=false)
        pd = isposdef(curvature)
        step = (pd ? curvature : fisher_factor) \ at.gradient
        if pd && norm(at.gradient, Inf) <= 1e-12
            # Near a flat conditional mode the Laplace determinant and its
            # gradient can diverge even when the mode score is small.
            resolution = sqrt(eps(Float64)) * max(1.0, opnorm(precision, Inf))
            isposdef(Symmetric(precision - resolution * I)) || return nothing
            refined = point(mode + step)
            second = cholesky(Symmetric(I + loading' * (refined.weight .* loading)); check=false)
            isposdef(second) || return nothing
            logdet_change = abs(logdet(second) - logdet(curvature))
            logdet_change <= 1e-7 || return nothing
            if check_predictive_mode
                trial_joint(z) = log_joint(z, centered - loading * z)
                _student_rank_check_predictive_mode(trial_joint, mode, at.joint, at.residual, scales, a, loading)
            end
            value = at.joint - logdet(curvature) / 2
            return (; value, at.score, at.weight, loading, weighted_loading, curvature, precision,
                     at.residual, at.denominator, a, ν, df_offsets, traits,
                     mode_gradient=norm(at.gradient, Inf), logdet_change)
        end

        old_gradient = norm(at.gradient, Inf)
        resolution = 4eps(Float64) * (1 + abs(at.joint))
        accepted = false
        for backtrack in 0:35
            proposed = mode + exp2(-backtrack) .* step
            trial = point(proposed)
            if trial.joint > at.joint ||
                    (trial.joint >= at.joint - resolution && norm(trial.gradient, Inf) < old_gradient)
                mode, at = proposed, trial
                accepted = true
                break
            end
        end
        accepted || return nothing
    end
    return nothing
end

function _gamma_observed_rank_mode(y, shapes, loading, intercept)
    mode = zeros(size(loading, 2))
    function log_joint(eta, candidate)
        all(x -> isfinite(x) && _clamp_eta(x) == x, eta) || return -Inf
        mean = exp.(eta)
        all(>=(1e-12), mean) || return -Inf
        return sum(_gamma_logker.(mean, shapes, y)) - dot(candidate, candidate) / 2
    end
    for _ in 1:100
        eta = intercept + loading * mode
        current = log_joint(eta, mode)
        isfinite(current) || return nothing
        ratio = y ./ exp.(eta)
        gradient = loading' * (shapes .* (ratio .- 1)) - mode
        maximum(abs, gradient) <= 1e-10 && return mode
        weight = shapes .* ratio
        curvature = cholesky(Symmetric(I + loading' * (weight .* loading)); check=false)
        isposdef(curvature) || return nothing
        direction = curvature \ gradient
        norm(direction, Inf) <= 8eps(Float64) * (1 + norm(mode, Inf)) &&
            norm(gradient, Inf) <= 1e-6 && return mode
        eta_direction = loading * direction
        slack = 8eps(Float64) * (1 + abs(current))
        powers = 0:24
        accepted = findfirst(powers) do power
            scale = exp2(-power)
            return log_joint(eta + scale * eta_direction, mode + scale * direction) >= current - slack
        end
        accepted === nothing && return nothing
        mode += exp2(-powers[accepted]) * direction
    end
    return nothing
end

function _dispersed_rank_mode_value(::Gamma, y, trials, design, covariance, beta, log_shapes, lift;
                                    allow_roundoff_psd=false, traits=nothing)
    trait_shapes = exp.(log_shapes)
    shapes = traits === nothing ? repeat(trait_shapes; outer=length(y) ÷ length(trait_shapes)) :
        trait_shapes[traits]
    all(shape -> isfinite(shape) && shape > 0, shapes) || return nothing
    return _gamma_rank_mode_value(y, design, covariance, beta, shapes, lift; allow_roundoff_psd)
end

function _gamma_rank_mode_value(y, design, covariance, beta, shapes, lift; allow_roundoff_psd=false)
    all(isfinite, covariance) && all(isfinite, beta) || return nothing
    factor = cholesky(Symmetric(covariance); check=false)
    basis = if isposdef(factor)
        factor.L
    else
        allow_roundoff_psd || return nothing
        rounded = _rank_covariance_loading(covariance, true)
        rounded === nothing && return nothing
        rounded
    end
    loading = lift === nothing ? Matrix(basis) : lift * basis
    intercept = design * beta
    mode = _gamma_observed_rank_mode(y, shapes, loading, intercept)
    mode === nothing && return nothing
    eta = intercept + loading * mode
    all(x -> isfinite(x) && _clamp_eta(x) == x, eta) || return nothing
    mean = exp.(eta)
    all(>=(1e-12), mean) || return nothing
    score = shapes .* ((y .- mean) ./ mean)
    norm(loading' * score - mode, Inf) <= 1e-6 || return nothing
    weight = shapes .* y ./ mean
    all(isfinite, weight) || return nothing
    weighted_loading = weight .* loading
    curvature = cholesky(Symmetric(I + loading' * weighted_loading); check=false)
    isposdef(curvature) || return nothing
    value = sum(_gamma_logker.(mean, shapes, y)) -
            (dot(mode, mode) + logdet(curvature)) / 2
    isfinite(value) || return nothing
    return (; value, score, weight, loading, weighted_loading, curvature, shapes, mean)
end

# The normalized log-link Exponential is Gamma at shape one. Its
# observed Hessian has the same mean derivative and no shape coordinate.
_exponential_rank_mode_value(y, design, covariance, beta, lift; allow_roundoff_psd=false) =
    _gamma_rank_mode_value(y, design, covariance, beta, 1.0, lift; allow_roundoff_psd)

function _dispersed_rank_mode_value(family::Beta, y, trials, design, covariance, beta, log_precisions, lift;
                                    allow_roundoff_psd=false, traits=nothing)
    all(isfinite, covariance) && all(isfinite, beta) || return nothing
    precisions = traits === nothing ? repeat(exp.(log_precisions); outer=length(y) ÷ length(log_precisions)) :
                 exp.(log_precisions[traits])
    all(precision -> isfinite(precision) && precision > 0, precisions) || return nothing
    factor = cholesky(Symmetric(covariance); check=false)
    basis = if isposdef(factor)
        factor.L
    else
        allow_roundoff_psd || return nothing
        rounded = _rank_covariance_loading(covariance, true)
        rounded === nothing && return nothing
        rounded
    end
    loading = lift === nothing ? Matrix(basis) : lift * basis
    intercept = design * beta
    families = [Beta(precision, 1.0) for precision in precisions]
    link = LogitLink()
    links = fill(link, length(y))
    mode, _ = _mixed_laplace_mode(families, links, y, trials, loading, intercept;
                                   tol=1e-10, maxiter=300)
    eta = intercept + loading * mode
    all(x -> isfinite(x) && _clamp_eta(x) == x, eta) || return nothing
    mean = linkinv.(Ref(link), eta)
    all(x -> _clamp_mu(family, x) == x, mean) || return nothing
    u = mean .* (1 .- mean)
    v = u .* (1 .- 2 .* mean)
    a = mean .* precisions
    b = (1 .- mean) .* precisions
    all(>(0), a) && all(>(0), b) || return nothing
    difference = log.(y) .- log1p.(-y) .- (digamma.(a) .- digamma.(b))
    tri_a = trigamma.(a)
    tri_b = trigamma.(b)
    scaled_u = precisions .* u
    scaled_v = precisions .* v
    score = scaled_u .* difference
    norm(loading' * score - mode, Inf) <= 1e-6 || return nothing
    weight = scaled_u.^2 .* (tri_a .+ tri_b) .- scaled_v .* difference
    all(isfinite, weight) || return nothing
    # Individual observed weights may be negative. The joint Hessian at
    # the mode must be positive definite for the Laplace log determinant.
    weighted_loading = weight .* loading
    curvature = cholesky(Symmetric(I + loading' * weighted_loading); check=false)
    isposdef(curvature) || return nothing
    value = sum(_beta_logker.(mean, precisions, y)) -
            (dot(mode, mode) + logdet(curvature)) / 2
    isfinite(value) || return nothing
    return (; value, score, weight, loading, weighted_loading, curvature, mean, precisions,
             a, b, tri_a, tri_b, u, difference, scaled_u, scaled_v)
end

function _rank_rising_harmonics(shape, count)
    if count <= 32
        first = second = third = 0.0
        for j in 0:(Int(count)-1)
            inverse = inv(shape + j)
            first += inverse
            second += inverse^2
            third += inverse^3
        end
        return first, second, third
    end
    endpoint = shape + count
    return digamma(endpoint) - digamma(shape),
           trigamma(shape) - trigamma(endpoint),
           (polygamma(2, endpoint) - polygamma(2, shape)) / 2
end

function _dispersed_rank_mode_value(::BetaBinom, y, trials, design, covariance, beta,
                                    log_precisions, lift; allow_roundoff_psd=false, traits=nothing)
    all(isfinite, covariance) && all(isfinite, beta) || return nothing
    trait_precisions = exp.(log_precisions)
    precisions = traits === nothing ? repeat(trait_precisions; outer=length(y) ÷ length(trait_precisions)) :
                 trait_precisions[traits]
    all(x -> isfinite(x) && x > 0, precisions) || return nothing
    factor = cholesky(Symmetric(covariance); check=false)
    basis = if isposdef(factor)
        factor.L
    else
        allow_roundoff_psd || return nothing
        rounded = _rank_covariance_loading(covariance, true)
        rounded === nothing && return nothing
        rounded
    end
    loading = lift === nothing ? Matrix(basis) : lift * basis
    intercept = design * beta
    mode, converged = _beta_binomial_mode_search(y, trials, loading, intercept, precisions;
                                               tol=1e-10, maxiter=300)
    converged || return nothing
    eta = intercept + loading * mode
    mean = linkinv.(Ref(LogitLink()), eta)
    all(x -> _BB_MU_LO < x < _BB_MU_HI, mean) || return nothing
    a, b = precisions .* mean, precisions .* (1 .- mean)
    successes = _rank_rising_harmonics.(a, y)
    failures = _rank_rising_harmonics.(b, trials .- y)
    slope = precisions .* mean .* (1 .- mean)
    second = slope .* (1 .- 2 .* mean)
    difference = first.(successes) .- first.(failures)
    sum_second = getindex.(successes, 2) .+ getindex.(failures, 2)
    score = slope .* difference
    norm(loading' * score - mode, Inf) <= 1e-6 || return nothing
    weight = slope.^2 .* sum_second .- second .* difference
    all(isfinite, weight) || return nothing
    # The existing beta-binomial line search uses positive curvature for
    # its steps. Use the signed observed curvature for the marginal score.
    weighted_loading = weight .* loading
    curvature = cholesky(Symmetric(I + loading' * weighted_loading); check=false)
    isposdef(curvature) || return nothing
    value = sum(betabinomial_logp.(y, eta, trials, precisions)) -
            (dot(mode, mode) + logdet(curvature)) / 2
    isfinite(value) || return nothing
    return (; value, score, weight, loading, weighted_loading, curvature, mean, precisions,
             a, b, successes, failures, slope, second, difference, sum_second)
end

function _dispersed_rank_mode_value(::NB1, y, trials, design, covariance, beta, log_dispersion, lift;
                                    traits=nothing, allow_roundoff_psd=false)
    all(isfinite, covariance) && all(isfinite, beta) || return nothing
    factor = if allow_roundoff_psd
        _rank_covariance_loading(covariance, true)
    else
        ordinary = cholesky(Symmetric(covariance); check=false)
        isposdef(ordinary) || return nothing
        ordinary.L
    end
    factor === nothing && return nothing
    loading = lift === nothing ? Matrix(factor) : lift * factor
    return _nb1_rank_loading_value(y, trials, loading, design * beta, log_dispersion; traits)
end

function _nb1_rank_loading_value(y, trials, loading, intercept, log_dispersion; traits=nothing)
    all(isfinite, loading) && all(isfinite, intercept) || return nothing
    trait_dispersion = exp.(log_dispersion)
    dispersion = traits === nothing ? repeat(trait_dispersion; outer=length(y) ÷ length(trait_dispersion)) :
        trait_dispersion[traits]
    all(x -> isfinite(x) && x > 0, dispersion) || return nothing
    families = NB1.(dispersion)
    link = LogLink()
    mode, converged = _nb1_grouped_site_mode(families, y, trials, loading, intercept, link;
                                             tol=1e-10, maxiter=300)
    converged || return nothing
    eta = intercept + loading * mode
    all(x -> isfinite(x) && _clamp_eta(x) == x, eta) || return nothing
    mean = exp.(eta)
    all(>=(1e-12), mean) || return nothing
    size = mean ./ dispersion
    all(x -> isfinite(x) && x > 0, size) || return nothing
    harmonics = _rank_rising_harmonics.(size, y)
    score = size .* (first.(harmonics) .- log1p.(dispersion))
    norm(loading' * score - mode, Inf) <= 1e-6 || return nothing
    second = size.^2 .* getindex.(harmonics, 2)
    third = size.^3 .* last.(harmonics)
    weight = second .- score
    all(isfinite, weight) || return nothing
    weighted_loading = weight .* loading
    curvature = cholesky(Symmetric(I + loading' * weighted_loading); check=false)
    isposdef(curvature) || return nothing
    value = sum(_glm_logpdf.(families, mean, trials, y)) -
            (dot(mode, mode) + logdet(curvature)) / 2
    isfinite(value) || return nothing
    return (; value, score, weight, loading, weighted_loading, curvature, mean, dispersion,
             second, third)
end

_masked_dispersed_rank_point(::NegativeBinomial, y, trials, design, covariance, beta, log_sizes, lift, traits) =
    _nb2_rank_mode_value(y, trials, design, covariance, beta, log_sizes, lift; predictive=true, traits)

_masked_dispersed_rank_point(family::Union{NB1,Gamma,Beta,BetaBinom}, y, trials, design, covariance, beta, log_dispersion, lift, traits) =
    _dispersed_rank_mode_value(family, y, trials, design, covariance, beta, log_dispersion, lift;
                               allow_roundoff_psd=true, traits)

_masked_dispersed_rank_point(::Exponential, y, trials, design, covariance, beta, log_dispersion, lift, traits) =
    _exponential_rank_mode_value(y, design, covariance, beta, lift; allow_roundoff_psd=true)

_nb2_rank_weight_eta(weight, mean_fraction) = weight * (1 - 2 * mean_fraction)

function _nb2_rank_size_derivatives(y, trials, score, weight, sizes, mean, families, mean_fraction)
    score_dispersion = score .* mean_fraction
    weight_dispersion = weight .* (2 .* mean_fraction - y ./ (sizes + y))
    density_dispersion = sizes .* _glm_logpdf_dphi.(families, mean, trials, Int.(y))
    return (; score_dispersion, weight_dispersion, density_dispersion)
end

function _dispersed_rank_gradient(::NegativeBinomial, result, y, trials, lift)
    (; score, weight, sizes, mean, families) = result
    mean_fraction = mean ./ (sizes + mean)
    weight_eta = _nb2_rank_weight_eta.(weight, mean_fraction)
    (; score_dispersion, weight_dispersion, density_dispersion) =
        _nb2_rank_size_derivatives(y, trials, score, weight, sizes, mean, families, mean_fraction)
    return _dispersed_rank_sensitivities(result, lift, weight_eta, score_dispersion,
                                        weight_dispersion, density_dispersion)
end

function _truncnb2_rank_cell_derivatives(rate, size, y)
    family = TruncatedNegBin2(size)
    link = LogLink()
    weight_eta = ForwardDiff.derivative(log_rate ->
        _truncnb2_observed_weight(family, exp(log_rate), y, link), log(rate))
    log_size = log(size)
    weight_dispersion = ForwardDiff.derivative(s ->
        _truncnb2_observed_weight(TruncatedNegBin2(exp(s)), rate, y, link), log_size)
    score_dispersion = ForwardDiff.derivative(s ->
        _glm_score(TruncatedNegBin2(exp(s)), rate, 1, rate, y), log_size)
    density_dispersion = ForwardDiff.derivative(s ->
        _glm_logpdf(TruncatedNegBin2(exp(s)), rate, 1, y), log_size)
    return (; weight_eta, score_dispersion, weight_dispersion, density_dispersion)
end

function _dispersed_rank_gradient(::TruncatedNegBin2, result, y, trials, lift)
    derivatives = _truncnb2_rank_cell_derivatives.(result.mean, result.sizes, y)
    return _dispersed_rank_sensitivities(result, lift, getproperty.(derivatives, :weight_eta),
        getproperty.(derivatives, :score_dispersion), getproperty.(derivatives, :weight_dispersion),
        getproperty.(derivatives, :density_dispersion))
end

_gamma_rank_shape_score(mean, shape, y) =
    ForwardDiff.derivative(log_shape -> _gamma_logker(mean, exp(log_shape), y), log(shape))

function _dispersed_rank_gradient(::Gamma, result, y, trials, lift)
    (; score, weight, shapes, mean) = result
    density_dispersion = _gamma_rank_shape_score.(mean, shapes, y)
    return _dispersed_rank_sensitivities(result, lift, -weight, score, weight, density_dispersion)
end

_beta_rank_precision_score(mean, precision, y) =
    ForwardDiff.derivative(log_precision -> _beta_logker(mean, exp(log_precision), y), log(precision))

function _dispersed_rank_gradient(::Beta, result, y, trials, lift)
    (; score, mean, precisions, a, b, tri_a, tri_b, u, difference, scaled_u, scaled_v) = result
    w = u .* (1 .- 6 .* u)
    tri_sum = tri_a .+ tri_b
    poly_a = polygamma.(2, a)
    poly_b = polygamma.(2, b)
    weight_eta = 3 .* scaled_u .* scaled_v .* tri_sum .+
                 scaled_u.^3 .* (poly_a .- poly_b) .- precisions .* w .* difference
    difference_log_precision = b .* tri_b .- a .* tri_a
    tri_sum_log_precision = a .* poly_a .+ b .* poly_b
    score_dispersion = score .+ scaled_u .* difference_log_precision
    weight_dispersion = scaled_u.^2 .* (2 .* tri_sum .+ tri_sum_log_precision) .-
                        scaled_v .* (difference .+ difference_log_precision)
    density_dispersion = _beta_rank_precision_score.(mean, precisions, y)
    return _dispersed_rank_sensitivities(result, lift, weight_eta, score_dispersion,
                                        weight_dispersion, density_dispersion)
end

function _dispersed_rank_gradient(::BetaBinom, result, y, trials, lift)
    (; score, mean, precisions, a, b, successes, failures, slope, second, difference, sum_second) = result
    first_a, first_b = first.(successes), first.(failures)
    second_a, second_b = getindex.(successes, 2), getindex.(failures, 2)
    third_a, third_b = last.(successes), last.(failures)
    third = slope .* (1 .- 6 .* mean .+ 6 .* mean.^2)
    weight_eta = 3 .* slope .* second .* sum_second .-
                 2 .* slope.^3 .* (third_a .- third_b) .- third .* difference
    score_scale = -a .* second_a .+ b .* second_b
    second_scale = -2 .* (a .* third_a .+ b .* third_b)
    score_dispersion = score .+ slope .* score_scale
    weight_dispersion = slope.^2 .* (2 .* sum_second .+ second_scale) .-
                        second .* (difference .+ score_scale)
    total_harmonic = first.(_rank_rising_harmonics.(precisions, trials))
    density_dispersion = a .* first_a .+ b .* first_b .- precisions .* total_harmonic
    return _dispersed_rank_sensitivities(result, lift, weight_eta, score_dispersion,
                                        weight_dispersion, density_dispersion)
end

function _dispersed_rank_gradient(::NB1, result, y, trials, lift)
    (; mean, dispersion, score, weight, second, third) = result
    mean_term = mean ./ (1 .+ dispersion)
    weight_eta = -score .+ 3 .* second .- 2 .* third
    score_dispersion = weight .- mean_term
    weight_dispersion = mean_term .- weight_eta
    density_dispersion = (y .- mean) ./ (1 .+ dispersion) .- score
    return _dispersed_rank_sensitivities(result, lift, weight_eta, score_dispersion,
                                        weight_dispersion, density_dispersion)
end

function _dispersed_rank_base_sensitivities(result, lift, weight_eta)
    (; score, weight, loading, weighted_loading, curvature) = result
    posterior_diag = vec(sum(loading .* transpose(curvature \ loading'); dims=2))
    correction = 0.5 .* weight_eta .* posterior_diag
    covariance_mul(v) = loading * (loading' * v)
    vc = covariance_mul(correction)
    adjoint = correction - weight .* vc + weighted_loading * (curvature \ (weighted_loading' * vc))
    mode_adjoint = covariance_mul(adjoint)

    # Project the covariance gradient back into the source span. The mean
    # and dispersion gradients stay in the original observation coordinates.
    W = lift === nothing ? Diagonal(weight) : lift' * (weight .* lift)
    WL = lift === nothing ? weighted_loading : lift' * weighted_loading
    G = W - WL * (curvature \ WL')
    a = lift === nothing ? score : lift' * score
    b = lift === nothing ? adjoint : lift' * adjoint
    return (; mean_score=score - adjoint, covariance_score=(a*a' - G - b*a' - a*b') / 2,
             posterior_diag, mode_adjoint)
end

function _dispersed_rank_sensitivities(result, lift, weight_eta, score_dispersion,
                                      weight_dispersion, density_dispersion; df_terms=nothing)
    (; mean_score, covariance_score, posterior_diag, mode_adjoint) =
        _dispersed_rank_base_sensitivities(result, lift, weight_eta)
    log_dispersion_gradient = density_dispersion - 0.5 .* posterior_diag .* weight_dispersion -
                              mode_adjoint .* score_dispersion
    sensitivities = (; mean_score, covariance_score, log_dispersion_gradient)
    df_terms === nothing && return sensitivities
    log_df_gradient = df_terms.density - 0.5 .* posterior_diag .* df_terms.weight -
                      mode_adjoint .* df_terms.score
    return (; sensitivities..., log_df_gradient)
end

function _dispersed_rank_gradient(::StudentTFamily, result, y, trials, lift)
    (; score, weight, residual, denominator, a, ν, df_offsets, traits) = result
    residual_fraction = residual.^2 ./ denominator
    scale_fraction = a ./ denominator
    ν_plus_one = ν .+ 1
    weight_eta = 2 .* score ./ denominator .* (3 .* scale_fraction .- residual_fraction)
    score_dispersion = -2 .* scale_fraction .* score
    weight_dispersion = 2 .* ν_plus_one .* scale_fraction ./ denominator .*
                        (3 .* residual_fraction .- scale_fraction)
    density_dispersion = ν_plus_one .* residual_fraction .- 1
    df_terms = if df_offsets !== nothing
        # Differentiate the same normalizer as the density, including its
        # stable large-df expansion. Each derivative is needed once per trait.
        normalizer_derivative = ForwardDiff.derivative.(Ref(_studentt_log_normalizer), 1 .+ df_offsets)
        dν = df_offsets[traits]
        scale_ratio = scale_fraction ./ ν
        df_score = dν .* (residual ./ denominator .- scale_ratio .* score)
        df_weight = dν .* (weight ./ ν_plus_one .+
            ν_plus_one .* scale_ratio ./ denominator .* (3 .* residual_fraction .- scale_fraction))
        df_density = dν .* (normalizer_derivative[traits] .+
            (ν_plus_one .* residual_fraction ./ ν .- log1p.(residual.^2 ./ a)) ./ 2)
        (; score=df_score, weight=df_weight, density=df_density)
    end
    return _dispersed_rank_sensitivities(result, lift, weight_eta, score_dispersion,
                                        weight_dispersion, density_dispersion; df_terms)
end

function _laplace_rank_fg!(F, gradient, theta, y, trials, design, projected, sources, p;
                           family=Poisson(), lift=nothing, allow_roundoff_psd=false, nb2_predictive=false,
                           beta_predictive=false, kernel_factors=nothing, binomial_link=nothing, observed=nothing)
    q = size(design, 2)
    ndisp = _rank_dispersion_count(family, p)
    dispersed = ndisp > 0 || family isa _MixedRankResponse
    covariance_end = length(theta) - ndisp
    coordinates = view(theta, q+1:covariance_end)
    # The fit supplies NB1 factors only for complete crossed sources.
    nb1_factorized = family isa NB1 && kernel_factors !== nothing
    source_factorized = nb1_factorized || family isa Union{TruncatedNegBin2,StudentTFamily} || binomial_link !== nothing
    covariance = if !source_factorized
        trait_covariances = _source_trait_covariances(sources, p, coordinates)
        observed === nothing || lift !== nothing ? sum(kron(K, B) for (K, B) in zip(projected, trait_covariances)) :
            _masked_canonical_rank_covariance(projected, trait_covariances, observed)
    end
    beta = view(theta, 1:q)
    result = if source_factorized
        factors = kernel_factors === nothing ? _rank_kernel_factors(sources, lift, p) : kernel_factors
        loading = binomial_link === nothing ? _rank_source_loading(sources, p, coordinates, factors, lift) :
            _binomial_rank_source_loading(sources, p, coordinates, factors, lift, observed)
        dispersion = view(theta, covariance_end+1:length(theta))
        if loading === nothing
            nothing
        elseif nb1_factorized
            _nb1_rank_loading_value(y, trials, loading, design * beta, dispersion)
        elseif binomial_link !== nothing
            _binomial_rank_loading_value(y, trials, loading, design * beta, binomial_link)
        else
            traits = observed === nothing ? nothing : observed.traits
            if observed !== nothing && lift === nothing
                loading = loading[observed.cells, :]
            end
            if family isa StudentTFamily
                _student_rank_loading_value(family, y, trials, loading, y - design * beta, dispersion; traits)
            else
                _truncnb2_rank_loading_value(y, trials, loading, design * beta, dispersion; traits)
            end
        end
    elseif family isa Exponential
        _exponential_rank_mode_value(y, design, covariance, beta, lift; allow_roundoff_psd)
    elseif observed !== nothing && dispersed
        log_dispersion = view(theta, covariance_end+1:length(theta))
        _masked_dispersed_rank_point(family, y, trials, design, covariance, beta, log_dispersion, lift, observed.traits)
    elseif nb2_predictive
        log_sizes = view(theta, covariance_end+1:length(theta))
        _nb2_rank_mode_value(y, trials, design, covariance, beta, log_sizes, lift; predictive=true)
    elseif dispersed
        log_dispersion = view(theta, covariance_end+1:length(theta))
        if beta_predictive
            _dispersed_rank_mode_value(family, y, trials, design, covariance, beta, log_dispersion, lift; allow_roundoff_psd=true)
        else
            _dispersed_rank_mode_value(family, y, trials, design, covariance, beta, log_dispersion, lift)
        end
    else
        _laplace_rank_mode_value(family, y, trials, design, covariance, beta; allow_roundoff_psd)
    end
    if result === nothing
        gradient === nothing || fill!(gradient, NaN)
        return F === nothing ? nothing : Inf
    end
    if gradient !== nothing
        covariance_gradient = if binomial_link !== nothing || family isa Exponential ||
                                 (family isa _MixedRankResponse && ndisp == 0)
            weight_eta = family isa Exponential ? -result.weight : result.weight_eta
            sensitivities = _dispersed_rank_base_sensitivities(result, lift, weight_eta)
            view(gradient, 1:q) .= -(design' * sensitivities.mean_score)
            sensitivities.covariance_score
        elseif ndisp > 0
            sensitivities = _dispersed_rank_gradient(family, result, y, trials, lift)
            view(gradient, 1:q) .= -(design' * sensitivities.mean_score)
            if family isa _MixedRankResponse
                dispersion_gradient = view(gradient, covariance_end+1:length(theta))
                fill!(dispersion_gradient, 0)
                for (coordinate, cell_gradient) in zip(result.dispersion_index, sensitivities.log_dispersion_gradient)
                    iszero(coordinate) || (dispersion_gradient[coordinate] -= cell_gradient)
                end
            elseif observed !== nothing
                dispersion_gradient = view(gradient, covariance_end+1:length(theta))
                fill!(dispersion_gradient, 0)
                for (trait, cell_gradient) in zip(observed.traits, sensitivities.log_dispersion_gradient)
                    dispersion_gradient[trait] -= cell_gradient
                end
                if family isa StudentTFamily && family.ν === nothing
                    for (trait, cell_gradient) in zip(observed.traits, sensitivities.log_df_gradient)
                        dispersion_gradient[p + trait] -= cell_gradient
                    end
                end
            elseif family isa StudentTFamily && family.ν === nothing
                view(gradient, covariance_end+1:covariance_end+p) .=
                    -vec(sum(reshape(sensitivities.log_dispersion_gradient, p, :); dims=2))
                view(gradient, covariance_end+p+1:length(theta)) .=
                    -vec(sum(reshape(sensitivities.log_df_gradient, p, :); dims=2))
            else
                view(gradient, covariance_end+1:length(theta)) .=
                    -vec(sum(reshape(sensitivities.log_dispersion_gradient, ndisp, :); dims=2))
            end
            sensitivities.covariance_score
        else
            # At the mode eta = X*beta + V*a. Work through
            # I + sqrt(W)*V*sqrt(W) to avoid inverting V.
            a = result.score
            S = Diagonal(sqrt.(result.weight))
            chol = cholesky(Symmetric(I + S * covariance * S))
            G = S * (chol \ Matrix(S))
            post_diag = diag(covariance) - vec(sum((covariance * G) .* covariance; dims=2))
            correction = 0.5 .* result.dweight .* post_diag
            adjoint = correction - G * (covariance * correction)
            view(gradient, 1:q) .= -(design' * (a - adjoint))
            (a*a' - G - adjoint*a' - a*adjoint') / 2
        end
        covariance_cells = lift === nothing ? observed : nothing
        _laplace_rank_covariance_gradient!(view(gradient, q+1:covariance_end), coordinates,
                                            covariance_gradient, projected, sources, p; observed=covariance_cells)
    end
    return F === nothing ? nothing : -result.value
end

function _masked_canonical_rank_covariance(projected, trait_covariances, observed)
    (; units, traits) = observed
    return sum(K[units, units] .* B[traits, traits] for (K, B) in zip(projected, trait_covariances))
end

function _check_masked_canonical_source_diagonals(projected, sources, observed, p, label; normalized_rtol=nothing)
    function patterns(trait)
        units = observed.units[observed.traits .== trait]
        return hcat((vec(K[units, units]) for K in projected)...)
    end
    function pattern_rank(matrix)
        normalized_rtol === nothing && return rank(matrix)
        lengths = [iszero(norm(column)) ? 1.0 : norm(column) for column in eachcol(matrix)]
        return rank(matrix ./ lengths'; rtol=normalized_rtol)
    end
    if all(s -> !s.common, sources)
        for trait in 1:p
            pattern_rank(patterns(trait)) == length(sources) ||
                throw(ArgumentError("$label source diagonals are confounded on observed units for trait row $trait"))
        end
        return nothing
    end
    # A tied diagonal has one coefficient across traits. Compress each
    # trait's kernel design by QR before checking their joint column rank.
    offsets = cumsum(vcat(0, [s.common ? 1 : p for s in sources]))
    blocks = map(1:p) do trait
        R = qr(patterns(trait)).R
        block = zeros(size(R, 1), offsets[end])
        for (j, source) in enumerate(sources)
            block[:, offsets[j] + (source.common ? 1 : trait)] .= view(R, :, j)
        end
        return block
    end
    pattern_rank(vcat(blocks...)) == offsets[end] ||
        throw(ArgumentError("$label source diagonals are confounded on the observed cells"))
    return nothing
end

# On the log-SD scale a nearly zero variance can have a tiny gradient even
# when increasing that variance improves the fitted likelihood. Probe each
# diagonal at a small SD while holding all other coordinates fixed.
function _masked_canonical_boundary_start(objective, theta, value, sources, p, q)
    best = nothing
    offset = q
    release_sd = log(0.05)
    for source in sources
        offset += _source_nparams(source, p)
        (source.mode === :indep || source.unique) || continue
        width = source.common ? 1 : p
        for j in offset-width+1:offset
            theta[j] < release_sd || continue
            trial = copy(theta)
            trial[j] = release_sd
            score = objective(trial)
            if score < value - 1e-8
                best, value = trial, score
            end
        end
    end
    return best
end

function _masked_censored_stall_options(warm_attempt, g_tol, iterations)
    warm_attempt === nothing && return nothing
    warm_attempt.diagnostic.termination in ("NoObjectiveChange", "NoXChange") || return nothing
    g_tol < warm_attempt.gradient <= 1e-4 || return nothing
    # Several unchanged objective values can occur before the fresh gradient
    # reaches its cutoff. Give the line search more chances to resolve them.
    return Optim.Options(; g_tol, iterations=min(iterations, 60), successive_f_tol=8)
end

function _laplace_rank_covariance_gradient!(gradient, coordinates, covariance_gradient, projected, sources, p;
                                            observed=nothing)
    n = size(first(projected), 1)
    weights = map(projected) do K
        weight = zeros(p, p)
        if observed === nothing
            for j in 1:n, i in 1:n
                rows = (i-1)*p+1:i*p
                cols = (j-1)*p+1:j*p
                @views weight .+= K[i,j] .* covariance_gradient[rows, cols]
            end
        else
            # Contract the observed-cell covariance score in its original
            # unit/trait positions. Omitted rows and columns contribute zero.
            (; units, traits) = observed
            for j in eachindex(units), i in eachindex(units)
                weight[traits[i], traits[j]] += K[units[i], units[j]] * covariance_gradient[i,j]
            end
        end
        weight
    end
    score(coordinates) = -sum(sum(W .* C) for (W,C) in
        zip(weights, _source_trait_covariances(sources, p, coordinates)))
    gradient .= ForwardDiff.gradient(score, coordinates)
    return gradient
end

_rank_start_response(::Union{Poisson,CensoredPoisson,NegativeBinomial,NB1}, Y, N) = log.(Y .+ 0.5)
_rank_start_response(::Union{TruncatedPoisson,TruncatedNegBin2}, Y, N) = log.(Y .- 0.5)
_rank_start_response(::Union{Binomial,BetaBinom}, Y, N) = log.((Y .+ 0.5) ./ (N .- Y .+ 0.5))
_rank_start_response(::Union{Gamma,Exponential}, Y, N) = log.(Float64.(Y))
_rank_start_response(::StudentTFamily, Y, N) = Float64.(Y)
function _rank_start_response(::Beta, Y, N)
    response = Float64.(Y)
    return log.(response) .- log1p.(-response)
end

function _laplace_rank_start(Y, design, sources; family=Poisson(), N=nothing, binomial_link=nothing,
                             observed=nothing)
    p, _ = size(Y)
    response = if observed !== nothing && family isa _MixedRankResponse
        _mixed_masked_rank_start(observed)
    elseif observed !== nothing
        binomial_link === nothing ? _rank_start_response(family, observed.y, observed.trials) :
            _binomial_rank_start_eta.(observed.y, observed.trials, Ref(binomial_link))
    elseif binomial_link === nothing
        _rank_start_response(family, Y, N)
    else
        _binomial_rank_start_eta.(Y, N, Ref(binomial_link))
    end
    coordinates = collect(design \ vec(response))
    for source in sources
        if source.mode === :latent
            loading = Matrix(Diagonal(fill(0.3, p)))[:, 1:source.rank]
            append!(coordinates, pack_lambda(loading))
        end
        append!(coordinates, fill(log(0.4), source.common ? 1 : p))
    end
    ndisp = _rank_dispersion_count(family, p)
    if family isa StudentTFamily && family.ν === nothing
        append!(coordinates, fill(log(_rank_initial_dispersion(family)), p))
        append!(coordinates, fill(log(2.0), p))
    elseif family isa _MixedRankResponse
        any(family.gaussian) && push!(coordinates, log(_rank_initial_dispersion(family)))
        append!(coordinates, log.(family.dispersion_start))
    elseif ndisp > 0
        append!(coordinates, fill(log(_rank_initial_dispersion(family)), ndisp))
    end
    return coordinates
end

function _laplace_rank_trials(::Union{Poisson,NegativeBinomial,NB1}, Y, N; require_positive_trait=true)
    N === nothing || throw(ArgumentError("count rank fitting does not use trial counts"))
    _check_response_support(:count, Y, nothing; caller="structured count rank fitting")
    all(y -> y <= min(maxintfloat(Float64), typemax(Int)), Y) ||
        throw(ArgumentError("count rank fitting requires counts exactly representable as Float64"))
    if require_positive_trait
        all(any(Y .> 0; dims=2)) || throw(ArgumentError("every trait must have positive total count"))
    end
    return ones(length(Y))
end

_masked_canonical_label(::Poisson) = "masked Poisson"
_masked_canonical_label(::TruncatedPoisson) = "masked zero-truncated Poisson"
_masked_canonical_label(::CensoredPoisson) = "masked right-censored Poisson"
_masked_canonical_label(::Binomial) = "masked Binomial"
_masked_canonical_label(::NegativeBinomial) = "masked NB2"
_masked_canonical_label(::TruncatedNegBin2) = "masked zero-truncated NB2"
_masked_canonical_label(::NB1) = "masked NB1"
_masked_canonical_label(::Gamma) = "masked Gamma"
_masked_canonical_label(::Exponential) = "masked Exponential"
_masked_canonical_label(::Beta) = "masked Beta"
_masked_canonical_label(::BetaBinom) = "masked beta-binomial"
_masked_canonical_label(::StudentTFamily) = "masked Student-t"

function _masked_canonical_rank_data(family, Y, mask, N=nothing;
                                     require_both_outcomes=true, check_above_one=true,
                                     check_censored_support=true)
    label = _masked_canonical_label(family)
    p = size(Y, 1)
    size(mask) == size(Y) || throw(DimensionMismatch("$label mask must match Y"))
    binomial = family isa Union{Binomial,BetaBinom}
    betabinomial = family isa BetaBinom
    continuous = family isa Union{Gamma,Exponential,Beta,StudentTFamily}
    truncated = family isa Union{TruncatedPoisson,TruncatedNegBin2}
    censored = family isa CensoredPoisson
    binomial || censored || N === nothing || throw(ArgumentError("$label rank fitting does not use trial counts"))
    if betabinomial
        N === nothing && throw(ArgumentError("$label requires a matching trial-count matrix N"))
        _check_beta_binomial_rank_precision(family)
    end
    cells = findall(vec(mask))
    traits = mod1.(cells, p)
    units = cld.(cells, p)
    values = vec(Y)[cells]
    any(ismissing, values) && throw(ArgumentError("$label cannot include missing observed responses"))
    max_count = min(maxintfloat(Float64), typemax(Int))
    trials = if continuous
        _laplace_rank_trials(family, values, N)
    elseif truncated
        _laplace_rank_trials(family, values, N; check_above_one=false)
    elseif censored
        _censored_rank_limits(Y, N, cells; mask, caller=label)
    elseif N === nothing
        ones(length(cells))
    else
        N isa AbstractMatrix && size(N) == size(Y) ||
            throw(ArgumentError("$label requires a matching trial-count matrix N"))
        measured = vec(N)[cells]
        minimum_trials = betabinomial ? 2 : 1
        requirement = betabinomial ? "at least two" : "positive"
        all(x -> x isa Real && isfinite(x) && minimum_trials <= x <= max_count && isinteger(x), measured) ||
            throw(ArgumentError("$label requires $requirement exactly representable integer trials in observed cells"))
        all(isone, measured) || all(>=(2), measured) ||
            throw(ArgumentError("$label requires all single trials or all grouped trials in observed cells"))
        Float64.(measured)
    end
    if !continuous && !truncated && !censored
        _check_response_support(binomial ? :binomial : :count, Y, mask; caller=label, N)
        all(y -> y <= max_count, values) ||
            throw(ArgumentError("$label requires counts exactly representable as Float64"))
    end
    for trait in 1:p
        trait_cells = findall(==(trait), traits)
        if censored
            check_censored_support && _check_censored_rank_trait(view(values, trait_cells),
                view(trials, trait_cells), "$label trait row $trait")
            continue
        end
        isempty(trait_cells) &&
            throw(ArgumentError("$label requires observations for every trait; trait row $trait has none"))
        continuous && continue
        measured_counts = view(values, trait_cells)
        if truncated
            !check_above_one || any(>(1), measured_counts) ||
                throw(ArgumentError("$label requires a measured count above one in every trait; trait row $trait has none"))
        elseif binomial
            successes = any(>(0), measured_counts)
            failures = any(i -> values[i] < trials[i], trait_cells)
            !require_both_outcomes || (successes && failures) ||
                throw(ArgumentError("$label requires an observed success and failure in every trait; trait row $trait lacks one outcome"))
        else
            any(>(0), measured_counts) ||
                throw(ArgumentError("$label requires a positive observed count in every trait; trait row $trait has none"))
        end
    end
    return (; cells, traits, units, y=Float64.(values), trials)
end

# Keep the checked-in masked Poisson evidence driver working across this refactor.
_masked_poisson_rank_data(Y, mask) = _masked_canonical_rank_data(Poisson(), Y, mask)

function _check_censored_rank_limits_size(Y, N)
    N isa AbstractMatrix && size(N) == size(Y) ||
        throw(ArgumentError("censored Poisson rank fitting requires a censor-limit matrix N matching Y"))
end

function _censored_rank_limits(Y, N, cells; mask=nothing, caller="censored Poisson rank fitting")
    _check_censored_rank_limits_size(Y, N)
    _check_response_support(:count, Y, mask; caller)
    max_count = min(maxintfloat(Float64), typemax(Int))
    all(i -> Y[i] <= max_count, cells) ||
        throw(ArgumentError("censored Poisson counts must be exactly representable as Float64"))
    limits = vec(N)[cells]
    all(c -> c isa Real && isfinite(c) && 0 <= c <= max_count && isinteger(c), limits) ||
        throw(ArgumentError("use 0 for exact counts and a positive integer censor limit in N"))
    all(i -> iszero(N[i]) || N[i] == Y[i], cells) ||
        throw(ArgumentError("a right-censored cell must record its censor limit in both Y and N"))
    return Float64.(limits)
end

function _check_censored_rank_trait(counts, limits, label)
    any(iszero, limits) || throw(ArgumentError("$label requires an exact count"))
    any(>(0), counts) || throw(ArgumentError("$label requires a positive count or censor limit"))
end

function _laplace_rank_trials(::CensoredPoisson, Y, N; check_trait_support=true)
    limits = _censored_rank_limits(Y, N, eachindex(vec(Y)))
    if check_trait_support
        for trait in axes(Y, 1)
            _check_censored_rank_trait(view(Y, trait, :), view(N, trait, :),
                                       "censored Poisson rank fitting for trait row $trait")
        end
    end
    return limits
end

function _laplace_rank_trials(family::Union{TruncatedPoisson,TruncatedNegBin2}, Y, N;
                              check_above_one=true)
    label = family isa TruncatedNegBin2 ? "truncated NB2" : "truncated Poisson"
    N === nothing || throw(ArgumentError("$label rank fitting does not use trial counts"))
    all(y -> 1 <= y <= min(maxintfloat(Float64), typemax(Int)) && isinteger(y), Y) ||
        throw(ArgumentError("$label rank fitting requires exactly representable positive integer counts"))
    (!check_above_one || all(any(Y .> 1; dims=2))) ||
        throw(ArgumentError("$label rank fitting requires a count above one in every trait"))
    if family isa TruncatedNegBin2
        isfinite(family.r) && family.r > 0 ||
            throw(ArgumentError("truncated NB2 rank fitting requires a positive finite initial size"))
    end
    return ones(length(Y))
end

function _check_beta_binomial_rank_precision(family::BetaBinom)
    isfinite(family.φ) && family.φ > 0 ||
        throw(ArgumentError("beta-binomial rank fitting requires a positive finite initial precision"))
    return nothing
end

function _laplace_rank_trials(family::Union{Binomial,BetaBinom}, Y, N; allow_constant_bernoulli=false,
                              require_both_outcomes=true)
    N isa AbstractMatrix && size(N) == size(Y) && (family isa BetaBinom || eltype(N) <: Union{Missing,Real}) ||
        throw(ArgumentError("binomial rank fitting requires a matching trial-count matrix N"))
    max_trials = min(maxintfloat(Float64), typemax(Int))
    minimum_trials = family isa Binomial ? 1 : 2
    all(k -> k isa Real && isfinite(k) && minimum_trials <= k <= max_trials && isinteger(k), N) ||
        throw(ArgumentError("binomial rank fitting requires at least $minimum_trials exactly representable integer trials in every cell"))
    bernoulli = all(isone, N)
    bernoulli || all(>=(2), N) ||
        throw(ArgumentError("structured binomial rank fitting requires all single trials or all grouped trials"))
    _check_response_support(:binomial, Y, nothing; caller="structured binomial rank fitting", N)
    if require_both_outcomes && !(allow_constant_bernoulli && bernoulli)
        all(any(Y .> 0; dims=2)) && all(any(Y .< N; dims=2)) ||
            throw(ArgumentError("every binomial trait must have both successes and failures"))
    end
    family isa BetaBinom && _check_beta_binomial_rank_precision(family)
    return vec(Float64.(N))
end

function _laplace_rank_trials(family::Gamma, Y, N)
    N === nothing || throw(ArgumentError("Gamma rank fitting does not use trial counts"))
    all(y -> isfinite(Float64(y)) && Float64(y) > 0, Y) ||
        throw(ArgumentError("Gamma rank fitting requires positive finite responses representable as Float64"))
    shape = _rank_initial_dispersion(family)
    isfinite(shape) && shape > 0 ||
        throw(ArgumentError("Gamma rank fitting requires a positive finite initial shape"))
    return ones(length(Y))
end

function _laplace_rank_trials(::Exponential, Y, N)
    N === nothing || throw(ArgumentError("Exponential rank fitting does not use trial counts"))
    all(y -> 0 < Float64(y) < Inf, Y) ||
        throw(ArgumentError("Exponential rank fitting requires positive finite responses representable as Float64"))
    return ones(length(Y))
end

function _laplace_rank_trials(family::Beta, Y, N)
    N === nothing || throw(ArgumentError("Beta rank fitting does not use trial counts"))
    response = Float64.(Y)
    all(y -> 0 < y < 1, response) ||
        throw(ArgumentError("Beta rank fitting requires responses strictly between zero and one in Float64"))
    all(y -> _clamp_y(family, y) == y, response) ||
        throw(ArgumentError("Beta rank fitting requires responses outside the endpoint clamp bands"))
    precision = _rank_initial_dispersion(family)
    isfinite(precision) && precision > 0 ||
        throw(ArgumentError("Beta rank fitting requires a positive finite initial precision"))
    return ones(length(Y))
end

function _laplace_rank_trials(family::StudentTFamily, Y, N)
    N === nothing || throw(ArgumentError("Student-t rank fitting does not use trial counts"))
    all(y -> y isa Real && isfinite(Float64(y)), Y) ||
        throw(ArgumentError("Student-t rank fitting requires finite responses representable as Float64"))
    (family.ν === nothing || isfinite(Float64(family.ν)) && Float64(family.ν) > 1) ||
        throw(ArgumentError("structured Student-t rank fitting requires fixed finite degrees of freedom greater than one"))
    scale = _rank_initial_dispersion(family)
    isfinite(scale) && scale > 0 ||
        throw(ArgumentError("Student-t rank fitting requires a positive finite initial scale"))
    return ones(length(Y))
end

function _rank_source_span(sources, projected, p)
    factors = [s.projection * cholesky(Symmetric(s.covariance)).L for s in sources]
    projections = hcat((factor ./ maximum(abs, factor) for factor in factors)...)
    F = svd(projections)
    k = count(>(maximum(F.S) * maximum(size(projections)) * eps(Float64)), F.S)
    k > 0 || throw(ArgumentError("covariance source projections have no shared observation span"))
    k == size(projections, 1) && return projected, nothing
    basis = F.U[:, 1:k]
    reduced = [basis' * K * basis for K in projected]
    all(isapprox(K, basis * R * basis'; rtol=1e-12, atol=0) for (K, R) in zip(projected, reduced)) ||
        throw(ArgumentError("source covariance cannot be represented in a common numerical span"))
    return reduced, kron(basis, Matrix{Float64}(I, p, p))
end

# Two sources are crossed when neither grouping of the measurement columns
# refines the other. Shared and nested groupings are not crossed.
function _has_crossed_rank_sources(sources)
    groups = map(sources) do source
        rows = collect(eachrow(source.projection))
        indexin(rows, unique(rows))
    end
    count_groups(labels) = length(unique(labels))
    return any(count_groups(collect(zip(groups[i], groups[j]))) > max(count_groups(groups[i]), count_groups(groups[j]))
               for i in eachindex(groups) for j in 1:i-1)
end

# Reduce the original rectangular kernel factors in the same basis used by
# the covariance derivatives. An individual kernel may have a smaller span.
function _rank_kernel_factors(sources, lift, p)
    basis = lift === nothing ? nothing : view(lift, 1:p:size(lift, 1), 1:p:size(lift, 2))
    return map(sources) do source
        factor = source.projection * cholesky(Symmetric(source.covariance)).L
        reduced = basis === nothing ? factor : basis' * factor
        return Matrix(transpose(qr!(Matrix(reduced')).R))
    end
end

# Form a Gram factor before adding low-rank and trait-specific variances.
# A Cholesky of the dense sum can round away the small positive variances.
function _rank_source_loading(sources, p, coordinates, kernel_factors, lift)
    offset = 0
    blocks = map(sources, kernel_factors) do source, kernel_factor
        nloading = source.mode === :latent ? rr_theta_len(p, source.rank) : 0
        loadings = iszero(nloading) ? zeros(eltype(coordinates), p, 0) :
            unpack_lambda(view(coordinates, offset+1:offset+nloading), p, source.rank)
        nparam = _source_nparams(source, p)
        log_sd = view(coordinates, offset+nloading+1:offset+nparam)
        offset += nparam
        trait_factor = if isempty(log_sd)
            loadings
        else
            sd = source.common ? fill(exp(only(log_sd)), p) : exp.(log_sd)
            hcat(loadings, Diagonal(sd))
        end
        return kron(kernel_factor, trait_factor)
    end
    rectangular = hcat(blocks...)
    all(isfinite, rectangular) || return nothing
    factor = transpose(qr!(Matrix(rectangular')).R)
    all(isfinite, factor) || return nothing
    return lift === nothing ? Matrix(factor) : lift * factor
end

_truncnb2_rank_loading(sources, p, coordinates, kernel_factors, lift) =
    _rank_source_loading(sources, p, coordinates, kernel_factors, lift)

# Data-only cold start for the non-concave Student-t likelihood. Estimate
# trait residual scales from within-replicate differences when available,
# and separate the source covariances with winsorized second moments.
function _student_rank_moment_start(Y, design, sources, kernels, initial, family;
                                    intercept_only, observed=nothing)
    p, n = size(Y)
    q = size(design, 2)
    seed = copy(initial)
    measured_units = observed === nothing ? nothing :
        [observed.units[observed.traits .== i] for i in 1:p]
    residual = if observed === nothing
        response = Float64.(Y)
        intercept_only ? response : response - reshape(design * view(initial, 1:q), p, n)
    else
        cells = zeros(p, n)
        cells[observed.cells] = intercept_only ? observed.y : observed.y - design * view(initial, 1:q)
        cells
    end
    measured(row, i) = measured_units === nothing ? view(row, i, :) : view(row, i, measured_units[i])
    center = [median(measured(residual, i)) for i in 1:p]
    if intercept_only
        seed[1:q] .= center
    else
        traits = observed === nothing ? repeat(1:p; outer=n) : observed.traits
        seed[1:q] .+= design \ center[traits]
    end
    residual = residual .- center

    # Observations with identical rows in every source share all latent terms.
    groups = Dict{Tuple,Vector{Int}}()
    for i in 1:n
        key = Tuple(Tuple(view(s.projection, i, :)) for s in sources)
        push!(get!(() -> Int[], groups, key), i)
    end
    replicate_pairs(group) = [(group[k], group[k+1]) for k in 1:2:(length(group)-1)]
    shared_pairs = observed === nothing ? reduce(vcat, replicate_pairs.(values(groups))) : nothing
    scales = map(1:p) do i
        marginal_scale = median(abs.(measured(residual, i))) / 0.6744897501960817
        pairs = if shared_pairs === nothing
            reduce(vcat, [replicate_pairs(intersect(group, measured_units[i])) for group in values(groups)])
        else
            shared_pairs
        end
        scale = isempty(pairs) ? marginal_scale :
            median([abs(residual[i, a] - residual[i, b]) for (a, b) in pairs]) / 0.9538725524
        isfinite(scale) && scale > 0 || (scale = marginal_scale)
        return isfinite(scale) && scale > 0 ? scale : _rank_initial_dispersion(family)
    end
    dispersion_end = length(seed) - _rank_dispersion_count(family, p)
    seed[dispersion_end+1:dispersion_end+p] .= log.(scales)
    clipped = clamp.(residual, -3 .* scales, 3 .* scales)
    basis = hcat(vec.(kernels)..., vec(Matrix{Float64}(I, n, n)))
    coefficients = zeros(length(sources) + 1, p, p)
    full_solver = observed === nothing ? _student_rank_moment_solver(basis) : nothing
    for j in 1:p, i in 1:j
        if full_solver === nothing
            # For symmetric kernels, the reversed trait products give the same
            # equations. Use only pairs where both contributing cells are measured.
            rows, cols = measured_units[i], measured_units[j]
            pairs = reshape(1:n^2, n, n)[rows, cols]
            solve = _student_rank_moment_solver(basis[vec(pairs), :])
            cross = clipped[i, rows] * clipped[j, cols]'
            coefficients[:, i, j] .= solve(vec(cross))
        else
            cross = (clipped[i, :] * clipped[j, :]' + clipped[j, :] * clipped[i, :]') / 2
            coefficients[:, i, j] .= full_solver(vec(cross))
        end
        coefficients[:, j, i] .= view(coefficients, :, i, j)
    end
    offset = q
    for (k, source) in enumerate(sources)
        moment = Symmetric(coefficients[k, :, :])
        variances = max.(diag(moment), 0.01 .* scales.^2)
        if source.mode === :latent
            spectrum = eigen(moment)
            keep = p-source.rank+1:p
            spectrum_floor = 0.01minimum(scales)^2
            strength = sqrt.(max.(spectrum.values[keep] .- median(variances) / 4, spectrum_floor))
            loadings = spectrum.vectors[:, keep] .* strength'
            triangular = Matrix(transpose(qr(Matrix(loadings')).R))
            packed = pack_lambda(triangular)
            seed[offset+1:offset+length(packed)] .= packed
            offset += length(packed)
            variances = max.(variances - vec(sum(abs2, loadings; dims=2)), 0.05 .* scales.^2)
        end
        sd = source.common ? [sqrt(mean(variances))] : sqrt.(variances)
        seed[offset+1:offset+length(sd)] .= log.(sd)
        offset += length(sd)
    end
    return seed
end

# The identity can alias a source. A minimum-norm decomposition still
# gives a finite start when the observed pairs cannot separate the moments.
function _student_rank_moment_solver(basis)
    if rank(basis) == size(basis, 2)
        decomposition = qr(basis)
        return values -> decomposition \ values
    end
    inverse = pinv(basis)
    return values -> inverse * values
end

function _prefer_student_rank_retry(retry, best)
    retry.ok != best.ok && return retry.ok
    return isfinite(retry.value) && (!isfinite(best.value) || retry.value < best.value)
end

# Propose one Newton correction when roundoff stalls a small masked mixed fit.
function _mixed_rank_stationary_start(fg!, theta, value, g_tol)
    1 <= length(theta) <= 32 || return nothing
    gradient = similar(theta)
    current = fg!(true, gradient, theta)
    magnitude = norm(gradient, Inf)
    isfinite(current) && g_tol < magnitude <= min(10g_tol, 1e-5) || return nothing

    hessian = Matrix{eltype(theta)}(undef, length(theta), length(theta))
    plus, minus = similar(theta), similar(theta)
    trial = copy(theta)
    step = 1e-5
    for k in eachindex(theta)
        trial[k] = theta[k] + step
        upper = fg!(true, plus, trial)
        trial[k] = theta[k] - step
        lower = fg!(true, minus, trial)
        trial[k] = theta[k]
        isfinite(upper) && isfinite(lower) || return nothing
        hessian[:, k] .= (plus .- minus) ./ (2step)
    end
    all(isfinite, hessian) || return nothing
    curvature = eigen(Symmetric((hessian + hessian') / 2))
    scale = maximum(abs, curvature.values)
    all(isfinite, curvature.values) && scale > 0 || return nothing
    precision = eps(eltype(theta))
    minimum(curvature.values) >= -length(theta) * precision * scale || return nothing
    # Near-zero variance coordinates can have almost no curvature. Leave
    # those directions alone and require stationarity in the full space.
    active = findall(>(sqrt(precision) * scale), curvature.values)
    isempty(active) && return nothing
    basis = curvature.vectors[:, active]
    projected = basis' * gradient
    norm(gradient - basis * projected, Inf) <= g_tol || return nothing
    direction = -basis * (projected ./ curvature.values[active])
    norm(direction, Inf) <= 1e-4 && dot(direction, gradient) < 0 || return nothing

    candidate = theta + direction
    score = fg!(true, plus, candidate)
    limit = min(value, current) + 8eps(max(1, abs(current)))
    isfinite(score) && score <= limit && norm(plus, Inf) <= g_tol || return nothing
    return (; candidate, limit)
end

function _fit_laplace_rank_sources(Y::AbstractMatrix{<:Union{Missing,Real}}; sources, X=nothing,
                                    family::_LaplaceRankFamily=Poisson(), N=nothing,
                                    g_tol=1e-5, iterations=500, optimizer=nothing,
                                    warm_optimizer=nothing, allow_roundoff_psd=false, nb2_predictive=false,
                                    beta_predictive=false,
                                    binomial_link::Union{Nothing,_NoncanonicalBinomialRankLink}=nothing,
                                    mask::Union{Nothing,AbstractMatrix{Bool}}=nothing,
                                    nb1_start=nothing, nb1_iteration_limit=nothing)
    binomial_link === nothing || family isa Binomial ||
        throw(ArgumentError("a noncanonical binomial link requires a binomial response"))
    p, n = size(Y)
    p > 0 && n >= 2 || throw(ArgumentError("Laplace rank fitting requires traits and at least two units"))
    observed = if mask === nothing
        nothing
    else
        family isa Union{Poisson,CensoredPoisson,TruncatedPoisson,Binomial,NB1,NegativeBinomial,TruncatedNegBin2,
                         Gamma,Exponential,Beta,BetaBinom,StudentTFamily,_MixedRankResponse} ||
            throw(ArgumentError("an observation mask on this path requires Poisson, right-censored Poisson, zero-truncated Poisson, Binomial, NB1, NB2, zero-truncated NB2, Gamma, Exponential, Beta, beta-binomial, Student-t, or a supported response mixture"))
        data = _masked_canonical_rank_data(family, Y, mask, N)
        length(unique(data.units)) >= 2 ||
            throw(ArgumentError("$(_masked_canonical_label(family)) requires at least two observed measurement columns"))
        data
    end
    trials = observed === nothing ? _laplace_rank_trials(family, Y, N) : observed.trials
    ndisp = _rank_dispersion_count(family, p)
    estimated_df = family isa StudentTFamily && family.ν === nothing
    df_boundary(theta) = estimated_df ?
        _student_rank_large_dfs(_student_rank_dfs(view(theta, length(theta)-p+1:length(theta)))) : Int[]
    student_eligible(attempt) = attempt.ok && isempty(df_boundary(attempt.theta))
    !(family isa NegativeBinomial) || (isfinite(family.r) && family.r > 0) ||
        throw(ArgumentError("negative binomial rank fitting requires a positive finite initial size"))
    isempty(sources) && throw(ArgumentError("supply at least one fitted covariance source"))
    length(unique(s.name for s in sources)) == length(sources) ||
        throw(ArgumentError("source names must be distinct"))
    all(s -> (s.mode === :indep || s.mode === :latent && s.unique) &&
             size(s.projection, 1) == n, sources) ||
        throw(ArgumentError("Laplace rank fitting requires source projections over Y and trait diagonals"))
    g_tol > 0 && isfinite(g_tol) && iterations >= 0 ||
        throw(ArgumentError("invalid optimizer tolerance or iteration limit"))
    design = X === nothing ? _trait_mean_design(p, n) : _source_mean_design(X, p, n)
    if observed !== nothing
        design = design[observed.cells, :]
        rank(design) == size(design, 2) ||
            throw(ArgumentError("$(_masked_canonical_label(family)) mean design is rank-deficient on the observed cells"))
    end
    q = size(design, 2)
    projected = [s.projection * s.covariance * s.projection' for s in sources]
    if observed === nothing
        rank(hcat(vec.(projected)...)) == length(sources) ||
            throw(ArgumentError("projected covariance sources must be linearly independent"))
    else
        _check_masked_canonical_source_diagonals(projected, sources, observed, p, _masked_canonical_label(family))
    end
    if family isa _MixedRankResponse && any(family.gaussian)
        if observed === nothing
            _validate_mixed_rank_residual(projected, sources, n)
        else
            _validate_mixed_rank_residual(projected, sources, family, observed)
        end
    end
    kernels = projected
    projected, lift = ndisp > 0 || family isa Union{Exponential,_MixedRankResponse} || binomial_link !== nothing ?
        _rank_source_span(sources, projected, p) : (projected, nothing)
    nb1_factorized = family isa NB1 && observed === nothing && _has_crossed_rank_sources(sources)
    kernel_factors = nb1_factorized || family isa Union{TruncatedNegBin2,StudentTFamily} || binomial_link !== nothing ?
        _rank_kernel_factors(sources, lift, p) : nothing
    if observed !== nothing && lift !== nothing
        # Reduce the covariance in the shared source span before gathering
        # rows. The gathered lift may be rectangular or rank-deficient.
        lift = lift[observed.cells, :]
    end
    y = observed === nothing ? vec(Float64.(Y)) : observed.y
    fg!(F, G, theta) = _laplace_rank_fg!(F, G, theta, y, trials, design, projected, sources, p;
                                       family, lift, allow_roundoff_psd, nb2_predictive, beta_predictive,
                                       kernel_factors, binomial_link, observed)
    initial = nb1_start === nothing ? _laplace_rank_start(Y, design, sources; family, N, binomial_link, observed) : nb1_start
    isfinite(fg!(true, nothing, initial)) || throw(ArgumentError("initial Laplace likelihood is unavailable"))
    default_method = Optim.LBFGS(linesearch=Optim.LineSearches.BackTracking())
    method = _optimizer_method(optimizer, default_method; route="structured Laplace rank")
    default_options = Optim.Options(; g_tol, iterations)
    function run(method, start, options=default_options)
        nb1_iteration_limit === nothing && return Optim.optimize(Optim.only_fg!(fg!), start, method, options)
        nb1_iteration_limit[] > 0 || error("NB1 restart iteration budget exhausted")
        cap = min(nb1_iteration_limit[], options.iterations)
        nb1_iteration_limit[] -= cap
        result = Optim.optimize(Optim.only_fg!(fg!), start, method, Optim.Options(; g_tol, iterations=cap))
        nb1_iteration_limit[] += cap - Optim.iterations(result)
        return result
    end
    function diagnose(result, method, start_kind)
        theta = Optim.minimizer(result)
        fresh = similar(theta)
        value = fg!(true, fresh, theta)
        gradient = norm(fresh, Inf)
        ok = Optim.converged(result) && isfinite(value) && isfinite(gradient) && gradient <= g_tol
        termination = isdefined(Optim, :termination_code) ?
            string(Optim.termination_code(result)) : "unavailable"
        diagnostic = (; start_kind, optimizer=string(nameof(typeof(method))), termination,
                      iterations=Optim.iterations(result), loglik=-value, gradient, accepted=ok, message="")
        if binomial_link !== nothing
            coordinates = view(theta, q+1:length(theta))
            loading = _binomial_rank_source_loading(sources, p, coordinates, kernel_factors, lift, observed)
            point = loading === nothing ? nothing : _binomial_rank_loading_value(y, trials, loading,
                design * view(theta, 1:q), binomial_link)
            inner = point === nothing ? (; mode_gradient=missing, logdet_curvature=missing) :
                (; point.mode_gradient, point.logdet_curvature)
            diagnostic = (; diagnostic..., inner...)
        elseif family isa StudentTFamily
            covariance_end = length(theta) - ndisp
            coordinates = view(theta, q+1:covariance_end)
            loading = _rank_source_loading(sources, p, coordinates, kernel_factors, lift)
            traits = observed === nothing ? nothing : observed.traits
            if loading !== nothing && observed !== nothing && lift === nothing
                loading = loading[observed.cells, :]
            end
            point = loading === nothing ? nothing : _student_rank_loading_value(family, y, trials,
                loading, y - design * view(theta, 1:q), view(theta, covariance_end+1:length(theta)); traits)
            inner = if point === nothing
                (; mode_gradient=missing, logdet_change=missing, curvature_ratio=missing)
            else
                spectrum = eigvals(point.precision)
                (; point.mode_gradient, point.logdet_change, curvature_ratio=first(spectrum) / last(spectrum))
            end
            diagnostic = (; diagnostic..., inner...)
            if estimated_df
                at_df_boundary = !isempty(df_boundary(theta))
                diagnostic = (; diagnostic..., accepted=ok && !at_df_boundary, at_df_boundary)
            end
        end
        return (; theta, value, gradient, ok, diagnostic)
    end
    best = diagnose(run(method, initial), method, :initial)
    diagnostics = NamedTuple[best.diagnostic]
    function record_retry_failure(retry_method, start_kind, termination, message)
        failure = (; start_kind, optimizer=string(nameof(typeof(retry_method))),
            termination, iterations=missing, loglik=missing, gradient=missing,
            accepted=false, message)
        if binomial_link !== nothing
            failure = (; failure..., mode_gradient=missing, logdet_curvature=missing)
        elseif family isa StudentTFamily
            failure = (; failure..., mode_gradient=missing, logdet_change=missing, curvature_ratio=missing)
        end
        estimated_df && (failure = (; failure..., at_df_boundary=missing))
        push!(diagnostics, failure)
        return nothing
    end
    function consider_retry(retry_method, start, start_kind; check_start=false, options=default_options)
        retry = try
            if check_start && !isfinite(fg!(true, nothing, start))
                return record_retry_failure(retry_method, start_kind, "InvalidStart",
                                            "initial Laplace likelihood is unavailable")
            end
            diagnose(run(retry_method, start, options), retry_method, start_kind)
        catch err
            err isa InterruptException && rethrow()
            return record_retry_failure(retry_method, start_kind, "Error", sprint(showerror, err))
        end
        push!(diagnostics, retry.diagnostic)
        if family isa StudentTFamily
            _prefer_student_rank_retry((; ok=student_eligible(retry), retry.value),
                                       (; ok=student_eligible(best), best.value)) && (best = retry)
        elseif retry.value <= best.value + 1e-8 && (retry.ok || retry.value < best.value)
            best = retry
        end
        return retry
    end
    if family isa StudentTFamily && optimizer === nothing && iterations > 0
        warm = warm_optimizer === nothing ? Optim.BFGS(linesearch=Optim.LineSearches.HagerZhang()) : warm_optimizer
        backtrack = Optim.BFGS(linesearch=Optim.LineSearches.BackTracking())
        function warm_student(attempt, kind)
            if attempt !== nothing && !attempt.ok && isfinite(attempt.value) && attempt.gradient <= 1e-3
                warmed = consider_retry(warm, attempt.theta, kind)
                if warmed === nothing || !warmed.ok
                    consider_retry(backtrack, attempt.theta, Symbol(kind, :_backtracking))
                end
            end
            return nothing
        end
        warm_student(best, :warm)
        robust = try
            _student_rank_moment_start(Y, design, sources, kernels, initial, family;
                                       intercept_only=X === nothing, observed)
        catch err
            err isa InterruptException && rethrow()
            record_retry_failure(method, :moments, "Error", sprint(showerror, err))
        end
        if robust !== nothing
            warm_student(consider_retry(method, robust, :moments; check_start=true), :moments_warm)
            if !student_eligible(best)
                narrow = copy(robust)
                dispersion_end = length(narrow) - ndisp
                narrow[dispersion_end+1:dispersion_end+p] .+= log(0.75)
                warm_student(consider_retry(method, narrow, :moments_narrow; check_start=true), :moments_narrow_warm)
            end
        end
        if estimated_df && !student_eligible(best)
            boundary = df_boundary(best.theta)
            for df_start in (20, 50)
                isempty(boundary) && break
                restart = copy(best.theta)
                restart[length(restart)-p .+ boundary] .= log(df_start - 1.0)
                kind = Symbol(:df_boundary_, df_start)
                warm_student(consider_retry(method, restart, kind; check_start=true), Symbol(kind, :_warm))
                student_eligible(best) && break
            end
        end
    elseif optimizer === nothing && !best.ok && isfinite(best.value) && iterations > 0
        # A warm dispersion fit can still have a resolvable gradient when
        # successive likelihood values agree to rounding. Hager–Zhang uses
        # derivatives in its approximate Wolfe criterion.
        use_wolfe = family isa Union{Gamma,Exponential,Beta,BetaBinom,NB1,TruncatedPoisson,TruncatedNegBin2,CensoredPoisson,_MixedRankResponse} ||
            binomial_link !== nothing
        linesearch = use_wolfe ? Optim.LineSearches.HagerZhang() : Optim.LineSearches.BackTracking()
        warm = warm_optimizer === nothing ? Optim.BFGS(; linesearch) : warm_optimizer
        warm_attempt = consider_retry(warm, best.theta, :warm)
        if !best.ok && (family isa Union{Gamma,BetaBinom} || beta_predictive)
            backtracking = Optim.LineSearches.BackTracking()
            consider_retry(Optim.BFGS(; linesearch=backtracking), initial, :backtracking)
            if !best.ok && (family isa Gamma || beta_predictive)
                # A cold restart also lets the derivative-based search take a different path.
                consider_retry(warm, initial, :cold_wolfe)
            end
        end
        if !best.ok
            perturbed = initial + 0.2 .* sin.(eachindex(initial))
            if isfinite(fg!(true, nothing, perturbed))
                consider_retry(method, perturbed, :perturbed)
            end
        end
        if !best.ok && family isa _MixedRankResponse
            consider_retry(warm, best.theta, :final_warm)
            stalled = best.diagnostic.termination in ("NoXChange", "NoObjectiveChange")
            if observed !== nothing && !best.ok && stalled
                try
                    proposal = _mixed_rank_stationary_start(fg!, best.theta, best.value, g_tol)
                    if proposal !== nothing
                        polished = diagnose(run(warm, proposal.candidate), warm, :stationary_polish)
                        accepted = polished.ok && polished.value <= proposal.limit &&
                            norm(polished.theta - best.theta, Inf) <= 1e-4
                        push!(diagnostics, (; polished.diagnostic..., accepted))
                        accepted && (best = polished)
                    end
                catch err
                    err isa InterruptException && rethrow()
                    record_retry_failure(warm, :stationary_polish, "Error", sprint(showerror, err))
                end
            end
        end
        if !best.ok && observed !== nothing && family isa CensoredPoisson
            continuation = _masked_censored_stall_options(warm_attempt, g_tol, iterations)
            if continuation !== nothing
                consider_retry(warm, best.theta, :warm_continuation; options=continuation)
            end
        end
    end
    if observed !== nothing && best.ok
        objective(theta) = fg!(true, nothing, theta)
        probe(attempt) = _masked_canonical_boundary_start(objective, attempt.theta, attempt.value, sources, p, q)
        release = probe(best)
        if optimizer === nothing && iterations > 0
            for _ in 1:2
                release === nothing && break
                prior = best
                retry = consider_retry(method, release, :variance_release)
                if retry !== nothing && !retry.ok && (retry.gradient <= 1e-4 || family isa Poisson)
                    warm = warm_optimizer === nothing ?
                        Optim.BFGS(linesearch=Optim.LineSearches.HagerZhang()) : warm_optimizer
                    # A stalled Poisson release can move far from the improving probe.
                    # Give the alternate method that probe as a fresh starting point.
                    warm_start = retry.gradient <= 1e-4 ? retry.theta : release
                    consider_retry(warm, warm_start, :variance_release_warm)
                end
                if !best.ok || best.value >= prior.value - 1e-8
                    best = prior
                    break
                end
                release = probe(best)
            end
        end
        if release !== nothing
            push!(diagnostics, (; start_kind=:variance_boundary, optimizer=missing,
                termination="ImprovingVarianceProbe", iterations=missing, loglik=-objective(release),
                gradient=missing, accepted=false,
                message="increasing a near-zero $(_masked_canonical_label(family)) source variance improved the likelihood"))
            best = (; best..., ok=false)
        end
    end
    covariance_end = length(best.theta) - ndisp
    trait_covariances = _source_trait_covariances(sources, p, view(best.theta, q+1:covariance_end))
    if binomial_link !== nothing
        recorded_successes, recorded_trials = if observed === nothing
            (Matrix{Float64}(Y), Matrix{Float64}(N))
        else
            (_binomial_rank_record_observed(Y, observed.cells, y),
             _binomial_rank_record_observed(Y, observed.cells, trials))
        end
        return BinomialRankSourcesFit(best.theta[1:q], trait_covariances, best.theta, -best.value,
                                      length(y), best.ok, best.gradient, length(diagnostics), diagnostics,
                                      binomial_link, recorded_successes, recorded_trials)
    end
    dispersion = exp.(best.theta[covariance_end+1:end])
    gaussian_sd = family isa _MixedRankResponse && any(family.gaussian) ? first(dispersion) : nothing
    trait_dispersion = gaussian_sd === nothing ? dispersion : dispersion[2:end]
    if family isa _MixedRankResponse
        gamma_slots = family.gamma[family.gamma .| family.nb2]
        shapes = trait_dispersion[gamma_slots]
        sizes = trait_dispersion[.!gamma_slots]
    else
        sizes = family isa Union{NegativeBinomial,TruncatedNegBin2} ? trait_dispersion : Float64[]
        shapes = family isa Gamma ? trait_dispersion : Float64[]
    end
    precisions = family isa Union{Beta,BetaBinom} ? dispersion : Float64[]
    nb1_dispersion = family isa NB1 ? dispersion : Float64[]
    scales = family isa StudentTFamily ? dispersion[1:p] : Float64[]
    dfs = if estimated_df
        _student_rank_dfs(view(best.theta, length(best.theta)-p+1:length(best.theta)))
    elseif family isa StudentTFamily
        fill(Float64(family.ν), p)
    else
        Float64[]
    end
    return LaplaceRankSourcesFit(best.theta[1:q], trait_covariances, best.theta, -best.value,
                                length(y), best.ok, best.gradient, length(diagnostics), diagnostics,
                                sizes, shapes, precisions, nb1_dispersion, gaussian_sd, scales, dfs)
end
