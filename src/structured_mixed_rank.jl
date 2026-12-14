function _mixed_rank_response(families, ntraits)
    length(families) == ntraits || throw(DimensionMismatch("supply one family per trait row"))
    all(family -> family isa Union{Normal,Poisson}, families) ||
        throw(ArgumentError("mixed structured rank selection supports Normal and Poisson family markers"))
    gaussian = BitVector(family isa Normal for family in families)
    any(gaussian) && !all(gaussian) ||
        throw(ArgumentError("use a single family marker for a homogeneous response matrix"))
    return _MixedRankResponse(gaussian)
end

_rank_initial_dispersion(::_MixedRankResponse) = 0.5

function _rank_start_response(family::_MixedRankResponse, Y, N)
    response = Float64.(Y)
    counts = .!family.gaussian
    response[counts, :] .= _rank_start_response(Poisson(), Y[counts, :], nothing)
    return response
end

function _laplace_rank_trials(family::_MixedRankResponse, Y, N)
    N === nothing || throw(ArgumentError("mixed Gaussian and Poisson rank fitting does not use trial counts"))
    all(y -> isfinite(Float64(y)), Y) ||
        throw(ArgumentError("mixed rank fitting requires finite responses representable as Float64"))
    _laplace_rank_trials(Poisson(), view(Y, .!family.gaussian, :), nothing)
    return ones(length(Y))
end

function _validate_mixed_rank_residual(projected, sources, n)
    # A common independent diagonal shifts Gaussian and count variances
    # together. A latent source can trade loading variance against that
    # common diagonal and leave a shift on the Gaussian traits alone.
    adjustable = [vec(K) ./ norm(K) for (K, source) in zip(projected, sources)
                  if !source.common || source.mode === :latent]
    isempty(adjustable) && return
    identity = vec(Matrix{Float64}(I, n, n)) / sqrt(n)
    rank(hcat(adjustable..., identity)) > length(adjustable) ||
        throw(ArgumentError("the Gaussian residual variance is aliased with adjustable source diagonals"))
end

function _dispersed_rank_mode_value(family::_MixedRankResponse, y, trials, design, covariance,
                                    beta, log_sd, lift)
    all(isfinite, covariance) && all(isfinite, beta) || return nothing
    sigma = exp(only(log_sd))
    variance = sigma^2
    isfinite(variance) && variance > 0 || return nothing
    factor = _rank_covariance_loading(covariance, true)
    factor === nothing && return nothing
    loading = lift === nothing ? factor : lift * factor
    intercept = design * beta
    gaussian = repeat(family.gaussian; outer=length(y) ÷ length(family.gaussian))
    counts = .!gaussian

    # Condition the Gaussian prior on the continuous responses exactly.
    # The remaining mode has a Poisson likelihood and a standard normal prior.
    normal_loading = loading[gaussian, :] ./ sigma
    normal_precision = cholesky(Symmetric(I + normal_loading' * normal_loading); check=false)
    isposdef(normal_precision) || return nothing
    normal_mode = normal_precision \ (normal_loading' * ((y[gaussian] - intercept[gaussian]) ./ sigma))
    count_loading = loading[counts, :] / normal_precision.U
    count_intercept = intercept[counts] + loading[counts, :] * normal_mode
    count_mode = _laplace_mode(Poisson(), y[counts], trials[counts], count_loading,
                               count_intercept, LogLink(); tol=1e-12, maxiter=150)
    mode = normal_mode + normal_precision.U \ count_mode
    eta = intercept + loading * mode
    all(isfinite, eta) && all(x -> _clamp_eta(x) == x, eta[counts]) || return nothing
    count_mean = exp.(eta[counts])
    all(x -> _clamp_mu(Poisson(), x) == x, count_mean) || return nothing
    residual = y - eta
    residual[counts] .= y[counts] .- count_mean
    score = copy(residual)
    score[gaussian] ./= variance
    norm(loading' * score - mode, Inf) <= 1e-6 || return nothing
    weight = fill(inv(variance), length(y))
    weight[counts] .= count_mean
    weighted_loading = weight .* loading
    curvature = cholesky(Symmetric(I + loading' * weighted_loading); check=false)
    isposdef(curvature) || return nothing
    normal_ll = sum(logpdf.(Normal(0.0, sigma), residual[gaussian]))
    count_ll = sum(logpdf.(Poisson.(count_mean), Int.(y[counts])))
    value = normal_ll + count_ll - (dot(mode, mode) + logdet(curvature)) / 2
    isfinite(value) || return nothing
    return (; value, score, weight, loading, weighted_loading, curvature, gaussian, residual, variance)
end

function _dispersed_rank_gradient(::_MixedRankResponse, result, y, trials, lift)
    (; gaussian, residual, variance, score, weight) = result
    weight_eta = ifelse.(gaussian, 0.0, weight)
    score_dispersion = ifelse.(gaussian, -2 .* score, 0.0)
    weight_dispersion = ifelse.(gaussian, -2 .* weight, 0.0)
    density_dispersion = ifelse.(gaussian, residual.^2 ./ variance .- 1, 0.0)
    return _dispersed_rank_sensitivities(result, lift, weight_eta, score_dispersion,
                                        weight_dispersion, density_dispersion)
end
