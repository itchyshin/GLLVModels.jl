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

_masked_canonical_label(::_MixedRankResponse) = "masked mixed Gaussian and Poisson"

function _masked_canonical_rank_data(family::_MixedRankResponse, Y, mask, N=nothing)
    label = _masked_canonical_label(family)
    size(mask) == size(Y) || throw(DimensionMismatch("$label mask must match Y"))
    N === nothing || throw(ArgumentError("$label rank fitting does not use trial counts"))
    p = size(Y, 1)
    cells = findall(vec(mask))
    traits, units = mod1.(cells, p), cld.(cells, p)
    values = vec(Y)[cells]
    any(ismissing, values) && throw(ArgumentError("$label cannot include missing observed responses"))
    y = Float64.(values)
    all(isfinite, y) || throw(ArgumentError("$label requires finite observed responses representable as Float64"))
    gaussian = family.gaussian[traits]
    max_count = min(maxintfloat(Float64), typemax(Int))
    for trait in 1:p
        trait_cells = findall(==(trait), traits)
        isempty(trait_cells) &&
            throw(ArgumentError("$label requires observations for every trait; trait row $trait has none"))
        family.gaussian[trait] && continue
        counts = view(values, trait_cells)
        all(value -> _in_support(:count, value, 1) && value <= max_count, counts) ||
            throw(ArgumentError("$label requires nonnegative exactly representable integer counts in trait row $trait"))
        any(>(0), counts) ||
            throw(ArgumentError("$label requires a positive observed count in each Poisson trait; trait row $trait has none"))
    end
    return (; cells, traits, units, y, trials=ones(length(cells)), gaussian)
end

function _mixed_masked_rank_start(observed)
    response = copy(observed.y)
    counts = .!observed.gaussian
    response[counts] .= _rank_start_response(Poisson(), view(response, counts), nothing)
    return response
end

function _validate_mixed_rank_residual(projected, sources, family::_MixedRankResponse, observed)
    # On each observed trait block, use the source diagonals as nuisance
    # directions. A common independent source ties its coefficient across
    # traits. Allow latent sources arbitrary diagonal shifts, as in the
    # complete-data alias check.
    shared = [s.common && s.mode === :indep for s in sources]
    p = length(family.gaussian)
    offsets = cumsum(vcat(0, ifelse.(shared, 1, p)))
    blocks = map(1:p) do trait
        units = observed.units[observed.traits .== trait]
        n = length(units)
        residual = family.gaussian[trait] ? vec(Matrix{Float64}(I, n, n)) : zeros(n^2)
        patterns = hcat((vec(K[units, units]) for K in projected)..., residual)
        # Compress each block before testing the joint source/residual span.
        factor = qr(patterns).R
        block = zeros(size(factor, 1), offsets[end] + 1)
        for j in eachindex(sources)
            block[:, offsets[j] + (shared[j] ? 1 : trait)] .= view(factor, :, j)
        end
        block[:, end] .= view(factor, :, size(factor, 2))
        return block
    end
    coordinates = vcat(blocks...)
    for column in eachcol(coordinates)
        scale = norm(column)
        iszero(scale) || (column ./= scale)
    end
    rank(coordinates) > rank(view(coordinates, :, 1:size(coordinates, 2)-1)) ||
        throw(ArgumentError("the Gaussian residual variance is aliased with source diagonals on the observed cells"))
    return nothing
end

function _dispersed_rank_mode_value(family::_MixedRankResponse, y, trials, design, covariance,
                                    beta, log_sd, lift;
                                    gaussian=repeat(family.gaussian; outer=length(y) ÷ length(family.gaussian)))
    all(isfinite, covariance) && all(isfinite, beta) || return nothing
    sigma = exp(only(log_sd))
    variance = sigma^2
    isfinite(variance) && variance > 0 || return nothing
    factor = _rank_covariance_loading(covariance, true)
    factor === nothing && return nothing
    loading = lift === nothing ? factor : lift * factor
    intercept = design * beta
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

_masked_dispersed_rank_point(family::_MixedRankResponse, y, trials, design, covariance, beta, log_sd, lift, traits) =
    _dispersed_rank_mode_value(family, y, trials, design, covariance, beta, log_sd, lift;
                               gaussian=family.gaussian[traits])

function _dispersed_rank_gradient(::_MixedRankResponse, result, y, trials, lift)
    (; gaussian, residual, variance, score, weight) = result
    weight_eta = ifelse.(gaussian, 0.0, weight)
    score_dispersion = ifelse.(gaussian, -2 .* score, 0.0)
    weight_dispersion = ifelse.(gaussian, -2 .* weight, 0.0)
    density_dispersion = ifelse.(gaussian, residual.^2 ./ variance .- 1, 0.0)
    return _dispersed_rank_sensitivities(result, lift, weight_eta, score_dispersion,
                                        weight_dispersion, density_dispersion)
end
