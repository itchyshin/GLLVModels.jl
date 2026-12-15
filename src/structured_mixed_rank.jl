function _mixed_rank_response(families, ntraits)
    length(families) == ntraits || throw(DimensionMismatch("supply one family per trait row"))
    supported = "mixed structured rank selection supports Normal and Poisson, with optional Exponential traits"
    all(family -> family isa Union{Normal,Poisson,Exponential}, families) ||
        throw(ArgumentError(supported))
    gaussian = BitVector(family isa Normal for family in families)
    poisson = BitVector(family isa Poisson for family in families)
    exponential = BitVector(family isa Exponential for family in families)
    (all(gaussian) || all(poisson) || all(exponential)) &&
        throw(ArgumentError("use a single family marker for a homogeneous response matrix"))
    any(gaussian) && any(poisson) || throw(ArgumentError(supported))
    return _MixedRankResponse(gaussian, exponential)
end

_rank_initial_dispersion(::_MixedRankResponse) = 0.5

function _rank_start_response(family::_MixedRankResponse, Y, N)
    response = Float64.(Y)
    counts = .!family.gaussian .& .!family.exponential
    response[counts, :] .= _rank_start_response(Poisson(), Y[counts, :], nothing)
    response[family.exponential, :] .= _rank_start_response(Exponential(), Y[family.exponential, :], nothing)
    return response
end

function _laplace_rank_trials(family::_MixedRankResponse, Y, N)
    N === nothing ||
        throw(ArgumentError("$(_structured_dispersed_cv_label(family)) rank fitting does not use trial counts"))
    all(y -> isfinite(Float64(y)), Y) ||
        throw(ArgumentError("mixed rank fitting requires finite responses representable as Float64"))
    counts = .!family.gaussian .& .!family.exponential
    _laplace_rank_trials(Poisson(), view(Y, counts, :), nothing)
    _laplace_rank_trials(Exponential(), view(Y, family.exponential, :), nothing)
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

_masked_canonical_label(family::_MixedRankResponse) = "masked $(_structured_dispersed_cv_label(family))"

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
    gaussian = family.gaussian[traits]
    exponential = family.exponential[traits]
    all(isfinite, view(y, .!exponential)) ||
        throw(ArgumentError("$label requires finite observed responses representable as Float64"))
    max_count = min(maxintfloat(Float64), typemax(Int))
    for trait in 1:p
        trait_cells = findall(==(trait), traits)
        isempty(trait_cells) &&
            throw(ArgumentError("$label requires observations for every trait; trait row $trait has none"))
        family.gaussian[trait] && continue
        if family.exponential[trait]
            all(i -> 0 < y[i] < Inf, trait_cells) ||
                throw(ArgumentError("$label requires positive finite Exponential responses in trait row $trait"))
            continue
        end
        counts = view(values, trait_cells)
        all(value -> _in_support(:count, value, 1) && value <= max_count, counts) ||
            throw(ArgumentError("$label requires nonnegative exactly representable integer counts in trait row $trait"))
        any(>(0), counts) ||
            throw(ArgumentError("$label requires a positive observed count in each Poisson trait; trait row $trait has none"))
    end
    return (; cells, traits, units, y, trials=ones(length(cells)), gaussian, exponential)
end

function _mixed_masked_rank_start(observed)
    response = copy(observed.y)
    counts = .!observed.gaussian .& .!observed.exponential
    response[counts] .= _rank_start_response(Poisson(), view(response, counts), nothing)
    response[observed.exponential] .= _rank_start_response(Exponential(),
                                                          view(response, observed.exponential), nothing)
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

# After exact Gaussian conditioning, optimize the concave log likelihood
# of the Poisson and Exponential cells with observed curvature.
function _mixed_rank_nongaussian_mode(y, trials, loading, intercept, exponential)
    any(exponential) ||
        return _laplace_mode(Poisson(), y, trials, loading, intercept, LogLink(); tol=1e-12, maxiter=150)
    counts = .!exponential
    mode = zeros(size(loading, 2))
    function terms(eta)
        all(x -> isfinite(x) && _clamp_eta(x) == x, eta) || return nothing
        mean = exp.(eta)
        all(>=(1e-12), mean) || return nothing
        weight = ifelse.(exponential, y ./ mean, mean)
        # The factorials are constant in the latent mode and are restored
        # in the final Poisson log density.
        density = dot(y[counts], eta[counts]) - sum(eta[exponential]) - sum(weight)
        return (; weight, density)
    end
    for _ in 1:100
        eta = intercept + loading * mode
        current = terms(eta)
        current === nothing && return nothing
        objective = current.density - dot(mode, mode) / 2
        isfinite(objective) || return nothing
        score = ifelse.(exponential, current.weight .- 1, y .- current.weight)
        gradient = loading' * score - mode
        norm(gradient, Inf) <= 1e-10 && return mode
        curvature = cholesky(Symmetric(I + loading' * (current.weight .* loading)); check=false)
        isposdef(curvature) || return nothing
        direction = curvature \ gradient
        eta_direction = loading * direction
        slack = 8eps(Float64) * (1 + abs(objective))
        powers = 0:24
        accepted = findfirst(powers) do power
            step = exp2(-power)
            candidate = mode + step * direction
            next = terms(eta + step * eta_direction)
            return next !== nothing && next.density - dot(candidate, candidate) / 2 >= objective - slack
        end
        accepted === nothing && return nothing
        mode += exp2(-powers[accepted]) * direction
    end
    return nothing
end

function _dispersed_rank_mode_value(family::_MixedRankResponse, y, trials, design, covariance,
                                    beta, log_sd, lift;
                                    traits=mod1.(eachindex(y), length(family.gaussian)))
    all(isfinite, covariance) && all(isfinite, beta) || return nothing
    sigma = exp(only(log_sd))
    variance = sigma^2
    isfinite(variance) && variance > 0 || return nothing
    factor = _rank_covariance_loading(covariance, true)
    factor === nothing && return nothing
    loading = lift === nothing ? factor : lift * factor
    intercept = design * beta
    gaussian = family.gaussian[traits]
    exponential = family.exponential[traits]
    nongaussian = .!gaussian
    counts = nongaussian .& .!exponential

    # Condition on the Gaussian observations exactly, then standardize the
    # resulting Gaussian prior before solving the remaining mode.
    normal_loading = loading[gaussian, :] ./ sigma
    normal_precision = cholesky(Symmetric(I + normal_loading' * normal_loading); check=false)
    isposdef(normal_precision) || return nothing
    normal_mode = normal_precision \ (normal_loading' * ((y[gaussian] - intercept[gaussian]) ./ sigma))
    other_loading = loading[nongaussian, :] / normal_precision.U
    other_intercept = intercept[nongaussian] + loading[nongaussian, :] * normal_mode
    other_mode = _mixed_rank_nongaussian_mode(y[nongaussian], trials[nongaussian], other_loading,
                                              other_intercept, exponential[nongaussian])
    other_mode === nothing && return nothing
    mode = normal_mode + normal_precision.U \ other_mode
    eta = intercept + loading * mode
    all(isfinite, eta) && all(x -> _clamp_eta(x) == x, eta[nongaussian]) || return nothing
    count_mean = exp.(eta[counts])
    all(x -> _clamp_mu(Poisson(), x) == x, count_mean) || return nothing
    exponential_mean = exp.(eta[exponential])
    all(>=(1e-12), exponential_mean) || return nothing
    ratio = y[exponential] ./ exponential_mean
    all(isfinite, ratio) || return nothing
    residual = y - eta
    residual[counts] .= y[counts] .- count_mean
    score = copy(residual)
    score[gaussian] ./= variance
    score[exponential] .= ratio .- 1
    norm(loading' * score - mode, Inf) <= 1e-6 || return nothing
    weight = fill(inv(variance), length(y))
    weight[counts] .= count_mean
    weight[exponential] .= ratio
    weighted_loading = weight .* loading
    curvature = cholesky(Symmetric(I + loading' * weighted_loading); check=false)
    isposdef(curvature) || return nothing
    normal_ll = sum(logpdf.(Normal(0.0, sigma), residual[gaussian]))
    count_ll = sum(logpdf.(Poisson.(count_mean), Int.(y[counts])))
    exponential_ll = -sum(eta[exponential]) - sum(ratio)
    value = normal_ll + count_ll + exponential_ll - (dot(mode, mode) + logdet(curvature)) / 2
    isfinite(value) || return nothing
    return (; value, score, weight, loading, weighted_loading, curvature, gaussian, exponential, residual, variance)
end

_masked_dispersed_rank_point(family::_MixedRankResponse, y, trials, design, covariance, beta, log_sd, lift, traits) =
    _dispersed_rank_mode_value(family, y, trials, design, covariance, beta, log_sd, lift; traits)

function _dispersed_rank_gradient(::_MixedRankResponse, result, y, trials, lift)
    (; gaussian, exponential, residual, variance, score, weight) = result
    weight_eta = ifelse.(gaussian, 0.0, ifelse.(exponential, -weight, weight))
    score_dispersion = ifelse.(gaussian, -2 .* score, 0.0)
    weight_dispersion = ifelse.(gaussian, -2 .* weight, 0.0)
    density_dispersion = ifelse.(gaussian, residual.^2 ./ variance .- 1, 0.0)
    return _dispersed_rank_sensitivities(result, lift, weight_eta, score_dispersion,
                                        weight_dispersion, density_dispersion)
end
