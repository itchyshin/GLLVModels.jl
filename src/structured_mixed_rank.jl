function _mixed_rank_response(families, ntraits)
    length(families) == ntraits || throw(DimensionMismatch("supply one family per trait row"))
    supported = "mixed structured rank selection supports Normal, Poisson, Exponential and Bernoulli traits, or mixtures among Normal, Poisson and Gamma, NB2 paired with Normal, Poisson, or both, or Normal with Gamma and NB2 and optional Bernoulli traits"
    all(family -> family isa Union{Normal,Poisson,Exponential,Bernoulli,Gamma,NegativeBinomial}, families) ||
        throw(ArgumentError(supported))
    gaussian = BitVector(family isa Normal for family in families)
    poisson = BitVector(family isa Poisson for family in families)
    exponential = BitVector(family isa Exponential for family in families)
    bernoulli = BitVector(family isa Bernoulli for family in families)
    gamma = BitVector(family isa Gamma for family in families)
    nb2 = BitVector(family isa NegativeBinomial for family in families)
    (all(gaussian) || all(poisson) || all(exponential) || all(bernoulli) || all(gamma) || all(nb2)) &&
        throw(ArgumentError("use a single family marker for a homogeneous response matrix"))
    gaussian_gamma_nb2 = any(gaussian) && any(gamma) && any(nb2) && all(gaussian .| gamma .| nb2 .| bernoulli)
    !gaussian_gamma_nb2 && any(gamma) && !all(gaussian .| poisson .| gamma) && throw(ArgumentError(supported))
    !gaussian_gamma_nb2 && any(nb2) && !all(gaussian .| poisson .| nb2) && throw(ArgumentError(supported))
    dispersion_start = Float64[_rank_initial_dispersion(families[i]) for i in findall(gamma .| nb2)]
    all(value -> isfinite(value) && value > 0, dispersion_start) ||
        throw(ArgumentError("mixed rank fitting requires positive finite initial Gamma shapes or NB2 sizes"))
    return _MixedRankResponse(gaussian, exponential, bernoulli, gamma, nb2, dispersion_start)
end

_rank_initial_dispersion(::_MixedRankResponse) = 0.5
_mixed_rank_counts(family) = .!family.gaussian .& .!family.exponential .& .!family.bernoulli .& .!family.gamma

function _check_mixed_rank_held_score(family::_MixedRankResponse, score, label,
                                     held_traits=eachindex(family.gaussian))
    has_density = any(held_traits) do trait
        family.gaussian[trait] || family.exponential[trait] || family.gamma[trait]
    end
    if has_density
        isfinite(score) || error("$label held log density must be finite")
    else
        isfinite(score) && score <= 0 || error("$label held log probability must be finite and nonpositive")
    end
    return nothing
end

function _mixed_rank_fit_dispersion(family::_MixedRankResponse, fit)
    dispersed = zeros(length(fit.shapes) + length(fit.sizes))
    gamma_slots = family.gamma[family.gamma .| family.nb2]
    dispersed[gamma_slots] .= fit.shapes
    dispersed[.!gamma_slots] .= fit.sizes
    return fit.gaussian_sd === nothing ? dispersed : [fit.gaussian_sd; dispersed]
end

function _rank_start_response(family::_MixedRankResponse, Y, N)
    response = Float64.(Y)
    counts = _mixed_rank_counts(family)
    response[counts, :] .= _rank_start_response(Poisson(), Y[counts, :], nothing)
    positive = family.exponential .| family.gamma
    response[positive, :] .= _rank_start_response(Exponential(), Y[positive, :], nothing)
    response[family.bernoulli, :] .= _rank_start_response(Binomial(), Y[family.bernoulli, :], 1)
    return response
end

function _check_mixed_rank_trials(family, N, label)
    N === nothing && return nothing
    any(family.bernoulli) &&
        throw(ArgumentError("$label Bernoulli implicitly uses one trial per measured cell. Omit N"))
    throw(ArgumentError("$label rank fitting does not use trial counts"))
end

function _check_mixed_rank_bernoulli(values, trait, label)
    all(value -> !ismissing(value) && (iszero(value) || isone(value)), values) ||
        throw(ArgumentError("$label requires Bernoulli responses of zero or one in trait row $trait"))
    any(iszero, values) && any(isone, values) ||
        throw(ArgumentError("$label requires Bernoulli responses with both outcomes in trait row $trait"))
    return nothing
end

function _check_mixed_rank_gamma(values, trait, label)
    all(value -> !ismissing(value) && 0 < Float64(value) < Inf, values) ||
        throw(ArgumentError("$label requires positive finite Gamma responses in trait row $trait"))
    return nothing
end

function _laplace_rank_trials(family::_MixedRankResponse, Y, N)
    label = _structured_dispersed_cv_label(family)
    _check_mixed_rank_trials(family, N, label)
    for trait in findall(family.bernoulli)
        _check_mixed_rank_bernoulli(view(Y, trait, :), trait, label)
    end
    for trait in findall(family.gamma)
        _check_mixed_rank_gamma(view(Y, trait, :), trait, label)
    end
    all(y -> isfinite(Float64(y)), Y) ||
        throw(ArgumentError("mixed rank fitting requires finite responses representable as Float64"))
    counts = _mixed_rank_counts(family)
    any(counts) && _laplace_rank_trials(Poisson(), view(Y, counts, :), nothing)
    any(family.exponential) && _laplace_rank_trials(Exponential(), view(Y, family.exponential, :), nothing)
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
    _check_mixed_rank_trials(family, N, label)
    p = size(Y, 1)
    cells = findall(vec(mask))
    traits, units = mod1.(cells, p), cld.(cells, p)
    values = vec(Y)[cells]
    any(ismissing, values) && throw(ArgumentError("$label cannot include missing observed responses"))
    y = Float64.(values)
    gaussian = family.gaussian[traits]
    exponential = family.exponential[traits]
    bernoulli = family.bernoulli[traits]
    gamma = family.gamma[traits]
    all(isfinite, view(y, .!exponential .& .!bernoulli .& .!gamma)) ||
        throw(ArgumentError("$label requires finite observed responses representable as Float64"))
    max_count = min(maxintfloat(Float64), typemax(Int))
    for trait in 1:p
        trait_cells = findall(==(trait), traits)
        isempty(trait_cells) &&
            throw(ArgumentError("$label requires observations for every trait; trait row $trait has none"))
        family.gaussian[trait] && continue
        if family.bernoulli[trait]
            _check_mixed_rank_bernoulli(view(values, trait_cells), trait, label)
            continue
        end
        if family.gamma[trait]
            _check_mixed_rank_gamma(view(y, trait_cells), trait, label)
            continue
        end
        if family.exponential[trait]
            all(i -> 0 < y[i] < Inf, trait_cells) ||
                throw(ArgumentError("$label requires positive finite Exponential responses in trait row $trait"))
            continue
        end
        counts = view(values, trait_cells)
        all(value -> _in_support(:count, value, 1) && value <= max_count, counts) ||
            throw(ArgumentError("$label requires nonnegative exactly representable integer counts in trait row $trait"))
        family_name = family.nb2[trait] ? "NB2" : "Poisson"
        any(>(0), counts) ||
            throw(ArgumentError("$label requires a positive observed count in each $family_name trait; trait row $trait has none"))
    end
    return (; cells, traits, units, y, trials=ones(length(cells)), gaussian, exponential, bernoulli, gamma)
end

function _mixed_masked_rank_start(observed)
    response = copy(observed.y)
    counts = _mixed_rank_counts(observed)
    response[counts] .= _rank_start_response(Poisson(), view(response, counts), nothing)
    positive = observed.exponential .| observed.gamma
    response[positive] .= _rank_start_response(Exponential(), view(response, positive), nothing)
    response[observed.bernoulli] .= _rank_start_response(Binomial(), view(response, observed.bernoulli), 1)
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

function _mixed_rank_bernoulli_terms(y, eta)
    success = linkinv(LogitLink(), eta)
    failure = linkinv(LogitLink(), -eta)
    signed_eta = isone(y) ? eta : -eta
    density = min(signed_eta, 0) - log1p(exp(-abs(signed_eta)))
    weight = success * failure
    score = isone(y) ? failure : -success
    return (; density, score, weight, weight_eta=weight * (failure - success))
end

# After exact Gaussian conditioning, use observed curvature to optimize
# the concave joint log density of the remaining cells.
function _mixed_rank_nongaussian_mode(y, trials, loading, intercept, positive, bernoulli, shapes, nb2, sizes;
                                     exponential, roundoff_refinement=false)
    has_bernoulli = any(bernoulli)
    has_nb2 = any(nb2)
    (any(positive) || has_bernoulli || has_nb2) ||
        return _laplace_mode(Poisson(), y, trials, loading, intercept, LogLink(); tol=1e-12, maxiter=150)
    log_link = .!bernoulli
    counts = log_link .& .!positive .& .!nb2
    refine_roundoff = roundoff_refinement || has_bernoulli || !any(counts)
    mode = zeros(size(loading, 2))
    mode_tolerance = 1e-10
    nb2_y = y[nb2]
    # R's .lv_mixed_laplace evaluates y / mean on the log scale for
    # Exponential cells. Their units need not match the count mean floor.
    bounded = log_link .& .!exponential
    log_amounts = log.(y[exponential])
    function terms(eta; record_scale=false)
        all(isfinite, eta) && all(x -> _clamp_eta(x) == x, view(eta, bounded)) || return nothing
        mean = exp.(ifelse.(bounded, eta, 0.0))
        all(>=(1e-12), mean) || return nothing
        weight = ifelse.(positive, shapes .* (y ./ mean), mean)
        weight[exponential] .= exp.(log_amounts .- eta[exponential])
        score = ifelse.(positive, weight .- shapes, y .- weight)
        binary = _mixed_rank_bernoulli_terms.(view(y, bernoulli), view(eta, bernoulli))
        weight[bernoulli] .= getproperty.(binary, :weight)
        score[bernoulli] .= getproperty.(binary, :score)
        # The final likelihood restores the terms constant in the
        # conditional mode, including count factorials.
        density = dot(y[counts], eta[counts]) - sum(shapes[positive] .* eta[positive]) -
                  sum(view(weight, log_link .& .!nb2)) + sum(cell -> cell.density, binary; init=0.0)
        density_scale = 0.0
        if has_nb2
            nb2_mean = mean[nb2]
            mean_ratio = nb2_mean ./ sizes
            weight[nb2] .= _nb2_observed_weight.(nb2_mean, sizes, nb2_y)
            score[nb2] .= (nb2_y .- nb2_mean) ./ (1 .+ mean_ratio)
            nb2_tail = dot(nb2_y .+ sizes, log1p.(mean_ratio))
            density += dot(nb2_y, eta[nb2]) - nb2_tail
            if record_scale
                density_scale = dot(y[counts], abs.(eta[counts])) + sum(view(weight, counts)) +
                                dot(nb2_y, abs.(eta[nb2])) + nb2_tail
            end
        end
        return (; weight, score, density, density_scale)
    end
    function converged_mode(candidate, refined)
        return refined !== nothing && isfinite(refined.density) &&
               norm(loading' * refined.score - candidate, Inf) <= mode_tolerance
    end
    for _ in 1:100
        eta = intercept + loading * mode
        current = terms(eta)
        current === nothing && return nothing
        objective = current.density - dot(mode, mode) / 2
        isfinite(objective) || return nothing
        gradient = loading' * current.score - mode
        norm(gradient, Inf) <= mode_tolerance && return mode
        curvature = cholesky(Symmetric(I + loading' * (current.weight .* loading)); check=false)
        isposdef(curvature) || return nothing
        direction = curvature \ gradient
        eta_direction = loading * direction
        slack = 8eps(Float64) * (1 + abs(objective))
        if refine_roundoff && !has_nb2 && dot(gradient, direction) <= 2slack
            # At roundoff-scale improvement, verify the final step by its
            # recomputed score instead of comparing rounded objective values.
            candidate = mode + direction
            converged_mode(candidate, terms(intercept + loading * candidate)) && return candidate
        end
        powers = 0:24
        accepted = findfirst(powers) do power
            step = exp2(-power)
            candidate = mode + step * direction
            next = terms(eta + step * eta_direction)
            return next !== nothing && next.density - dot(candidate, candidate) / 2 >= objective - slack
        end
        if has_nb2 && accepted != firstindex(powers)
            # The sum of large NB2 terms can hide the final objective gain.
            # Compare against the magnitudes of the unreduced terms at both
            # points, then require the existing score and precision checks.
            candidate = mode + direction
            refined = terms(intercept + loading * candidate; record_scale=true)
            if converged_mode(candidate, refined)
                penalty = dot(candidate, candidate) / 2
                objective_change = refined.density - penalty - objective
                current_scale = terms(eta; record_scale=true).density_scale + dot(mode, mode) / 2
                roundoff_bound = 8eps(Float64) * (1 + current_scale + refined.density_scale + penalty)
                if isfinite(roundoff_bound) && isfinite(objective_change) && objective_change >= -roundoff_bound
                    precision = Symmetric(I + loading' * (refined.weight .* loading))
                    all(isfinite, precision) && isposdef(cholesky(precision; check=false)) && return candidate
                end
            end
        end
        accepted === nothing && return nothing
        mode += exp2(-powers[accepted]) * direction
    end
    return nothing
end

function _dispersed_rank_mode_value(family::_MixedRankResponse, y, trials, design, covariance,
                                    beta, log_dispersion, lift;
                                    traits=mod1.(eachindex(y), length(family.gaussian)))
    all(isfinite, covariance) && all(isfinite, beta) || return nothing
    has_gaussian = any(family.gaussian)
    length(log_dispersion) == _rank_dispersion_count(family, length(family.gaussian)) || return nothing
    sigma = has_gaussian ? exp(first(log_dispersion)) : nothing
    variance = has_gaussian ? sigma^2 : nothing
    has_gaussian && !(isfinite(variance) && variance > 0) && return nothing
    factor = _rank_covariance_loading(covariance, true)
    factor === nothing && return nothing
    loading = lift === nothing ? factor : lift * factor
    intercept = design * beta
    gaussian = family.gaussian[traits]
    exponential = family.exponential[traits]
    bernoulli = family.bernoulli[traits]
    gamma = family.gamma[traits]
    nb2 = family.nb2[traits]
    positive = exponential .| gamma
    # A shared Gaussian SD, when present, precedes the shape or size
    # coordinates. Assign those coordinates in the original trait order.
    dispersed = family.gamma .| family.nb2
    trait_dispersion = (cumsum(dispersed) .+ Int(has_gaussian)) .* dispersed
    dispersion_index = ifelse.(gaussian, 1, trait_dispersion[traits])
    shapes = ones(length(y))
    shapes[gamma] .= exp.(log_dispersion[dispersion_index[gamma]])
    all(shape -> isfinite(shape) && shape > 0, shapes) || return nothing
    sizes = exp.(log_dispersion[dispersion_index[nb2]])
    all(size -> isfinite(size) && size > 0, sizes) || return nothing
    nongaussian = .!gaussian
    log_link = nongaussian .& .!bernoulli
    counts = log_link .& .!positive .& .!nb2

    mode = if has_gaussian
        # Condition on Gaussian observations and standardize the resulting
        # latent Gaussian prior before solving the remaining mode.
        normal_loading = loading[gaussian, :] ./ sigma
        normal_precision = cholesky(Symmetric(I + normal_loading' * normal_loading); check=false)
        isposdef(normal_precision) || return nothing
        normal_mode = normal_precision \ (normal_loading' * ((y[gaussian] - intercept[gaussian]) ./ sigma))
        other_loading = loading[nongaussian, :] / normal_precision.U
        other_intercept = intercept[nongaussian] + loading[nongaussian, :] * normal_mode
        other_mode = _mixed_rank_nongaussian_mode(y[nongaussian], trials[nongaussian], other_loading,
                                                  other_intercept, positive[nongaussian], bernoulli[nongaussian],
                                                  shapes[nongaussian], nb2[nongaussian], sizes;
                                                  exponential=exponential[nongaussian])
        other_mode === nothing && return nothing
        normal_mode + normal_precision.U \ other_mode
    else
        _mixed_rank_nongaussian_mode(y, trials, loading, intercept, positive, bernoulli, shapes, nb2, sizes;
                                     exponential, roundoff_refinement=true)
    end
    mode === nothing && return nothing
    eta = intercept + loading * mode
    all(isfinite, eta) && all(x -> _clamp_eta(x) == x, eta[log_link .& .!exponential]) || return nothing
    count_mean = exp.(eta[counts])
    all(x -> _clamp_mu(Poisson(), x) == x, count_mean) || return nothing
    gamma_mean = exp.(eta[gamma])
    all(>=(1e-12), gamma_mean) || return nothing
    amount_weight = exp.(log.(y[exponential]) .- eta[exponential])
    gamma_ratio = y[gamma] ./ gamma_mean
    all(isfinite, amount_weight) && all(isfinite, gamma_ratio) || return nothing
    binary = _mixed_rank_bernoulli_terms.(view(y, bernoulli), view(eta, bernoulli))
    residual = y - eta
    residual[counts] .= y[counts] .- count_mean
    score = copy(residual)
    has_gaussian && (score[gaussian] ./= variance)
    score[exponential] .= amount_weight .- 1
    score[gamma] .= shapes[gamma] .* (gamma_ratio .- 1)
    nb2_mean = exp.(eta[nb2])
    score[nb2] .= (y[nb2] .- nb2_mean) ./ (1 .+ nb2_mean ./ sizes)
    score[bernoulli] .= getproperty.(binary, :score)
    norm(loading' * score - mode, Inf) <= 1e-6 || return nothing
    weight = similar(eta)
    has_gaussian && (weight[gaussian] .= inv(variance))
    weight[counts] .= count_mean
    weight[exponential] .= amount_weight
    weight[gamma] .= shapes[gamma] .* gamma_ratio
    weight[nb2] .= _nb2_observed_weight.(nb2_mean, sizes, y[nb2])
    weight[bernoulli] .= getproperty.(binary, :weight)
    weight_eta = ifelse.(gaussian, 0.0, ifelse.(positive, -weight, weight))
    weight_eta[bernoulli] .= getproperty.(binary, :weight_eta)
    weight_eta[nb2] .= _nb2_rank_weight_eta.(weight[nb2], nb2_mean ./ (sizes + nb2_mean))
    weighted_loading = weight .* loading
    curvature = cholesky(Symmetric(I + loading' * weighted_loading); check=false)
    isposdef(curvature) || return nothing
    normal_ll = has_gaussian ? sum(logpdf.(Normal(0.0, sigma), residual[gaussian])) : 0.0
    count_ll = isempty(count_mean) ? 0.0 : sum(logpdf.(Poisson.(count_mean), Int.(y[counts])))
    exponential_ll = -sum(eta[exponential]) - sum(amount_weight)
    gamma_ll = sum(_gamma_logker.(gamma_mean, shapes[gamma], y[gamma]))
    bernoulli_ll = sum(cell -> cell.density, binary; init=0.0)
    nb2_ll = sum(_nb2_logpdf_mean.(nb2_mean, sizes, Int.(y[nb2])))
    value = normal_ll + count_ll + exponential_ll + gamma_ll + bernoulli_ll + nb2_ll -
            (dot(mode, mode) + logdet(curvature)) / 2
    isfinite(value) || return nothing
    return (; value, score, weight, weight_eta, loading, weighted_loading, curvature, gaussian, residual,
            variance, gamma, gamma_mean, shapes, nb2, nb2_mean, sizes, dispersion_index)
end

_masked_dispersed_rank_point(family::_MixedRankResponse, y, trials, design, covariance, beta, log_dispersion, lift, traits) =
    _dispersed_rank_mode_value(family, y, trials, design, covariance, beta, log_dispersion, lift; traits)

function _dispersed_rank_gradient(::_MixedRankResponse, result, y, trials, lift)
    (; gaussian, residual, variance, score, weight, weight_eta, gamma, gamma_mean, shapes, nb2, nb2_mean, sizes) = result
    score_dispersion = zeros(length(y))
    weight_dispersion = zeros(length(y))
    density_dispersion = zeros(length(y))
    if any(gaussian)
        score_dispersion[gaussian] .= -2 .* score[gaussian]
        weight_dispersion[gaussian] .= -2 .* weight[gaussian]
        density_dispersion[gaussian] .= residual[gaussian].^2 ./ variance .- 1
    end
    score_dispersion[gamma] .= score[gamma]
    weight_dispersion[gamma] .= weight[gamma]
    density_dispersion[gamma] .= _gamma_rank_shape_score.(gamma_mean, shapes[gamma], y[gamma])
    if any(nb2)
        families = [NegativeBinomial(size, 0.5) for size in sizes]
        derivatives = _nb2_rank_size_derivatives(y[nb2], trials[nb2], score[nb2], weight[nb2], sizes, nb2_mean,
            families, nb2_mean ./ (sizes + nb2_mean))
        score_dispersion[nb2] .= derivatives.score_dispersion
        weight_dispersion[nb2] .= derivatives.weight_dispersion
        density_dispersion[nb2] .= derivatives.density_dispersion
    end
    return _dispersed_rank_sensitivities(result, lift, weight_eta, score_dispersion,
                                        weight_dispersion, density_dispersion)
end
