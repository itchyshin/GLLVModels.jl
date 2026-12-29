# Fixed-coordinate replay for the structured rank likelihood. It does
# not use the predictor clamp of the fitting objective.
function _compoisson_finite_moments(y, η, ν; audit=false)
    mode = exp(η / ν)
    isfinite(η) && isfinite(mode) && mode <= 0.8 * G._CMP_LOGZ_CAP ||
        throw(DomainError(η, "COM-Poisson predictor exceeds the finite-series domain"))
    support_end = max(64.0, ceil(mode + 16sqrt(mode / ν + 1)))
    support_end <= 50_000 ||
        throw(DomainError(support_end, "COM-Poisson support audit exceeds the series limit"))
    support = 0:Int(support_end)
    pivot = floor(Int, mode)
    log_factorial = G.loggamma(pivot + 1.0)
    centered_logmass(k) = (k - pivot) * η - ν * (G.loggamma(k + 1.0) - log_factorial)
    logweights = map(centered_logmass, support)
    peak = maximum(logweights)
    weights = exp.(logweights .- peak)
    total = sum(weights)
    offset = sum((k - pivot) * p for (k, p) in zip(support, weights)) / total
    variance = sum((k - pivot - offset)^2 * p for (k, p) in zip(support, weights)) / total
    log_normalizer = peak + log(total)
    value = centered_logmass(y) - log_normalizer
    score = y - pivot - offset
    all(isfinite, (value, score, variance)) ||
        throw(DomainError(η, "COM-Poisson finite-series moments are nonfinite"))

    tail_bound = 0.0
    if audit
        # The ratio for the count-weighted fourth moment decreases beyond
        # the last included count. Its geometric envelope bounds all lower moments.
        last_count = last(support)
        log_ratio = η - ν * log(last_count + 1.0) + 4log1p(1 / last_count)
        log_ratio < 0 || throw(DomainError(log_ratio, "COM-Poisson tail is not decreasing"))
        tail_bound = exp(last(logweights) - log_normalizer + 4log(last_count) + log_ratio) /
                     -expm1(log_ratio)
        isfinite(tail_bound) && tail_bound <= 1e-11 ||
            throw(DomainError(tail_bound, "COM-Poisson normalizer tail exceeds the audit tolerance"))
    end
    return (; value, score, variance, tail_bound)
end

function _compoisson_finite_state(y, design, β, ν, z; audit=false)
    η = β + design * z
    rows = map((count, rate) -> _compoisson_finite_moments(count, rate, ν; audit), y, η)
    weights = getproperty.(rows, :variance)
    gradient = design' * getproperty.(rows, :score) - z
    information = Symmetric(design' * (weights .* design) + I)
    joint = sum(row -> row.value, rows) - dot(z, z) / 2
    return (; η, rows, weights, gradient, information, joint)
end

function _compoisson_finite_mode(y, design, β, ν)
    z = zeros(size(design, 2))
    point = _compoisson_finite_state(y, design, β, ν, z)
    isempty(z) && return z, point
    for _ in 1:200
        norm(point.gradient, Inf) <= 1e-7 && return z, point
        step = G._safe_solve(point.information, point.gradient)
        step === nothing && break
        accepted = false
        for halving in 0:24
            proposal = z + step / 2.0^halving
            attempt = try
                _compoisson_finite_state(y, design, β, ν, proposal)
            catch err
                err isa DomainError || rethrow()
                continue
            end
            if attempt.joint >= point.joint - 32eps(Float64) * max(1, abs(point.joint))
                z, point = proposal, attempt
                accepted = true
                break
            end
        end
        accepted || break
    end
    throw(DomainError(norm(point.gradient, Inf), "COM-Poisson finite-series conditional mode is not stationary"))
end

function _compoisson_finite_rank_audit(Y, sources, θ; site_groups)
    cells = G._compoisson_rank_data(Y, sources, site_groups, nothing)
    length(θ) == cells.layout.npar || throw(DimensionMismatch("wrong COM-Poisson rank parameter count"))
    all(isfinite, θ) || throw(DomainError(nothing, "COM-Poisson rank parameters must be finite"))
    ν = exp(θ[end])
    isfinite(ν) && ν > 0 || throw(DomainError(ν, "COM-Poisson exponent must be finite and positive"))
    β = θ[cells.traits]
    blocks = G._compoisson_rank_covariances(θ, cells.layout)
    traits = cells.represented_traits
    covariance = sum(K .* block[traits, traits] for (K, block) in zip(cells.kernels, blocks))
    root = G._compoisson_rank_support(covariance)
    design = root[cells.rows, :]
    z, point = _compoisson_finite_mode(cells.y, design, β, ν)
    correction = isempty(z) ? 0.0 : logdet(cholesky(point.information)) / 2
    value = point.joint - correction

    checked = _compoisson_finite_state(cells.y, design, β, ν, z; audit=true)
    all(>(1e-8), checked.weights) ||
        throw(DomainError(minimum(checked.weights), "COM-Poisson finite-series mode hits the curvature floor"))
    tail_bound = maximum(row -> row.tail_bound, checked.rows)
    normalization = sum(cells.y .* checked.η .- ν .* G.loggamma.(cells.y .+ 1) .-
                        G.compoisson_logz.(checked.η, ν)) - dot(z, z) / 2 - correction
    normalization_gap = abs(normalization - value)
    normalization_gap <= 1e-8 ||
        throw(DomainError(normalization_gap, "COM-Poisson finite-series normalization audit disagrees"))
    return (; value, measured=length(cells.y), support_rank=size(root, 2), represented=length(traits),
            mode_gradient=norm(checked.gradient, Inf), normalization_gap, tail_bound,
            predictor_range=extrema(checked.η))
end
