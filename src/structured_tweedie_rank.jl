const _TWEEDIE_RANK_POWER_LO = 1 + inv(1 + exp(12.0))
const _TWEEDIE_RANK_POWER_HI = 1 + inv(1 + exp(-12.0))
const _TWEEDIE_RANK_POWER_SPAN = _TWEEDIE_RANK_POWER_HI - _TWEEDIE_RANK_POWER_LO

_tweedie_rank_power(x) = _TWEEDIE_RANK_POWER_LO + _TWEEDIE_RANK_POWER_SPAN / 2 * (1 + x / hypot(1, x))
_tweedie_rank_dpower(x) = _TWEEDIE_RANK_POWER_SPAN / (2 * hypot(1, x)^3)
function _tweedie_rank_raw(power)
    centered = 2 * (power - _TWEEDIE_RANK_POWER_LO) / _TWEEDIE_RANK_POWER_SPAN - 1
    return centered / sqrt(1 - centered^2)
end

struct TweedieRankSourcesFit <: StatsAPI.StatisticalModel
    beta::Vector{Float64}
    trait_covariances::Vector{Matrix{Float64}}
    dispersion::Vector{Float64}
    powers::Vector{Float64}
    parameters::Vector{Float64}
    loglik::Float64
    observations::Int
    converged::Bool
    gradient_norm::Float64
    mode_gradient::Float64
    optimizer_diagnostics::Vector{NamedTuple}
end

loglikelihood(fit::TweedieRankSourcesFit) = fit.loglik
nobs(fit::TweedieRankSourcesFit) = fit.observations
dof(fit::TweedieRankSourcesFit) = length(fit.parameters)

# Tweedie exponential-dispersion kernel and observed Laplace determinant.
# Normalizing constants are independent of the conditional mean and therefore
# do not enter the conditional Newton search.
function _tweedie_rank_mode(y, loading, beta, phi, powers)
    a, b = 1 .- powers, 2 .- powers
    function evaluate(z)
        eta = beta + loading * z
        u = y .* exp.(a .* eta) ./ phi
        v = exp.(b .* eta) ./ phi
        kernel = u ./ a .- v ./ b
        score = u .- v
        penalty = dot(z, z) / 2
        joint = sum(kernel) - penalty
        gradient = loading' * score - z
        return (; eta, u, v, kernel, score, penalty, joint, gradient)
    end
    z = zeros(size(loading, 2))
    point = evaluate(z)
    for _ in 1:100
        isfinite(point.joint) && all(isfinite, point.gradient) || return nothing
        weight = b .* point.v .- a .* point.u
        all(isfinite, weight) || return nothing
        weighted_loading = weight .* loading
        curvature = cholesky(Symmetric(I + loading' * weighted_loading); check=false)
        isposdef(curvature) || return nothing
        mode_gradient = norm(point.gradient, Inf)
        if mode_gradient <= 1e-10
            return (; point..., a, b, weight, weighted_loading, curvature, loading, mode_gradient)
        end
        step = curvature \ point.gradient
        slack = 4eps(Float64) * (1 + abs(point.joint))
        accepted = false
        for backtrack in 0:30
            trial = z + exp2(-backtrack) .* step
            test = evaluate(trial)
            if test.joint > point.joint ||
                    (test.joint >= point.joint - slack && norm(test.gradient, Inf) < mode_gradient)
                z, point, accepted = trial, test, true
                break
            end
        end
        accepted || return nothing
    end
    return nothing
end

function _tweedie_rank_normalizer(y, dispersion, power, free_power, differentiate)
    y == 0 && return (; value=0.0, logphi=0.0, power=0.0)
    differentiate || return (; value=_tweedie_logA(y, dispersion, power), logphi=0.0, power=0.0)
    yf, φf, pf = Float64(y), Float64(dispersion), Float64(power)
    if _tweedie_use_quad(yf, φf, pf)
        # Stirling-factored 97-point trapezoidal rule around j*, matching `_tweedie_logA`
        # without series truncation or log(φ) cancellation at tiny dispersion (#1177).
        nu = (2.0 - pf) / (pf - 1.0)
        one_plus_nu = inv(pf - 1.0)
        jstar = yf^(2.0 - pf) / (φf * (2.0 - pf))
        N = jstar * one_plus_nu
        s0 = sqrt((pf - 1.0) * jstar)
        h = 0.25
        m = -Inf
        for k in -48:48
            dx = (h * k) * s0
            x = jstar + dx
            t = dx / jstar
            fk = N * _tweedie_g(t) - _tweedie_stirling_rem(x) - _tweedie_stirling_rem(x * nu)
            fk > m && (m = fk)
        end
        dnu = -inv((pf - 1.0)^2)
        const_dp = free_power ? (dnu * (pf - 1.0) * log(yf) - nu / (pf - 1.0) + inv(2.0 - pf)) : 0.0
        total = 0.0; weighted_j = 0.0; weighted_power = 0.0
        for k in -48:48
            dx = (h * k) * s0
            x = jstar + dx
            t = dx / jstar
            fk = N * _tweedie_g(t) - _tweedie_stirling_rem(x) - _tweedie_stirling_rem(x * nu)
            w = (abs(k) == 48 ? 0.5 : 1.0) * exp(fk - m)
            total += w
            weighted_j += w * x
            if free_power
                dp_k = x * (const_dp - dnu * (log1p(t) + _tweedie_digamma_minus_log(x * nu)))
                weighted_power += w * dp_k
            end
        end
        rem = -log(yf) + 0.5 * log(nu) - log(2π) + log(h * s0) + m + log(total)
        return (; value=N + rem, logphi=-one_plus_nu * weighted_j / total,
                 power=weighted_power / total)
    end
    # The term weights are those of the native Dunn-Smyth series. Its log
    # derivatives are posterior-weighted derivatives of the log terms.
    nu = (2 - power) / (power - 1)
    log_ratio = log(y) - log(power-1) - log(dispersion)
    a = nu * log_ratio - log(dispersion) - log(2-power)
    dnu = -inv((power-1)^2)
    da = dnu * log_ratio - nu / (power-1) + inv(2-power)
    logterm(j) = j * a - loggamma(j+1.0) - loggamma(j * nu)
    dp(j) = free_power ? j * (da - dnu * digamma(j * nu)) : 0.0
    j = max(1, round(Int, y^(2-power) / (dispersion * (2-power))))
    height = logterm(j)
    while true
        up = logterm(j+1)
        down = j > 1 ? logterm(j-1) : -Inf
        max(up, down) > height || break
        j, height = up >= down ? (j+1, up) : (j-1, down)
    end
    cap = _tweedie_series_cap(j)
    total, weighted_j, weighted_power = 1.0, Float64(j), dp(j)
    for direction in (-1, 1)
        for step in 1:cap
            k = j + direction * step
            k >= 1 || break
            relative = logterm(k) - height
            weight = exp(relative)
            total += weight
            weighted_j += weight * k
            weighted_power += weight * dp(k)
            relative < -37 && break
        end
    end
    return (; value=-log(y) + height + log(total), logphi=-(1+nu) * weighted_j / total,
             power=weighted_power / total)
end

function _tweedie_rank_point(theta, Y, sources, geometry, fixed_power; differentiate=false,
                             observed=nothing, lift=_delta_rank_measurement_lift(geometry.lift, observed))
    p, n = size(Y)
    free_power = fixed_power === nothing
    end_source = length(theta) - (free_power ? 2p : p)
    coordinates = view(theta, p+1:end_source)
    dispersion = exp.(view(theta, end_source+1:end_source+p))
    raw_powers = view(theta, end_source+p+1:length(theta))
    powers = free_power ? _tweedie_rank_power.(raw_powers) : fill(fixed_power, p)
    beta = view(theta, 1:p)
    y, phi, power, intercept = if observed === nothing
        (vec(Y), repeat(dispersion, n), repeat(powers, n), repeat(beta, n))
    else
        traits = observed.traits
        (observed.y, dispersion[traits], powers[traits], beta[traits])
    end
    # In the allowed numerical region, the native summation's 5000 terms on
    # either side include even a wide positive-count series.
    valid = all(isfinite, theta) && all(d -> 1e-6 < d < 1e8, dispersion) &&
        all(i -> y[i] == 0 || y[i]^(2 - power[i]) / (phi[i] * (2 - power[i])) < 1e5, eachindex(y))
    loading = valid ? _rank_source_loading(sources, p, coordinates, geometry.kernel_factors, lift) : nothing
    point = loading === nothing ? nothing : _tweedie_rank_mode(y, loading, intercept, phi, power)
    point === nothing && return nothing
    terms = _tweedie_rank_normalizer.(y, phi, power, free_power, differentiate)
    value = -(point.penalty + logdet(point.curvature) / 2 -
              sum(point.kernel .+ getproperty.(terms, :value)))
    isfinite(value) || return nothing
    return (; point..., terms, value, coordinates, raw_powers, end_source)
end

function _tweedie_rank_trait_gradient!(gradient, derivative, observed)
    if observed === nothing
        gradient .= -vec(sum(reshape(derivative, length(gradient), :); dims=2))
    else
        fill!(gradient, 0)
        for (i, trait) in enumerate(observed.traits)
            gradient[trait] -= derivative[i]
        end
    end
    return gradient
end

function _tweedie_rank_fg!(F, gradient, theta, Y, sources, geometry, fixed_power;
                           observed=nothing, lift=_delta_rank_measurement_lift(geometry.lift, observed))
    point = _tweedie_rank_point(theta, Y, sources, geometry, fixed_power;
                                 differentiate=gradient !== nothing, observed, lift)
    if point === nothing
        gradient === nothing || fill!(gradient, NaN)
        return F === nothing ? nothing : Inf
    end
    if gradient !== nothing
        p = size(Y, 1)
        (; terms, coordinates, raw_powers, end_source) = point
        (; a, b, u, v, eta, score, weight, kernel) = point
        weight_eta = b.^2 .* v .- a.^2 .* u
        sensitivity = _dispersed_rank_base_sensitivities(point, lift, weight_eta)
        _tweedie_rank_trait_gradient!(view(gradient, 1:p), sensitivity.mean_score, observed)
        _laplace_rank_covariance_gradient!(view(gradient, p+1:end_source), coordinates,
            sensitivity.covariance_score, geometry.projected, sources, p)
        phi_derivative = getproperty.(terms, :logphi) .- kernel .+
            sensitivity.posterior_diag ./ 2 .* weight .+ sensitivity.mode_adjoint .* score
        _tweedie_rank_trait_gradient!(view(gradient, end_source+1:end_source+p), phi_derivative, observed)
        if fixed_power === nothing
            density = u .* (inv.(a.^2) .- eta ./ a) .- v .* (inv.(b.^2) .- eta ./ b) .+
                getproperty.(terms, :power)
            power_derivative = density .- sensitivity.posterior_diag ./ 2 .* (score .- eta .* weight) .+
                sensitivity.mode_adjoint .* eta .* score
            power_gradient = view(gradient, end_source+p+1:length(theta))
            _tweedie_rank_trait_gradient!(power_gradient, power_derivative, observed)
            power_gradient .*= _tweedie_rank_dpower.(raw_powers)
        end
    end
    return F === nothing ? nothing : -point.value
end

function _tweedie_rank_start(Y, sources, geometry, power; observed=nothing)
    p = size(Y, 1)
    start, by_group = if observed === nothing
        offset = _tweedie_log_offset(Y, nothing)
        (log.(vec(mean(Y; dims=2))),
         hcat([vec(mean(log.(Y[:, geometry.ids .== g] .+ offset); dims=2)) for g in 1:geometry.sites]...))
    else
        rows = _delta_rank_trait_rows(Y, observed)
        offset = _tweedie_log_offset(reshape(observed.y, :, 1), nothing)
        proxy(y, _) = log(y + offset)
        (log.(mean.(rows)), _structured_rank_measured_group_means(proxy, rows, observed, geometry.ids))
    end
    direction = eigvecs(Symmetric(cov(by_group; dims=2)))[:, end]
    direction[1] < 0 && (direction .*= -1)
    for source in sources
        source.mode === :latent && append!(start, 0.4 .* direction)
        append!(start, fill(log(0.35), p))
    end
    append!(start, zeros(p))
    power === nothing || append!(start, fill(_tweedie_rank_raw(power), p))
    return start
end

# When an objective change is smaller than rounding error, line search can
# stop above the requested gradient tolerance. Take a local Newton step in
# resolved positive-curvature directions and keep it only after rechecking
# the objective and gradient. Near-zero variance directions can be flat.
function _tweedie_rank_refine(fg!, best, g_tol)
    theta = best.theta
    gradient = similar(theta)
    fg!(true, gradient, theta)
    H = zeros(length(theta), length(theta))
    plus_gradient, minus_gradient = similar(theta), similar(theta)
    for j in eachindex(theta)
        plus, minus = copy(theta), copy(theta)
        h = 1e-4 * max(1, abs(theta[j]))
        plus[j] += h
        minus[j] -= h
        fg!(nothing, plus_gradient, plus)
        fg!(nothing, minus_gradient, minus)
        H[:, j] .= (plus_gradient .- minus_gradient) ./ (2h)
    end
    all(isfinite, H) || return best
    spectral = eigen(Symmetric((H + H') / 2))
    cutoff = sqrt(eps(Float64)) * max(1, maximum(abs, spectral.values))
    active = spectral.values .> cutoff
    any(active) || return best
    basis = spectral.vectors[:, active]
    step = -basis * ((basis' * gradient) ./ spectral.values[active])
    norm(step, Inf) <= 0.25 || return best
    for h in (1.0, 0.5, 0.25)
        trial = theta + h * step
        value = fg!(true, gradient, trial)
        residual = norm(gradient, Inf)
        if isfinite(value) && value <= best.value + 1e-8 && residual < best.residual
            return (; theta=trial, value, residual, ok=residual <= g_tol)
        end
    end
    return best
end

function _fit_tweedie_rank_sources(Y, sources, geometry, start_power, fixed_power;
                                  g_tol, iterations, optimizer, observed=nothing)
    p = size(Y, 1)
    lift = _delta_rank_measurement_lift(geometry.lift, observed)
    fg!(F, G, theta) = _tweedie_rank_fg!(F, G, theta, Y, sources, geometry, fixed_power; observed, lift)
    objective(theta) = fg!(true, nothing, theta)
    start = _tweedie_rank_start(Y, sources, geometry, fixed_power === nothing ? start_power : nothing; observed)
    isfinite(objective(start)) || throw(ArgumentError("initial structured Tweedie Laplace likelihood is unavailable"))
    linesearch() = Optim.LineSearches.BackTracking()
    default = Optim.LBFGS(; linesearch=linesearch())
    method = _optimizer_method(optimizer, default; route="structured Tweedie rank")
    options = Optim.Options(; g_tol, iterations)
    diagnostics = NamedTuple[]
    function attempt(method, initial, stage)
        result = Optim.optimize(Optim.only_fg!(fg!), initial, method, options)
        theta = Optim.minimizer(result)
        gradient = similar(theta)
        value = fg!(true, gradient, theta)
        residual = norm(gradient, Inf)
        ok = Optim.converged(result) && isfinite(value) && residual <= g_tol
        push!(diagnostics, (; stage, iterations=Optim.iterations(result), loglik=-value, gradient=residual, ok))
        return (; theta, value, residual, ok)
    end
    function refine_endpoint(endpoint, stage)
        for _ in 1:2
            !endpoint.ok && endpoint.residual <= 100g_tol || break
            refined = _tweedie_rank_refine(fg!, endpoint, g_tol)
            refined.residual < endpoint.residual || break
            endpoint = refined
            push!(diagnostics, (; stage, iterations=1, loglik=-endpoint.value,
                                 gradient=endpoint.residual, ok=endpoint.ok))
        end
        return endpoint
    end
    best = attempt(method, start, :initial)
    if optimizer === nothing && iterations > 0 && !best.ok && isfinite(best.value)
        retry = attempt(Optim.BFGS(; linesearch=linesearch()), best.theta, :warm_retry)
        if retry.value <= best.value + 1e-8 &&
                (retry.ok || retry.residual < best.residual || retry.value < best.value - 1e-8)
            best = retry
        end
        best = refine_endpoint(best, :gradient_refinement)
    end
    boundary(best) = best.ok ? _delta_rank_boundary_start(objective, best.theta, best.value, sources, p) : nothing
    release = boundary(best)
    if optimizer === nothing && iterations > 0
        for _ in 1:2
            release === nothing && break
            retry = attempt(default, release, :variance_release)
            retry = refine_endpoint(retry, :variance_release_refinement)
            retry.ok && retry.value < best.value || break
            best = retry
            release = boundary(best)
        end
    end
    release === nothing || push!(diagnostics, (; stage=:variance_boundary, iterations=missing,
        loglik=-objective(release), gradient=missing, ok=false))

    theta = best.theta
    end_source = length(theta) - (fixed_power === nothing ? 2p : p)
    coordinates = view(theta, p+1:end_source)
    covariance = _source_trait_covariances(sources, p, coordinates)
    phi = exp.(theta[end_source+1:end_source+p])
    powers = fixed_power === nothing ? _tweedie_rank_power.(theta[end_source+p+1:end]) : fill(fixed_power, p)
    point = _tweedie_rank_point(theta, Y, sources, geometry, fixed_power; observed, lift)
    observations = observed === nothing ? length(Y) : length(observed.cells)
    return TweedieRankSourcesFit(theta[1:p], covariance, phi, powers, theta, -best.value, observations,
        best.ok && release === nothing && point !== nothing, best.residual,
        point === nothing ? Inf : point.mode_gradient, diagnostics)
end

function _tweedie_rank_validate_support(Y, label; observed=nothing)
    for (trait, row) in enumerate(_delta_rank_trait_rows(Y, observed))
        length(unique(filter(>(0), row))) >= 2 ||
            throw(ArgumentError("$label requires at least two distinct positive amounts in trait row $trait"))
    end
    return nothing
end

function _tweedie_rank_diagnostic(fit, candidate, p, g_tol, fixed_power)
    free_power = fixed_power === nothing
    dof(fit) == (free_power ? 3p : 2p) + sum(s -> _source_nparams(s, p), candidate) ||
        return "structured Tweedie fit returned the wrong parameter count"
    last(fit.optimizer_diagnostics).stage === :variance_boundary &&
        return "increasing a near-zero source variance improved the structured Tweedie likelihood"
    fit.converged ||
        return "structured Tweedie optimization did not converge (outer gradient $(fit.gradient_norm), target $g_tol)"
    all(>=(0.1), fit.dispersion) || return "structured Tweedie fitted dispersion is below 0.1"
    free_power && !all(x -> _TWEEDIE_RANK_POWER_LO + 1e-5 < x < _TWEEDIE_RANK_POWER_HI - 1e-5, fit.powers) &&
        return "structured Tweedie fitted power reached the numerical boundary"
    return nothing
end

function _tweedie_rank_held_point(theta, Y, candidate, geometry, Y_train, training_geometry, fixed_power, fit_loglik;
                                 mask=nothing, training_mask=nothing)
    observed_training = _delta_rank_observed(Y_train, training_mask)
    train = _tweedie_rank_point(theta, Y_train, candidate, training_geometry, fixed_power; observed=observed_training)
    train !== nothing && isapprox(train.value, fit_loglik; atol=1e-7, rtol=0) ||
        error("structured Tweedie training fit and predictive likelihood disagree")
    observed = _delta_rank_observed(Y, mask)
    joint = _tweedie_rank_point(theta, Y, candidate, geometry, fixed_power; observed)
    joint === nothing && error("structured Tweedie joint Laplace likelihood failed at the training parameters")
    score = joint.value - train.value
    isfinite(score) || error("structured Tweedie held log score is not finite")
    return (; training_loglik=train.value, joint_loglik=joint.value, held_score=score,
             joint_mode_gradient=joint.mode_gradient)
end

function _tweedie_rank_cv_point(Y, candidate, geometry, training, start_power, fixed_power;
                                g_tol, iterations, optimizer, mask=nothing)
    p = size(Y, 1)
    Y_train = Y[:, training]
    training_mask = mask === nothing ? nothing : mask[:, training]
    observed = _delta_rank_observed(Y_train, training_mask)
    observations = observed === nothing ? length(Y_train) : length(observed.cells)
    mask === nothing || observations < count(mask) || error("structured Tweedie fold has no observed held responses")
    label = "structured Tweedie training data"
    _tweedie_rank_validate_support(Y_train, label; observed)
    training_geometry = _delta_rank_training_geometry(geometry, training, p; label="structured Tweedie")
    _delta_rank_validate_measured_groups(training_geometry, observed, candidate, p, label)
    fit = _fit_tweedie_rank_sources(Y_train, candidate, training_geometry, start_power, fixed_power;
                                     g_tol, iterations, optimizer, observed)
    diagnostic = _tweedie_rank_diagnostic(fit, candidate, p, g_tol, fixed_power)
    diagnostic === nothing || error("structured Tweedie training fold: $diagnostic")
    nobs(fit) == observations || error("structured Tweedie training fit returned the wrong observation count")
    point = _tweedie_rank_held_point(fit.parameters, Y, candidate, geometry, Y_train, training_geometry,
                                    fixed_power, loglikelihood(fit); mask, training_mask)
    return (; point..., fit)
end

function _select_tweedie_ranks(Y, sources, family; ranks, criterion, site_groups, tie_atol, mask,
                               X, coefficient_names, N, sigma_eps_fixed, g_tol, iterations, optimizer,
                               link, predictor, folds, power, power_group)
    criterion === :blocked_cv || folds === nothing ||
        throw(ArgumentError("fold assignments require criterion=:blocked_cv"))
    link isa Union{Nothing,LogLink} ||
        throw(ArgumentError("structured Tweedie rank selection requires LogLink()"))
    predictor === nothing && X === nothing && coefficient_names === nothing ||
        throw(ArgumentError("structured Tweedie rank selection uses one log mean intercept per trait"))
    N === nothing && sigma_eps_fixed === nothing ||
        throw(ArgumentError("structured Tweedie rank selection estimates one dispersion per trait and uses no trials"))
    mask === nothing || mask isa AbstractMatrix{Bool} ||
        throw(ArgumentError("structured Tweedie mask must be a Boolean matrix"))
    g_tol > 0 && isfinite(g_tol) && iterations >= 0 ||
        throw(ArgumentError("invalid optimizer tolerance or iteration limit"))
    power_group in (nothing, :shared, :species) ||
        throw(ArgumentError("structured Tweedie power_group must be :shared or :species"))
    free_power = power_group === :species
    free_power && power !== nothing &&
        throw(ArgumentError("power cannot fix a value when power_group=:species estimates per-trait powers"))
    value = power === nothing ? family.p : power
    value isa Real && _TWEEDIE_RANK_POWER_LO <= value <= _TWEEDIE_RANK_POWER_HI ||
        throw(ArgumentError("structured Tweedie power must lie within the native interior power interval"))
    free_power && !(_TWEEDIE_RANK_POWER_LO < value < _TWEEDIE_RANK_POWER_HI) &&
        throw(ArgumentError("structured Tweedie free power must start strictly inside the native power interval"))
    resolved_mask = _derive_obs_mask(mask, Y; caller="structured Tweedie rank selection")
    mask = resolved_mask === nothing || all(resolved_mask) ? nothing : resolved_mask
    values = Float64.(mask === nothing ? Y : Y[mask])
    all(y -> isfinite(y) && y >= 0, values) ||
        throw(ArgumentError("structured Tweedie measured responses must be finite and nonnegative"))
    Y = if mask === nothing
        values
    else
        data = fill(NaN, size(Y))
        data[mask] = values
        data
    end
    observed = _delta_rank_observed(Y, mask)
    label = "structured Tweedie"
    _tweedie_rank_validate_support(Y, label; observed)
    p, n = size(Y)
    _, grid = _structured_rank_grid(sources, ranks, p)
    all(configuration -> all(<=(1), configuration), grid) ||
        throw(ArgumentError("structured Tweedie rank selection supports ranks zero or one"))
    geometry = _delta_rank_sources(sources, site_groups, n, p; label)
    _delta_rank_validate_measured_groups(geometry, observed, sources, p, label)
    fixed_power = free_power ? nothing : Float64(value)
    fit_candidate(candidate) =
        _fit_tweedie_rank_sources(Y, candidate, geometry, Float64(value), fixed_power;
                                   g_tol, iterations, optimizer, observed)
    check_fit(fit, candidate) = _tweedie_rank_diagnostic(fit, candidate, p, g_tol, fixed_power)
    result = if criterion === :blocked_cv
        function evaluate(candidate, training)
            point = _tweedie_rank_cv_point(Y, candidate, geometry, training, Float64(value), fixed_power;
                                           g_tol, iterations, optimizer, mask)
            return point.held_score
        end
        counts(training) = _structured_rank_measured_fold_counts(observed, geometry.ids, training, iszero)
        _structured_blocked_grid(evaluate, fit_candidate, sources, ranks, folds, p, n, tie_atol;
                                  groups=site_groups, check_refit=check_fit,
                                  fold_counts=observed === nothing ? Returns((;)) : counts)
    else
        cells = observed === nothing ? length(Y) : length(observed.cells)
        sites = observed === nothing ? geometry.sites : length(unique(geometry.ids[observed.units]))
        _select_structured_ranks(fit_candidate, sources, ranks; ntraits=p, cells, sites,
                                 criterion, tie_atol, check_fit)
    end
    return mask === nothing ? result : merge(result, (; observation_mask=copy(mask)))
end
