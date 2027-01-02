# Per-trait cumulative-link source models. The legacy ordinal
# fitter has its own clamped scalar probabilities and remains independent.
struct OrdinalRankSourcesFit{L<:Link} <: StatsAPI.StatisticalModel
    beta::Vector{Float64}
    trait_covariances::Vector{Matrix{Float64}}
    cutpoints::Vector{Vector{Float64}}
    link::L
    parameters::Vector{Float64}
    loglik::Float64
    observations::Int
    converged::Bool
    gradient_norm::Float64
    optimizer_diagnostics::Vector{NamedTuple}
end

coef(fit::OrdinalRankSourcesFit) = fit.beta
loglikelihood(fit::OrdinalRankSourcesFit) = fit.loglik
nobs(fit::OrdinalRankSourcesFit) = fit.observations
dof(fit::OrdinalRankSourcesFit) = length(fit.parameters)

StatsAPI.coefnames(fit::OrdinalRankSourcesFit) = ["beta[$j]" for j in eachindex(fit.beta)]
isconverged(fit::OrdinalRankSourcesFit) = fit.converged

function Base.show(io::IO, fit::OrdinalRankSourcesFit)
    print(io, "OrdinalRankSourcesFit(link=", nameof(typeof(fit.link)),
          ", traits=", length(fit.beta), ", sources=", length(fit.trait_covariances),
          ", nobs=", nobs(fit), ", dof=", dof(fit), ", logLik=", loglikelihood(fit),
          ", converged=", isconverged(fit), ")")
end

Base.show(io::IO, ::MIME"text/plain", fit::OrdinalRankSourcesFit) = show(io, fit)

# Match OrdinalPerTraitFit, including the fixed zero and NaN padding.
function extract_cutpoints(fit::OrdinalRankSourcesFit)
    counts = length.(fit.cutpoints)
    τ = fill(NaN, length(counts), maximum(counts; init=0))
    for (j, cuts) in enumerate(fit.cutpoints)
        τ[j, 1:length(cuts)] .= cuts
    end
    return (; τ, C=counts .+ 1)
end

_ordinal_rank_logcdf(x, ::LogitLink) = min(x, 0.0) - log1p(exp(-abs(x)))
_ordinal_rank_logcdf(x, ::ProbitLink) = logcdf(Normal(), x)
_ordinal_rank_logccdf(x, link) = _ordinal_rank_logcdf(-x, link)

# Match the native log-scale underflow rule, without the legacy Julia floor.
const _ORDINAL_RANK_LOG_FLOOR = log(1e-300)
const _ORDINAL_RANK_SATURATED = (; logmass=_ORDINAL_RANK_LOG_FLOOR, score=0.0, weight=0.0, weight_eta=0.0,
    density_lower=0.0, density_upper=0.0, score_lower=0.0, score_upper=0.0, weight_lower=0.0, weight_upper=0.0)
const _ORDINAL_RANK_UNMEASURED = merge(_ORDINAL_RANK_SATURATED, (; logmass=0.0))

# The native log-difference ceiling only acts when two log endpoints are
# indistinguishable at working precision. Its clipped factor is constant.
const _ORDINAL_RANK_LOG_DIFF_CEILING = -1.2e-16

function _ordinal_rank_interval(lower, upper, link)
    if !(lower < upper)
        return (; logmass=-Inf, clipped=false, right_tail=false, leading=-Inf)
    elseif lower == -Inf || upper == Inf
        logmass = lower == -Inf ? _ordinal_rank_logcdf(upper, link) : _ordinal_rank_logccdf(lower, link)
        return (; logmass, clipped=false, right_tail=false, leading=logmass)
    end
    right_tail = lower > -upper
    if link isa LogitLink
        # F(u) − F(l) = F(u) (1 − F(l)) (1 − exp(l − u)).
        leading = _ordinal_rank_logcdf(upper, link) + _ordinal_rank_logccdf(lower, link)
        difference = lower - upper
    else
        leading, other = right_tail ? (_ordinal_rank_logccdf(lower, link), _ordinal_rank_logccdf(upper, link)) :
                                      (_ordinal_rank_logcdf(upper, link), _ordinal_rank_logcdf(lower, link))
        leading == -Inf && return (; logmass=-Inf, clipped=false, right_tail, leading)
        difference = other - leading
    end
    logmass = leading + log(-expm1(min(difference, _ORDINAL_RANK_LOG_DIFF_CEILING)))
    return (; logmass, clipped=difference > _ORDINAL_RANK_LOG_DIFF_CEILING, right_tail, leading)
end

function _ordinal_rank_cell(lower, upper, link::LogitLink)
    (; logmass, clipped) = _ordinal_rank_interval(lower, upper, link)
    lower < upper && logmass < _ORDINAL_RANK_LOG_FLOOR && return _ORDINAL_RANK_SATURATED
    logFl, logFu = _ordinal_rank_logcdf(lower, link), _ordinal_rank_logcdf(upper, link)
    logQl, logQu = _ordinal_rank_logccdf(lower, link), _ordinal_rank_logccdf(upper, link)
    logfl, logfu = logFl + logQl, logFu + logQu
    fl, fu = exp(logfl), exp(logfu)
    fpl, fpu = fl * (exp(logQl) - exp(logFl)), fu * (exp(logQu) - exp(logFu))
    score = exp(logFl) - exp(logQu)
    density_lower = clipped ? -exp(logFl) : -exp(logfl-logmass)
    density_upper = clipped ? exp(logQu) : exp(logfu-logmass)
    return (; logmass, score, weight=fl+fu, weight_eta=-(fpl+fpu), density_lower, density_upper,
        score_lower=fl, score_upper=fu, weight_lower=fpl, weight_upper=fpu)
end

function _ordinal_rank_cell(lower, upper, link::ProbitLink)
    # An unrestricted interval has unit mass and no endpoint derivatives.
    lower == -Inf && upper == Inf && return _ORDINAL_RANK_UNMEASURED
    (; logmass, clipped, right_tail, leading) = _ordinal_rank_interval(lower, upper, link)
    lower < upper && logmass < _ORDINAL_RANK_LOG_FLOOR && return _ORDINAL_RANK_SATURATED
    density_logmass = logmass
    if clipped
        density_logmass = leading
        lower, upper = right_tail ? (lower, Inf) : (-Inf, upper)
    end
    A = isfinite(lower) ? exp(logpdf(Normal(), lower) - density_logmass) : 0.0
    B = isfinite(upper) ? exp(logpdf(Normal(), upper) - density_logmass) : 0.0
    # Factor differences of endpoint density ratios when both bounds are
    # finite. This avoids cancellation when the two cutpoints are close.
    if isfinite(lower) && isfinite(upper)
        width = upper - lower
        square_difference = width * (upper + lower)
        log_ratio = -square_difference / 2
        score = log_ratio > 0 ? B * expm1(-log_ratio) : -A * expm1(log_ratio)
        first_difference = -lower * score + width * B
        second_difference = (lower^2 - 1) * score - square_difference * B
    else
        score = A - B
        first_difference = isfinite(lower) ? -lower * A : upper * B
        second_difference = isfinite(lower) ? (lower^2 - 1) * A : -(upper^2 - 1) * B
    end
    weight = score^2 + first_difference
    weight_eta = -second_difference - 3score * first_difference - 2score^3
    score_lower = isfinite(lower) ? A * (score - lower) : 0.0
    score_upper = isfinite(upper) ? B * (upper - score) : 0.0
    weight_lower = isfinite(lower) ? 2score * score_lower + A * (lower^2 - 1 + first_difference) : 0.0
    weight_upper = isfinite(upper) ? 2score * score_upper - B * (upper^2 - 1 + first_difference) : 0.0
    return (; logmass, score, weight, weight_eta, density_lower=-A, density_upper=B,
             score_lower, score_upper, weight_lower, weight_upper)
end

function _ordinal_rank_mode_value(Y, loading, beta, cutpoints, link)
    p, n = size(Y)
    all(isfinite, beta) || return nothing
    # Zero is internal only. Unmeasured cells have unit likelihood and zero
    # derivatives, while retaining the original source projection geometry.
    codes = vec(Y)
    lower = Vector{Float64}(undef, length(Y))
    upper = similar(lower)
    for i in 1:n, j in 1:p
        c, cuts = Y[j, i], cutpoints[j]
        iszero(c) && continue
        cell = (i - 1) * p + j
        lower[cell] = c == 1 ? -Inf : cuts[c-1] - beta[j]
        upper[cell] = c > length(cuts) ? Inf : cuts[c] - beta[j]
    end
    function at_mode(z)
        shift = loading * z
        terms = map(eachindex(codes)) do cell
            iszero(codes[cell]) ? _ORDINAL_RANK_UNMEASURED :
                _ordinal_rank_cell(lower[cell] - shift[cell], upper[cell] - shift[cell], link)
        end
        joint = sum(t -> t.logmass, terms) - dot(z, z) / 2
        score = getproperty.(terms, :score)
        gradient = loading' * score - z
        return (; terms, joint, score, gradient)
    end

    z = zeros(size(loading, 2))
    at = at_mode(z)
    for _ in 1:100
        isfinite(at.joint) && all(isfinite, at.gradient) || return nothing
        weight = getproperty.(at.terms, :weight)
        all(isfinite, weight) || return nothing
        weighted_loading = weight .* loading
        precision = Symmetric(I + loading' * weighted_loading)
        curvature = cholesky(precision; check=false)
        isposdef(curvature) || return nothing
        mode_gradient = norm(at.gradient, Inf)
        if mode_gradient <= 1e-10
            resolution = sqrt(eps(Float64)) * max(1.0, opnorm(precision, Inf))
            isposdef(Symmetric(precision - resolution * I)) || return nothing
            value = at.joint - logdet(curvature) / 2
            return (; value, at.terms, at.score, weight, loading, weighted_loading, curvature, mode_gradient)
        end
        step = curvature \ at.gradient
        slack = 4eps(Float64) * (1 + abs(at.joint))
        accepted = false
        for backtrack in 0:30
            trial_mode = z + exp2(-backtrack) .* step
            trial = at_mode(trial_mode)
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

function _ordinal_rank_cutpoints(logspacings, levels)
    offset = 0
    cuts = map(levels) do K
        increments = exp.(view(logspacings, offset+1:offset+K-2))
        offset += K - 2
        return vcat(0.0, cumsum(increments))
    end
    return cuts
end

function _ordinal_rank_cutpoint_gradient!(gradient, Y, levels, result, sensitivities, logspacings)
    p, n = size(Y)
    cuts = [zeros(K - 1) for K in levels]
    for i in 1:n, j in 1:p
        cell = (i - 1) * p + j
        c = Y[j, i]
        iszero(c) && continue
        terms = result.terms[cell]
        posterior_half = sensitivities.posterior_diag[cell] / 2
        adjoint = sensitivities.mode_adjoint[cell]
        if c > 1
            cuts[j][c-1] += terms.density_lower - posterior_half * terms.weight_lower - adjoint * terms.score_lower
        end
        if c < levels[j]
            cuts[j][c] += terms.density_upper - posterior_half * terms.weight_upper - adjoint * terms.score_upper
        end
    end
    # Each increasing spacing enters this and every subsequent cutpoint.
    offset = 0
    for j in 1:p
        total = 0.0
        for k in levels[j]-1:-1:2
            total += cuts[j][k]
            gradient[offset+k-1] = -exp(logspacings[offset+k-1]) * total
        end
        offset += levels[j] - 2
    end
    return gradient
end

function _ordinal_rank_fg!(F, gradient, theta, Y, levels, projected, sources, p;
                           link=LogitLink(), lift=nothing, kernel_factors)
    covariance_end = length(theta) - sum(K -> K - 2, levels)
    coordinates = view(theta, p+1:covariance_end)
    logspacings = view(theta, covariance_end+1:length(theta))
    cuts = _ordinal_rank_cutpoints(logspacings, levels)
    valid = all(c -> all(isfinite, c) && all(>(0), diff(c)), cuts)
    loading = valid ? _rank_source_loading(sources, p, coordinates, kernel_factors, lift) : nothing
    result = loading === nothing ? nothing : _ordinal_rank_mode_value(Y, loading, view(theta, 1:p), cuts, link)
    if result === nothing
        gradient === nothing || fill!(gradient, NaN)
        return F === nothing ? nothing : Inf
    end
    if gradient !== nothing
        sensitivities = _dispersed_rank_base_sensitivities(result, lift, getproperty.(result.terms, :weight_eta))
        view(gradient, 1:p) .= -vec(sum(reshape(sensitivities.mean_score, p, :); dims=2))
        _laplace_rank_covariance_gradient!(view(gradient, p+1:covariance_end), coordinates,
                                            sensitivities.covariance_score, projected, sources, p)
        _ordinal_rank_cutpoint_gradient!(view(gradient, covariance_end+1:length(theta)),
                                         Y, levels, result, sensitivities, logspacings)
    end
    return F === nothing ? nothing : -result.value
end

function _ordinal_rank_levels(Y; mask=nothing, caller="structured ordinal rank selection")
    Y isa AbstractMatrix && !isempty(Y) ||
        throw(ArgumentError("$caller requires a nonempty trait-by-unit matrix"))
    mask === nothing || (mask isa AbstractMatrix{Bool} && axes(mask) == axes(Y)) ||
        throw(ArgumentError("$caller requires a Boolean mask matching the response matrix"))
    _check_ordinal_levels(Y, mask; caller)
    return map(axes(Y, 1)) do j
        row = view(Y, j, :)
        measured = mask === nothing ? row : row[view(mask, j, :)]
        any(ismissing, measured) &&
            throw(ArgumentError("$caller found a missing measured response in trait row $j. Mark it unobserved in mask."))
        K = length(unique(measured))
        K >= 2 && minimum(measured) == 1 && maximum(measured) == K ||
            throw(ArgumentError("$caller requires contiguous levels starting at 1 and at least two measured levels in trait row $j"))
        K
    end
end

_ordinal_rank_codes(Y, ::Nothing) = Int.(Y)
_ordinal_rank_codes(Y, mask) = map((y, observed) -> observed ? Int(y) : 0, Y, mask)

function _ordinal_rank_start(Y, levels, sources, link)
    p = size(Y, 1)
    beta = zeros(p)
    logspacings = Float64[]
    for j in 1:p
        counts = zeros(Int, levels[j])
        for c in view(Y, j, :)
            iszero(c) && continue
            counts[c] += 1
        end
        cdf_points = cumsum(counts)[1:end-1] ./ sum(counts)
        quantiles = _ord_quantile.(cdf_points, Ref(link))
        beta[j] = -first(quantiles)
        append!(logspacings, log.(diff(quantiles)))
    end
    for source in sources
        if source.mode === :latent
            append!(beta, pack_lambda(Matrix(Diagonal(fill(0.3, p)))[:, 1:source.rank]))
        end
        append!(beta, fill(log(0.4), source.common ? 1 : p))
    end
    return [beta; logspacings]
end

function _ordinal_rank_controls(g_tol, iterations, optimizer)
    g_tol isa Real && !(g_tol isa Bool) && isfinite(g_tol) && g_tol > 0 ||
        throw(ArgumentError("structured ordinal g_tol must be finite and positive"))
    iterations isa Real && !(iterations isa Bool) && isinteger(iterations) &&
        0 <= iterations <= typemax(Int) ||
        throw(ArgumentError("structured ordinal iterations must be a nonnegative integer"))
    if optimizer isa Union{Symbol,AbstractString}
        name = lowercase(String(optimizer))
        name in ("lbfgs", "bfgs") ||
            throw(ArgumentError("structured ordinal optimizer must be lbfgs or bfgs"))
        optimizer = Symbol(name)
    end
    optimizer === nothing || optimizer isa Union{Symbol,Optim.LBFGS,Optim.BFGS} ||
        throw(ArgumentError("structured ordinal optimizer must be nothing, lbfgs, bfgs or an Optim LBFGS or BFGS instance"))
    return Int(iterations), optimizer
end

function _fit_ordinal_rank_sources(Y, levels, sources, link; g_tol, iterations, optimizer)
    p, n = size(Y)
    isempty(sources) && throw(ArgumentError("supply at least one fitted covariance source"))
    all(s -> s.mode === :indep || s.mode === :latent && s.unique, sources) ||
        throw(ArgumentError("structured ordinal rank selection requires trait-specific or common source uniqueness"))
    iterations, optimizer = _ordinal_rank_controls(g_tol, iterations, optimizer)
    projected = [s.projection * s.covariance * s.projection' for s in sources]
    observed = Y .!= 0
    complete = all(observed)
    function independent_variance(kernel)
        diagonal = Matrix{Float64}(I, size(kernel)...) .* (tr(kernel) / size(kernel, 1))
        return isapprox(kernel, diagonal; rtol=1e-10, atol=0)
    end
    for (source, kernel) in zip(sources, projected)
        independent = if complete
            independent_variance(kernel)
        else
            by_trait = map(eachrow(observed)) do measured
                independent_variance(kernel[measured, measured])
            end
            source.common ? all(by_trait) : any(by_trait)
        end
        independent && throw(ArgumentError("ordinal covariance source $(source.name) projects to independent observation-level variance; use a correlated or replicated source"))
    end
    if complete
        rank(hcat(vec.(projected)...)) == length(sources) ||
            throw(ArgumentError("projected covariance sources must be linearly independent"))
    else
        cells = findall(observed)
        _check_masked_canonical_source_diagonals(projected, sources,
            (; units=getindex.(cells, 2), traits=getindex.(cells, 1)), p, "structured ordinal")
    end
    projected, lift = _rank_source_span(sources, projected, p)
    kernel_factors = _rank_kernel_factors(sources, lift, p)
    fg!(F, g, theta) = _ordinal_rank_fg!(F, g, theta, Y, levels, projected, sources, p;
                                        link, lift, kernel_factors)
    initial = _ordinal_rank_start(Y, levels, sources, link)
    isfinite(fg!(true, nothing, initial)) || throw(ArgumentError("initial ordinal Laplace likelihood is unavailable"))
    default = Optim.LBFGS(linesearch=Optim.LineSearches.BackTracking())
    method = _optimizer_method(optimizer, default; route="structured ordinal rank")
    controls = Optim.Options(; g_tol, iterations)
    diagnostics = NamedTuple[]
    function attempt(method, start, start_kind)
        result = Optim.optimize(Optim.only_fg!(fg!), start, method, controls)
        theta = Optim.minimizer(result)
        gradient = similar(theta)
        value = fg!(true, gradient, theta)
        residual = norm(gradient, Inf)
        ok = Optim.converged(result) && isfinite(value) && isfinite(residual) && residual <= g_tol
        termination = isdefined(Optim, :termination_code) ? string(Optim.termination_code(result)) : "unavailable"
        push!(diagnostics, (; start_kind, optimizer=string(nameof(typeof(method))), termination,
                             iterations=Optim.iterations(result), loglik=-value, gradient=residual, accepted=ok, message=""))
        return (; theta, value, gradient=residual, ok)
    end
    best = attempt(method, initial, :initial)
    if optimizer === nothing && !best.ok && isfinite(best.value) && iterations > 0
        for (start_kind, linesearch) in ((:warm, Optim.LineSearches.HagerZhang()),
                                        (:warm_backtracking, Optim.LineSearches.BackTracking()))
            warm = Optim.BFGS(; linesearch)
            retry = try
                attempt(warm, best.theta, start_kind)
            catch err
                err isa InterruptException && rethrow()
                push!(diagnostics, (; start_kind, optimizer="BFGS", termination="Error", iterations=missing,
                                     loglik=missing, gradient=missing, accepted=false, message=sprint(showerror, err)))
                nothing
            end
            retry === nothing && continue
            if retry.value <= best.value + 1e-8 && (retry.ok || retry.value < best.value)
                best = retry
            end
            best.ok && break
        end
    end
    covariance_end = length(best.theta) - sum(K -> K - 2, levels)
    covariances = _source_trait_covariances(sources, p, view(best.theta, p+1:covariance_end))
    cuts = _ordinal_rank_cutpoints(view(best.theta, covariance_end+1:length(best.theta)), levels)
    return OrdinalRankSourcesFit(best.theta[1:p], covariances, cuts, link, best.theta, -best.value,
                                 count(observed), best.ok, best.gradient, diagnostics)
end


function _ordinal_rank_cv_point(Y, sources, fit)
    p = size(Y, 1)
    projected = [s.projection * s.covariance * s.projection' for s in sources]
    _, lift = _rank_source_span(sources, projected, p)
    covariance_end = length(fit.parameters) - sum(cuts -> length(cuts) - 1, fit.cutpoints)
    coordinates = view(fit.parameters, p+1:covariance_end)
    loading = _rank_source_loading(sources, p, coordinates, _rank_kernel_factors(sources, lift, p), lift)
    loading === nothing && error("ordinal predictive covariance factor could not be verified")
    point = _ordinal_rank_mode_value(Y, loading, fit.beta, fit.cutpoints, fit.link)
    point === nothing && error("ordinal predictive conditional mode or signed curvature could not be verified")
    return point
end

# The final parameters are trait-ordered log spacings, excluding each zero anchor.
function _check_ordinal_rank_cutpoints(fit, levels)
    length.(fit.cutpoints) == levels .- 1 ||
        throw(ArgumentError("ordinal training cutpoints do not match the training category map"))
    free = sum(K -> K - 2, levels)
    offset = length(fit.parameters) - free
    offset >= length(levels) ||
        throw(ArgumentError("ordinal training fit is missing cutpoint parameters"))
    rebuilt = _ordinal_rank_cutpoints(view(fit.parameters, offset+1:length(fit.parameters)), levels)
    for (j, cuts) in enumerate(fit.cutpoints)
        iszero(first(cuts)) && all(isfinite, cuts) && all(>(0), diff(cuts)) &&
            all(isfinite, rebuilt[j]) && all(>(0), diff(rebuilt[j])) &&
            all(isapprox.(cuts, rebuilt[j]; rtol=1e-12, atol=0)) ||
            throw(ArgumentError("ordinal training cutpoints for trait $j must start at zero, increase strictly and match the fitted log spacings"))
    end
end

function _structured_ordinal_cv_point(Y, training, sources, fit_candidate; mask=nothing)
    Y isa AbstractMatrix || throw(ArgumentError("ordinal fold requires a trait-by-unit matrix"))
    training isa AbstractVector || throw(ArgumentError("ordinal training columns must be a vector"))
    if training isa AbstractVector{Bool}
        length(training) == size(Y, 2) || throw(ArgumentError("ordinal training mask must match the measurement columns"))
        training = findall(training)
    end
    !isempty(training) && allunique(training) &&
        all(i -> i isa Integer && !(i isa Bool) && i in axes(Y, 2), training) ||
        throw(ArgumentError("ordinal training columns must be distinct, nonempty and in range"))
    length(training) < size(Y, 2) || throw(ArgumentError("ordinal fold requires held measurement columns"))
    mask === nothing || (mask isa AbstractMatrix{Bool} && axes(mask) == axes(Y)) ||
        throw(ArgumentError("ordinal fold requires a Boolean mask matching the response matrix"))
    training_data = Y[:, training]
    train_mask = mask === nothing ? nothing : mask[:, training]
    levels = _ordinal_rank_levels(training_data; mask=train_mask, caller="structured ordinal training fold")
    held = setdiff(axes(Y, 2), training)
    mask !== nothing && !any(view(mask, :, held)) &&
        error("ordinal fold has no observed held responses")
    for (j, K) in enumerate(levels)
        for i in held
            (mask === nothing || mask[j, i]) || continue
            c = Y[j, i]
            c isa Real && isfinite(c) && isinteger(c) && 1 <= c <= K ||
                throw(ArgumentError("ordinal held category outside the training map 1:$K for trait $j"))
        end
    end
    training_sources = _structured_training_sources(sources, training)
    codes = _ordinal_rank_codes(training_data, train_mask)
    fit = fit_candidate(codes, levels, training_sources)
    fit.converged || error("ordinal training fit did not converge: gradient $(fit.gradient_norm)")
    nobs(fit) == count(!iszero, codes) || error("ordinal training fit returned the wrong observation count")
    _check_ordinal_rank_cutpoints(fit, levels)
    train = _ordinal_rank_cv_point(codes, training_sources, fit)
    isapprox(train.value, loglikelihood(fit); atol=1e-7, rtol=0) ||
        error("ordinal training fit and joint predictive model have different likelihoods")
    joint = _ordinal_rank_cv_point(_ordinal_rank_codes(Y, mask), sources, fit)
    score = joint.value - train.value
    isfinite(score) && score <= 0 ||
        error("ordinal held log probability must be finite and nonpositive; got $score")
    return (; fit, training_loglik=train.value, joint_loglik=joint.value, held_score=score)
end

_structured_ordinal_cv_score(Y, training, sources, fit_candidate; mask=nothing) =
    _structured_ordinal_cv_point(Y, training, sources, fit_candidate; mask).held_score

function _select_ordinal_ranks(Y, mask, sources, link; ranks, criterion, folds, site_groups, sites,
                              tie_atol, g_tol, iterations, optimizer)
    p, n = size(Y)
    iterations, optimizer = _ordinal_rank_controls(g_tol, iterations, optimizer)
    fit_candidate(data, levels, candidate) =
        _fit_ordinal_rank_sources(data, levels, candidate, link; g_tol, iterations, optimizer)
    refit(candidate) = fit_candidate(_ordinal_rank_codes(Y, mask), _ordinal_rank_levels(Y; mask), candidate)
    result = if criterion === :blocked_cv
        observed_units = mask === nothing ? trues(n) : vec(any(mask; dims=1))
        function counts(training)
            held = setdiff(axes(Y, 2), training)
            n_train = count(view(mask, :, training))
            n_held = count(view(mask, :, held))
            groups_train = length(unique(site_groups[training[observed_units[training]]]))
            groups_held = length(unique(site_groups[held[observed_units[held]]]))
            return (; n_train, n_held, groups_train, groups_held)
        end
        function evaluate(candidate, training)
            length(unique(site_groups[training[observed_units[training]]])) >= 2 ||
                error("each ordinal training fold requires at least two groups with measured responses")
            return _structured_ordinal_cv_score(Y, training, candidate, fit_candidate; mask)
        end
        _structured_blocked_grid(evaluate, refit, sources, ranks, folds, p, n, tie_atol;
            groups=site_groups, fold_counts=mask === nothing ? Returns((;)) : counts)
    else
        folds === nothing || throw(ArgumentError("fold assignments require criterion=:blocked_cv"))
        levels = _ordinal_rank_levels(Y; mask)
        codes = _ordinal_rank_codes(Y, mask)
        fit_all(candidate) = fit_candidate(codes, levels, candidate)
        _select_structured_ranks(fit_all, sources, ranks;
            ntraits=p, cells=mask === nothing ? length(Y) : count(mask), sites, criterion, tie_atol)
    end
    return mask === nothing ? result : merge(result, (; observation_mask=copy(mask)))
end
