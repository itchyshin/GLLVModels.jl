# The observed likelihood is the Gaussian marginal on selected cells.
function _masked_rank_gaussian_nll(theta, y, design, sources, p, kernels, traits, fixed_sd)
    covariance, residual, _, _ = _masked_rank_gaussian_components(theta, y, design, sources, p, kernels, traits, fixed_sd)
    infinity = oftype(zero(eltype(covariance)), Inf)
    all(isfinite, covariance) || return infinity
    factor = cholesky(Symmetric(covariance); check=false)
    isposdef(factor) || return infinity
    return (length(y) * log(2pi) + logdet(factor) + dot(residual, factor \ residual)) / 2
end

function _masked_rank_gaussian_components(theta, y, design, sources, p, kernels, traits, fixed_sd)
    q = size(design, 2)
    last_source = length(theta) - (fixed_sd === nothing)
    sigma = fixed_sd === nothing ? exp(theta[end]) : fixed_sd
    coordinates = view(theta, q+1:last_source)
    covariances = _source_trait_covariances(sources, p, coordinates)
    covariance = sum(K .* B[traits, traits] for (K, B) in zip(kernels, covariances))
    covariance += sigma^2 * I
    residual = y - design * view(theta, 1:q)
    return covariance, residual, sigma, coordinates
end

function _masked_rank_gaussian_fg!(F, gradient, theta, y, design, sources, p, kernels, traits, fixed_sd)
    covariance, residual, sigma, coordinates =
        _masked_rank_gaussian_components(theta, y, design, sources, p, kernels, traits, fixed_sd)
    factor = all(isfinite, covariance) ? cholesky(Symmetric(covariance); check=false) : nothing
    if factor === nothing || !isposdef(factor)
        gradient === nothing || fill!(gradient, NaN)
        return F === nothing ? nothing : Inf
    end
    whitened = factor \ residual
    if gradient !== nothing
        q = size(design, 2)
        gradient[1:q] .= -(design' * whitened)
        covariance_score = (whitened * whitened' - inv(factor)) / 2
        observed = (; units=eachindex(traits), traits)
        _laplace_rank_covariance_gradient!(view(gradient, q+1:q+length(coordinates)), coordinates,
            covariance_score, kernels, sources, p; observed)
        fixed_sd === nothing && (gradient[end] = -2sigma^2 * tr(covariance_score))
    end
    return F === nothing ? nothing : (length(y) * log(2pi) + logdet(factor) + dot(residual, whitened)) / 2
end

function _masked_rank_residual_aliased(sources, kernels, traits, p)
    # Use the span of source trait diagonals on the observed cells.
    # Allow every latent source arbitrary diagonal changes for this check:
    # a mask can hide the off-diagonals that normally restrict those changes.
    patterns = Vector{Float64}[]
    for (source, K) in zip(sources, kernels)
        if source.mode === :indep && source.common
            push!(patterns, vec(K .* (traits .== traits')))
        else
            for trait in 1:p
                indicator = traits .== trait
                push!(patterns, vec(K .* (indicator * indicator')))
            end
        end
    end
    nonzero = filter(v -> !iszero(norm(v)), patterns)
    isempty(nonzero) && return false
    identity = vec(Matrix{Float64}(I, length(traits), length(traits)))
    coordinates = hcat((v / norm(v) for v in nonzero)...)
    projection = coordinates * (pinv(coordinates) * identity)
    return isapprox(projection, identity; rtol=1e-10, atol=0)
end

function _fit_masked_gaussian_rank(Y, mask, sources; X, coefficient_names, sigma_eps_fixed,
                                    g_tol, iterations, optimizer, analytic_gradient=false,
                                    start=nothing)
    p, n = size(Y)
    cells = findall(vec(mask))
    traits = mod1.(cells, p)
    units = cld.(cells, p)
    y = Float64.(vec(Y)[cells])
    D = X === nothing ? _trait_mean_design(p, n) : _source_mean_design(X, p, n)
    design = D[cells, :]
    q = size(design, 2)
    rank(design) == q || throw(ArgumentError("mean design is rank-deficient on the observed cells"))
    names = _source_coefficient_names(coefficient_names, q; default_trait_names=X === nothing)
    fitted_sources = [SourceCovariance(s.covariance, s.projection; name=s.name, mode=s.mode,
        rank=s.mode === :latent ? s.rank : nothing, unique=s.unique, common=s.common) for s in sources]
    kernels = [s.projection[units, :] * s.covariance * s.projection[units, :]'
               for s in fitted_sources]
    if analytic_gradient
        observed = (; units=eachindex(traits), traits)
        _check_masked_canonical_source_diagonals(kernels, fitted_sources, observed, p, "masked Gaussian";
                                                 normalized_rtol=1e-8)
    end
    fixed_sd = sigma_eps_fixed === nothing ? nothing : _source_fixed_sigma(sigma_eps_fixed)
    fixed_sd === nothing && _masked_rank_residual_aliased(fitted_sources, kernels, traits, p) &&
        throw(ArgumentError("the observed-cell diagonal check cannot rule out residual confounding; supply sigma_eps_fixed"))
    beta = design \ y
    if fixed_sd === nothing
        (q >= length(y) || sum(abs2, y - design * beta) == 0) &&
            throw(ArgumentError("mean design fits every observed response; supply sigma_eps_fixed"))
    end
    initial = copy(beta)
    for source in fitted_sources
        if source.mode !== :indep
            k = source.mode === :dep ? p : source.rank
            loadings = [i < j ? 0.0 : i == j ? 0.5 : 0.05 for i in 1:p, j in 1:k]
            append!(initial, pack_lambda(loadings))
        end
        if source.mode === :indep || source.unique
            append!(initial, fill(log(0.25), source.common ? 1 : p))
        end
    end
    fixed_sd === nothing && push!(initial, log(max(std(y) / 2, 0.1)))
    if start !== nothing
        length(start) == length(initial) || throw(DimensionMismatch(
            "masked Gaussian start requires $(length(initial)) parameters"))
        initial = collect(Float64, start)
        all(isfinite, initial) || throw(ArgumentError("masked Gaussian start must be finite"))
    end
    objective(theta) = _masked_rank_gaussian_nll(theta, y, design, fitted_sources, p, kernels, traits, fixed_sd)
    method = _optimizer_method(optimizer, Optim.LBFGS(); route="masked Gaussian rank")
    options = Optim.Options(; g_tol=Float64(g_tol), iterations=Int(iterations))
    fg!(F, gradient, theta) = _masked_rank_gaussian_fg!(F, gradient, theta, y, design, fitted_sources,
                                                       p, kernels, traits, fixed_sd)
    function exact_gradient(theta)
        gradient = similar(theta)
        fg!(nothing, gradient, theta)
        return gradient
    end
    result = if analytic_gradient
        Optim.optimize(Optim.only_fg!(fg!), initial, method, options)
    else
        Optim.optimize(objective, initial, method, options; autodiff=:forward)
    end
    if analytic_gradient && optimizer === nothing && start === nothing && Optim.converged(result)
        current = Optim.minimizer(result)
        value = objective(current)
        start = _masked_canonical_boundary_start(objective, current, value, fitted_sources, p, q)
        if start !== nothing
            retry = Optim.optimize(Optim.only_fg!(fg!), start, method, options)
            candidate = Optim.minimizer(retry)
            if Optim.converged(retry) && objective(candidate) < value - 1e-8 &&
               norm(exact_gradient(candidate), Inf) <= g_tol
                result = retry
            end
        end
    end
    estimate = Optim.minimizer(result)
    value = objective(estimate)
    gradient_norm = Inf
    min_eig = NaN
    if isfinite(value)
        gradient = analytic_gradient ? exact_gradient(estimate) : ForwardDiff.gradient(objective, estimate)
        gradient_norm = all(isfinite, gradient) ? norm(gradient, Inf) : Inf
        H = analytic_gradient ? _grad_fd_hessian(exact_gradient, estimate) : ForwardDiff.hessian(objective, estimate)
        min_eig = H !== nothing && all(isfinite, H) ? eigmin(Symmetric(H)) : NaN
    end
    converged = Optim.converged(result) && gradient_norm <= g_tol
    reason = converged ? :converged : !isfinite(value) ? :invalid_final :
             Optim.iterations(result) >= iterations ? :iteration_limit : :gradient_not_converged
    last_source = length(estimate) - (fixed_sd === nothing)
    trait_covariances = _source_trait_covariances(fitted_sources, p, view(estimate, q+1:last_source))
    sigma = fixed_sd === nothing ? exp(estimate[end]) : fixed_sd
    return GaussianSourcesFit(estimate[1:q], sigma, trait_covariances, fitted_sources, estimate, -value,
        converged, gradient_norm, min_eig, isfinite(min_eig) && min_eig > 0,
        Optim.iterations(result), reason, length(y), fixed_sd !== nothing, D, (p, n), names)
end

# gllvmTMB's Gaussian restart diagnostic applies even with a loose optimizer tolerance.
function _gaussian_restart_eligible(fit)
    return fit.converged && isfinite(fit.loglik) && isfinite(fit.gradient_norm) &&
           fit.gradient_norm < 1e-2
end

function _fit_two_kernel_gaussian_restarts(Y, mask, sources; coefficient_names, sigma_eps_fixed, g_tol,
                                           iterations=500)
    length(sources) == 2 && all(s -> s.mode === :latent && s.rank > 0 && s.unique && !s.common, sources) ||
        throw(ArgumentError("Gaussian kernel restarts require two positive-rank latent sources with trait-specific variances"))
    fixed_sd = _source_fixed_sigma(sigma_eps_fixed)
    p = size(Y, 1)
    means = if mask === nothing
        vec(mean(Y; dims=2))
    else
        [mean(Y[t, view(mask, t, :)]) for t in axes(Y, 1)]
    end
    function reciprocal_start(scale)
        start = copy(means)
        for (source, multiplier) in zip(sources, (scale, inv(scale)))
            loadings = [i < j ? 0.0 : i == j ? 0.5 : 0.05 for i in 1:p, j in 1:source.rank]
            append!(start, pack_lambda(loadings .* multiplier))
            append!(start, fill(log(0.25), p))
        end
        return start
    end
    bfgs = Optim.BFGS(linesearch=Optim.LineSearches.BackTracking())
    stages = (
        (; name=:primary, iterations, optimizer=Optim.LBFGS(), start=nothing),
        (; name=:first_source_smaller, iterations, optimizer=bfgs, start=reciprocal_start(0.5)),
        (; name=:first_source_larger, iterations, optimizer=bfgs, start=reciprocal_start(2.0)),
    )
    attempts = NamedTuple[]
    best = nothing
    chosen_start = nothing
    for (; name, iterations, optimizer, start) in stages  # each attempt gets the full cap
        fit = try
            if mask === nothing
                fit_gaussian_sources(Y; sources, coefficient_names, start,
                                     sigma_eps_fixed=fixed_sd, g_tol, iterations, optimizer)
            else
                _fit_masked_gaussian_rank(Y, mask, sources; X=nothing, coefficient_names,
                                          sigma_eps_fixed=fixed_sd, g_tol, iterations, optimizer,
                                          analytic_gradient=true, start)
            end
        catch err
            err isa Union{PosDefException,SingularException,DomainError,OverflowError} || rethrow()
            push!(attempts, (; name, budget=iterations, iterations=missing, loglik=missing,
                         converged=false, gradient_norm=missing, eligible=false, message=sprint(showerror, err)))
            continue
        end
        eligible = _gaussian_restart_eligible(fit)
        message = fit.converged && !eligible && isfinite(fit.loglik) ?
            "Gaussian kernel restart requires a finite maximum absolute gradient below 0.01" :
            string(fit.stopping_reason)
        push!(attempts, (; name, budget=iterations, fit.iterations, fit.loglik, fit.converged,
                         fit.gradient_norm, eligible, message))
        if eligible && (best === nothing || fit.loglik > best.loglik)
            best = fit
            chosen_start = name
        end
    end
    return (; fit=best, chosen_start, attempts)
end

function _rank_gaussian_restart_fit!(receipts, Y, mask, sources; coefficient_names, sigma_eps_fixed,
                                     g_tol, fold, iterations=500)
    result = _fit_two_kernel_gaussian_restarts(Y, mask, sources; coefficient_names, sigma_eps_fixed, g_tol,
                                               iterations)
    ranks = (; (s.name => s.rank for s in sources)...)
    observations = mask === nothing ? length(Y) : count(mask)
    push!(receipts, (; ranks, fold, observations, result.chosen_start, result.attempts))
    result.fit === nothing && error("No eligible Gaussian kernel fit after three starts")
    return result.fit
end
