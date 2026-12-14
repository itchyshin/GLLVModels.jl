# The observed likelihood is the Gaussian marginal on selected cells.
function _masked_rank_gaussian_nll(theta, y, design, sources, p, kernels, traits, fixed_sd)
    q = size(design, 2)
    last_source = length(theta) - (fixed_sd === nothing)
    sigma = fixed_sd === nothing ? exp(theta[end]) : fixed_sd
    covariances = _source_trait_covariances(sources, p, view(theta, q+1:last_source))
    covariance = sum(K .* B[traits, traits] for (K, B) in zip(kernels, covariances))
    covariance += sigma^2 * I
    infinity = oftype(zero(eltype(covariance)), Inf)
    all(isfinite, covariance) || return infinity
    factor = cholesky(Symmetric(covariance); check=false)
    isposdef(factor) || return infinity
    residual = y - design * view(theta, 1:q)
    return (length(y) * log(2pi) + logdet(factor) + dot(residual, factor \ residual)) / 2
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
                                    g_tol, iterations, optimizer)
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
    objective(theta) = _masked_rank_gaussian_nll(theta, y, design, fitted_sources, p, kernels, traits, fixed_sd)
    method = _optimizer_method(optimizer, Optim.LBFGS(); route="masked Gaussian rank")
    options = Optim.Options(; g_tol=Float64(g_tol), iterations=Int(iterations))
    result = Optim.optimize(objective, initial, method, options; autodiff=:forward)
    estimate = Optim.minimizer(result)
    value = objective(estimate)
    gradient_norm = Inf
    min_eig = NaN
    if isfinite(value)
        gradient = ForwardDiff.gradient(objective, estimate)
        gradient_norm = all(isfinite, gradient) ? norm(gradient, Inf) : Inf
        H = ForwardDiff.hessian(objective, estimate)
        min_eig = all(isfinite, H) ? eigmin(Symmetric(H)) : NaN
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
