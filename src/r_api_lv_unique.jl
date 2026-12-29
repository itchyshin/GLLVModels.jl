# Gaussian marginal for predictor-informed unit scores with fixed observation
# noise. Response intercepts are profiled by centering both matrices.
struct _GaussianLVVarianceFit
    loadings::Matrix{Float64}
    axis_effects::Matrix{Float64}
    unique_variance::Vector{Float64}
    observation_variance::Float64
    packed::Vector{Float64}
    loglik::Float64
    converged::Bool
end

loglikelihood(fit::_GaussianLVVarianceFit) = fit.loglik

function _gaussian_lv_variance_parts(θ, p, K, q)
    nr = rr_theta_len(p, K)
    mean_end = q*K
    loading_start = length(θ) - nr + 1
    a = reshape(view(θ, 1:mean_end), q, K)
    unique_variance = exp.(2 .* view(θ, (mean_end+1):(loading_start-1)))
    Λ = unpack_lambda(view(θ, loading_start:length(θ)), p, K)
    return a, Λ, unique_variance
end

function _gaussian_lv_variance_nll(θ, Y, X, K, obsvar)
    p, n = size(Y)
    a, Λ, d = _gaussian_lv_variance_parts(θ, p, K, size(X, 2))
    diagonal = isempty(d) ? fill(obsvar, p) : obsvar .+ d
    P = cholesky(Symmetric(Λ*Λ' + Diagonal(diagonal)); check=false)
    issuccess(P) || return oftype(first(θ), Inf)
    E = Y - Λ * (X*a)'
    return (p*n*log(2π) + n*logdet(P) + sum(abs2, P.L \ E)) / 2
end

function _fit_gaussian_lv_variance(Y, X, K, sigma, with_unique; iterations, g_tol)
    obsvar = sigma^2
    isfinite(obsvar) && obsvar > 0 ||
        throw(ArgumentError("The observation variance must be positive and representable."))
    p = size(Y, 1)
    initial = fit_gaussian_gllvm(Y; K, X_lv=X, iterations, g_tol)
    Λ, a = initial.pars.Λ, initial.pars.alpha_lv
    d = if with_unique
        # Start the response variances at the residual variance of the
        # shared-noise fit, excluding the fixed observation part.
        shared = initial.pars.σ_eps^2
        fill(log(sqrt(max(shared - obsvar, 0.01 * shared, obsvar * 1e-4))), p)
    else
        Float64[]
    end
    θ0 = vcat(vec(a), d, pack_lambda(Λ))
    objective(θ) = _gaussian_lv_variance_nll(θ, Y, X, K, obsvar)
    gradient!(dest, θ) = ForwardDiff.gradient!(dest, objective, θ)
    res = Optim.optimize(objective, gradient!, θ0, Optim.LBFGS(),
                         Optim.Options(g_abstol=g_tol, iterations=iterations))
    θ = Optim.minimizer(res)
    isfinite(Optim.minimum(res)) || throw(ArgumentError("The Gaussian latent predictor likelihood is not finite."))
    a, Λ, d = _gaussian_lv_variance_parts(θ, p, K, size(X, 2))
    return _GaussianLVVarianceFit(Λ, Matrix(a), d, obsvar, θ, -Optim.minimum(res), Optim.converged(res))
end

_lv_loadings(fit::GllvmFit) = fit.pars.Λ
_lv_loadings(fit::_GaussianLVVarianceFit) = fit.loadings
_lv_coefficients(fit::GllvmFit) = fit.pars.alpha_lv
_lv_coefficients(fit::_GaussianLVVarianceFit) = fit.axis_effects

function _lv_formula_innovation(fit::GllvmFit, Y, X)
    return getLV(fit, Y; X_lv=X, rotate=false, component=:innovation)
end

function _lv_formula_innovation(fit::_GaussianLVVarianceFit, Y, X)
    Λ, a = fit.loadings, fit.axis_effects
    D = isempty(fit.unique_variance) ? fill(fit.observation_variance, size(Y, 1)) :
        fit.unique_variance .+ fit.observation_variance
    residual = Y - Λ * (X*a)'
    V = Symmetric(Λ*Λ' + Diagonal(D))
    return Matrix((Λ' * (cholesky(V) \ residual))')
end

function _lv_variance_effects_from_packed(θ, p, K, q)
    a, Λ, _ = _gaussian_lv_variance_parts(θ, p, K, q)
    return vec(Λ*a')
end
