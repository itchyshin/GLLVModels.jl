const _NB2LVVarianceFit = _CountLVVarianceFit{Vector{Float64}}

function _nb2_lv_parts(θ, p, K, q)
    loading_end = p + q*K + rr_theta_len(p, K)
    size_end = loading_end + p
    β, a, Λ, _ = _poisson_lv_parts(view(θ, 1:loading_end), p, K, q)
    sizes = exp.(view(θ, (loading_end+1):size_end))
    d = exp.(view(θ, (size_end+1):length(θ)))
    return β, a, Λ, sizes, d
end

function _nb2_lv_formula_nll(θ, Y, X, K)
    β, a, Λ, sizes, d = _nb2_lv_parts(θ, size(Y, 1), K, size(X, 2))
    all(v -> isfinite(v) && v > 0, sizes) || return Inf
    offset = Λ * (X*a)'
    return -nb_grouped_marginal_loglik_laplace(Y, _poisson_lv_factor(Λ, d), β, sizes;
                                             offset, tol=1e-10, maxiter=200)
end

function _nb2_lv_modes(Y, X, β, a, Λ, sizes, d)
    loadings = _poisson_lv_factor(Λ, d)
    offset = Λ * (X*a)'
    families = [NegativeBinomial(s, 0.5) for s in sizes]
    trials = ones(Int, size(Y, 1))
    return hcat((first(_nb_grouped_site_mode(families, view(Y, :, i), trials,
                  loadings, β, LogLink(); offset=view(offset, :, i), tol=1e-10, maxiter=200))
                 for i in axes(Y, 2))...)
end

function _nb2_lv_start(Y, X, K)
    empirical = log.(Y .+ 0.5)
    predictor_mean = mean(X; dims=1)
    centered_X = X .- predictor_mean
    response_mean = mean(empirical; dims=2)
    centered_Y = empirical .- response_mean
    slopes = (centered_X \ centered_Y')'
    residuals = centered_Y .- slopes*centered_X'
    _, loadings = _grouped_warm_start(residuals, K, nothing, nothing)
    Λ = _lower_triangular_loadings(0.65 .* loadings)
    a = (pinv(Λ) * slopes)'
    # Empirical log-count means are biased down by count variation.
    β = vec(response_mean .- slopes*predictor_mean') .+ 0.25
    return vcat(β, vec(a), pack_lambda(Λ), zeros(size(Y, 1)))
end

function _fit_quoted_nb2_lv(formula, data; unit, response, trait=nothing,
                           contrasts=Dict{Symbol,Any}(), se::Bool=true,
                           iterations::Integer=500, g_tol::Real=1e-6)
    (; Y, X, K, with_unique, frame, names, labels, unit_names, order, unit_key, label_key) =
        _lv_formula_inputs(formula, data; unit, response, trait, contrasts)
    _require_integer_responses(Y, "NB2 lv formula")
    _require_int_range(Y, "NB2 lv formula")
    counts = Int.(Y)
    p = size(Y, 1)
    objective(t) = _nb2_lv_formula_nll(t, counts, X, K)
    gradient!(dest, t) = ForwardDiff.gradient!(dest, objective, t)
    method = Optim.LBFGS(linesearch=Optim.LineSearches.BackTracking())
    controls = Optim.Options(g_abstol=g_tol, iterations=iterations)
    shared = Optim.optimize(objective, gradient!, _nb2_lv_start(Y, X, K), method, controls)
    result = if with_unique
        start = vcat(Optim.minimizer(shared), fill(log(0.3), p))
        Optim.optimize(objective, gradient!, start, method, controls)
    else
        shared
    end
    θ, ll = Optim.minimizer(result), -Optim.minimum(result)
    isfinite(ll) || throw(ArgumentError("The NB2 latent predictor likelihood is not finite."))
    β, a, Λ, sizes, d = _nb2_lv_parts(θ, p, K, size(X, 2))
    modes = _nb2_lv_modes(counts, X, β, a, Λ, sizes, d)
    fit = _CountLVVarianceFit(collect(β), Λ, Matrix(a), d, modes, θ, ll,
                              Optim.converged(result), sizes)
    return _LVFormulaFit(fit, frame, Y, X, zeros(size(X, 2)), fit.intercept, names,
                         labels, unit_names, order, unit_key, label_key, se)
end

_count_lv_formula_nll(::_NB2LVVarianceFit, θ, Y, X, K) = _nb2_lv_formula_nll(θ, Y, X, K)
_count_lv_link_residual(fit::_NB2LVVarianceFit, object) =
    _link_residual_one.(Ref(NegativeBinomial()), Ref(LogLink()), 0.0, fit.sizes)
