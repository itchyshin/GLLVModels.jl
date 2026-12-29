struct _CountLVVarianceFit{D}
    intercept::Vector{Float64}
    loadings::Matrix{Float64}
    axis_effects::Matrix{Float64}
    unique_sd::Vector{Float64}
    modes::Matrix{Float64}
    packed::Vector{Float64}
    loglik::Float64
    converged::Bool
    sizes::D
end

const _PoissonLVVarianceFit = _CountLVVarianceFit{Nothing}

function _PoissonLVVarianceFit(intercept, loadings, axis_effects, unique_sd, modes, packed,
                               loglik, converged)
    return _CountLVVarianceFit(intercept, loadings, axis_effects, unique_sd, modes, packed,
                               loglik, converged, nothing)
end

loglikelihood(fit::_CountLVVarianceFit) = fit.loglik

function _poisson_lv_parts(θ, p, K, q)
    effect_end = p + q*K
    loading_end = effect_end + rr_theta_len(p, K)
    β = view(θ, 1:p)
    a = reshape(view(θ, (p+1):effect_end), q, K)
    Λ = unpack_lambda(view(θ, (effect_end+1):loading_end), p, K)
    d = exp.(view(θ, (loading_end+1):length(θ)))
    return β, a, Λ, d
end

_poisson_lv_factor(Λ, d) = isempty(d) ? Λ : hcat(Λ, Diagonal(d))

function _poisson_lv_formula_nll(θ, Y, X, K)
    β, a, Λ, d = _poisson_lv_parts(θ, size(Y, 1), K, size(X, 2))
    offset = Λ * (X*a)'
    return -poisson_marginal_loglik_laplace(Y, _poisson_lv_factor(Λ,d), β;
                                            offset, tol=1e-11, maxiter=200)
end

function _poisson_lv_modes(Y, X, β, a, Λ, d)
    L = _poisson_lv_factor(Λ,d)
    offset = Λ * (X*a)'
    trials = ones(Int,size(Y,1))
    return hcat((_laplace_mode(Poisson(), view(Y,:,i), trials, L, β, LogLink();
                               offset=view(offset,:,i), tol=1e-11, maxiter=200)
                 for i in axes(Y,2))...)
end

function _fit_quoted_poisson_lv(formula, data; unit, response, trait=nothing,
                                contrasts=Dict{Symbol,Any}(), se::Bool=true,
                                iterations::Integer=500, g_tol::Real=1e-6)
    (; Y, X, K, with_unique, frame, names, labels, unit_names, order, unit_key, label_key) =
        _lv_formula_inputs(formula, data; unit, response, trait, contrasts)
    _require_integer_responses(Y, "Poisson lv formula")
    _require_int_range(Y, "Poisson lv formula")
    counts = Int.(Y)
    start = fit_poisson_gllvm(counts; K, X_lv=X, iterations, g_tol)
    θ, ll, converged = start.theta_packed, start.loglik, start.converged
    p = size(counts,1)
    if with_unique
        θ0 = vcat(θ, fill(log(0.2), p))
        objective(t) = _poisson_lv_formula_nll(t, counts, X, K)
        gradient!(dest, t) = ForwardDiff.gradient!(dest, objective, t)
        result = Optim.optimize(objective, gradient!, θ0, Optim.LBFGS(),
                                Optim.Options(g_abstol=g_tol, iterations=iterations))
        θ, ll, converged = Optim.minimizer(result), -Optim.minimum(result), Optim.converged(result)
    end
    isfinite(ll) || throw(ArgumentError("The Poisson latent predictor likelihood is not finite."))
    β, a, Λ, d = _poisson_lv_parts(θ, p, K, size(X, 2))
    modes = _poisson_lv_modes(counts, X, β, a, Λ, d)
    fit = _PoissonLVVarianceFit(collect(β), Λ, Matrix(a), d, modes, θ, ll, converged)
    return _LVFormulaFit(fit, frame, Y, X, zeros(size(X,2)), fit.intercept, names, labels,
                         unit_names, order, unit_key, label_key, se)
end

# Match the triangular loading orientation used in the R report. The raw
# optimizer coordinates remain in their original orientation for inference.
_lv_count_sign(fit) = [iszero(v) ? 1.0 : sign(v) for v in diag(fit.loadings)]
_lv_loadings(fit::_CountLVVarianceFit) = fit.loadings .* _lv_count_sign(fit)'
_lv_coefficients(fit::_CountLVVarianceFit) = fit.axis_effects .* _lv_count_sign(fit)'
_lv_formula_innovation(fit::_CountLVVarianceFit, Y, X) =
    Matrix(fit.modes[1:size(fit.loadings,2), :]') .* _lv_count_sign(fit)'
_lv_response_effect_extractor(::_CountLVVarianceFit) = _lv_effects_from_packed

function _lv_axis_extractor(fit::_CountLVVarianceFit)
    signs = _lv_count_sign(fit)
    return (t,p,K,q) -> vec(reshape(view(t,(p+1):(p+K*q)),q,K) .* signs')
end

_count_lv_formula_nll(::_PoissonLVVarianceFit, θ, Y, X, K) = _poisson_lv_formula_nll(θ, Y, X, K)

function _lv_formula_information(object::_LVFormulaFit{<:_CountLVVarianceFit})
    fit = object.fit
    Y, X = Int.(object.response_matrix), object.design
    p, K = size(fit.loadings)
    θ = fit.packed
    objective(t) = _count_lv_formula_nll(fit, t, Y, X, K)
    # The pinned R Wald report uses optimHess: central differences of
    # the gradient with an absolute step of 0.001 on the fitted coordinates.
    H = Matrix{Float64}(undef, length(θ), length(θ))
    for j in eachindex(θ)
        plus, minus = copy(θ), copy(θ)
        plus[j] += .001
        minus[j] -= .001
        H[:,j] = (ForwardDiff.gradient(objective,plus) -
                  ForwardDiff.gradient(objective,minus)) / .002
    end
    return H, θ, p, K, size(X,2)
end

function _lv_formula_conditional(object::_LVFormulaFit{<:_CountLVVarianceFit})
    fit = object.fit
    return fit.intercept .+ fit.loadings * (object.design*fit.axis_effects)' .+
           _poisson_lv_factor(fit.loadings,fit.unique_sd) * fit.modes
end

_lv_prediction_scale(::_CountLVVarianceFit, values, scale) = scale === :response ? exp.(values) : values
_lv_predict_type(::_CountLVVarianceFit) = :link
fitted(object::_LVFormulaFit{<:_CountLVVarianceFit}; type=:response) = predict(object; type).est

function _count_lv_link_residual(fit::_PoissonLVVarianceFit, object)
    μ = vec(mean(exp.(_lv_formula_conditional(object)); dims=2))
    return _link_residual_one.(Ref(Poisson()), Ref(LogLink()), μ, nothing)
end

"""
    extract_Sigma(fit::_LVFormulaFit{<:_CountLVVarianceFit}; level=:unit,
                  part=:total, link_residual=:auto)

Report the unit covariance for a Poisson or NB2 latent predictor. With
`link_residual=:auto`, the total adds a log-scale residual on the diagonal.
For Poisson this is `log(1 + 1 / μ)`, using each response's mean conditional
count `μ`. For NB2 it is the trigamma of each response's fitted size.
Pass `link_residual=:none` for the fitted unit covariance alone.
"""
function extract_Sigma(object::_LVFormulaFit{<:_CountLVVarianceFit}; level=:unit,
                       part=:total, link_residual=:auto)
    _replicated_score_tier(level) === :unit ||
        throw(ArgumentError("This count latent predictor fit has one unit tier."))
    component = _sigma_choice(part, "part", ("total", "shared", "unique", "psi"))
    component == "psi" && (component = "unique")
    residual = _sigma_choice(link_residual,"link_residual",("auto","none"))
    fit = object.fit
    labels = object.response_names
    d = isempty(fit.unique_sd) ? zeros(length(labels)) : fit.unique_sd.^2
    meta = (; level="unit", part=component, note=String[])
    component == "unique" && return (; s=_GaussianNamedVector(d,copy(labels)), meta...)
    S = fit.loadings*fit.loadings'
    if component == "total"
        residual == "auto" && (d .+= _count_lv_link_residual(fit, object))
        S += Diagonal(d)
    end
    Σ = _GaussianNamedMatrix(S,copy(labels),Tuple(labels))
    component == "shared" && return (; Sigma=Σ, meta...)
    R = _GaussianNamedMatrix(_cov2cor(S),copy(labels),Tuple(labels))
    return (; Sigma=Σ, R, meta...)
end

function VP(object::_LVFormulaFit{<:_CountLVVarianceFit})
    fit = object.fit
    shared = vec(sum(abs2,fit.loadings;dims=2))
    shares, labels = if isempty(fit.unique_sd)
        hcat(shared), ("rr_B",)
    else
        hcat(shared,fit.unique_sd.^2), ("rr_B","diag_B")
    end
    return _GaussianNamedMatrix(shares ./ sum(shares;dims=2),copy(object.response_names),labels)
end
