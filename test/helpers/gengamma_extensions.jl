# Unexported extensions for scorecard row miss_family_gengamma.
#
# gllvmTMB exports delta_gengamma(), gamma_mix(), lognormal_mix(), and
# nbinom2_mix(), and it documents a latent-variable mean, but the
# multivariate template has no runtime case for any of them (FAM-19 and
# the family registry: blocked, constructor-only). Nothing here is
# exported, and fit_gllvm still refuses gengamma(). Public names stay a
# maintainer decision.
#
# REFERENCE-FORMULA, not a gllvmTMB() fit.
#
# Delta (standard hurdle). Occurrence probability π = logistic(ηz).
# Positive mean μ = exp(ηc). A zero contributes log(1-π). A positive y
# contributes log(π) + gengamma_logpdf(y, μ, σ, Q). The positive part is
# not renormalised: a continuous law has no atom at zero, which is the
# same split DeltaGamma uses. The poisson-link map is a different formula
# and lives in gengamma_delta_variants.jl.
#
# Mixture (Thorson, Stewart & Punt 2011, as named by the constructors).
# Two components share a scale. p is the probability of the larger mean.
# That mean is μ * (exp(log_ratio) + 1), and μ is the smaller mean.
#   gamma:     shape φ, scale = mean/φ
#   lognormal: sdlog = φ, meanlog = log(mean) - φ²/2
#   nbinom2:   size = φ, variance = mean + mean²/φ
#
# Latent K = 1. The site marginal is a 21-node Gauss–Hermite expectation
# under z ~ Normal(0, 1) of the product of Prentice densities. This is
# not a Laplace approximation. Both sides use the same rule.

const _GENGAMMA_GH_N = 21

function _gengamma_delta_logpdf(y::Real, prob::Real, mean::Real, sigma::Real, Q::Real)
    (0 < prob < 1) || return oftype(float(y), NaN)
    if y == 0
        return log1p(-prob)
    elseif y > 0
        lp = gengamma_logpdf(y, mean, sigma, Q)
        isfinite(lp) || return oftype(float(y), lp)
        return log(prob) + lp
    else
        return oftype(float(y), NaN)
    end
end

function _gengamma_delta_loglik(Y::AbstractMatrix{<:Real}, ηz, ηc, σ, Q)
    p, n = size(Y)
    ηzv = _gengamma_per_trait(ηz, p, "ηz")
    ηcv = _gengamma_per_trait(ηc, p, "ηc")
    σv = _gengamma_per_trait(σ, p, "σ")
    Qv = _gengamma_per_trait(Q, p, "Q")
    s = 0.0
    @inbounds for t in 1:p
        prob = inv(1 + exp(-ηzv[t]))
        μ = exp(ηcv[t])
        for i in 1:n
            lp = _gengamma_delta_logpdf(Y[t, i], prob, μ, σv[t], Qv[t])
            isfinite(lp) || return oftype(s, NaN)
            s += lp
        end
    end
    return s
end

function _fit_gengamma_delta_independent(Y::AbstractMatrix{<:Real};
        g_tol::Real = 1e-6, iterations::Integer = 300)
    p, n = size(Y)
    (p >= 1 && n >= 1) || throw(ArgumentError(
        "_fit_gengamma_delta_independent: Y must have at least one trait and one site"))
    ηz = Vector{Float64}(undef, p)
    ηc = Vector{Float64}(undef, p)
    σ = Vector{Float64}(undef, p)
    Q = Vector{Float64}(undef, p)
    loglik = 0.0
    converged = true
    iters = 0
    for t in 1:p
        y = collect(Float64.(@view Y[t, :]))
        all(yi -> yi >= 0 && isfinite(yi), y) || throw(ArgumentError(
            "_fit_gengamma_delta_independent: responses must be finite and >= 0"))
        npos = count(>(0), y)
        (0 < npos < length(y)) || throw(ArgumentError(
            "_fit_gengamma_delta_independent: each trait needs both a zero and a positive value"))
        phat = npos / length(y)
        θ0 = [log(phat / (1 - phat)), log(mean(y[y .> 0])), log(0.5), 0.5]
        function negll(θ)
            prob = inv(1 + exp(-θ[1]))
            μ = exp(θ[2])
            sig = exp(θ[3])
            q = θ[4]
            s = 0.0
            @inbounds for yi in y
                lp = _gengamma_delta_logpdf(yi, prob, μ, sig, q)
                isfinite(lp) || return _NLL_SENTINEL
                s += lp
            end
            return -s
        end
        res = Optim.optimize(negll, θ0, Optim.BFGS(),
            Optim.Options(g_tol = g_tol, iterations = iterations,
                          x_abstol = 1e-12, f_reltol = 1e-14);
            autodiff = :finite)
        θ̂ = Optim.minimizer(res)
        on_edge = !(1 + exp(θ̂[3]) * θ̂[4] > 1e-4)
        ll, conv, it = _fit_objective_verdict(res, negll;
            relative_gradient_tol = g_tol,
            boundary_check_available = true,
            boundary_params = on_edge ? String["Q"] : String[])
        ηz[t] = θ̂[1]
        ηc[t] = θ̂[2]
        σ[t] = exp(θ̂[3])
        Q[t] = θ̂[4]
        loglik += ll
        converged &= conv
        iters += it
    end
    return (ηz = ηz, ηc = ηc, σ = σ, Q = Q, loglik = loglik,
            converged = converged, iterations = iters)
end

function _mix2_logpdf(lp_regular::Real, lp_extreme::Real, prob::Real)
    (0 < prob < 1) || return NaN
    (isnan(lp_regular) || isnan(lp_extreme)) && return NaN
    a = log1p(-prob) + lp_regular
    b = log(prob) + lp_extreme
    m = max(a, b)
    isfinite(m) || return float(m)
    return m + log(exp(a - m) + exp(b - m))
end

function _mix_component_logpdf(kind::Symbol, y::Real, mean::Real, phi::Real)
    (mean > 0 && phi > 0) || return NaN
    if kind === :gamma
        y > 0 || return NaN
        return logpdf(Gamma(phi, mean / phi), y)
    elseif kind === :lognormal
        y > 0 || return NaN
        return logpdf(LogNormal(log(mean) - phi^2 / 2, phi), y)
    elseif kind === :nbinom2
        (y >= 0 && y == round(y)) || return NaN
        return logpdf(NegativeBinomial(phi, phi / (phi + mean)), y)
    else
        throw(ArgumentError("_mix_component_logpdf: kind must be :gamma, :lognormal, or :nbinom2"))
    end
end

function _mix2_obs_logpdf(kind::Symbol, y::Real, mean::Real, phi::Real,
        prob::Real, log_ratio::Real)
    ratio = exp(log_ratio) + 1
    return _mix2_logpdf(
        _mix_component_logpdf(kind, y, mean, phi),
        _mix_component_logpdf(kind, y, mean * ratio, phi),
        prob)
end

function _mix2_loglik(kind::Symbol, y::AbstractVector{<:Real}, mean::Real, phi::Real,
        prob::Real, log_ratio::Real)
    s = 0.0
    @inbounds for yi in y
        lp = _mix2_obs_logpdf(kind, yi, mean, phi, prob, log_ratio)
        isfinite(lp) || return oftype(s, NaN)
        s += lp
    end
    return s
end

function _mix_start_logphi(kind::Symbol)
    kind === :lognormal && return log(0.4)
    (kind === :gamma || kind === :nbinom2) && return log(2.0)
    throw(ArgumentError("_mix_start_logphi: kind must be :gamma, :lognormal, or :nbinom2"))
end

function _fit_mix2_independent(kind::Symbol, y::AbstractVector{<:Real};
        g_tol::Real = 1e-6, iterations::Integer = 300)
    yy = collect(Float64.(y))
    isempty(yy) && throw(ArgumentError("_fit_mix2_independent: y is empty"))
    all(isfinite, yy) || throw(ArgumentError("_fit_mix2_independent: y must be finite"))
    if kind === :nbinom2
        all(yi -> yi >= 0 && yi == round(yi), yy) || throw(ArgumentError(
            "_fit_mix2_independent: nbinom2 responses must be non-negative integers"))
    else
        all(>(0), yy) || throw(ArgumentError(
            "_fit_mix2_independent: gamma and lognormal responses must be positive"))
    end
    # Shared start. p = 0.25 and ratio = exp(0)+1 = 2, so the mixture
    # mean is 1.25 times the regular mean.
    p0 = 0.25
    μ0 = mean(yy) / 1.25
    μ0 > 0 || throw(ArgumentError("_fit_mix2_independent: the start mean is not positive"))
    θ0 = [log(μ0), _mix_start_logphi(kind), log(p0 / (1 - p0)), 0.0]
    function negll(θ)
        mu = exp(θ[1])
        phi = exp(θ[2])
        pr = inv(1 + exp(-θ[3]))
        lp = _mix2_loglik(kind, yy, mu, phi, pr, θ[4])
        isfinite(lp) || return _NLL_SENTINEL
        return -lp
    end
    res = Optim.optimize(negll, θ0, Optim.BFGS(),
        Optim.Options(g_tol = g_tol, iterations = iterations,
                      x_abstol = 1e-12, f_reltol = 1e-14);
        autodiff = :finite)
    θ̂ = Optim.minimizer(res)
    prob = inv(1 + exp(-θ̂[3]))
    # ratio = exp(log_ratio)+1. A log_ratio below log(0.05) puts the two
    # means within 5% of each other, so (p, log_ratio) are not separated.
    separated = θ̂[4] > log(0.05) && 0.02 < prob < 0.98
    ll, conv, it = _fit_objective_verdict(res, negll;
        relative_gradient_tol = g_tol,
        boundary_check_available = true,
        boundary_params = separated ? String[] : String["log_ratio"])
    return (μ = exp(θ̂[1]), ϕ = exp(θ̂[2]), p = prob,
            log_ratio = θ̂[4], loglik = ll, converged = conv, iterations = it)
end

# Probabilists' Gauss–Hermite. Nodes are on the Normal(0, 1) scale.
# Weights are the expectation weights (they sum to 1): E[f(Z)] ≈ Σ wᵢ f(zᵢ).
function _gh_normal_rule(n::Integer)
    n >= 2 || throw(ArgumentError("_gh_normal_rule: n must be at least 2"))
    J = zeros(Float64, n, n)
    for i in 1:(n - 1)
        J[i, i + 1] = J[i + 1, i] = sqrt(Float64(i))
    end
    F = eigen(Symmetric(J))
    z = F.values
    logw = log.(abs2.(@view F.vectors[1, :]))
    perm = sortperm(z)
    return z[perm], logw[perm]
end

function _logsumexp(v::AbstractVector{<:Real})
    m = maximum(v)
    isfinite(m) || return m
    s = zero(m)
    @inbounds for x in v
        s += exp(x - m)
    end
    return m + log(s)
end

function _gengamma_site_loglik_gh(y::AbstractVector{<:Real}, λ, β, σ, Q,
        z::AbstractVector{<:Real}, logw::AbstractVector{<:Real})
    p = length(y)
    T = promote_type(eltype(y), eltype(λ), eltype(β), eltype(σ), eltype(Q),
        eltype(z), eltype(logw))
    acc = Vector{T}(undef, length(z))
    @inbounds for i in eachindex(z)
        s = T(logw[i])
        zi = z[i]
        for t in 1:p
            μ = exp(β[t] + λ[t] * zi)
            lp = gengamma_logpdf(y[t], μ, σ[t], Q[t])
            isfinite(lp) || return T(NaN)
            s += lp
        end
        acc[i] = s
    end
    return _logsumexp(acc)
end

function _gengamma_marginal_loglik_gh(Y::AbstractMatrix{<:Real}, λ, β, σ, Q;
        nquad::Integer = _GENGAMMA_GH_N)
    p, n = size(Y)
    (p >= 1 && n >= 1) || throw(ArgumentError(
        "_gengamma_marginal_loglik_gh: Y must have at least one trait and one site"))
    λv = _gengamma_per_trait(λ, p, "λ")
    βv = _gengamma_per_trait(β, p, "β")
    σv = _gengamma_per_trait(σ, p, "σ")
    Qv = _gengamma_per_trait(Q, p, "Q")
    z, logw = _gh_normal_rule(nquad)
    s = 0.0
    y = Vector{Float64}(undef, p)
    for i in 1:n
        @inbounds for t in 1:p
            y[t] = Y[t, i]
        end
        lp = _gengamma_site_loglik_gh(y, λv, βv, σv, Qv, z, logw)
        isfinite(lp) || return oftype(s, NaN)
        s += lp
    end
    return s
end

function _fit_gengamma_lv_gh(Y::AbstractMatrix{<:Real};
        g_tol::Real = 1e-6, iterations::Integer = 300,
        nquad::Integer = _GENGAMMA_GH_N)
    p, n = size(Y)
    (p >= 1 && n >= 1) || throw(ArgumentError(
        "_fit_gengamma_lv_gh: Y must have at least one trait and one site"))
    all(yi -> yi > 0 && isfinite(yi), Y) || throw(ArgumentError(
        "_fit_gengamma_lv_gh: responses must be finite and positive"))
    z, logw = _gh_normal_rule(nquad)
    β0 = log.(vec(mean(Y; dims = 2)))
    θ0 = vcat(β0, fill(0.4, p), fill(log(0.5), p), fill(0.5, p))
    ycol = Vector{Float64}(undef, p)
    function negll(θ)
        β = @view θ[1:p]
        λ = @view θ[(p + 1):(2p)]
        sig = exp.(@view θ[(2p + 1):(3p)])
        q = @view θ[(3p + 1):(4p)]
        s = zero(θ[1])
        for i in 1:n
            @inbounds for t in 1:p
                ycol[t] = Y[t, i]
            end
            lp = _gengamma_site_loglik_gh(ycol, λ, β, sig, q, z, logw)
            isfinite(lp) || return _NLL_SENTINEL * one(θ[1])
            s += lp
        end
        return -s
    end
    # Finite differences overflow once σ is small and Q is large.
    res = Optim.optimize(negll, θ0,
        Optim.BFGS(; linesearch = Optim.LineSearches.BackTracking(order = 3)),
        Optim.Options(g_tol = g_tol, iterations = iterations,
                      x_abstol = 1e-12, f_reltol = 1e-14);
        autodiff = :forward)
    θ̂ = Optim.minimizer(res)
    siĝ = exp.(θ̂[(2p + 1):(3p)])
    q̂ = θ̂[(3p + 1):(4p)]
    on_edge = any(t -> !(1 + siĝ[t] * q̂[t] > 1e-4), 1:p)
    ll, conv, it = _fit_objective_verdict(res, negll;
        relative_gradient_tol = g_tol,
        boundary_check_available = true,
        boundary_params = on_edge ? String["Q"] : String[])
    β̂ = collect(θ̂[1:p])
    λ̂ = collect(θ̂[(p + 1):(2p)])
    # The latent sign is unidentified. Fix it by the first loading.
    if λ̂[1] < 0
        λ̂ .*= -1
    end
    return (β = β̂, λ = λ̂, σ = siĝ, Q = collect(q̂), loglik = ll,
            converged = conv, iterations = it, nquad = nquad)
end
