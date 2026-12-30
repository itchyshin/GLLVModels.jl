# Gaussian-variational (VA / ELBO) marginal for the Binomial/Bernoulli GLLVM
# with logit link. Companion to families/variational.jl (the Poisson VA, where the
# expectation E_q[log p] is closed-form). For the Binomial/logit family there is
# no closed form for E_q[log(1+e^η)], so the expectation is evaluated by 1-D
# Gauss–Hermite (GH) quadrature.
#
# Under q(z_s) = N(m_s, diag(v_s)) the linear predictor is Gaussian:
#   η_ts ~ N(μ_t, σ²_t),   μ_t = β_t + (Λ m_s)_t,   σ²_t = Σ_k Λ_tk² v_sk.
# For y_t ~ Binomial(N_t, logistic(η_t)),
#   log p(y_t|η_t) = logbinom(N_t,y_t) + y_t η_t − N_t log(1+e^{η_t}),
# so under q
#   E_q[log p(y_t|η_t)] = logbinom(N_t,y_t) + y_t μ_t − N_t S(μ_t, σ²_t),
# evaluated by G-point Gauss–Hermite quadrature (x_j,w_j), Σ w_j = √π, at the nodes
#   η_j = clamp(μ + √(2σ²) x_j, ±30)   (`_clamp_eta`, for numerical safety),
#   E_q[y η − N log(1+e^η)] ≈ Σ_j (w_j/√π) (y η_j − N log1p(exp(η_j))).
# The SAME clamped η_j enters the linear and the softplus term, so the per-cell value
# is ≤ 0 (a genuine log-pmf) and the ELBO cannot run away past |η| = 30.
#
# Per site,
#   ELBO_s = Σ_t E_q[log p(y_t|η_t)] − KL_s,
#   KL_s   = ½ Σ_k (v_sk + m_sk² − 1 − log v_sk).
# The variational params (m_s, v_s) are profiled per site by jointly minimising the
# negative ELBO over [m; logv] with L-BFGS (finite-difference autodiff; K small),
# starting from m=0, logv=0 and reconstructing v=exp(logv). As Λ→0 (σ²→0) the
# optimum is the prior (m=0, v=1, KL=0) and S collapses to log(1+e^β), so the ELBO
# reduces EXACTLY to the independent-Binomial loglik.

# `_gauss_hermite(G)` is shared with the other VA families (defined in
# families/variational.jl, included first).

# E_q[y·η − N·log(1+e^η)] for η ~ N(μ,σ²) by Gauss–Hermite quadrature with
# precomputed nodes/weights (xs,ws) where Σ ws = √π. The √π normaliser turns the GH
# weights into the N(μ,σ²) expectation. BOTH the linear and the softplus term use the
# same clamped η at each node, so the per-node value is log P(y|η) − logbinom ≤ 0 for
# y ≤ N and the ELBO stays a lower bound (and bounded above) for |η| > 30.
@inline function _cond_loglik_expect(y::Real, N::Real, μ::Real, σ2::Real,
        xs::AbstractVector, ws::AbstractVector)
    sd = sqrt(2 * max(σ2, 0.0))
    acc = 0.0
    @inbounds for j in eachindex(xs)
        η = _clamp_eta(μ + sd * xs[j])
        acc += ws[j] * (y * η - N * log1p(exp(η)))
    end
    return acc / sqrt(π)
end

# logbinom(N,y) = log C(N,y).
@inline _logbinom(N::Real, y::Real) =
    loggamma(N + 1) - loggamma(y + 1) - loggamma(N - y + 1)

# Negative per-site ELBO as a function of φ = [m (K); logv (K)]. `Λ2 = Λ.^2`,
# (xs,ws) the GH rule. Used as the inner objective for the per-site L-BFGS solve.
function _neg_elbo_site_binomial(φ::AbstractVector, y::AbstractVector,
        N::AbstractVector, Λ::AbstractMatrix, Λ2::AbstractMatrix, β::AbstractVector,
        xs::AbstractVector, ws::AbstractVector; obs = nothing)
    p, K = size(Λ)
    m  = φ[1:K]
    lv = φ[(K + 1):(2K)]
    v  = exp.(lv)
    σ2 = Λ2 * v
    μ  = β .+ Λ * m
    ℓ = zero(eltype(φ))
    @inbounds for t in 1:p
        (obs !== nothing && !obs[t]) && continue
        ℓ += _logbinom(N[t], y[t]) + _cond_loglik_expect(y[t], N[t], μ[t], σ2[t], xs, ws)
    end
    # KL(q‖prior) = ½ Σ_k (v_k + m_k² − 1 − log v_k); log v_k = lv_k.
    kl = zero(eltype(φ))
    @inbounds for k in 1:K
        kl += v[k] + m[k]^2 - 1 - lv[k]
    end
    kl *= 0.5
    return -(ℓ - kl)
end

# In-place gradient of the negative per-site Binomial ELBO at φ = [m (K); logv (K)].
# Recomputes the GH nodes η_{tj} EXACTLY as _neg_elbo_site_binomial does (same
# (xs,ws), same _clamp_eta; the clamp derivative is applied). With ℓ(y,η) = y·η − N·log(1+e^η) the conditional-density
# η-derivative is ℓ'(y,η) = y − N·logistic(η), and the generic GH chain rule gives
#   a_t = Σ_j (w_j/√π)·ℓ'(y_t,η_{tj}),  b_t = Σ_j (w_j/√π)·ℓ'(y_t,η_{tj})·x_j,
#   ∂E_q_t/∂m_k  = Λ_tk·a_t,
#   ∂E_q_t/∂lv_k = (Λ_tk²·v_k / √(2σ²_t))·b_t   (0 when σ²_t==0),
# so with KL = ½ Σ_k (v_k + m_k² − 1 − lv_k),
#   ∂ELBO/∂m_k  = Σ_t Λ_tk·a_t − m_k,
#   ∂ELBO/∂lv_k = Σ_t (Λ_tk²·v_k/√(2σ²_t))·b_t − ½(v_k − 1).
# The objective is −ELBO, so G holds the negation. (_clamp_eta's derivative is 1 inside
# ±30 and 0 outside, matching the value path.)
function _va_site_binomial_grad!(G::AbstractVector, φ::AbstractVector,
        y::AbstractVector, N::AbstractVector, Λ::AbstractMatrix, Λ2::AbstractMatrix,
        β::AbstractVector, xs::AbstractVector, ws::AbstractVector; obs = nothing)
    p, K = size(Λ)
    m  = @view φ[1:K]
    lv = @view φ[(K + 1):(2K)]
    v  = exp.(lv)
    σ2 = Λ2 * v
    μ  = β .+ Λ * m
    invsqrtpi = 1.0 / sqrt(π)
    a = zeros(eltype(φ), p)
    b = zeros(eltype(φ), p)
    @inbounds for t in 1:p
        (obs !== nothing && !obs[t]) && continue
        sd = sqrt(2.0 * max(σ2[t], 0.0))
        at = zero(eltype(φ)); bt = zero(eltype(φ))
        for j in eachindex(xs)
            ηu = μ[t] + sd * xs[j]
            η = _clamp_eta(ηu)
            ℓp = y[t] - N[t] / (1.0 + exp(-η))     # ℓ'(y,η) = y − N·logistic(η)
            abs(ηu) < _ETA_CLAMP || (ℓp = 0.0)     # d clamp/dη = 0 outside ±30
            at += ws[j] * ℓp
            bt += ws[j] * ℓp * xs[j]
        end
        a[t] = invsqrtpi * at
        b[t] = invsqrtpi * bt
    end
    @inbounds for k in 1:K
        gm = zero(eltype(φ)); gv = zero(eltype(φ))
        for t in 1:p
            gm += Λ[t, k] * a[t]
            if σ2[t] > 0
                gv += (Λ2[t, k] * v[k] / sqrt(2.0 * σ2[t])) * b[t]
            end
        end
        dELBO_dm  = gm - m[k]
        dELBO_dlv = gv - 0.5 * (v[k] - 1)
        G[k]      = -dELBO_dm
        G[K + k]  = -dELBO_dlv
    end
    return G
end

# Per-site Binomial ELBO at the profiled variational optimum (m_s, v_s), found by
# jointly minimising the negative ELBO over [m; logv] with L-BFGS (analytic gradient).
function _va_site_binomial(y::AbstractVector, N::AbstractVector, Λ::AbstractMatrix,
        Λ2::AbstractMatrix, β::AbstractVector, xs::AbstractVector, ws::AbstractVector;
        maxiter::Integer = 100, tol::Real = 1e-9, obs = nothing)
    K = size(Λ, 2)
    # K = 0: there is no variational parameter, and Optim's L-BFGS indexes its
    # zero-length start (a BoundsError). The ELBO is the conditional log-density at β.
    K == 0 && return -_neg_elbo_site_binomial(Float64[], y, N, Λ, Λ2, β, xs, ws; obs = obs)
    φ0 = zeros(2K)   # m = 0, logv = 0 ⇒ v = 1 (the prior)
    f(φ) = _neg_elbo_site_binomial(φ, y, N, Λ, Λ2, β, xs, ws; obs = obs)
    g!(G, φ) = _va_site_binomial_grad!(G, φ, y, N, Λ, Λ2, β, xs, ws; obs = obs)
    res = Optim.optimize(f, g!, φ0, Optim.LBFGS(),
                         Optim.Options(g_tol = tol, iterations = maxiter))
    return -Optim.minimum(res)
end

# Sibling of `_va_site_binomial` that ALSO returns the converged variational params.
# Returns (ELBO_s, m*, v*) where m*, v* are length-K vectors (v on the natural,
# not log, scale). Used by the envelope-theorem outer gradient: at the inner
# optimum ∂ELBO/∂(m,v)=0, so dELBO/dθ = ∂ELBO/∂θ holding (m*,v*) fixed.
function _va_site_binomial_mv(y::AbstractVector, N::AbstractVector,
        Λ::AbstractMatrix, Λ2::AbstractMatrix, β::AbstractVector,
        xs::AbstractVector, ws::AbstractVector;
        maxiter::Integer = 100, tol::Real = 1e-9, obs = nothing)
    K = size(Λ, 2)
    K == 0 && return (-_neg_elbo_site_binomial(Float64[], y, N, Λ, Λ2, β, xs, ws; obs = obs),
                      Float64[], Float64[])                  # see `_va_site_binomial`
    φ0 = zeros(2K)   # m = 0, logv = 0 ⇒ v = 1 (the prior)
    f(φ) = _neg_elbo_site_binomial(φ, y, N, Λ, Λ2, β, xs, ws; obs = obs)
    g!(G, φ) = _va_site_binomial_grad!(G, φ, y, N, Λ, Λ2, β, xs, ws; obs = obs)
    res = Optim.optimize(f, g!, φ0, Optim.LBFGS(),
                         Optim.Options(g_tol = tol, iterations = maxiter))
    φ̂ = Optim.minimizer(res)
    m = φ̂[1:K]
    v = exp.(φ̂[(K + 1):(2K)])
    return (-Optim.minimum(res), m, v)
end

# One full inner-solve pass over all `n` sites for given (Λ, β): returns the total
# ELBO together with the converged variational means/variances stacked as K×n
# matrices M, V (columns = sites). This is the single pass the envelope-theorem
# outer gradient consumes — both objective and gradient come out of one solve.
function _va_binomial_solve_all(Y::AbstractMatrix, N::AbstractMatrix,
        Λ::AbstractMatrix, Λ2::AbstractMatrix, β::AbstractVector,
        xs::AbstractVector, ws::AbstractVector;
        maxiter::Integer = 100, tol::Real = 1e-9, mask = nothing)
    K = size(Λ, 2)
    n = size(Y, 2)
    M = Matrix{Float64}(undef, K, n)
    V = Matrix{Float64}(undef, K, n)
    acc = 0.0
    @inbounds for s in 1:n
        obs = mask === nothing ? nothing : view(mask, :, s)
        elbo_s, m_s, v_s = _va_site_binomial_mv(view(Y, :, s), view(N, :, s), Λ,
                                                Λ2, β, xs, ws;
                                                maxiter = maxiter, tol = tol, obs = obs)
        acc += elbo_s
        M[:, s] = m_s
        V[:, s] = v_s
    end
    return acc, M, V
end

# Envelope-theorem outer gradient of the TOTAL ELBO over θ = [β; pack_lambda(Λ)],
# given the converged (M, V) from `_va_binomial_solve_all`. Returns the gradient of
# the OBJECTIVE (−ELBO) in θ-packed layout, written into `G`. Binomial has NO
# dispersion parameter, so there is no log-disp tail.
#
# At the inner optimum the (m,v) partials vanish, so the total θ-gradient equals the
# partial ∂ELBO/∂θ at fixed (m*,v*). The KL term is θ-independent and drops out.
# With per-(t,s) GH-weighted sums (logistic(η)=1/(1+e^{-η})):
#   a_ts = Σ_j (w_j/√π)·ℓ'_η,   ℓ'_η = y − N·logistic(η)
#   b_ts = Σ_j (w_j/√π)·ℓ'_η·x_j
#   ∂ELBO/∂β_t  = Σ_s a_ts
#   ∂ELBO/∂Λ_tk = Σ_s [ a_ts·M[k,s] + b_ts·(2·Λ_tk·V[k,s]/√(2σ²_ts)) ]   (σ²=0 ⇒ 0)
function _va_binomial_outer_grad!(G::AbstractVector, Y::AbstractMatrix,
        N::AbstractMatrix, Λ::AbstractMatrix, Λ2::AbstractMatrix,
        β::AbstractVector, M::AbstractMatrix, V::AbstractMatrix,
        xs::AbstractVector, ws::AbstractVector; mask = nothing)
    p, K = size(Λ)
    n = size(Y, 2)
    invsqrtpi = 1.0 / sqrt(π)
    gβ = zeros(Float64, p)
    gΛ = zeros(Float64, p, K)
    @inbounds for s in 1:n
        m_s = view(M, :, s)
        v_s = view(V, :, s)
        σ2 = Λ2 * v_s
        μ = β .+ Λ * m_s
        for t in 1:p
            (mask !== nothing && !mask[t, s]) && continue
            σ2t = σ2[t]
            sd = sqrt(2.0 * max(σ2t, 0.0))
            at = 0.0; bt = 0.0
            for j in eachindex(xs)
                ηu = μ[t] + sd * xs[j]
                η = _clamp_eta(ηu)
                ℓη = Y[t, s] - N[t, s] / (1.0 + exp(-η))   # y − N·logistic(η)
                abs(ηu) < _ETA_CLAMP || (ℓη = 0.0)         # d clamp/dη = 0 outside ±30
                wj = ws[j]
                at += wj * ℓη
                bt += wj * ℓη * xs[j]
            end
            a_ts = invsqrtpi * at
            b_ts = invsqrtpi * bt
            gβ[t] += a_ts
            for k in 1:K
                gΛ[t, k] += a_ts * m_s[k]
                if σ2t > 0
                    gΛ[t, k] += b_ts * (2.0 * Λ[t, k] * v_s[k] / sd)
                end
            end
        end
    end
    # Objective is −ELBO ⇒ negate.
    rr = rr_theta_len(p, K)
    @inbounds for t in 1:p
        G[t] = -gβ[t]
    end
    gΛpacked = pack_lambda(gΛ)
    @inbounds for i in 1:rr
        G[p + i] = -gΛpacked[i]
    end
    return G
end

"""
    binomial_marginal_loglik_va(Y, N, Λ, β; maxiter=100, tol=1e-9, gh=20, mask=nothing) -> Float64

Gaussian-variational (VA) log-marginal lower bound (ELBO) over the `n` sites
(columns) of a Binomial GLLVM with logit link — `Y` the p×n integer response
matrix, `N` the matching p×n trial counts (all-ones ⇒ Bernoulli), `Λ` p×K, `β`
length-p. The per-site variational posterior `q(z_s)=N(m_s, diag(v_s))` is profiled
out by L-BFGS over `[m; log v]`. The non-conjugate expectation `E_q[log(1+e^η)]` is
evaluated by `gh`-point Gauss–Hermite quadrature. The returned value is a **lower
bound** on the true log-marginal (≤ it for any `q`); as `Λ→0` it equals the
independent-Binomial loglik exactly. Companion to
[`poisson_marginal_loglik_va`](@ref) and [`binomial_marginal_loglik_laplace`](@ref).
`mask` drops cells (`nothing` keeps every cell); unobserved entries of `Y` are ignored.
"""
function binomial_marginal_loglik_va(Y::AbstractMatrix, N::AbstractMatrix,
        Λ::AbstractMatrix, β::AbstractVector; maxiter::Integer = 100,
        tol::Real = 1e-9, gh::Integer = 20, mask = nothing)
    size(Λ, 1) == size(Y, 1) == length(β) ||
        throw(DimensionMismatch("Λ, Y, β must share p = $(size(Y,1)) rows"))
    size(N) == size(Y) ||
        throw(DimensionMismatch("N must match Y size $(size(Y))"))
    _va_check_mask(mask, Y)
    _va_check_response("binomial_marginal_loglik_va", Y, mask)
    _check_response_support(:binomial, Y, mask; caller = "binomial_marginal_loglik_va", N = N)
    Λ2 = Λ .^ 2
    xs, ws = _gauss_hermite(gh)
    acc = 0.0
    @inbounds for s in axes(Y, 2)
        obs = mask === nothing ? nothing : view(mask, :, s)
        acc += _va_site_binomial(view(Y, :, s), view(N, :, s), Λ, Λ2, β, xs, ws;
                                 maxiter = maxiter, tol = tol, obs = obs)
    end
    return acc
end

"""
    fit_binomial_gllvm_va(Y; N=nothing, K, link=LogitLink(), …) -> BinomialFit

Fit a Binomial GLLVM by maximising the **variational** lower bound
([`binomial_marginal_loglik_va`](@ref)) over `[β; vec(Λ)]` with L-BFGS — the VA
counterpart of [`fit_binomial_gllvm`](@ref) (which maximises the Laplace
marginal). `Y` is a p×n integer response matrix; `N` the matching trial counts
(default all-ones, i.e. Bernoulli / binary).
`N` may hold whole-valued reals, and anything at unobserved cells, as in
[`fit_binomial_gllvm`](@ref). The trial matrix actually used
is stored on the returned fit, and post-fit calls use it when they are given no
`N`. Same warm start as the Laplace
driver (empirical link-scale intercepts + SVD loadings); the outer optimiser is
driven by an exact envelope-theorem analytic gradient (one inner-solve pass per
evaluation). The returned `BinomialFit`'s `loglik` field holds the maximised ELBO (a
lower bound on the true log-marginal), not the log-likelihood. Use it to compare
fits of the same model to the same data (for example from different starts); it is
usually a little below the Laplace `loglik`. [`aic`](@ref) and [`bic`](@ref) warn on
such a fit. The ELBO is derived
for the logit link only: any other `link` throws `ArgumentError`.

A `Y` that contains `missing` is fitted, not rejected: the observation mask is
derived from those cells (a one-time `@info`) and unobserved cells are dropped
from the ELBO. Pass `mask` to drop additional cells.
"""
function fit_binomial_gllvm_va(Y::AbstractMatrix{<:Integer};
        N::Union{Nothing, AbstractMatrix} = nothing, K::Integer,
        link::Link = LogitLink(),
        g_tol::Real = 1e-5, iterations::Integer = 500,
        maxiter::Integer = 100, tol::Real = 1e-9, mask = nothing)
    _va_require_canonical_link("fit_binomial_gllvm_va", link, LogitLink())
    p, n = size(Y)
    Nm = N === nothing ? fill(1, p, n) : _whole_trials(N, Y, mask; caller = "fit_binomial_gllvm_va")
    size(Nm) == (p, n) || throw(DimensionMismatch("N must be $(p)×$(n)"))
    _va_check_fit_mask(mask, Y)
    _check_response_support(:binomial, Y, mask; caller = "fit_binomial_gllvm_va", N = Nm)
    rr = rr_theta_len(p, K)

    # warm start: empirical link-scale intercepts + SVD (PPCA-like) loadings
    Zemp = [linkfun(link, clamp((Y[t, i] + 0.5) / (Nm[t, i] + 1), 1e-4, 1 - 1e-4))
            for t in 1:p, i in 1:n]
    mask === nothing || _mask_warmstart!(Zemp, mask)
    β0 = vec(sum(Zemp; dims = 2)) ./ n
    Zc = Zemp .- β0
    F = svd(Zc)
    kk = min(K, length(F.S))
    Λ0 = zeros(p, K)
    @inbounds for j in 1:kk
        Λ0[:, j] = F.U[:, j] .* (F.S[j] / sqrt(n))
    end

    θ0 = vcat(β0, pack_lambda(Λ0))
    xs, ws = _gauss_hermite(20)
    # Combined objective/gradient: ONE inner-solve pass per evaluation. The outer
    # gradient is exact via the envelope theorem (∂ELBO/∂(m,v)=0 at the inner
    # optimum), eliminating the finite-difference factor of ~2·length(θ).
    function fg!(F, G, θ)
        β = θ[1:p]
        Λ = unpack_lambda(θ[(p + 1):(p + rr)], p, K)
        Λ2 = Λ .^ 2
        elbo, M, V = _va_binomial_solve_all(Y, Nm, Λ, Λ2, β, xs, ws;
                                            maxiter = maxiter, tol = tol, mask = mask)
        if G !== nothing
            _va_binomial_outer_grad!(G, Y, Nm, Λ, Λ2, β, M, V, xs, ws; mask = mask)
        end
        if F !== nothing
            return isfinite(elbo) ? -elbo : 1e12
        end
        return nothing
    end
    ls = Optim.LBFGS(linesearch = Optim.LineSearches.BackTracking(order = 3))
    res = Optim.optimize(Optim.only_fg!(fg!), θ0, ls,
                         Optim.Options(g_tol = g_tol, iterations = iterations))
    θ̂ = Optim.minimizer(res)
    β̂ = θ̂[1:p]
    Λ̂ = unpack_lambda(θ̂[(p + 1):(p + rr)], p, K)
    base = BinomialFit(β̂, Λ̂, link, _fit_verdict(res)...)
    trials_store = _stored_binomial_trials(Nm)
    return _mark_variational(BinomialFit(base.β, base.Λ, base.link, base.loglik, base.converged,
        base.iterations, base.alpha_lv, base.theta_packed, base.hessian,
        base.saturation, base.integration, base.loading_ridge, base.offset,
        trials_store, n, _fit_gradient_norm(res), false))
end

function fit_binomial_gllvm_va(Y::AbstractMatrix{<:Union{Missing,Integer}};
        mask = nothing, kwargs...)
    if mask === nothing
        Yc, msk = _va_materialize_derived(Y, 0, "fit_binomial_gllvm_va")
    else
        Yc, msk = _va_materialize_explicit(Y, 0, mask)
    end
    return fit_binomial_gllvm_va(Yc; mask = msk, kwargs...)
end
