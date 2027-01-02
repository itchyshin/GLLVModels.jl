# Gaussian-variational (VA / ELBO) marginal for the Exponential GLLVM (log link).
# Companion to families/variational.jl. The Exponential is the dispersion-free
# special case of the Gamma (shape α ≡ 1; families/exponential.jl), so — exactly as
# for Gamma, and unlike Binomial/NB — the VA ELBO is CLOSED FORM (no Gauss–Hermite).
#
# Exponential(mean μ = e^η)  ⇒  log p(y|η) = −η − y e^{−η}  (= Gamma α=1).
# Under q(z_s)=N(m_s, diag(v_s)) the predictor is η_ts ~ N(μη_t, σ²_t),
#   μη_t = β_t + (Λ m_s)_t,   σ²_t = Σ_k Λ_tk² v_sk,   E_q[e^{−η_t}] = e^{−μη_t+σ²_t/2},
# so the per-trait expectation is closed-form:
#   E_q[log p(y_t)] = −μη_t − y_t e^{−μη_t+σ²_t/2}.
# Per site,
#   ELBO_s = Σ_t E_q[log p(y_t)] − KL_s,   KL_s = ½ Σ_k (v_sk + m_sk² − 1 − log v_sk).
# As Λ→0 (σ²→0, μη=β, optimal q = prior m=0,v=1,KL=0) the ELBO reduces EXACTLY to the
# independent-Exponential loglik. The variational params (m_s, v_s) are profiled per
# site by minimising the negative ELBO over [m; logv] with L-BFGS (K small).

# Per-site Exponential ELBO at variational params ψ = [m (K); logv (K)].
function _va_site_exponential_elbo(ψ::AbstractVector, y::AbstractVector,
        Λ::AbstractMatrix, Λ2::AbstractMatrix, β::AbstractVector; obs = nothing)
    p, K = size(Λ)
    m  = @view ψ[1:K]
    lv = @view ψ[(K + 1):(2K)]
    v  = exp.(lv)
    σ2 = Λ2 * v
    μη = β .+ Λ * m
    ℓ = zero(eltype(ψ))
    @inbounds for t in 1:p
        (obs !== nothing && !obs[t]) && continue
        w = exp(_clamp_eta(-μη[t] + 0.5 * σ2[t]))          # E_q[e^{−η_t}]
        ℓ += -μη[t] - y[t] * w
    end
    kl = 0.5 * sum(v .+ m .^ 2 .- 1.0 .- lv)
    return ℓ - kl
end

# In-place gradient of the negative per-site Exponential ELBO at ψ = [m (K); logv (K)].
# Recomputes w_t = E_q[e^{−η_t}] exactly as _va_site_exponential_elbo does. The
# (positive) ELBO gradient is the Gamma gradient at α = 1:
#   ∂ELBO/∂m_k  = Σ_t Λ_tk·(y_t·w_t − 1) − m_k
#   ∂ELBO/∂lv_k = −½·v_k·Σ_t Λ_tk²·y_t·w_t − ½·v_k + ½
# and the objective is −ELBO, so G holds the negation of both. (_clamp_eta's
# derivative is treated as 1; the clamp is inactive for benign data.)
function _va_site_exponential_grad!(G::AbstractVector, ψ::AbstractVector, y::AbstractVector,
        Λ::AbstractMatrix, Λ2::AbstractMatrix, β::AbstractVector; obs = nothing)
    p, K = size(Λ)
    m  = @view ψ[1:K]
    lv = @view ψ[(K + 1):(2K)]
    v  = exp.(lv)
    σ2 = Λ2 * v
    μη = β .+ Λ * m
    @inbounds for k in 1:K
        gm = zero(eltype(ψ)); gv = zero(eltype(ψ))
        for t in 1:p
            (obs !== nothing && !obs[t]) && continue
            w = exp(_clamp_eta(-μη[t] + 0.5 * σ2[t]))      # E_q[e^{−η_t}]
            gm += Λ[t, k] * (y[t] * w - 1)
            gv += Λ2[t, k] * y[t] * w
        end
        dELBO_dm  = gm - m[k]
        dELBO_dlv = -0.5 * v[k] * gv - 0.5 * v[k] + 0.5
        G[k]      = -dELBO_dm
        G[K + k]  = -dELBO_dlv
    end
    return G
end

# Profile (m_s, v_s) for one site by minimising the negative ELBO over [m; logv].
function _va_site_exponential(y::AbstractVector, Λ::AbstractMatrix, Λ2::AbstractMatrix,
        β::AbstractVector; maxiter::Integer = 100, tol::Real = 1e-9, obs = nothing)
    K = size(Λ, 2)
    # K = 0: there is no variational parameter, and Optim's L-BFGS indexes its
    # zero-length start (a BoundsError). The ELBO is the conditional log-density at β.
    K == 0 && return _va_site_exponential_elbo(Float64[], y, Λ, Λ2, β; obs = obs)
    negelbo(ψ) = -_va_site_exponential_elbo(ψ, y, Λ, Λ2, β; obs = obs)
    g!(G, ψ) = _va_site_exponential_grad!(G, ψ, y, Λ, Λ2, β; obs = obs)
    # Second start and the choice between the two: `_va_site_profile_value` (variational_gamma.jl).
    return _va_site_profile_value(negelbo, g!, K, () -> _va_gamma_alt_start(y, Λ2, β, 1.0, obs);
                                  maxiter = maxiter, tol = tol)
end

"""
    exponential_marginal_loglik_va(Y, Λ, β; maxiter=100, tol=1e-9, mask=nothing) -> Float64

Gaussian-variational (VA) log-marginal lower bound (ELBO) over the `n` sites
(columns) of an Exponential GLLVM with log link — `Y` the p×n positive matrix, `Λ`
p×K, `β` length-p. The per-site posterior `q(z_s)=N(m_s, diag(v_s))` is profiled out;
the Exponential ELBO is closed-form (no quadrature). The value is a **lower bound**
on the true log-marginal; as `Λ→0` it equals the independent-Exponential loglik
exactly. Companion to [`exponential_marginal_loglik_laplace`](@ref).
`mask` drops cells (`nothing` keeps every cell); unobserved entries of `Y` are ignored.
"""
function exponential_marginal_loglik_va(Y::AbstractMatrix, Λ::AbstractMatrix,
        β::AbstractVector; maxiter::Integer = 100, tol::Real = 1e-9, mask = nothing)
    size(Λ, 1) == size(Y, 1) == length(β) ||
        throw(DimensionMismatch("Λ, Y, β must share p = $(size(Y,1)) rows"))
    _va_check_mask(mask, Y)
    _va_check_response("exponential_marginal_loglik_va", Y, mask)
    _check_response_support(:positive, Y, mask; caller = "exponential_marginal_loglik_va")
    Λ2 = Λ .^ 2
    acc = 0.0
    @inbounds for s in axes(Y, 2)
        obs = mask === nothing ? nothing : view(mask, :, s)
        acc += _va_site_exponential(view(Y, :, s), Λ, Λ2, β; maxiter = maxiter,
                                    tol = tol, obs = obs)
    end
    return acc
end

"""
    fit_exponential_gllvm_va(Y; K, link=LogLink(), …) -> ExponentialFit

Fit an Exponential GLLVM by maximising the **variational** lower bound
([`exponential_marginal_loglik_va`](@ref)) over `[β; vec(Λ)]` with L-BFGS — the VA
counterpart of [`fit_exponential_gllvm`](@ref) (which maximises the Laplace
marginal). Same warm start (log row-mean intercepts + SVD loadings) and
finite-difference gradient. The returned `ExponentialFit`'s `loglik` field holds the
maximised ELBO (a lower bound on the true log-marginal), so it is usually a little
below the Laplace `loglik` for the same data, and [`aic`](@ref) and [`bic`](@ref) warn
on such a fit. (No dispersion — `Var = μ²` is fixed.) The
ELBO is derived for the log link only: any other `link` throws `ArgumentError`.

A `Y` that contains `missing` is fitted, not rejected: the observation mask is
derived from those cells (a one-time `@info`) and unobserved cells are dropped
from the ELBO. Pass `mask` to drop additional cells.
"""
function fit_exponential_gllvm_va(Y::AbstractMatrix{<:Real}; K::Integer,
        link::Link = LogLink(),
        β_init = nothing, Λ_init = nothing,
        g_tol::Real = 1e-5, iterations::Integer = 500,
        maxiter::Integer = 100, tol::Real = 1e-9, mask = nothing)
    _va_require_canonical_link("fit_exponential_gllvm_va", link, LogLink())
    _va_check_fit_mask(mask, Y)
    _check_response_support(:positive, Y, mask; caller = "fit_exponential_gllvm_va")
    p, n = size(Y)
    rr = rr_theta_len(p, K)
    _va_check_start("fit_exponential_gllvm_va", p, K; β_init = β_init, Λ_init = Λ_init)

    Zemp = log.(max.(Y, 1e-6))
    mask === nothing || _mask_warmstart!(Zemp, mask)
    # Start values are taken to Float64: `float.(x)` keeps a Float32 start as Float32, and
    # with no Float64 dispersion entry in θ0 the whole optimisation then ran in Float32.
    β0 = β_init === nothing ? vec(sum(Zemp; dims = 2)) ./ n : collect(Float64, β_init)
    Λ0 = if Λ_init === nothing
        Zc = Zemp .- β0
        F = svd(Zc)
        kk = min(K, length(F.S))
        L = zeros(p, K)
        @inbounds for j in 1:kk
            L[:, j] = F.U[:, j] .* (F.S[j] / sqrt(n))
        end
        L
    else
        collect(Float64, Λ_init)
    end

    θ0 = vcat(β0, pack_lambda(Λ0))
    function negelbo(θ)
        β = θ[1:p]
        Λ = unpack_lambda(θ[(p + 1):(p + rr)], p, K)
        v = try
            -exponential_marginal_loglik_va(Y, Λ, β; maxiter = maxiter, tol = tol,
                                            mask = mask)
        catch e
            e isa InterruptException && rethrow()
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    ls = Optim.LBFGS(linesearch = Optim.LineSearches.BackTracking(order = 3))
    res = Optim.optimize(negelbo, θ0, ls, Optim.Options(g_tol = g_tol, iterations = iterations);
                         autodiff = :finite)
    θ̂ = Optim.minimizer(res)
    β̂ = θ̂[1:p]
    Λ̂ = unpack_lambda(θ̂[(p + 1):(p + rr)], p, K)
    return _with_n_sites(_mark_variational(ExponentialFit(β̂, Λ̂, link, _fit_verdict(res)...)), Y; mask=mask)
end

function fit_exponential_gllvm_va(Y::AbstractMatrix{<:Union{Missing,Real}};
        mask = nothing, kwargs...)
    if mask === nothing
        Yc, msk = _va_materialize_derived(Y, 1.0, "fit_exponential_gllvm_va")
    else
        Yc, msk = _va_materialize_explicit(Y, 1.0, mask)
    end
    return fit_exponential_gllvm_va(Yc; mask = msk, kwargs...)
end
