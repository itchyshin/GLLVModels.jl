# Gaussian-variational (VA / ELBO) marginal for the Gamma GLLVM (log link, shape α).
# Companion to families/variational.jl. The Gamma log-density is linear in η and in
# e^{-η}, both of which have closed-form Gaussian expectations, so — like Poisson,
# and unlike Binomial/NB — the VA ELBO is CLOSED FORM (no Gauss–Hermite needed).
#
# Gamma(shape α, scale μ/α), μ = e^η (so E[y]=μ, Var=μ²/α; matches families/gamma.jl):
#   log p(y|η,α) = (α−1) log y − y α e^{−η} − α η + α log α − logΓ(α).
# Under q(z_s)=N(m_s, diag(v_s)) the predictor is η_ts ~ N(μη_t, σ²_t),
#   μη_t = β_t + (Λ m_s)_t,   σ²_t = Σ_k Λ_tk² v_sk,   E_q[e^{−η_t}] = e^{−μη_t+σ²_t/2},
# so the per-trait expectation is closed-form:
#   E_q[log p(y_t)] = (α−1) log y_t − y_t α e^{−μη_t+σ²_t/2} − α μη_t + α log α − logΓ(α).
# Per site,
#   ELBO_s = Σ_t E_q[log p(y_t)] − KL_s,   KL_s = ½ Σ_k (v_sk + m_sk² − 1 − log v_sk).
# As Λ→0 (σ²→0, μη=β, optimal q = prior m=0,v=1,KL=0) the ELBO reduces EXACTLY to the
# independent-Gamma loglik. The variational params (m_s, v_s) are profiled per site by
# minimising the negative ELBO over [m; logv] with L-BFGS (K small).

# Per-site Gamma ELBO at variational params ψ = [m (K); logv (K)].
function _va_site_gamma_elbo(ψ::AbstractVector, y::AbstractVector,
        Λ::AbstractMatrix, Λ2::AbstractMatrix, β::AbstractVector, α::Real;
        obs = nothing)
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
        ℓ += (α - 1) * log(y[t]) - y[t] * α * w - α * μη[t] + α * log(α) - loggamma(α)
    end
    kl = 0.5 * sum(v .+ m .^ 2 .- 1.0 .- lv)
    return ℓ - kl
end

# In-place gradient of the negative per-site Gamma ELBO at ψ = [m (K); logv (K)].
# Recomputes w_t = E_q[e^{−η_t}] exactly as _va_site_gamma_elbo does. The (positive)
# ELBO gradient is
#   ∂ELBO/∂m_k  = α·Σ_t Λ_tk·(y_t·w_t − 1) − m_k
#   ∂ELBO/∂lv_k = −½·α·v_k·Σ_t Λ_tk²·y_t·w_t − ½·v_k + ½
# and the objective is −ELBO, so G holds the negation of both. (_clamp_eta's
# derivative is treated as 1; the clamp is inactive for benign data.)
function _va_site_gamma_grad!(G::AbstractVector, ψ::AbstractVector, y::AbstractVector,
        Λ::AbstractMatrix, Λ2::AbstractMatrix, β::AbstractVector, α::Real;
        obs = nothing)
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
        dELBO_dm  = α * gm - m[k]
        dELBO_dlv = -0.5 * α * v[k] * gv - 0.5 * v[k] + 0.5
        G[k]      = -dELBO_dm
        G[K + k]  = -dELBO_dlv
    end
    return G
end

# Second starting point for the closed-form sites (Gamma, Exponential, delta-Gamma):
# m = 0 and, per factor, the variance that is stationary at m = 0 when the variance
# term in the exponent is dropped, v_k = 1 / (1 + α Σ_t Λ_tk² y_t e^{−β_t}), over the
# observed positive cells. At the prior (v = 1) the exponent −β_t + ½ Σ_k Λ_tk² can be
# far above zero, so the search starts from an ELBO of order −1e13 or lower; this point
# has no such term.
function _va_gamma_alt_start(y::AbstractVector, Λ2::AbstractMatrix, β::AbstractVector,
        α::Real, obs)
    p, K = size(Λ2)
    ψ = zeros(2K)
    @inbounds for k in 1:K
        acc = 0.0
        for t in 1:p
            (obs !== nothing && !obs[t]) && continue
            y[t] > 0 || continue
            acc += Λ2[t, k] * y[t] * exp(min(-β[t], 700.0))
        end
        ψ[K + k] = -log1p(min(α * acc, floatmax(Float64)))
    end
    return ψ
end

# Inner solve shared by the closed-form sites. The search from the prior (m = 0, v = 1)
# is run exactly as before, and its value is returned when it converged. When it stopped
# at the iteration cap, or the line search threw, the search is run once more from
# `_va_gamma_alt_start` and the larger of the two values is returned (each is the ELBO at
# some q, so each is a lower bound and the larger one is the tighter). Before this the
# first value was returned unchecked: with loadings of about 2 or more it could be the
# ELBO at an iterate far from the optimum (−380 where the optimum is −6.9; −1e11 on other
# sites), and a line-search `AssertionError` reached the caller. If both searches throw,
# the first error is rethrown.
function _va_site_profile_value(negelbo, g!, K::Integer, altstart; maxiter::Integer, tol::Real)
    opts = Optim.Options(g_tol = tol, iterations = maxiter)
    best = -Inf
    first_err = nothing
    try
        res = Optim.optimize(negelbo, g!, zeros(2K), Optim.LBFGS(), opts)
        Optim.converged(res) && return -Optim.minimum(res)
        best = -Optim.minimum(res)
    catch err
        err isa InterruptException && rethrow()
        first_err = err
    end
    try
        res = Optim.optimize(negelbo, g!, altstart(), Optim.LBFGS(), opts)
        val = -Optim.minimum(res)
        (first_err !== nothing || (isfinite(val) && !(best >= val))) && (best = val)
    catch err
        err isa InterruptException && rethrow()
        first_err === nothing || throw(first_err)
    end
    return best
end

# Profile (m_s, v_s) for one site by minimising the negative ELBO over [m; logv].
function _va_site_gamma(y::AbstractVector, Λ::AbstractMatrix, Λ2::AbstractMatrix,
        β::AbstractVector, α::Real; maxiter::Integer = 100, tol::Real = 1e-9,
        obs = nothing)
    K = size(Λ, 2)
    # K = 0: there is no variational parameter, and Optim's L-BFGS indexes its
    # zero-length start (a BoundsError). The ELBO is the conditional log-density at β.
    K == 0 && return _va_site_gamma_elbo(Float64[], y, Λ, Λ2, β, α; obs = obs)
    negelbo(ψ) = -_va_site_gamma_elbo(ψ, y, Λ, Λ2, β, α; obs = obs)
    g!(G, ψ) = _va_site_gamma_grad!(G, ψ, y, Λ, Λ2, β, α; obs = obs)
    return _va_site_profile_value(negelbo, g!, K, () -> _va_gamma_alt_start(y, Λ2, β, α, obs);
                                  maxiter = maxiter, tol = tol)
end

"""
    gamma_marginal_loglik_va(Y, Λ, β, α; maxiter=100, tol=1e-9, mask=nothing) -> Float64

Gaussian-variational (VA) log-marginal lower bound (ELBO) over the `n` sites
(columns) of a Gamma GLLVM with log link and shape `α > 0` — `Y` the p×n positive
matrix, `Λ` p×K, `β` length-p. The per-site posterior `q(z_s)=N(m_s, diag(v_s))` is
profiled out; the Gamma ELBO is closed-form (no quadrature). The value is a **lower
bound** on the true log-marginal; as `Λ→0` it equals the independent-Gamma loglik
exactly. Companion to [`gamma_marginal_loglik_laplace`](@ref).
`mask` drops cells (`nothing` keeps every cell); unobserved entries of `Y` are ignored.
"""
function gamma_marginal_loglik_va(Y::AbstractMatrix, Λ::AbstractMatrix,
        β::AbstractVector, α::Real; maxiter::Integer = 100, tol::Real = 1e-9,
        mask = nothing)
    size(Λ, 1) == size(Y, 1) == length(β) ||
        throw(DimensionMismatch("Λ, Y, β must share p = $(size(Y,1)) rows"))
    _va_check_mask(mask, Y)
    _va_check_response("gamma_marginal_loglik_va", Y, mask)
    _check_response_support(:positive, Y, mask; caller = "gamma_marginal_loglik_va")
    α > 0 || throw(ArgumentError("shape α must be > 0"))
    Λ2 = Λ .^ 2
    acc = 0.0
    @inbounds for s in axes(Y, 2)
        obs = mask === nothing ? nothing : view(mask, :, s)
        acc += _va_site_gamma(view(Y, :, s), Λ, Λ2, β, float(α); maxiter = maxiter,
                              tol = tol, obs = obs)
    end
    return acc
end

# `fit_gamma_gllvm_va` and `fit_delta_gamma_gllvm_va` keep the shape inside [1e-3, 1e3] by
# clamping `log α` INSIDE the objective. Outside that range the objective does not depend
# on `log α` at all, so its derivative there is exactly zero and the gradient test passes
# however much the ELBO would still gain from a larger (or smaller) shape: the fit came
# back with the shape at the bound and `converged = true`. A shape that ends at a bound
# (within 0.1 percent on the log scale counts, since a finite-difference step straddles
# it) is reported as not converged, with a warning that says so.
function _va_shape_bound_verdict(conv::Bool, logα::Real, logαlo::Real, logαhi::Real;
        caller::AbstractString)
    at_hi = logα >= logαhi - 1e-3
    at_lo = logα <= logαlo + 1e-3
    (conv && (at_hi || at_lo)) || return conv
    lo = round(exp(logαlo); sigdigits = 6)
    hi = round(exp(logαhi); sigdigits = 6)
    @warn "$caller: the shape ended at its $(at_hi ? "upper" : "lower") bound ($(at_hi ? hi : lo)); " *
          "the variational objective is flat in the shape beyond the bound, so this is not " *
          "an optimum and converged is false. The data ask for a shape outside " *
          "[$lo, $hi]; the Laplace fitter has no such bound."
    return false
end

"""
    fit_gamma_gllvm_va(Y; K, link=LogLink(), …) -> GammaFit

Fit a Gamma GLLVM by maximising the **variational** lower bound
([`gamma_marginal_loglik_va`](@ref)) over `[β; vec(Λ); log α]` with L-BFGS, jointly
estimating the shape `α` — the VA counterpart of [`fit_gamma_gllvm`](@ref) (which
maximises the Laplace marginal). Same warm start (log row-mean intercepts + SVD
loadings + `α₀=2`) and finite-difference gradient. The returned `GammaFit`'s
`loglik` field holds the maximised ELBO (a lower bound on the true log-marginal);
[`aic`](@ref) and [`bic`](@ref) warn on such a fit.
The ELBO is derived for the log link only: any other `link` throws `ArgumentError`.

The shape is confined to `[1e-3, 1e3]`. A fit whose shape ends at either bound is
returned with `converged = false` and a warning, because the objective is flat in the
shape beyond the bound.

A `Y` that contains `missing` is fitted, not rejected: the observation mask is
derived from those cells (a one-time `@info`) and unobserved cells are dropped
from the ELBO. Pass `mask` to drop additional cells.
"""
function fit_gamma_gllvm_va(Y::AbstractMatrix{<:Real}; K::Integer,
        link::Link = LogLink(),
        g_tol::Real = 1e-5, iterations::Integer = 500,
        maxiter::Integer = 100, tol::Real = 1e-9, mask = nothing)
    _va_require_canonical_link("fit_gamma_gllvm_va", link, LogLink())
    _va_check_fit_mask(mask, Y)
    _check_response_support(:positive, Y, mask; caller = "fit_gamma_gllvm_va")
    p, n = size(Y)
    rr = rr_theta_len(p, K)

    Zemp = log.(max.(Y, 1e-6))
    mask === nothing || _mask_warmstart!(Zemp, mask)
    β0 = vec(sum(Zemp; dims = 2)) ./ n
    Zc = Zemp .- β0
    F = svd(Zc)
    kk = min(K, length(F.S))
    Λ0 = zeros(p, K)
    @inbounds for j in 1:kk
        Λ0[:, j] = F.U[:, j] .* (F.S[j] / sqrt(n))
    end
    logα0 = log(2.0)

    θ0 = vcat(β0, pack_lambda(Λ0), logα0)
    # Shape bounds: α·logα − logΓ(α) suffers catastrophic cancellation at very large
    # α, which lets the optimiser run α away to nonsense (e.g. 1e125). Confine the
    # shape to a generous, numerically safe range; the true shape is always inside it.
    logαlo, logαhi = log(1e-3), log(1e3)
    function negelbo(θ)
        β = θ[1:p]
        Λ = unpack_lambda(θ[(p + 1):(p + rr)], p, K)
        α = exp(clamp(θ[p + rr + 1], logαlo, logαhi))
        v = try
            -gamma_marginal_loglik_va(Y, Λ, β, α; maxiter = maxiter, tol = tol,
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
    α̂ = exp(clamp(θ̂[p + rr + 1], logαlo, logαhi))
    loglik, conv, its = _fit_verdict(res)
    conv = _va_shape_bound_verdict(conv, θ̂[p + rr + 1], logαlo, logαhi;
                                   caller = "fit_gamma_gllvm_va")
    return _with_n_sites(_mark_variational(GammaFit(β̂, Λ̂, α̂, link, loglik, conv, its)), Y; mask = mask)
end

function fit_gamma_gllvm_va(Y::AbstractMatrix{<:Union{Missing,Real}};
        mask = nothing, kwargs...)
    if mask === nothing
        Yc, msk = _va_materialize_derived(Y, 1.0, "fit_gamma_gllvm_va")
    else
        Yc, msk = _va_materialize_explicit(Y, 1.0, mask)
    end
    return fit_gamma_gllvm_va(Yc; mask = msk, kwargs...)
end
