# Gaussian-variational (VA / ELBO) marginal for the Delta-Gamma two-part GLLVM
# (occurrence Bernoulli × positive Gamma, log-link mean). Companion to
# families/twopart.jl (the Laplace path) and families/variational_gamma.jl (the
# closed-form Gamma VA). With the v1 convention Λ_z = 0 the occurrence part is
# CONSTANT in the latent z — π_t = logistic(β^z_t) — so the only z-dependence is
# through the positive part's η^c. The positive Gamma log-density is linear in η^c
# and in e^{−η^c}, both of which have closed-form Gaussian expectations, so (as for
# the Gamma VA) the Delta-Gamma ELBO is CLOSED FORM (no Gauss–Hermite).
#
# Gamma(shape α, scale μ/α), μ = e^{η^c} (E[y|y>0]=μ, Var=μ²/α; matches twopart.jl):
#   log p(y>0 | η, α) = log π + (α−1) log y − y α e^{−η^c} − α η^c + α log α − logΓ(α),
#   log p(y=0)        = log(1 − π).
# Under q(z_s)=N(m_s, diag(v_s)) the positive predictor is η^c_ts ~ N(μη_t, σ²_t),
#   μη_t = β^c_t + (Λc m_s)_t,   σ²_t = Σ_k Λc_tk² v_sk,   E_q[e^{−η^c_t}] = e^{−μη_t+σ²_t/2},
# so the per-trait positive expectation is closed form. Per site,
#   ELBO_s = Σ_t L_t − KL_s,   KL_s = ½ Σ_k (v_sk + m_sk² − 1 − log v_sk),
#   L_t = (y_t==0) ? log(1−π_t)
#                  : log(π_t) + [(α−1) log y_t − y_t α e^{−μη_t+σ²_t/2} − α μη_t + α log α − logΓ(α)].
# As Λc→0 (σ²→0, μη=β^c, optimal q = prior m=0,v=1,KL=0) the ELBO reduces EXACTLY to
# the independent two-part Delta-Gamma loglik. The variational params (m_s, v_s) are
# profiled per site by minimising the negative ELBO over [m; logv] with L-BFGS (K small).

# Per-site Delta-Gamma ELBO at variational params ψ = [m (K); logv (K)].
function _va_site_dgamma_elbo(ψ::AbstractVector, y::AbstractVector,
        Λc::AbstractMatrix, Λc2::AbstractMatrix, βz::AbstractVector,
        βc::AbstractVector, α::Real; obs = nothing)
    p, K = size(Λc)
    m  = @view ψ[1:K]
    lv = @view ψ[(K + 1):(2K)]
    v  = exp.(lv)
    σ2 = Λc2 * v
    μη = βc .+ Λc * m
    ℓ = zero(eltype(ψ))
    @inbounds for t in 1:p
        (obs !== nothing && !obs[t]) && continue
        π = inv(one(βz[t]) + exp(-βz[t]))                  # occurrence prob (constant in z)
        π = clamp(π, 1e-12, 1 - 1e-12)
        if y[t] > 0
            w = exp(_clamp_eta(-μη[t] + 0.5 * σ2[t]))      # E_q[e^{−η^c_t}]
            ℓ += log(π) + (α - 1) * log(y[t]) - y[t] * α * w -
                 α * μη[t] + α * log(α) - loggamma(α)
        else
            ℓ += log1p(-π)
        end
    end
    kl = 0.5 * sum(v .+ m .^ 2 .- 1.0 .- lv)
    return ℓ - kl
end

# In-place gradient of the negative per-site Delta-Gamma ELBO at ψ = [m; logv].
# Recomputes w_t = E_q[e^{−η^c_t}] exactly as _va_site_dgamma_elbo does. The
# occurrence part and y=0 species are constant in z, so the sums run ONLY over
# species with y_t>0. The (positive) ELBO gradient is
#   ∂ELBO/∂m_k  = α·Σ_{t:y_t>0} Λc_tk·(y_t·w_t − 1) − m_k
#   ∂ELBO/∂lv_k = −½·α·v_k·Σ_{t:y_t>0} Λc_tk²·y_t·w_t − ½·v_k + ½
# and the objective is −ELBO, so G holds the negation of both. (_clamp_eta's
# derivative is treated as 1; the clamp is inactive for benign data.)
function _va_site_dgamma_grad!(G::AbstractVector, ψ::AbstractVector, y::AbstractVector,
        Λc::AbstractMatrix, Λc2::AbstractMatrix, βz::AbstractVector,
        βc::AbstractVector, α::Real; obs = nothing)
    p, K = size(Λc)
    m  = @view ψ[1:K]
    lv = @view ψ[(K + 1):(2K)]
    v  = exp.(lv)
    σ2 = Λc2 * v
    μη = βc .+ Λc * m
    @inbounds for k in 1:K
        gm = zero(eltype(ψ)); gv = zero(eltype(ψ))
        for t in 1:p
            (obs !== nothing && !obs[t]) && continue
            y[t] > 0 || continue
            w = exp(_clamp_eta(-μη[t] + 0.5 * σ2[t]))      # E_q[e^{−η^c_t}]
            gm += Λc[t, k] * (y[t] * w - 1)
            gv += Λc2[t, k] * y[t] * w
        end
        dELBO_dm  = α * gm - m[k]
        dELBO_dlv = -0.5 * α * v[k] * gv - 0.5 * v[k] + 0.5
        G[k]      = -dELBO_dm
        G[K + k]  = -dELBO_dlv
    end
    return G
end

# Profile (m_s, v_s) for one site by minimising the negative ELBO over [m; logv].
function _va_site_dgamma(y::AbstractVector, Λc::AbstractMatrix, Λc2::AbstractMatrix,
        βz::AbstractVector, βc::AbstractVector, α::Real;
        maxiter::Integer = 100, tol::Real = 1e-9, obs = nothing)
    K = size(Λc, 2)
    # K = 0: there is no variational parameter, and Optim's L-BFGS indexes its
    # zero-length start (a BoundsError). The ELBO is the conditional log-density at β.
    K == 0 && return _va_site_dgamma_elbo(Float64[], y, Λc, Λc2, βz, βc, α; obs = obs)
    negelbo(ψ) = -_va_site_dgamma_elbo(ψ, y, Λc, Λc2, βz, βc, α; obs = obs)
    g!(G, ψ) = _va_site_dgamma_grad!(G, ψ, y, Λc, Λc2, βz, βc, α; obs = obs)
    # Second start and the choice between the two: `_va_site_profile_value` (variational_gamma.jl).
    # Only the positive cells enter the search, as in the gradient above.
    return _va_site_profile_value(negelbo, g!, K, () -> _va_gamma_alt_start(y, Λc2, βc, α, obs);
                                  maxiter = maxiter, tol = tol)
end

"""
    delta_gamma_marginal_loglik_va(Y, Λc, βz, βc, α; maxiter=100, tol=1e-9, mask=nothing) -> Float64

Gaussian-variational (VA) log-marginal lower bound (ELBO) over the `n` sites
(columns) of a Delta-Gamma two-part GLLVM: occurrence probability
`π = logistic(β^z)` (intercept-only, `Λ_z = 0` — constant in the latent z) times a
positive Gamma with mean `μ = exp(β^c + Λ_c z)` and shape `α > 0`. `Y` is p×n with
`0` for absences and positive reals for the positive part, `Λc` is p×K, `βz`/`βc`
length-p. The per-site posterior `q(z_s)=N(m_s, diag(v_s))` is profiled out; the
Delta-Gamma ELBO is closed form (no quadrature). The value is a **lower bound** on
the true log-marginal; as `Λ_c → 0` it equals the independent two-part Delta-Gamma
loglik exactly. Companion to [`delta_gamma_marginal_loglik_laplace`](@ref).
`mask` drops cells (`nothing` keeps every cell). A dropped cell is neither an
absence nor a positive, even when its placeholder is `0` or positive.
"""
function delta_gamma_marginal_loglik_va(Y::AbstractMatrix, Λc::AbstractMatrix,
        βz::AbstractVector, βc::AbstractVector, α::Real;
        maxiter::Integer = 100, tol::Real = 1e-9, mask = nothing)
    size(Λc, 1) == size(Y, 1) == length(βz) == length(βc) ||
        throw(DimensionMismatch("Λc, Y, βz, βc must share p = $(size(Y,1)) rows"))
    _va_check_mask(mask, Y)
    _va_check_response("delta_gamma_marginal_loglik_va", Y, mask)
    _check_response_support(:nonneg_real, Y, mask; caller = "delta_gamma_marginal_loglik_va")
    α > 0 || throw(ArgumentError("shape α must be > 0"))
    Λc2 = Λc .^ 2
    acc = 0.0
    @inbounds for s in axes(Y, 2)
        obs = mask === nothing ? nothing : view(mask, :, s)
        acc += _va_site_dgamma(view(Y, :, s), Λc, Λc2, βz, βc, float(α);
                               maxiter = maxiter, tol = tol, obs = obs)
    end
    return acc
end

"""
    fit_delta_gamma_gllvm_va(Y; K, link=LogLink(), …) -> DeltaGammaFit

Fit a Delta-Gamma two-part GLLVM by maximising the **variational** lower bound
([`delta_gamma_marginal_loglik_va`](@ref)) over `[βz; βc; vec(Λc); log α]` with
L-BFGS, jointly estimating the shape `α` — the VA counterpart of
[`fit_delta_gamma_gllvm`](@ref) (which maximises the Laplace marginal). Same warm
start as the Laplace fit (occurrence logits from the empirical presence rate, `βc`
from `log` mean positives, `Λc` from the SVD of positive-part log-residuals, a
method-of-moments `α₀`) and finite-difference gradient, with the same `log α` clamp
to `[log(1e-3), log(1e3)]` used by [`fit_gamma_gllvm_va`](@ref) to avoid the
catastrophic-cancellation runaway in `α log α − logΓ(α)`. The returned `DeltaGammaFit`'s
`loglik` field holds the maximised ELBO (a lower bound on the true log-marginal);
[`aic`](@ref) and [`bic`](@ref) warn on such a fit.
The ELBO is derived for the log link only: any other `link` throws `ArgumentError`.
A fit whose shape ends at either bound is returned with `converged = false` and a warning.

A `Y` that contains `missing` is fitted, not rejected: the observation mask is
derived from those cells (a one-time `@info`) and unobserved cells are dropped
from the ELBO. A dropped cell is not scored as a zero. Pass `mask` to drop
additional cells.
"""
function fit_delta_gamma_gllvm_va(Y::AbstractMatrix{<:Real}; K::Integer,
        link::Link = LogLink(),
        g_tol::Real = 1e-5, iterations::Integer = 500,
        maxiter::Integer = 100, tol::Real = 1e-9, mask = nothing)
    _va_require_canonical_link("fit_delta_gamma_gllvm_va", link, LogLink())
    p, n = size(Y)
    _va_check_fit_mask(mask, Y)
    _check_twopart_support("fit_delta_gamma_gllvm_va", Y, _tp_positive_ok, "0 or a finite positive real")
    rr = rr_theta_len(p, K)

    βz0 = Vector{Float64}(undef, p); βc0 = Vector{Float64}(undef, p)
    @inbounds for t in 1:p
        if mask === nothing
            npres = count(>(0), view(Y, t, :))
            nobs = n
        else
            npres = 0
            nobs = 0
            for j in 1:n
                mask[t, j] || continue
                nobs += 1
                Y[t, j] > 0 && (npres += 1)
            end
        end
        pr = clamp((npres + 0.5) / (nobs + 1), 1e-3, 1 - 1e-3)
        βz0[t] = log(pr / (1 - pr))
        s = 0.0; c = 0
        for j in 1:n
            (mask === nothing || mask[t, j]) || continue
            if Y[t, j] > 0
                s += Y[t, j]; c += 1
            end
        end
        βc0[t] = c == 0 ? 0.0 : log(max(s / c, 1e-6))
    end
    # method-of-moments shape from standardised positives r = y/μ̂ (mean≈1, Var≈1/α)
    sumsq = 0.0; nres = 0
    @inbounds for t in 1:p
        μt = exp(βc0[t])
        for j in 1:n
            (mask === nothing || mask[t, j]) || continue
            if Y[t, j] > 0
                r = Y[t, j] / μt - 1.0; sumsq += r^2; nres += 1
            end
        end
    end
    α0 = nres > 1 ? clamp((nres - 1) / sumsq, 0.1, 100.0) : 1.0
    Zc = [(mask === nothing || mask[t, j]) && Y[t, j] > 0 ?
          log(max(Y[t, j], 1e-6)) - βc0[t] : 0.0 for t in 1:p, j in 1:n]
    F = svd(Zc); kk = min(K, length(F.S))
    Λc0 = zeros(p, K)
    @inbounds for j in 1:kk
        Λc0[:, j] = F.U[:, j] .* (F.S[j] / sqrt(n))
    end

    θ0 = vcat(βz0, βc0, pack_lambda(Λc0), log(α0))
    # Shape bounds: α·logα − logΓ(α) suffers catastrophic cancellation at very large
    # α, which lets the optimiser run α away to nonsense. Confine the shape to a
    # generous, numerically safe range (same trick as fit_gamma_gllvm_va).
    logαlo, logαhi = log(1e-3), log(1e3)
    function negelbo(θ)
        βz = θ[1:p]; βc = θ[(p + 1):(2p)]
        Λc = unpack_lambda(θ[(2p + 1):(2p + rr)], p, K)
        α = exp(clamp(θ[2p + rr + 1], logαlo, logαhi))
        v = try
            -delta_gamma_marginal_loglik_va(Y, Λc, βz, βc, α; maxiter = maxiter,
                                            tol = tol, mask = mask)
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
    βz = θ̂[1:p]; βc = θ̂[(p + 1):(2p)]
    Λc = unpack_lambda(θ̂[(2p + 1):(2p + rr)], p, K)
    α = exp(clamp(θ̂[2p + rr + 1], logαlo, logαhi))
    # A shape at the bound is not an optimum: `_va_shape_bound_verdict` (variational_gamma.jl).
    loglik, conv, its = _fit_verdict(res)
    conv = _va_shape_bound_verdict(conv, θ̂[2p + rr + 1], logαlo, logαhi;
                                   caller = "fit_delta_gamma_gllvm_va")
    return _mark_variational(DeltaGammaFit(βz, βc, Λc, α, loglik, conv, its))
end

function fit_delta_gamma_gllvm_va(Y::AbstractMatrix{<:Union{Missing,Real}};
        mask = nothing, kwargs...)
    if mask === nothing
        Yc, msk = _va_materialize_derived(Y, 1.0, "fit_delta_gamma_gllvm_va")
    else
        Yc, msk = _va_materialize_explicit(Y, 1.0, mask)
    end
    return fit_delta_gamma_gllvm_va(Yc; mask = msk, kwargs...)
end
