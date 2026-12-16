# Zero-truncated Poisson family for the generic Laplace core.
#
# Twin gllvmTMB family_id 10 (`truncated_poisson()`, log link; y ≥ 1 strictly):
#   ℓ = log Poisson(y; μ) − log(1 − e^{−μ}),   μ = exp(η), η = β + Λz.
# Score / weight (log link: me = μ) match the hurdle positive-block formulas:
#   μ_tr = μ / (1 − e^{−μ}),   s = y − μ_tr,   W = μ_tr (1 + μ − μ_tr).
# Cite: gllvmTMB `src/gllvmTMB.cpp` fid==10; `R/families.R` truncated_poisson().

"""
    TruncatedPoisson()

Marker for zero-truncated Poisson (support `{1,2,…}`; log link on the
*untruncated* mean `μ = exp(η)`). Distinct from Distributions.jl `Poisson()` and
from the hurdle occurrence×truncated two-part family.
"""
struct TruncatedPoisson end

_clamp_mu(::TruncatedPoisson, μ) = max(μ, 1e-12)

# Below this μ the literal forms `1 − e^{−μ}` and `1 + μ − μ_tr` lose their leading digits.
# Measured on the literal forms: the variance was 22% low at μ = 1e-8, 1.7e3 times too
# large at μ = 1e-10, and NEGATIVE (−2.2e-5, a negative Laplace weight) at μ = 1e-12, the
# `_clamp_mu` floor; the truncated mean was off by 2.2e-5 there, and so was the score.
# At or above it the literal forms are kept, so ordinary fits are bit-identical.
const _TRUNCPOIS_SMALL_MU = 1.0e-2

# e^μ − 1 − μ = Σ_{k ≥ 2} μ^k / k!, summed directly for 0 < μ < `_TRUNCPOIS_SMALL_MU`
# (the k = 9 term is below 3e-24 of the sum). Generic in the number type (ForwardDiff).
function _truncpois_expm1mx(μ)
    return μ^2 / 2 * (1 + μ / 3 * (1 + μ / 4 * (1 + μ / 5 * (1 + μ / 6 * (1 + μ / 7 * (1 + μ / 8))))))
end

# Truncated mean / variance helpers (untruncated μ > 0).
function _truncpois_mean_var(μ)
    p0 = exp(-μ)
    if μ < _TRUNCPOIS_SMALL_MU
        # 1 − p₀ = −expm1(−μ), and 1 + μ − μ_tr = p₀ (e^μ − 1 − μ) / (1 − p₀), every factor
        # positive, so the variance cannot round to a negative number.
        denom = -expm1(-μ)
        μtr = μ / denom
        var_tr = μtr * p0 * _truncpois_expm1mx(μ) / denom
        return μtr, var_tr
    end
    denom = 1 - p0
    μtr = μ / denom
    var_tr = μtr * (1 + μ - μtr)
    return μtr, var_tr
end

# General-link score: ∂ℓ/∂η = [(y − μ_tr)/μ] · me. Log link ⇒ me = μ ⇒ y − μ_tr.
function _glm_score(::TruncatedPoisson, μ, n, me, y)
    μtr, _ = _truncpois_mean_var(μ)
    return (y - μtr) / μ * me
end

# Observed ≡ Fisher here, verified by expansion: var_tr = μtr(1+μ−μtr) gives
# exactly μ[(1−p₀)−μp₀]/(1−p₀)² = μ·dμtr/dμ, which is y-free. Zero-truncation
# does not reintroduce a y-dependence, so this family is unaffected by the
# selector.
_glm_weight_matches_observed(::TruncatedPoisson, ::LogLink) = true

function _glm_weight(::TruncatedPoisson, μ, n, me)
    _, var_tr = _truncpois_mean_var(μ)
    return (me / μ)^2 * var_tr
end

function _glm_logpdf(::TruncatedPoisson, μ, n, y)
    yi = Int(y)
    yi < 1 && return oftype(μ, -Inf)
    # log(1 − e^{−μ}). For small μ, `log1p(-exp(-μ))` inherits the rounding of e^{−μ}
    # (relative error about eps/μ) and the old `log(μ)` shortcut below 1e-8 dropped the
    # −μ/2 term; `-expm1(-μ)` is accurate throughout. Unchanged at ordinary μ.
    log_nz = μ < _TRUNCPOIS_SMALL_MU ? log(-expm1(-μ)) : log1p(-exp(-μ))
    return logpdf(Poisson(μ), yi) - log_nz
end

# Enable Fisher-scoring backtracking like Poisson.
_laplace_mode_should_backtrack(::TruncatedPoisson) = true

"""
    truncated_poisson_marginal_loglik_laplace(Y, Λ, β, link=LogLink(); kwargs...) -> Float64

Laplace log-marginal for a zero-truncated Poisson GLLVM. `Y` must be integer
counts with every observed cell `≥ 1` (zeros are invalid under this family).
"""
truncated_poisson_marginal_loglik_laplace(Y::AbstractMatrix,
        Λ::AbstractMatrix, β::AbstractVector, link::Link = LogLink(); kwargs...) =
    marginal_loglik_laplace(TruncatedPoisson(), Y, ones(Int, size(Y)), Λ, β, link; kwargs...)

"""
    TruncatedPoissonFit

Result of [`fit_truncated_poisson_gllvm`](@ref).
"""
struct TruncatedPoissonFit
    β::Vector{Float64}
    Λ::Matrix{Float64}
    link::Link
    loglik::Float64
    converged::Bool
    iterations::Int
    theta_packed::Vector{Float64}
end

function Base.show(io::IO, f::TruncatedPoissonFit)
    p, K = size(f.Λ)
    print(io, "TruncatedPoissonFit(p=", p, ", K=", K,
          ", link=", nameof(typeof(f.link)),
          ", loglik=", round(f.loglik; sigdigits = 7),
          f.converged ? "" : ", NOT CONVERGED", ")")
end

"""
    fit_truncated_poisson_gllvm(Y; K, link=LogLink(), …) -> TruncatedPoissonFit

Fit a zero-truncated Poisson GLLVM by Laplace + LBFGS (finite-difference
outer gradient). Twin-aligned: log link on untruncated `μ`, support `y ≥ 1`.
Throws if any observed cell is `< 1`.
"""
function fit_truncated_poisson_gllvm(Y::AbstractMatrix; K::Integer,
        link::Link = LogLink(), mask = nothing, offset = nothing,
        β_init = nothing, Λ_init = nothing,
        g_tol::Real = 1e-5, iterations::Integer = 500,
        newton_maxiter::Integer = 100, newton_tol::Real = 1e-9)
    link isa LogLink || throw(ArgumentError(
        "fit_truncated_poisson_gllvm: only LogLink is supported (twin truncated_poisson)"))
    # y = 0 is rejected by the dedicated zero check below (its message names the cell); this one
    # catches negative, non-integer and non-finite cells before the Integer conversion.
    _check_response_support(:count, Y, _resolve_obs_mask(mask, Y); caller = "fit_truncated_poisson_gllvm")
    p, n = size(Y)
    offset = _normalize_offset(offset, p, n; Y = Y, mask = mask,
                               caller = "fit_truncated_poisson_gllvm")
    rr = rr_theta_len(p, K)
    msk = _resolve_obs_mask(mask, Y)
    Yc = Integer.(_sanitize_unobserved(Y, msk, 1))   # placeholder 1 for masked (never enters ℓ)
    # Reject zeros in observed cells.
    @inbounds for t in 1:p, s in 1:n
        (msk !== nothing && !msk[t, s]) && continue
        Yc[t, s] < 1 && throw(ArgumentError(
            "truncated_poisson requires y ≥ 1; found y=$(Yc[t, s]) at ($t,$s)"))
    end

    Zemp = [linkfun(link, max(Float64(Yc[t, i]), 1.0)) for t in 1:p, i in 1:n]
    offset === nothing || (Zemp .-= offset)
    if msk !== nothing
        @inbounds for t in 1:p
            obs = view(msk, t, :)
            cnt = count(obs)
            rowmean = cnt > 0 ? sum(Zemp[t, i] for i in 1:n if msk[t, i]) / cnt : 0.0
            for i in 1:n
                msk[t, i] || (Zemp[t, i] = rowmean)
            end
        end
    end
    β0 = β_init === nothing ? vec(sum(Zemp; dims = 2)) ./ n :
         _rescue_beta_init(collect(float.(β_init)), Zemp, offset; mask = msk,
                           guarded = _eta_cap_guarded(link), caller = "fit_truncated_poisson_gllvm")   # #874
    Zc = Zemp .- β0
    Λ0 = if Λ_init === nothing
        F = svd(Zc)
        kk = min(K, length(F.S))
        L = zeros(p, K)
        @inbounds for j in 1:kk
            L[:, j] = F.U[:, j] .* (F.S[j] / sqrt(n))
        end
        L
    else
        collect(float.(Λ_init))
    end

    θ0 = vcat(β0, pack_lambda(Λ0))
    N1 = ones(Int, size(Yc))
    function negll(θ)
        β = θ[1:p]
        Λ = unpack_lambda(θ[(p + 1):(p + rr)], p, K)
        _eta_cap_guarded(link) && _eta_above_clamp(β, offset; mask = msk) && return 1e12   # #869: η-clamp plateau
        v = try
            -marginal_loglik_laplace(TruncatedPoisson(), Yc, N1, Λ, β, link;
                                     mask = msk, offset = offset,
                                     maxiter = newton_maxiter, tol = newton_tol)
        catch
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    ls = Optim.LBFGS(linesearch = Optim.LineSearches.BackTracking(order = 3))
    opts = Optim.Options(g_tol = g_tol, iterations = iterations)
    res = Optim.optimize(negll, θ0, ls, opts; autodiff = :finite)
    θ̂ = Optim.minimizer(res)
    β̂ = θ̂[1:p]
    Λ̂ = unpack_lambda(θ̂[(p + 1):(p + rr)], p, K)
    loglik, conv, iters = _fit_verdict(res)
    conv = _eta_cap_verdict(conv, link, β̂, offset; mask = msk,
                            caller = "fit_truncated_poisson_gllvm")
    return TruncatedPoissonFit(β̂, Λ̂, link, loglik, conv, iters,
                               collect(Float64, θ̂))
end
