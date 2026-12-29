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

# Subtract the lower endpoint before computing the score at y = 1.
function _truncpois_excess_variance(μ)
    if μ < 1e-3
        μ2 = μ^2
        return μ / 2 + μ2 * (1/12 - μ2/720), μ / 2 + μ2 * (1/6 - μ2/180)
    end
    μtr = μ / (-expm1(-μ))
    return μtr - 1, μtr * (1 - μtr * exp(-μ))
end

# General-link score: ∂ℓ/∂η = [(y − μ_tr)/μ] · me. Log link ⇒ me = μ ⇒ y − μ_tr.
function _glm_score(::TruncatedPoisson, μ, n, me, y)
    excess, _ = _truncpois_excess_variance(μ)
    return ((y - 1) - excess) * (me / μ)
end

# Observed ≡ Fisher here, verified by expansion: var_tr = μtr(1+μ−μtr) gives
# exactly μ[(1−p₀)−μp₀]/(1−p₀)² = μ·dμtr/dμ, which is y-free. Zero-truncation
# does not reintroduce a y-dependence, so this family is unaffected by the
# selector.
_glm_weight_matches_observed(::TruncatedPoisson, ::LogLink) = true

function _glm_weight(::TruncatedPoisson, μ, n, me)
    _, var_tr = _truncpois_excess_variance(μ)
    return (me / μ)^2 * var_tr
end

function _glm_logpdf(::TruncatedPoisson, μ, n, y)
    yi = Int(y)
    yi < 1 && return oftype(μ, -Inf)
    if μ < 1e-3
        # log(μ / expm1(μ)) is the only rate-dependent term at y = 1.
        μ2 = μ^2
        return logpdf(Poisson(μ), yi - 1) + μ / 2 -
            μ2 * (1/24 - μ2/2880) - log(yi)
    end
    log_nz = log(-expm1(-μ))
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

Result of [`fit_truncated_poisson_gllvm`](@ref). `offset` is the p×n training offset the fit was
made with (`nothing` when none was given); `getLV`, `predict` and `residuals` use it by default.
"""
struct TruncatedPoissonFit
    β::Vector{Float64}
    Λ::Matrix{Float64}
    link::Link
    loglik::Float64
    converged::Bool
    iterations::Int
    theta_packed::Vector{Float64}
    offset::Union{Nothing,Matrix{Float64}}   # training offset (p×n); `nothing` = none
end

# Pre-offset compat tier (7 positional args): no stored training offset.
TruncatedPoissonFit(β, Λ, link, loglik, converged, iterations, theta_packed) =
    TruncatedPoissonFit(β, Λ, link, loglik, converged, iterations, theta_packed, nothing)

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

`n_init` (default `1`, a single start; the call is then exactly the fit without the keyword)
fits from `n_init` starts and returns the one with the highest log-likelihood, preferring
converged fits, with the same seeding and selection as `n_init` in [`fit_nb_gllvm`](@ref)
(start 1 is the usual warm start or your `Λ_init`; starts `2:n_init` use seeded
lower-triangular `0.3 * randn` loadings). Fit time is roughly `n_init` times the
single-start time. A start that throws is skipped; if all of starts `2:n_init` fail, the first
fit is returned.
"""
function fit_truncated_poisson_gllvm(Y::AbstractMatrix; K::Integer, n_init::Integer = 1, kwargs...)
    n_init >= 1 || throw(ArgumentError("fit_truncated_poisson_gllvm: n_init must be at least 1; got $n_init"))
    return _best_of_starts(_fit_truncated_poisson_gllvm_start, Y, K, n_init, kwargs)
end

function _fit_truncated_poisson_gllvm_start(Y::AbstractMatrix; K::Integer,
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
    # Start values are taken to Float64: `float.(x)` keeps a Float32 start as Float32, and
    # with no Float64 dispersion entry in θ0 the whole optimisation then ran in Float32.
    β0 = β_init === nothing ? vec(sum(Zemp; dims = 2)) ./ n :
         _rescue_beta_init(collect(Float64, β_init), Zemp, offset; mask = msk,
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
        collect(Float64, Λ_init)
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
        catch e
            e isa InterruptException && rethrow()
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
                               collect(Float64, θ̂), _stored_offset(offset))
end
