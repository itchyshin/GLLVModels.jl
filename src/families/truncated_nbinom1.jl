# Zero-truncated NB1 family for the generic Laplace core (first slice: shared φ).
#
# R twin: gllvmTMB `truncated_nbinom1(link = "log")` (R/families.R). The R constructor
# is exported, but the current multivariate fitter rejects it ("Unsupported family"),
# and `src/gllvmTMB.cpp` has no family id for it (only fid 10 truncated Poisson and
# fid 11 truncated NB2). What the R side pins down is the semantics, and they are
# those of the R constructor's `linkinv` plus the C++ NB1 (fid 15) and truncated NB2
# (fid 11) kernels:
#
#   NB1:          Var = μ(1 + φ), size r = μ/φ, p0 = P(Y = 0) = (1 + φ)^(-μ/φ)
#   truncated:    ℓ = log NB1(y; μ, φ) − log(1 − p0),   y ≥ 1,   μ = exp(η)
#   R linkinv:    E[Y | Y ≥ 1] = μ / (1 − p0),  log p0 = −(μ/φ) log1p(φ)
#
# log link only, as on the twin. φ is shared across traits in this slice; the twin's
# NB1 route is per-trait (`log_phi_nbinom1`), so a per-trait φ is the follow-up.
#
# With a = −log p0 = c μ and c = log1p(φ)/φ, the μ-derivatives of the truncation
# term −log(1 − e^(−a)) are
#     ∂/∂μ   = −c / expm1(a)
#     ∂²/∂μ² = +c² e^a / expm1(a)²
# and the NB1 part contributes S_y/φ² (S_y = Σ_{k<y} 1/(r+k)²) to −∂²ℓ/∂μ². The
# truncated Fisher information is therefore E_trunc[S_Y]/φ² − c² e^a / expm1(a)²,
# with E_trunc[S_Y] = E_NB1[S_Y]/(1 − p0) because S_0 = 0.

export TruncatedNegBin1, fit_truncated_nbinom1_gllvm, TruncatedNegBin1Fit,
       truncated_nbinom1_marginal_loglik_laplace

"""
    TruncatedNegBin1(φ)
    TruncatedNegBin1()

EXPERIMENTAL: marker for zero-truncated NB1 (support `{1,2,…}`; log link on the *untruncated*
mean `μ = exp(η)`; linear-variance dispersion `φ` with `Var = μ(1 + φ)` before
truncation) — the Julia counterpart of gllvmTMB's `truncated_nbinom1()`. The log
density is `log NB1(y; μ, φ) − log(1 − p0)` with `p0 = (1 + φ)^(−μ/φ)`.

The `φ` field is a tag payload only: [`fit_truncated_nbinom1_gllvm`](@ref) always
estimates a shared `φ` (start `φ_init`, default 1) and never reads this field.
Pass the marker to [`fit_gllvm`](@ref) as `family = TruncatedNegBin1()`.

The current gllvmTMB fitter refuses `truncated_nbinom1()`, so there is no fitted R
twin to compare against; the density is pinned to the R constructor's `linkinv` and
the C++ NB1 / truncated NB2 kernels instead.
"""
struct TruncatedNegBin1{T<:Real}
    φ::T
end
TruncatedNegBin1() = TruncatedNegBin1{Float64}(1.0)

_clamp_mu(::TruncatedNegBin1, μ) = max(μ, 1e-12)
_laplace_mode_should_backtrack(::TruncatedNegBin1) = true

# a = −log p0 = (μ/φ) log1p(φ), and c = log1p(φ)/φ (→ 1 as φ → 0).
_truncnb1_a(μ, φ) = (μ / φ) * log1p(φ)
_truncnb1_c(φ) = log1p(φ) / φ
# Algebraically inv(expm1(a)), without overflow for large a.
_truncnb1_inv_expm1(a) = exp(-a) / (-expm1(-a))
# Algebraically exp(a) / expm1(a)^2, without overflow for large a.
_truncnb1_curvature_factor(a) = exp(-a) / (-expm1(-a))^2

# E[Y | Y ≥ 1] = μ / (1 − p0): the R constructor's `linkinv`.
function _truncnb1_mean(μ, φ)
    return μ / (-expm1(-_truncnb1_a(μ, φ)))
end

function _glm_logpdf(f::TruncatedNegBin1, μ, n, y)
    yi = Int(y)
    yi < 1 && return oftype(float(μ), -Inf)
    φ = f.φ
    return _nb2_logpdf_mean(μ, μ / φ, yi) - log(-expm1(-_truncnb1_a(μ, φ)))
end

# ∂ℓ/∂μ for one cell.
function _truncnb1_score_mu(f::TruncatedNegBin1, μ, y)
    φ = f.φ
    d1, _ = _nb1_rise_diffs(μ / φ, Int(y))
    return (d1 - log1p(φ)) / φ - _truncnb1_c(φ) * _truncnb1_inv_expm1(_truncnb1_a(μ, φ))
end

_glm_score(f::TruncatedNegBin1, μ, n, me, y) = me * _truncnb1_score_mu(f, μ, y)

# Expected-information weight wrt η: me² · I_μ (see the header for I_μ).
function _glm_weight(f::TruncatedNegBin1, μ, n, me)
    φ = float(f.φ)
    a = _truncnb1_a(μ, φ)
    c = _truncnb1_c(φ)
    I_μ = _nb1_fisher_mu(μ, φ) * (1 + _truncnb1_inv_expm1(a)) - c^2 * _truncnb1_curvature_factor(a)
    return me^2 * max(I_μ, 1e-12)
end

# Observed conditional curvature −∂²ℓ/∂η² at the log link (TMB's Laplace curvature):
#   −μ ℓ_μ − μ² ℓ_μμ,  ℓ_μμ = −S_y/φ² + c² e^a / expm1(a)².
function _truncnb1_observed_weight(f::TruncatedNegBin1, μ, y, link::Link)
    link isa LogLink || throw(ArgumentError(
        "hessian=:observed for truncated_nbinom1 is supported only with LogLink()"))
    φ = float(f.φ)
    a = _truncnb1_a(μ, φ)
    c = _truncnb1_c(φ)
    _, d2 = _nb1_rise_diffs(μ / φ, Int(y))
    ℓ_μ = _truncnb1_score_mu(f, μ, y)
    ℓ_μμ = d2 / φ^2 + c^2 * _truncnb1_curvature_factor(a)
    return -μ * ℓ_μ - μ^2 * ℓ_μμ
end

_default_hessian(::TruncatedNegBin1, ::LogLink) = :observed
_glm_obs_weight(f::TruncatedNegBin1, μ, n, me, y, link::LogLink, η) =
    _truncnb1_observed_weight(f, μ, y, link)

"""
    truncated_nbinom1_marginal_loglik_laplace(Y, Λ, β, φ; link=LogLink(),
                                              hessian=:observed, kwargs...) -> Float64

EXPERIMENTAL: Laplace log-marginal over the `n` sites (columns) of a zero-truncated NB1 GLLVM with
shared dispersion `φ` (`Var = μ(1+φ)` before truncation) — a thin wrapper over the
family-generic `marginal_loglik_laplace` with the `TruncatedNegBin1(φ)` marker. `Y` is
the p×n integer count matrix with every observed cell `≥ 1`; `Λ` p×K; `β` length-p.
With `Λ = 0` it is the sum of the independent zero-truncated NB1 log densities.
`hessian = :observed` (default, TMB's curvature) or `:fisher`.
"""
function truncated_nbinom1_marginal_loglik_laplace(Y::AbstractMatrix, Λ::AbstractMatrix,
        β::AbstractVector, φ::Real; link::Link = LogLink(), kwargs...)
    link isa LogLink || throw(ArgumentError(
        "truncated_nbinom1_marginal_loglik_laplace: only LogLink is supported (twin truncated_nbinom1)"))
    return marginal_loglik_laplace(TruncatedNegBin1(float(φ)), Y, ones(Int, size(Y)),
                                   Λ, β, link; kwargs...)
end

"""
    TruncatedNegBin1Fit

EXPERIMENTAL: result of [`fit_truncated_nbinom1_gllvm`](@ref); intercepts `β` (length p), loadings
`Λ` (p×K), the shared dispersion `φ` (`Var = μ(1+φ)` before truncation), the `link`,
the maximised Laplace `loglik`, the optimiser `converged` flag, `iterations`, the
Laplace curvature `hessian` the objective used, and the p×n training `offset`
(`nothing` when none).
"""
struct TruncatedNegBin1Fit
    β::Vector{Float64}
    Λ::Matrix{Float64}
    φ::Float64
    link::Link
    loglik::Float64
    converged::Bool
    iterations::Int
    hessian::Symbol
    offset::Union{Nothing,Matrix{Float64}}
end

function Base.show(io::IO, f::TruncatedNegBin1Fit)
    p, K = size(f.Λ)
    print(io, "TruncatedNegBin1Fit(p=", p, ", K=", K, ", φ=", round(f.φ; sigdigits = 4),
          ", link=", nameof(typeof(f.link)),
          ", loglik=", round(f.loglik; sigdigits = 7),
          f.converged ? "" : ", NOT CONVERGED", ")")
end

"""
    fit_truncated_nbinom1_gllvm(Y; K, link=LogLink(), mask=nothing, offset=nothing,
                                hessian=:observed, φ_init=nothing, …) -> TruncatedNegBin1Fit

EXPERIMENTAL: fit a zero-truncated NB1 GLLVM by L-BFGS (finite-difference outer gradient) over
`[β; pack(Λ); log φ]` on the Laplace marginal
([`truncated_nbinom1_marginal_loglik_laplace`](@ref)), with one `φ` shared across
traits. `Y` is a p×n integer matrix (may contain `missing`; masked cells are dropped)
whose observed cells are all `≥ 1`; `K` the latent dimension. Only the log link is
supported, as on the twin `truncated_nbinom1()`.

First slice: no Laplace breakdown guard and no per-trait `φ` yet (see the dev-log
after-task report); `converged` requires Optim's verdict and the gradient test.
"""
function fit_truncated_nbinom1_gllvm(Y::AbstractMatrix; K::Integer,
        link::Link = LogLink(), mask = nothing, offset = nothing,
        hessian::Symbol = :observed,
        β_init = nothing, Λ_init = nothing, φ_init = nothing,
        g_tol::Real = 1e-5, iterations::Integer = 500,
        newton_maxiter::Integer = 100, newton_tol::Real = 1e-9)
    link isa LogLink || throw(ArgumentError(
        "fit_truncated_nbinom1_gllvm: only LogLink is supported (twin truncated_nbinom1)"))
    hessian in (:observed, :fisher) || throw(ArgumentError(
        "fit_truncated_nbinom1_gllvm: hessian must be :observed or :fisher; got :$hessian"))
    _check_response_support(:count, Y, _resolve_obs_mask(mask, Y);
                            caller = "fit_truncated_nbinom1_gllvm")
    p, n = size(Y)
    offset = _normalize_offset(offset, p, n; Y = Y, mask = mask,
                               caller = "fit_truncated_nbinom1_gllvm")
    rr = rr_theta_len(p, K)
    msk = _resolve_obs_mask(mask, Y)
    Yc = Integer.(_sanitize_unobserved(Y, msk, 1))
    @inbounds for t in 1:p, s in 1:n
        (msk !== nothing && !msk[t, s]) && continue
        Yc[t, s] < 1 && throw(ArgumentError(
            "truncated_nbinom1 requires y ≥ 1; found y=$(Yc[t, s]) at ($t,$s)"))
    end

    Zemp = [linkfun(link, max(Float64(Yc[t, i]), 1.0)) for t in 1:p, i in 1:n]
    offset === nothing || (Zemp .-= offset)
    if msk !== nothing
        @inbounds for t in 1:p
            cnt = count(view(msk, t, :))
            rowmean = cnt > 0 ? sum(Zemp[t, i] for i in 1:n if msk[t, i]) / cnt : 0.0
            for i in 1:n
                msk[t, i] || (Zemp[t, i] = rowmean)
            end
        end
    end
    β0 = β_init === nothing ? vec(sum(Zemp; dims = 2)) ./ n :
         _rescue_beta_init(collect(float.(β_init)), Zemp, offset; mask = msk,
                           guarded = _eta_cap_guarded(link),
                           caller = "fit_truncated_nbinom1_gllvm")
    Λ0 = if Λ_init === nothing
        F = svd(Zemp .- β0)
        kk = min(K, length(F.S))
        L = zeros(p, K)
        @inbounds for j in 1:kk
            L[:, j] = F.U[:, j] .* (F.S[j] / sqrt(n))
        end
        L
    else
        collect(float.(Λ_init))
    end
    logφ0 = φ_init === nothing ? log(1.0) : log(float(φ_init))

    function negll(θ)
        β = θ[1:p]
        Λ = unpack_lambda(θ[(p + 1):(p + rr)], p, K)
        φ = exp(θ[p + rr + 1])
        _eta_cap_guarded(link) && _eta_above_clamp(β, offset; mask = msk) && return 1e12
        v = try
            -truncated_nbinom1_marginal_loglik_laplace(Yc, Λ, β, φ; link = link,
                    mask = msk, offset = offset, hessian = hessian,
                    maxiter = newton_maxiter, tol = newton_tol)
        catch e
            e isa InterruptException && rethrow()
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    ls = Optim.LBFGS(linesearch = Optim.LineSearches.BackTracking(order = 3))
    opts = Optim.Options(g_tol = g_tol, iterations = iterations)
    res = Optim.optimize(negll, vcat(β0, pack_lambda(Λ0), logφ0), ls, opts; autodiff = :finite)
    θ̂ = collect(Float64, Optim.minimizer(res))
    β̂ = θ̂[1:p]
    Λ̂ = unpack_lambda(θ̂[(p + 1):(p + rr)], p, K)
    φ̂ = exp(θ̂[p + rr + 1])
    ll, conv, iters = _fit_verdict(Optim.minimum(res),
        Optim.converged(res) && _nb1_grouped_g_met(res, g_tol), Optim.iterations(res))
    conv = _eta_cap_verdict(conv, link, β̂, offset; mask = msk,
                            caller = "fit_truncated_nbinom1_gllvm")
    return TruncatedNegBin1Fit(β̂, Λ̂, φ̂, link, ll, conv, iters, hessian, _stored_offset(offset))
end
