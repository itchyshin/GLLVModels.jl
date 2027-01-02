# Quadratic-response GLLVM (species optima / tolerances).
#
# In the linear Laplace GLLVM (src/families/laplace.jl) each species responds to
# the latent gradient through a *linear* predictor η_t(z) = β_t + Σ_k Λ_tk z_k.
# The quadratic-response model adds a per-species quadratic term:
#
#     η_t(z) = β_t + Σ_k Λ_tk z_k + Σ_k D_tk z_k²        (z ~ N(0, I_K))
#
# When D_tk < 0 the response is unimodal along latent axis k with an optimum
# (niche centre) at z_k* = −Λ_tk / (2 D_tk) and a tolerance (niche width) set by
# the curvature; D_tk > 0 gives a U-shaped (anti-optimum) response. This is the
# ecological "optimum/tolerance" parameterisation popularised by canonical and
# quadratic ordination (van der Aart & Smeenk-Enserink; ter Braak's Gaussian
# response model), here as a latent-variable GLLVM.
#
# Mathematically this is *the linear Laplace model with a z-dependent Jacobian*:
#     J_tk(z) = ∂η_t/∂z_k = Λ_tk + 2·D_tk·z_k.
# Everything else — the family score/weight/log-density, the μ/η clamps, the SPD
# Gauss–Newton (expected-information) Hessian and its logdet — is reused verbatim
# from the family pieces. The mode-finder differs only in that J is recomputed at
# each Fisher-scoring step (in the linear model J = Λ is constant).
#
# Reduction: at D = 0, J = Λ for all z, A = Λ'WΛ + I, and η = β + Λz, so each
# site's quadratic Laplace term is byte-for-byte the linear `laplace_loglik_site`,
# and `quadratic_marginal_loglik_laplace` reduces EXACTLY to
# `marginal_loglik_laplace` (tested at atol = 1e-8).

# --- per-site quadratic Laplace (mirrors families/laplace.jl, recomputing J) ---

# μ clamp of the quadratic kernels. The shared Beta clamp (1e-6) is reached at η = ±13.8.
# A species with a narrow tolerance is beyond that at ordinary sites, and there the clamped
# log density is flat in η while the score formula is not: the line search sees no gain
# along the step and the site gets no value, even at the parameters that made the data.
# For Beta only the η clamp (±30) is left to act; this one keeps μ inside (0, 1) for the
# links that reach 0 or 1 before that. At D = 0 the value therefore equals the linear Beta
# kernel's only while every |η| is below 13.8.
_quadratic_clamp_mu(family, μ) = _clamp_mu(family, μ)
_quadratic_clamp_mu(::Beta, μ) = clamp(μ, 1e-14, 1 - 1e-14)

# Per-site log-posterior `ℓ(z) − ½z'z` under the quadratic predictor, with the same
# η/μ clamps as the mode search. The line search in `_quadratic_mode_conv` compares it.
function _quadratic_mode_logpost(family, y::AbstractVector, n::AbstractVector,
        Λ::AbstractMatrix, D::AbstractMatrix, β::AbstractVector, link::Link,
        z::AbstractVector)
    q = -0.5 * dot(z, z)
    @inbounds for t in eachindex(y)
        η = β[t]
        for k in eachindex(z)
            η += Λ[t, k] * z[k] + D[t, k] * z[k]^2
        end
        μ = _quadratic_clamp_mu(family, linkinv(link, _clamp_eta(link, η)))
        q += _glm_logpdf(family, μ, n[t], y[t])
    end
    return q
end

# Inner mode-finder with a convergence report. Returns `(ẑ, converged)` for one site
# under the quadratic predictor, with the Jacobian J = Λ + 2·D·diag(z) rebuilt at
# every iteration.
#
# Before 2026-12-14 this loop took full Gauss–Newton (Fisher-scoring) steps with no
# damping and returned whatever `z` it held after `maxiter`, converged or not. With a
# z-dependent Jacobian the Gauss–Newton matrix J'WJ + I is not the curvature of the
# log-posterior (it drops the term −2·diag(D's)), so the undamped iteration is not a
# contraction: it cycled, or ran away (z ≈ 7e4 on a 6-species Poisson site with
# D ≈ −0.3), and `quadratic_loglik_site` then returned a FINITE wrong value (−2.7e9 at
# that site, against −15.87 by quadrature) that slipped past the fitter's 1e12
# sentinel. Fits stopped at such points with `converged = true`, below the linear fit
# they nest (#1244).
#
# Now: the step solves the full curvature C = J'W_obs J + I − 2·diag(D's) when that
# matrix is positive definite (Newton). Every step is backtracked until the per-site
# log-posterior does not decrease. `converged` is true only when the full proposed
# step is below `tol`. At D = 0 the two matrices coincide for a canonical link and the
# iteration is the linear model's Fisher scoring.
#
# Where C is not positive definite the second-order model of the log-posterior has no
# maximum, and the step comes from the Gauss–Newton matrix J'WJ + I. That is an ascent
# direction, but its length ignores the negative curvature: near a saddle the search
# creeps away from it and can use all `maxiter` steps at parameters where a mode
# exists (two NB2 sites needed 117 and 134 steps). Until 2026-12-23 such a site was
# left without a value, and a point with zero gradient was certified even when it was
# a saddle or a local minimum.
#
# Now the search has two stages (`_quadratic_mode_search`). The first is the search
# just described, with one change: a point where C is not positive definite and the
# step is below `tol` is stationary but is not known to be a maximum. The search
# first tries to leave it along the eigenvector of the smallest eigenvalue of C, in
# both senses, and certifies it only if no step along that line gains more than
# rounding. A site the first stage does not certify gets a second search from z = 0
# that follows the negative curvature: with C = V·diag(λ)·V' and the gradient
# γ = V'g in that basis, the step along each eigenvector is γ_i/|λ_i|, the Newton
# step where λ_i > 0 and the same length uphill where λ_i < 0 (the model rises on
# that side). Each component is at most `_QUADRATIC_MODE_RADIUS`, because the model
# says nothing about how far to go where it has no maximum. The same backtracking and
# the same certificate apply; the Gauss–Newton step remains there only for a C that
# is not finite. The first stage is kept so that a site it certifies keeps its mode:
# where a site has several maxima the two steps can end at different ones.
const _QUADRATIC_MODE_RADIUS = 1.0

function _quadratic_mode_conv(family, y::AbstractVector, n::AbstractVector,
        Λ::AbstractMatrix, D::AbstractMatrix, β::AbstractVector, link::Link;
        maxiter::Integer = 100, tol::Real = 1e-9)
    z, ok = _quadratic_mode_search(family, y, n, Λ, D, β, link, false, maxiter, tol)
    ok && return z, true
    return _quadratic_mode_search(family, y, n, Λ, D, β, link, true, maxiter, tol)
end

# One stage of the search. `curved = false`: Gauss–Newton step where C is not positive
# definite. `curved = true`: the step from the eigen decomposition of C.
function _quadratic_mode_search(family, y::AbstractVector, n::AbstractVector,
        Λ::AbstractMatrix, D::AbstractMatrix, β::AbstractVector, link::Link,
        curved::Bool, maxiter::Integer, tol::Real)
    K = size(Λ, 2)
    z = zeros(K)
    canonical = _glm_weight_matches_observed(family, link)
    r = _QUADRATIC_MODE_RADIUS
    for _ in 1:maxiter
        η  = _clamp_eta.(Ref(link), β .+ Λ * z .+ D * (z .^ 2))
        μ  = _quadratic_clamp_mu.(Ref(family), linkinv.(Ref(link), η))
        me = mu_eta.(Ref(link), η)
        s  = _glm_score.(Ref(family), μ, n, me, y)
        W  = _glm_weight.(Ref(family), μ, n, me)
        J  = Λ .+ 2 .* D .* z'                        # p×K, J[t,k] = Λ[t,k] + 2 D[t,k] z[k]
        g  = J' * s .- z                              # gradient of the log-posterior
        Wo = canonical ? W :
             [_glm_obs_weight(family, μ[t], n[t], me[t], y[t], link, η[t]) for t in eachindex(y)]
        C  = Symmetric(J' * (Wo .* J) + I - 2 .* Diagonal(D' * s))   # full curvature
        finiteC = all(isfinite, C)
        ch = finiteC ? cholesky(C; check = false) : nothing
        newton = ch !== nothing && issuccess(ch)
        indefinite = !newton && finiteC && all(isfinite, g)
        E  = indefinite && curved ? eigen(C) : nothing
        Δ  = if newton
            ch \ g
        elseif E !== nothing
            E.vectors * clamp.((E.vectors' * g) ./ max.(abs.(E.values), eps()), -r, r)
        else
            _safe_solve(Symmetric(J' * (W .* J) + I), g)             # Gauss–Newton, SPD
        end
        (Δ === nothing || !all(isfinite, Δ)) && return z, false
        stationary = maximum(abs, Δ) < tol
        stationary && !indefinite && return z .+ Δ, true
        stationary && E === nothing && (E = eigen(C))
        q0 = _quadratic_mode_logpost(family, y, n, Λ, D, β, link, z)
        if isfinite(q0)
            # The slack only absorbs rounding in q once the step is tiny. Leaving a
            # stationary point must gain more than that.
            slack = 1e-12 * (1 + abs(q0))
            v = Δ
            if stationary
                v = E.vectors[:, argmin(E.values)]
                v = (dot(v, g) < 0 ? -r : r) .* v
            end
            gain = stationary ? slack : -slack
            accepted = false
            for d in (stationary ? (v, -v) : (v,))
                step = 1.0
                for _half in 1:40
                    ztrial = z .+ step .* d
                    q1 = _quadratic_mode_logpost(family, y, n, Λ, D, β, link, ztrial)
                    if isfinite(q1) && q1 >= q0 + gain
                        z = ztrial
                        accepted = true
                        break
                    end
                    step *= 0.5
                end
                accepted && break
            end
            # No way up from a stationary point: a maximum as far as rounding can tell.
            accepted || return (stationary ? (z .+ Δ, true) : (z, false))
        else
            z = z .+ Δ
        end
    end
    return z, false
end

# The mode alone, for `getLV`/`predict`. Unchanged contract: a plain score, with no
# convergence flag, even at a site whose search did not converge.
function _quadratic_mode(family, y::AbstractVector, n::AbstractVector,
        Λ::AbstractMatrix, D::AbstractMatrix, β::AbstractVector, link::Link;
        maxiter::Integer = 100, tol::Real = 1e-9)
    return first(_quadratic_mode_conv(family, y, n, Λ, D, β, link;
                                      maxiter = maxiter, tol = tol))
end

"""
    quadratic_loglik_site(family, y, n, Λ, D, β, link; maxiter=100, tol=1e-9) -> Float64

Laplace-approximated log-marginal for one site of a quadratic-response GLLVM. The
latent predictor is `η_t(z) = β_t + Σ_k Λ_tk z_k + Σ_k D_tk z_k²`. `Λ`, `D` are
both p×K (`D` are the per-species quadratic coefficients). Returns
`ℓ(ẑ) − ½ẑ'ẑ − ½logdet(J'WJ + I)`, with the Jacobian `J[t,k] = Λ_tk + 2 D_tk ẑ_k`
evaluated at the converged mode `ẑ`. At `D = 0` this equals `laplace_loglik_site`.

The mode is searched from `z = 0`, by up to two searches of at most `maxiter` steps
each. A site can have several modes; the value is taken at the one the search reaches,
which need not be the highest. Returns `-Inf` when neither search is certified.
"""
function quadratic_loglik_site(family, y::AbstractVector, n::AbstractVector,
        Λ::AbstractMatrix, D::AbstractMatrix, β::AbstractVector, link::Link;
        hessian::Symbol = _default_hessian(family, link),
        maxiter::Integer = 100, tol::Real = 1e-9)
    (hessian === :fisher || hessian === :observed) || throw(ArgumentError(
        "hessian must be :fisher or :observed; got :$hessian"))
    p = size(Λ, 1)
    z, ok = _quadratic_mode_conv(family, y, n, Λ, D, β, link; maxiter = maxiter, tol = tol)
    # No certified mode ⇒ no Laplace value: −Inf, so the fitter's failure sentinel fires
    # (the rule of the linear kernels, `_laplace_site_off` and `_mixed_loglik_site`).
    ok || return -Inf
    η  = _clamp_eta.(Ref(link), β .+ Λ * z .+ D * (z .^ 2))
    μ  = _quadratic_clamp_mu.(Ref(family), linkinv.(Ref(link), η))
    me = mu_eta.(Ref(link), η)
    # This kernel builds its own J'WJ + I and logdet, so the generic core's
    # selector never reached it. The MODE SEARCH (`_quadratic_mode`) stays on
    # Fisher; only the log-det takes the selector.
    W  = if hessian === :fisher || _glm_weight_matches_observed(family, link)
        _glm_weight.(Ref(family), μ, n, me)
    else
        [_glm_obs_weight(family, μ[t], n[t], me[t], y[t], link, η[t]) for t in 1:p]
    end
    J  = Λ .+ 2 .* D .* z'
    A  = Symmetric(J' * (W .* J) + I)
    ℓ = 0.0
    @inbounds for t in 1:p
        ℓ += _glm_logpdf(family, μ[t], n[t], y[t])
    end
    return ℓ - 0.5 * dot(z, z) - 0.5 * _laplace_logdet(A)
end

"""
    quadratic_marginal_loglik_laplace(family, Y, N, Λ, D, β, link; maxiter=100, tol=1e-9) -> Float64

Total Laplace log-marginal over the `n` sites (columns) of a **quadratic-response**
GLLVM, where the latent predictor carries a per-species quadratic term:

    η_{ts}(z_s) = β_t + Σ_k Λ_tk z_{sk} + Σ_k D_tk z_{sk}²,   z_s ~ N(0, I_K).

`family` is a `Distributions` marker (e.g. `Poisson()`); `Y`, `N` are the p×n
response and trial-count matrices (`N` is ignored by families without trials);
`Λ` and `D` are both p×K; `β` length-p; `link` a `Link`. When `D < 0` species `t`
has a unimodal response with optimum at `−Λ_tk/(2 D_tk)` along latent axis `k`.

At `D = 0` (the linear model) this reduces EXACTLY to `marginal_loglik_laplace`,
because the Jacobian `J = Λ` becomes constant in `z`.
"""
function quadratic_marginal_loglik_laplace(family, Y::AbstractMatrix, N::AbstractMatrix,
        Λ::AbstractMatrix, D::AbstractMatrix, β::AbstractVector, link::Link; kwargs...)
    size(D) == size(Λ) ||
        throw(DimensionMismatch("D has size $(size(D)) but Λ has size $(size(Λ))"))
    acc = 0.0
    @inbounds for s in axes(Y, 2)
        acc += quadratic_loglik_site(family, view(Y, :, s), view(N, :, s),
                                     Λ, D, β, link; kwargs...)
    end
    return acc
end

# ---------------------------------------------------------------------------
# Fit driver.
# ---------------------------------------------------------------------------

"""
    QuadraticFit

Result of [`fit_quadratic_gllvm`](@ref): a quadratic-response GLLVM fit. Fields:
`family` (the Distributions marker), per-species intercepts `β` (length p), linear
loadings `Λ` (p×K), quadratic coefficients `D` (p×K), `dispersion` (`r`/`φ`/`α`, or
`NaN` when the family has none), `link`, the maximised Laplace `loglik`,
`converged`, `iterations`, and `N` (the Binomial trial counts the fit was trained on,
p×n `Matrix{Int}`; `nothing` for a one-trial or non-Binomial fit). [`getLV`](@ref) and
[`predict`](@ref) default to the stored `N`.
"""
struct QuadraticFit
    family::Distribution
    β::Vector{Float64}
    Λ::Matrix{Float64}
    D::Matrix{Float64}
    dispersion::Float64
    link::Link
    loglik::Float64
    converged::Bool
    iterations::Int
    N::Union{Nothing, Matrix{Int}}   # training Binomial trial counts (p×n); `nothing` = one trial
end

# Pre-`N` compat tier (9 positional args): no stored trial counts.
QuadraticFit(family, β, Λ, D, dispersion, link, loglik, converged, iterations) =
    QuadraticFit(family, β, Λ, D, dispersion, link, loglik, converged, iterations, nothing)

# ---------------------------------------------------------------------------
# Post-fit ordination: getLV / predict (parallel to the linear families in
# src/postfit.jl, but the per-site mode is the quadratic Fisher-scoring solve
# `_quadratic_mode`, and the predictor carries the per-species quadratic term).
# ---------------------------------------------------------------------------

_loadings(fit::QuadraticFit) = fit.Λ
_loglik(fit::QuadraticFit)   = fit.loglik

# Free params: β (p) + reduced linear loadings Λ + quadratic coefficients D (p×K,
# full — the quadratic term breaks the rotational symmetry, so D is not reduced)
# + a dispersion (where the family has one).
function _nparams(fit::QuadraticFit)
    p, K = size(fit.Λ)
    return p + (p * K - div(K * (K - 1), 2)) + p * K + (isnan(fit.dispersion) ? 0 : 1)
end

# Trial counts for the post-fit methods: explicit `N` wins, else the stored `N`,
# else one trial. A stored `N` of another shape than `Y` is an error, not a guess.
function _quadratic_post_N(fit::QuadraticFit, Y::AbstractMatrix, N)
    N === nothing || return N
    fit.N === nothing && return fill(1, size(Y))
    size(fit.N) == size(Y) || throw(ArgumentError(
        "N: the fit stored trial counts of size $(size(fit.N)) but Y has size $(size(Y)); pass N = ... with the trial counts for Y"))
    return fit.N
end

"""
    getLV(fit::QuadraticFit, Y; rotate=true, N=nothing) -> n×K matrix

Conditional latent-variable scores for a quadratic-response fit: the per-site mode
`ẑₛ` from the per-site mode search (`_quadratic_mode`) at the fitted
`(Λ, D, β)` and dispersion; a site whose search fails gets its last point, without a
warning. `Y` is the `p×n` response matrix; `rotate=true`
applies the canonical [`rotation`](@ref). `N` is the `p×n` Binomial trial-count
matrix; when omitted it defaults to the `N` stored in the fit (one trial if the fit
had none). If `Y` has a different shape from the stored `N`, pass `N` explicitly.
"""
function getLV(fit::QuadraticFit, Y::AbstractMatrix{<:Real};
               rotate::Bool = true, N::Union{Nothing, AbstractMatrix} = nothing)
    p, n = size(Y)
    K = size(fit.Λ, 2)
    fam = _cov_family(fit.family, fit.dispersion)
    Nm = _quadratic_post_N(fit, Y, N)
    # With neither `N` nor stored counts, `nothing` keeps the advice to pass `N`.
    _check_postfit_response(fit.family, Y, N === nothing && fit.N === nothing ? nothing : Nm,
                            "getLV(::QuadraticFit)")
    Z = Matrix{Float64}(undef, K, n)
    @inbounds for s in 1:n
        Z[:, s] = _quadratic_mode(fam, view(Y, :, s), view(Nm, :, s), fit.Λ, fit.D, fit.β, fit.link)
    end
    Zt = permutedims(Z)
    return rotate ? Zt * _svd_rotation(fit.Λ) : Zt
end

"""
    predict(fit::QuadraticFit, Y; type=:response, N=nothing) -> p×n matrix

In-sample fitted values at the quadratic conditional mode `ẑ` (see [`getLV`](@ref)):
`type=:link` returns the linear predictor `η = β + Λ ẑ + D ẑ²`; `type=:response`
applies the inverse link to the (clamped) `η`. `N` is as in [`getLV`](@ref): it
defaults to the trial counts stored in the fit.

For links other than the identity link, the response-scale value is computed from `η` clamped to [-30, 30]; gllvmTMB returns the unclamped inverse link, so the two differ only when |η| > 30.
"""
function predict(fit::QuadraticFit, Y::AbstractMatrix{<:Real}; type::Symbol = :response,
                 N::Union{Nothing, AbstractMatrix} = nothing)
    type in (:link, :response) ||
        throw(ArgumentError("type must be :link or :response; got :$type"))
    Z = getLV(fit, Y; rotate = false, N = N)                 # n×K
    η = fit.β .+ fit.Λ * Z' .+ fit.D * ((Z') .^ 2)    # p×n
    type === :link && return η
    return linkinv.(Ref(fit.link), _clamp_eta.(Ref(fit.link), η))
end

function Base.show(io::IO, f::QuadraticFit)
    p, K = size(f.Λ)
    print(io, "QuadraticFit(", nameof(typeof(f.family)), ", p=", p, ", K=", K)
    isnan(f.dispersion) || print(io, ", disp=", round(f.dispersion; sigdigits = 4))
    print(io, ", loglik=", round(f.loglik; sigdigits = 7),
          f.converged ? "" : ", NOT CONVERGED", ")")
end

# Decision #1244: the quadratic model contains the linear GLLVM (D = 0), so its maximum
# likelihood is at least that of the linear fit. A quadratic fit that still ends below the
# linear fit has not converged. Where the data support no curvature or no latent factor the
# two maxima are equal, and the fits then differ by rounding and by where each optimiser
# stopped, so a shortfall within `slack` is a tie.
function _quadratic_veto_converged_below_nested(loglik::Real, nested_loglik::Real,
        converged::Bool, slack::Real = 1e-6)
    converged && isfinite(nested_loglik) && isfinite(loglik) &&
        loglik < nested_loglik - slack && return false
    return converged
end

# Where the likelihood flattens towards a limit (NB2 counts with no overdispersion, r -> Inf) a
# fit that stops at gradient `g_tol` is still short by about `g_tol` per such direction (up to
# 7e-6 seen at the default 1e-5). The floor of 1e-6 is for rounding.
_quadratic_nested_slack(g_tol::Real) = max(1e-6, 10 * g_tol)

function _quadratic_nested_linear_fit(Y::AbstractMatrix, family, K::Integer, link::Link,
        N; g_tol::Real, iterations::Integer, newton_maxiter::Integer, newton_tol::Real)
    kwargs = (; K = K, link = link, g_tol = g_tol, iterations = iterations,
              newton_maxiter = newton_maxiter, newton_tol = newton_tol)
    # Beta and NB1 must use their shared-dispersion fitters: `fit_gllvm` gives them one
    # dispersion per trait, which is not nested here.
    # The linear fit is silent: its warnings name a model the user did not ask for and advise on
    # estimates that are never returned. Errors still reach the caller.
    # Only the binomial fitter takes trial counts, as integers; the quadratic fitter has already
    # checked that they are whole numbers.
    return Base.CoreLogging.with_logger(Base.CoreLogging.NullLogger()) do
        family isa Beta ? fit_beta_gllvm(Y; kwargs...) :
        family isa NB1 ? fit_nb1_gllvm(Y; kwargs...) :
        family isa Binomial && N !== nothing ?
            fit_gllvm(Y; family = family, N = Matrix{Int}(N), kwargs...) :
        fit_gllvm(Y; family = family, kwargs...)
    end
end

function _quadratic_nested_linear_loglik(Y::AbstractMatrix, family, K::Integer, link::Link,
        N; g_tol::Real, iterations::Integer, newton_maxiter::Integer, newton_tol::Real)
    return _quadratic_nested_linear_fit(Y, family, K, link, N; g_tol = g_tol,
        iterations = iterations, newton_maxiter = newton_maxiter,
        newton_tol = newton_tol).loglik
end

_quadratic_linear_disp(nf::NBFit)    = nf.r
_quadratic_linear_disp(nf::BetaFit)  = nf.φ
_quadratic_linear_disp(nf::GammaFit) = nf.α
_quadratic_linear_disp(nf::NB1Fit)   = nf.φ
_quadratic_linear_disp(nf)           = NaN

# Pack a nested linear fit (`D = 0`) into the quadratic parameter vector `θ`.
# Returns `nothing` if the linear fit has non-finite log-likelihood or parameters.
function _quadratic_linear_start_theta(nf, p::Integer, K::Integer, has_disp::Bool)
    nf === nothing && return nothing
    (hasproperty(nf, :loglik) && isfinite(nf.loglik)) || return nothing
    (hasproperty(nf, :β) && hasproperty(nf, :Λ)) || return nothing
    β = nf.β
    Λ = nf.Λ
    (length(β) == p && size(Λ) == (p, K)) || return nothing
    (all(isfinite, β) && all(isfinite, Λ)) || return nothing
    Λl = istril(Λ) ? Float64.(Λ) : _lower_triangular_loadings(Float64.(Λ))
    D0 = zeros(Float64, p, K)
    if has_disp
        disp = _quadratic_linear_disp(nf)
        (isfinite(disp) && disp > 0) || return nothing
        θ = vcat(Float64.(β), pack_lambda(Λl), vec(D0), log(Float64(disp)))
    else
        θ = vcat(Float64.(β), pack_lambda(Λl), vec(D0))
    end
    return all(isfinite, θ) ? θ : nothing
end

# Compare two quadratic-start candidates: higher finite log-likelihood wins; within `tie_tol`
# prefer a converged candidate, then strictly higher log-likelihood.
function _quadratic_better_candidate(cand, best, tie_tol::Real)
    isfinite(cand.ll) || return false
    isfinite(best.ll) || return true
    cand.ll > best.ll + tie_tol && return true
    best.ll > cand.ll + tie_tol && return false
    cand.conv != best.conv && return cand.conv
    return cand.ll > best.ll
end

"""
    fit_quadratic_gllvm(Y; family=Poisson(), K, link=nothing, N=nothing, …) -> QuadraticFit

Fit a **quadratic-response** GLLVM by L-BFGS over `θ = [β; pack_lambda(Λ); vec(D); (log-dispersion)]`
on the quadratic Laplace marginal (`quadratic_marginal_loglik_laplace`). The latent
predictor is `η_{ts} = β_t + Σ_k Λ_tk z_{sk} + Σ_k D_tk z_{sk}²` with `z_s ~ N(0, I_K)`;
the per-species quadratic coefficients `D` (p×K) encode species optima/tolerances
(`D_tk < 0` ⇒ unimodal, optimum at `−Λ_tk/(2 D_tk)`).

`family` is a `Distributions` marker — `Poisson()`, `NegativeBinomial()`,
`Binomial()`, `Beta()`, or `Gamma()` — and dispatches the marginal (its dispersion,
where present, is jointly estimated). `Y` is `p × n`; `N` supplies Binomial trial
counts (default all-ones). Finite-difference gradient (the Laplace inner mode-finder
is not forward-AD-friendly). Multi-start: runs L-BFGS from both (1) empirical link-scale
intercepts `β0` (`_cov_zemp` row means), an SVD loadings init `Λ0`, and `D0 = 0`, and
(2) the fitted nested linear GLLVM's estimates with `D0 = 0` when available, keeping the
higher log-likelihood (preferring a converged fit on ties within slack).

A parameter value at which the mode search fails at any site has no likelihood value
(see `GLLVModels.quadratic_loglik_site`) and the optimiser steps back from it. With strong curvature a site can have several modes and the Laplace
value can be far from the integral, so a higher `loglik` is not proof of a better fit.

A reported `converged = true` also requires the quadratic log-likelihood to be at
least that of the nested linear fit (`D = 0`, the same family and `K`). A shortfall of
up to `10 * g_tol` (and never less than 1e-6) is accepted, because the two optimisers
do not stop at exactly the same point. A quadratic fit that still ends further below
that reference is reported as not converged. If the linear fit cannot be done, a
warning says so and `converged` is left as it was.

```julia
fit = fit_quadratic_gllvm(Y; family = Poisson(), K = 2)
fit.D            # estimated quadratic (optimum/tolerance) coefficients, p×K
```
"""
function fit_quadratic_gllvm(Y::AbstractMatrix{<:Real}; mask = nothing, family = Poisson(),
        K::Integer, link::Union{Nothing, Link} = nothing,
        N::Union{Nothing, AbstractMatrix} = nothing,
        g_tol::Real = 1e-5, iterations::Integer = 500,
        newton_maxiter::Integer = 100, newton_tol::Real = 1e-9)
    _refuse_mask_route("fit_quadratic_gllvm", mask)
    p, n = size(Y)
    family isa Binomial &&
        _validate_binomial_family_trials(family, Y; N = N, caller = "fit_quadratic_gllvm")
    rr = rr_theta_len(p, K)
    lk = link === nothing ? _cov_default_link(family) : link
    Nm = N === nothing ? fill(1, p, n) : N
    has_disp = _cov_has_disp(family)
    _refuse_identity_link("fit_quadratic_gllvm", family, link)
    _check_family_response_support(family, Y, nothing; caller = "fit_quadratic_gllvm", N = N)
    pK = p * K

    # Start 1: link-scale empirical intercepts + SVD loadings, D0 = 0 (linear model).
    Zemp = _cov_zemp(family, Y, Nm, lk)
    β0 = vec(sum(Zemp; dims = 2)) ./ n
    Zc = Zemp .- β0
    F = svd(Zc); kk = min(K, length(F.S))
    Λ0 = zeros(p, K)
    @inbounds for j in 1:kk
        Λ0[:, j] = F.U[:, j] .* (F.S[j] / sqrt(n))
    end
    D0 = zeros(p, K)

    θ0 = has_disp ? vcat(β0, pack_lambda(Λ0), vec(D0), log(_cov_disp_init(family))) :
                    vcat(β0, pack_lambda(Λ0), vec(D0))
    function negll(θ)
        β = θ[1:p]
        Λ = unpack_lambda(θ[(p + 1):(p + rr)], p, K)
        D = reshape(θ[(p + rr + 1):(p + rr + pK)], p, K)
        disp = has_disp ? exp(θ[p + rr + pK + 1]) : NaN
        v = try
            # Inside the `try`: exp(log-dispersion) can underflow to 0.0 (see fit_gllvm_cov).
            fam = _cov_family(family, disp)
            -quadratic_marginal_loglik_laplace(fam, Y, Nm, Λ, D, β, lk;
                                               maxiter = newton_maxiter, tol = newton_tol)
        catch e
            e isa InterruptException && rethrow()
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    ls = Optim.LBFGS(linesearch = Optim.LineSearches.BackTracking(order = 3))
    opts = Optim.Options(g_tol = g_tol, iterations = iterations)
    slack = _quadratic_nested_slack(g_tol)

    res_svd = Optim.optimize(negll, θ0, ls, opts; autodiff = :finite)

    # Nested linear fit (D = 0): provides both a second warm start and the exact
    # nesting reference that a converged quadratic fit cannot fall below (refs #1244).
    nested_fit, nested_err = try
        (_quadratic_nested_linear_fit(Y, family, K, lk, N; g_tol = g_tol,
                                      iterations = iterations,
                                      newton_maxiter = newton_maxiter,
                                      newton_tol = newton_tol), nothing)
    catch e
        e isa InterruptException && rethrow()
        (nothing, e)
    end
    nested_ll = nested_fit === nothing ? NaN : Float64(nested_fit.loglik)

    # Start 2: nested linear fit estimates with D = 0, when available and finite.
    θ_lin = _quadratic_linear_start_theta(nested_fit, p, K, has_disp)
    res_lin = if θ_lin !== nothing && !_nll_failed(negll(θ_lin))
        try
            Optim.optimize(negll, θ_lin, ls, opts; autodiff = :finite)
        catch e
            e isa InterruptException && rethrow()
            nothing
        end
    else
        nothing
    end

    function _eval_quadratic_start(res)
        ll, raw_conv, iters = _fit_verdict(res)
        # Apply the nested-linear check first, then test stops on "no change" for
        # stationarity (refs #1244, #505).
        conv = _quadratic_veto_converged_below_nested(ll, nested_ll, raw_conv, slack)
        conv && (conv = _fit_verdict(res, negll)[2])
        return (res = res, ll = ll, raw_conv = raw_conv, conv = conv, iters = iters)
    end

    best = _eval_quadratic_start(res_svd)
    if res_lin !== nothing
        cand_lin = _eval_quadratic_start(res_lin)
        _quadratic_better_candidate(cand_lin, best, slack) && (best = cand_lin)
    end

    if best.raw_conv && nested_err !== nothing
        @warn "fit_quadratic_gllvm: the linear fit (D = 0) that `converged` is checked against could not be done, so that check was skipped." error = sprint(showerror, nested_err)
    end

    θ̂ = Optim.minimizer(best.res)
    β̂ = θ̂[1:p]
    Λ̂ = unpack_lambda(θ̂[(p + 1):(p + rr)], p, K)
    D̂ = reshape(θ̂[(p + rr + 1):(p + rr + pK)], p, K)
    disp̂ = has_disp ? exp(θ̂[p + rr + pK + 1]) : NaN
    loglik, conv, iters = best.ll, best.conv, best.iters
    # Binomial trial counts are kept so `getLV` / `predict` can default to them.
    Nstore = (N !== nothing && family isa Binomial &&
              all(x -> x isa Real && isfinite(x) && x == round(x), N)) ? Matrix{Int}(N) : nothing
    return QuadraticFit(family, β̂, Λ̂, D̂, disp̂, lk, loglik, conv, iters, Nstore)
end
