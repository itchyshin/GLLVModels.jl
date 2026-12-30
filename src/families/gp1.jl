# Generalized-Poisson type-1 (GP-1, Famoye/Consul–Jain) family pieces for the
# generic Laplace core (src/families/laplace.jl). GLLVModels.jl issue #104.
#
# Mean parameterization with a SIGNED scalar dispersion α (over- or under-dispersion):
#   y ~ GP1(μ, α),   μ = exp(η) (log link),   E[y] = μ,   Var = μ (1 + α μ)².
# α = 0 is the Poisson limit; α > 0 overdisperses (Var > μ), α < 0 underdisperses.
#
# pmf (Famoye 1993 mean-parameterized GP-1), with g = 1 + α μ and h = 1 + α y:
#   P(y) = (μ/g)^y · h^(y-1) / y! · exp(−μ h / g),    y = 0, 1, 2, …
# Domain: g = 1 + α μ > 0 and h = 1 + α y > 0.
#
# NOTE — pmf correction (issue #104 task spec). The task wrote the leading factor as
#   μ · g^(−y)   (i.e. a single power of μ),
# which does NOT normalize to 1 and does NOT reduce to Poisson at α → 0 (verified
# numerically: at α ≈ 0 the written form gives P(0) ≠ exp(−μ)). The correct Famoye
# GP-1 leading factor is (μ/g)^y = μ^y g^(−y). With (μ/g)^y the pmf:
#   • sums to 1 for α ≥ 0 (machine precision, verified numerically); for α < 0 the
#     Consul/Famoye GP has finite support y < 1/|α| and the truncated tail loses a
#     small mass when |α|μ is large (e.g. μ=8, α=−0.10 ⇒ sum≈0.983) — an intrinsic
#     property of the underdispersed GP, not an implementation error. Overdispersion
#     (α > 0) is the unconstrained, exactly-normalized regime,
#   • has E[y] = μ and Var = μ(1+α μ)² exactly (the task's stated variance; exact for
#     α ≥ 0 and for mild underdispersion), and
#   • reduces to Poisson(μ) as α → 0.
# This file implements the CORRECT (μ/g)^y form; the stated variance Var = μ(1+α μ)²
# from the task is reproduced exactly. (Numerical confirmation in test/test_gp1_laplace.jl.)
#
# log-pmf (the implemented form):
#   logL = y(log μ − log g) + (y−1) log h − lgamma(y+1) − μ h / g.
#
# Score / weight wrt η (log link ⇒ me = dμ/dη = μ):
#   dlogL/dμ = y/μ − y α/g − h/g²
#   s = me · dlogL/dμ = y − μ y α/g − μ h/g²        (E[s] = 0; α→0 ⇒ s = y − μ)
#   W = E[s²] = μ / g² = μ / (1+α μ)²               (EXACT Fisher info wrt η, ≥ 0 ⇒ SPD;
#                                                     α→0 ⇒ W = μ, matching Poisson)
# The Fisher weight is exact here (E[s²] = μ/g² verified numerically), so A = Λ'WΛ + I
# is SPD by construction, exactly as for Poisson.

# Marker — carries the SIGNED scalar dispersion α (Var = μ(1+α μ)²). Unlike NB's r,
# Beta's φ, Gamma's α (all positive, packed as log-param), GP-1's α may be negative and
# is therefore packed RAW (no log transform) in the fit path.
"""
    GeneralizedPoisson1(α)

Family marker for the generalized-Poisson type-1 (Famoye / Consul–Jain) count
distribution with a signed scalar dispersion `α`, log link and mean `E[y] = μ`,
`Var[y] = μ(1 + αμ)²`. `α = 0` is the Poisson limit, `α > 0` overdisperses and
`α < 0` underdisperses. Pass it as `family` to [`fit_gllvm`](@ref), or fit directly
with [`fit_gp1_gllvm`](@ref). On those routes `α` is a tag payload: it is required by
the constructor but always estimated, so seed the search with `α_init` of
[`fit_gp1_gllvm`](@ref) rather than the marker value.
"""
struct GeneralizedPoisson1{T}
    α::T
end

# Canonical link is log (registered here, not in links.jl, since the marker is our
# own struct — mirrors `Ordinal` in ordinal.jl).
default_link(::GeneralizedPoisson1) = LogLink()

# Domain-safe μ (shared with the Poisson idiom). The α-domain guard 1+αμ>0 is handled
# in the score/weight/log-pmf below (and the η-clamp keeps μ bounded).
_clamp_mu(::GeneralizedPoisson1, μ) = max(μ, 1e-12)

# Opt into the damped mode-search backtracking (#611). Undamped Fisher steps from
# z = 0 overshoot on sites with large counts and a large loading: on the #611
# fixture (healthy_seed_101, site 115, y = [0, 38, 79, 1]) the search stopped at
# ẑ = 0.705 with d(log joint)/dz = -42.8, while the single mode is at -1.624. The
# site's Laplace value was then 36.6 too low, and the error switched on and off
# as β moved by 1e-6, so the outer L-BFGS stopped at the edge of that jump and
# reported converged.
_laplace_mode_should_backtrack(::GeneralizedPoisson1) = true

# Score wrt η (me = μ): s = y − μ y α/g − μ h/g². α→0 short-circuits to the Poisson
# score y − μ to avoid 0·(…)/g cancellation noise near the limit.
function _glm_score(f::GeneralizedPoisson1, μ, n, me, y)
    a = f.α
    abs(a) < 1e-10 && return (y - μ) / μ * me          # Poisson score (= y − μ for me = μ)
    g = 1 + a * μ
    h = 1 + a * y
    return me * (y / μ - y * a / g - h / g^2)
end

# Fisher weight wrt η: W = μ / g² (exact expected information). α→0 ⇒ W = μ.
function _glm_weight(f::GeneralizedPoisson1, μ, n, me)
    a = f.α
    abs(a) < 1e-10 && return me^2 / μ                  # Poisson weight (= μ for me = μ)
    g = 1 + a * μ
    return me^2 / (μ * g^2)                            # me²/Var, Var = μ g²
end

# A positive curvature surrogate for the log-link mode search. The exact
# curvature can be negative away from the mode, where the Fisher weight
# provides a positive fallback. The reported Laplace log determinant still
# uses the requested Fisher or observed weight.
function _laplace_mode_step_weight(f::GeneralizedPoisson1, μ, n, me, y, ::LogLink, η)
    fisher = _glm_weight(f, μ, n, me)
    g = 1 + f.α * μ
    observed = fisher * (1 + 2 * f.α * (y - μ) / g)
    return observed > 0 ? observed : fisher
end

_laplace_mode_robust(::GeneralizedPoisson1) = true

# Counts at or above this use the rearranged log-pmf below (α > 0 only). The direct
# formula subtracts terms of size y·log(y) (≈4e19 at y = 10^18), so its Float64
# rounding error grows like y·log(y)·eps: ≈3e-9 at y = 10^6, but thousands by
# y = 10^18. Measured at y = 10^18, α = 0.0361, μ = 8.23e10 (the per-site mode of
# the fit that reported loglik = +6795.99): direct Float64 = +9216.0, 256-bit
# BigFloat = −59.8232. A positive log-pmf is impossible. Below the threshold the
# direct formula is kept unchanged, so no fit on ordinary counts moves.
const _GP1_Y_STABLE = 1e6

# Conditional log-pmf. α→0 delegates to Poisson's logpdf (exact, avoids cancellation).
function _glm_logpdf(f::GeneralizedPoisson1, μ, n, y)
    a = f.α
    abs(a) < 1e-10 && return logpdf(Poisson(μ), Int(y))
    a > 0 && y >= _GP1_Y_STABLE && return _gp1_logpdf_large_y(a, μ, y)
    g = 1 + a * μ
    h = 1 + a * y
    # A trial outside the negative-dispersion support has zero density.
    g > 0 && h > 0 || return zero(g) - Inf
    return y * (log(μ) - log(g)) + (y - 1) * log(h) - loggamma(y + 1.0) - μ * h / g
end

# The same log-pmf for α > 0 and large y, rearranged so the y·log(y) terms cancel
# algebraically instead of in floating point. With g = 1+αμ, h = 1+αy, u = 1/g,
# v = 1/(αy) and Stirling's lgamma(y+1) = y·log(y) − y + ½log(2πy) + δ(y):
#   logL = y·(log1p(−u) + u) + y·(log1p(v) − v) + 1/(α g) − log(h) − ½log(2πy) − δ(y),
# using αμ/g = 1 − u and 1/α − μ/g = 1/(α g). Each remaining term is small or of
# one sign, so the sum keeps full relative precision near the mode.
# δ(y) = 1/(12y) − 1/(360y³) + 1/(1260y⁵), truncation error < 1e-33 at y ≥ 10^6.
function _gp1_logpdf_large_y(a, μ, y)
    yf = float(y)
    g = 1 + a * μ
    h = 1 + a * yf
    u = 1 / g
    v = 1 / (a * yf)
    δ = 1 / (12yf) - 1 / (360yf^3) + 1 / (1260yf^5)
    return yf * _gp1_log1pmx(-u) + yf * _gp1_log1pmx(v) + 1 / (a * g) -
           log(h) - 0.5 * log(2π * yf) - δ
end

# log1p(x) − x without the cancellation of that literal difference at small |x|
# (it loses relative precision like eps/|x|; measured 1e-11 relative error in the
# GP-1 log-pmf at μ = 10^6, y = 10^18). For |x| < 0.5, with r = x/(2+x):
#   log1p(x) − x = −2r²/(1−r) + 2(r³/3 + r⁵/5 + …),
# 17 odd terms suffice since |r| ≤ 1/3. Generic in the number type (ForwardDiff).
function _gp1_log1pmx(x)
    abs(x) < 0.5 || return log1p(x) - x
    r = x / (2 + x)
    r2 = r * r
    s = zero(r)
    for k in 35:-2:3
        s = s * r2 + 1 / k
    end
    return -2r2 / (1 - r) + 2 * r * r2 * s
end

# Upper support: α<0 gives finite support y < 1/|α| (h = 1+αy > 0); α≥0 is unbounded.
_gp1_ymax(α) = α < 0 ? floor(Int, -1 / α - 1e-9) : typemax(Int)

# Total mass of the pmf over its support at α < 0. It is 1 only while |α|μ is small: near
# the truncation wall it falls below 1 or, worse for a likelihood, rises above it.
function _gp1_mass(α, μ)
    1 + α * μ > 0 || return NaN
    return sum(exp(_glm_logpdf(GeneralizedPoisson1(α), μ, 1, k)) for k in 0:_gp1_ymax(α))
end

# How far below `from` (< 0) α may be searched: down in steps of 0.01, not past `lo`, while
# the pmf still sums to 1 within 1e-3 at every mean in `μs`. Beyond that point the
# likelihood is not that of a probability model: on 0/1 counts with 30% ones it keeps
# rising to α → −1, above the saturated Bernoulli value, where the pmf sums to 1.08.
function _gp1_lower_edge(μs, from, lo)
    proper(α) = all(μ -> abs(_gp1_mass(α, μ) - 1) <= 1e-3, μs)
    edge = from
    (from < 0 && proper(from)) || return edge
    while edge > lo
        next = max(edge - 0.01, lo)
        proper(next) || break
        edge = next
    end
    return edge
end

# CDF F(y)=P(Y≤y) summed from the log-pmf (GP-1 has no Distributions object). Used by
# Dunn–Smyth residuals; caps at the α<0 truncation support.
function _gp1_cdf(f::GeneralizedPoisson1, μ, y::Integer)
    y < 0 && return 0.0
    yt = min(Int(y), _gp1_ymax(f.α))
    s = 0.0
    @inbounds for k in 0:yt
        s += exp(_glm_logpdf(f, μ, 1, k))
    end
    return min(s, 1.0)
end

# Inverse-CDF GP-1 sampler (parametric bootstrap for confint). For α≥0 the loop is
# capped well beyond the mean μ + 50·sd (sd = √μ·(1+αμ)) so it always terminates.
function _rand_gp1(rng::AbstractRNG, f::GeneralizedPoisson1, μ)
    a = f.α
    kmax = a < 0 ? _gp1_ymax(a) : ceil(Int, μ + 50 * sqrt(μ) * (1 + a * μ) + 100)
    u = rand(rng)
    c = 0.0
    @inbounds for k in 0:kmax
        c += exp(_glm_logpdf(f, μ, 1, k))
        c >= u && return k
    end
    return kmax
end

"""
    gp1_marginal_loglik_laplace(Y, Λ, β, α; link=LogLink(), kwargs...) -> Float64

Total Laplace log-marginal over the `n` sites (columns) of a generalized-Poisson
type-1 (GP-1, Famoye) GLLVM with SIGNED dispersion `α` (`Var = μ(1+α μ)²`,
`μ = exp(η)`) — a thin wrapper over the family-generic `marginal_loglik_laplace`
with the `GeneralizedPoisson1(α)` marker. `Y` is the p×n integer count matrix; `Λ`
p×K; `β` length-p. As `α → 0` this tends to the Poisson marginal.
"""
gp1_marginal_loglik_laplace(Y::AbstractMatrix, Λ::AbstractMatrix, β::AbstractVector,
        α::Real; link::Link = LogLink(), kwargs...) =
    marginal_loglik_laplace(GeneralizedPoisson1(float(α)), Y, ones(Int, size(Y)), Λ, β, link; kwargs...)

# ---------------------------------------------------------------------------
# Fit driver (GP-1 family slice 2).
# ---------------------------------------------------------------------------

# The Laplace log-marginal sums, per site, a GP-1 log-pmf (≤ 0: a pmf value is
# never above 1) plus the Laplace correction −½ẑ'ẑ − ½logdet(Λ'WΛ + I). Under the
# default `hessian = :fisher` the weight W = μ/g² ≥ 0, so logdet ≥ 0 and the
# correction is ≤ 0. Under `:observed` W can be negative; a positive total there
# would mean A is near-singular and the Laplace approximation itself has broken
# down, which is not a usable fit either. The true marginal of a pmf is ≤ 0, and the
# margin below is floating-point headroom only.
const _GP1_LOGLIK_MAX = 1e-6

"""
    _gp1_verdict(optim_converged, nll) -> (converged, loglik, reason)

Convergence contract for [`fit_gp1_gllvm`](@ref)'s inner `(β, Λ)` solves (per the
#502/#505 rule: a per-family verdict rather than a change to the shared
`_fit_verdict`). A non-finite objective, one at or above the shared failure
threshold (`_nll_failed`), or a log-likelihood above `_GP1_LOGLIK_MAX` returns
`(false, -Inf, :objective_impossible)`. Otherwise it returns
`(optim_converged, -nll, :ok)`, the same values `_fit_verdict` gives. The
positive-value check exists because the direct GP-1 log-pmf read back rounding
noise as data at a count of 10^18 (`fit_gp1_gllvm` reported `converged = true`
at loglik = +6795.99; see `_GP1_Y_STABLE`).
"""
function _gp1_verdict(optim_converged::Bool, nll::Real)
    _nll_failed(nll) && return (false, -Inf, :objective_impossible)
    ll = -Float64(nll)
    ll <= _GP1_LOGLIK_MAX || return (false, -Inf, :objective_impossible)
    return (optim_converged, ll, :ok)
end

"""
    GP1Fit

Result of [`fit_gp1_gllvm`](@ref): intercepts `β` (length p), loadings `Λ` (p×K),
the estimated SIGNED dispersion `α` (Var = μ(1+α μ)²), the `link`, the maximised
Laplace `loglik`, the optimiser `converged` flag, and `iterations`.
`offset` is the p×n training offset the fit was made with (`nothing` when it had none);
[`predict`](@ref), [`getLV`](@ref) and `residuals` use it by default.
"""
struct GP1Fit
    β::Vector{Float64}
    Λ::Matrix{Float64}
    α::Float64
    link::Link
    loglik::Float64
    converged::Bool
    iterations::Int
    hessian::Symbol   # the Laplace log-det curvature this fit's objective used
    offset::Union{Nothing,Matrix{Float64}}   # training offset (p×n); `nothing` = none
end

# Pre-offset compat tier (8 positional args): no stored training offset.
GP1Fit(β, Λ, α, link, loglik, converged, iterations, hessian) =
    GP1Fit(β, Λ, α, link, loglik, converged, iterations, hessian, nothing)

# Positional compatibility constructor (2026-08-28): every pre-existing
# construction site builds a default-curvature fit; the `hessian` field
# records the objective identity so `confint`/bootstrap can rebuild THE
# SAME objective instead of guessing (the audit's confint-consistency class).
GP1Fit(β, Λ, α, link, loglik, converged, iterations) =
    GP1Fit(β, Λ, α, link, loglik, converged, iterations, _default_hessian(GeneralizedPoisson1(0.0), link))

function Base.show(io::IO, f::GP1Fit)
    p, K = size(f.Λ)
    print(io, "GP1Fit(p=", p, ", K=", K, ", α=", round(f.α; sigdigits = 4),
          ", link=", nameof(typeof(f.link)),
          ", loglik=", round(f.loglik; sigdigits = 7),
          f.converged ? "" : ", NOT CONVERGED", ")")
end

"""
    fit_gp1_gllvm(Y; K, link=LogLink(), α_init=nothing, …) -> GP1Fit

Fit a generalized-Poisson type-1 (GP-1) GLLVM, jointly estimating the SIGNED dispersion
`α` (`Var = μ(1+α μ)²`) with the intercepts `β` and loadings `Λ`. `Y` is a p×n integer
count matrix (may contain `missing`); `K` the latent dimension.

Fitting strategy — **profile over α**. The family dispersion `α` and the latent-factor
variance are *substitutes* for overdispersion, and a single joint L-BFGS over `[β;Λ;α]`
collapses (it drives `Λ→0` and `α` to the bound — a much worse optimum) because a
finite-difference gradient through the Laplace inner solve cannot resolve that trade-off.
Instead we profile `α`: for each value on a warm-start-chained grid we fit `(β,Λ)` at
fixed `α` (a well-conditioned, Poisson-like problem), then Brent-refine `α` on the profile
and re-fit `(β,Λ)` at the optimum. The Laplace marginal is `gp1_marginal_loglik_laplace`;
warm start = empirical log-mean intercepts + an SVD (PPCA-style) loadings init. The inner
solves use finite-difference gradients; an analytic-gradient joint fit is not
currently available.

`α_bound` caps `|α|` (default 2.0 ⇒ extreme overdispersion `Var = μ(1+2μ)²`); raise it if a
fit saturates near the cap. `α_init`, if given, is added to the profile grid as a seed.

Missing data: pass a `mask` (p×n Bool, `false` = unobserved) or `missing` entries in `Y`;
masked cells are dropped from the marginal and the warm start.

`hessian` selects the curvature for the Laplace log determinant. The log-link
default is `:fisher` (expected information), and `:observed` uses the conditional
curvature. The log-link mode search uses positive observed curvature with
Fisher curvature as a fallback under either setting.
"""
function fit_gp1_gllvm(Y::AbstractMatrix; K::Integer,
        link::Link = LogLink(), mask = nothing, offset = nothing,
        hessian::Symbol = _default_hessian(GeneralizedPoisson1(0.0), link),
        β_init = nothing, Λ_init = nothing, α_init = nothing,
        α_bound::Real = 2.0,
        g_tol::Real = 1e-5, iterations::Integer = 500,
        newton_maxiter::Integer = 100, newton_tol::Real = 1e-9)
    _check_response_support(:count, Y, _resolve_obs_mask(mask, Y); caller = "fit_gp1_gllvm")
    # A bound of 0 or below (or NaN / Inf) left the profile grid empty and the fit died on
    # a FieldError (`best` was still `nothing`).
    (isfinite(α_bound) && α_bound > 0) || throw(ArgumentError(
        "fit_gp1_gllvm: α_bound must be finite and positive; got $α_bound"))
    p, n = size(Y)
    offset = _normalize_offset(offset, p, n; Y = Y, mask = mask,
                               caller = "fit_gp1_gllvm")
    rr = rr_theta_len(p, K)
    hessian in (:fisher, :observed) || throw(ArgumentError(
        "fit_gp1_gllvm: hessian must be :fisher or :observed; got :$hessian"))

    # NA handling: observation mask + sanitized counts (see fit_poisson_gllvm).
    msk = _resolve_obs_mask(mask, Y)
    Yc = Integer.(_sanitize_unobserved(Y, msk, 0))

    Zemp = [linkfun(link, max(Yc[t, i] + 0.5, 1e-4)) for t in 1:p, i in 1:n]
    offset === nothing || (Zemp .-= offset)           # offset (η = β + offset + Λz)
    _mask_warmstart!(Zemp, msk)
    β0 = β_init === nothing ? vec(sum(Zemp; dims = 2)) ./ n :
         _rescue_beta_init(collect(float.(β_init)), Zemp, offset; mask = msk,
                           guarded = _eta_cap_guarded(link), caller = "fit_gp1_gllvm")   # #874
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
        collect(float.(Λ_init))
    end

    N1 = ones(Int, size(Yc))                           # unit trials, hoisted out of the closure
    ls = Optim.LBFGS(linesearch = Optim.LineSearches.BackTracking(order = 3))
    opts = Optim.Options(g_tol = g_tol, iterations = iterations)

    # Inner solve: optimize (β,Λ) at FIXED α, warm-started from (βs,Λs). The forbidden
    # region 1+αμ≤0 is caught by the marginal's own guard and surfaces here as 1e12.
    function fit_bL(α, βs, Λs)
        θ0 = vcat(βs, pack_lambda(Λs))
        function negll(θ)
            β = θ[1:p]
            Λ = unpack_lambda(θ[(p + 1):(p + rr)], p, K)
            _eta_cap_guarded(link) && _eta_above_clamp(β, offset; mask = msk) && return 1e12   # #869: η-clamp plateau
            v = try
                -marginal_loglik_laplace(GeneralizedPoisson1(α), Yc, N1, Λ, β, link;
                                         hessian = hessian,
                                         mask = msk, offset = offset,
                                         maxiter = newton_maxiter, tol = newton_tol)
            catch
                return 1e12
            end
            return isfinite(v) ? v : 1e12
        end
        res = Optim.optimize(negll, θ0, ls, opts; autodiff = :finite)
        θ̂ = Optim.minimizer(res)
        # FIXED 2026-08-26 (Rose audit). `nll` here previously carried
        # `Optim.minimum(res)` UNSCREENED — no leading `-`, so the `-Optim.minimum(res)`
        # grep this session's sentinel sweep used to find escape sites never matched this
        # file. `_fit_verdict` returns `(-Inf, false, iters)` on a plateau; negate its
        # loglik back to an `nll` convention so `best.nll`/`r.nll < best.nll` below keep
        # working unchanged (a screened failure now reports `Inf`, so it can never win
        # `best`'s min-nll selection against any grid point that actually solved).
        # `_gp1_verdict` adds the positive-loglik check to `_fit_verdict`'s sentinel
        # screen (identical result on every healthy point), so an impossible value
        # reports `nll = Inf` and never wins `best` below.
        conv, ll, _reason = _gp1_verdict(Optim.converged(res), Optim.minimum(res))
        iters = Optim.iterations(res)
        (β = θ̂[1:p], Λ = unpack_lambda(θ̂[(p + 1):(p + rr)], p, K),
         nll = -ll, converged = conv, iters = iters)
    end

    # Profile grid over α (kept strictly inside ±α_bound), seeded with α_init if given.
    base = [-0.1, -0.05, 0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5]
    cap = 0.99 * α_bound
    grid = sort!(unique!(vcat(filter(a -> abs(a) < cap, base),
                              α_init === nothing ? Float64[] : [clamp(float(α_init), -cap, cap)])))

    βc, Λc = copy(β0), copy(Λ0)
    best = nothing
    for α in grid
        r = fit_bL(α, βc, Λc)
        r.nll < 1e11 && (βc, Λc = r.β, r.Λ)            # chain only from feasible fits
        if best === nothing || r.nll < best.nll
            best = (α = α, β = r.β, Λ = r.Λ, nll = r.nll,
                    converged = r.converged, iters = r.iters)
        end
    end

    # An infeasible grid leaves no fitted means for the lower-edge scan.
    if !isfinite(best.nll)
        return GP1Fit(best.β, best.Λ, best.α, link, -Inf, false, best.iters,
                      hessian, _stored_offset(offset))
    end

    # Brent-refine α on the profile in the bracket around the best grid point, then
    # re-fit (β,Λ) at the refined α from the best warm start. Never accept a worse point.
    i = findfirst(==(best.α), grid)
    # When the best grid point is the last (or first) one, the search runs on to the
    # bound ±0.99·α_bound, not back to that grid point. Bracketing [grid[end-1], grid[end]]
    # there meant α̂ could never pass the top grid value 1.5 (or go below −0.1) whatever
    # `α_bound` was, and the fit still reported converged: on counts with a variance/mean
    # ratio near 40 it returned α̂ = 1.5 exactly for α_bound = 2 and for α_bound = 10,
    # 0.4 log-likelihood units below the optimum at α = 1.59.
    # Below zero the support y < 1/|α| is finite, so the lower end stops just above
    # −1/max(y); beyond it every observed maximum has probability zero. It also stops where
    # the pmf no longer sums to 1 at the means of the best grid fit (`_gp1_lower_edge`).
    ymax_obs = 0
    @inbounds for t in 1:p, s in 1:n
        (msk === nothing || msk[t, s]) && (ymax_obs = max(ymax_obs, Int(Yc[t, s])))
    end
    lo_edge = max(-cap, -(1 - 1e-6) / max(ymax_obs, 1))
    ends = Float64[]
    if i == 1
        μs = Float64[]
        for s in 1:n
            ms = msk === nothing ? nothing : view(msk, :, s)
            os = offset === nothing ? nothing : view(offset, :, s)
            z = _laplace_mode(GeneralizedPoisson1(best.α), view(Yc, :, s), view(N1, :, s),
                              best.Λ, best.β, link; mask = ms, offset = os,
                              maxiter = newton_maxiter, tol = newton_tol)
            η = best.β .+ best.Λ * z
            os === nothing || (η = η .+ os)
            for t in 1:p
                (ms === nothing || ms[t]) || continue
                push!(μs, _clamp_mu(GeneralizedPoisson1(best.α), linkinv(link, _clamp_eta(η[t]))))
            end
        end
        push!(ends, _gp1_lower_edge(μs, grid[1], lo_edge))
    end
    i == length(grid) && push!(ends, cap)
    # That stretch is first scanned in 6 steps, each warm-started from the one before, and
    # Brent then works between the neighbours of the best point. Brent assumes one peak, and
    # over the whole stretch the profile can have two: at fixed α the (β, Λ) problem can have
    # one optimum with large loadings and one with small, and which is higher changes with α.
    # Brent alone could then settle on the lower peak, well short of the bound.
    from = best
    for edge in ends
        edge == from.α && continue
        βs, Λs = from.β, from.Λ
        for α in range(from.α, edge; length = 7)[2:end]
            r = fit_bL(α, βs, Λs)
            if r.nll < 1e11                            # chain only from feasible fits
                βs, Λs = r.β, r.Λ
            end
            push!(grid, α)
            r.nll < best.nll && (best = (α = α, β = r.β, Λ = r.Λ, nll = r.nll,
                                         converged = r.converged, iters = r.iters))
        end
    end
    sort!(grid)
    fit_star = best
    i = findfirst(==(best.α), grid)
    lo, hi = grid[max(i - 1, 1)], grid[min(i + 1, length(grid))]
    if hi > lo
        # Resolve the shallow profile finely enough that nearby bracket paths
        # do not leave avoidable likelihood loss on ordinary counts.
        rb = Optim.optimize(α -> fit_bL(α, best.β, best.Λ).nll, lo, hi, Optim.Brent();
                            abs_tol = 1e-5)
        rstar = fit_bL(Optim.minimizer(rb), best.β, best.Λ)
        rstar.nll < best.nll && (fit_star = (α = Optim.minimizer(rb), β = rstar.β,
            Λ = rstar.Λ, nll = rstar.nll, converged = rstar.converged, iters = rstar.iters))
    end

    conv = _eta_cap_verdict(fit_star.converged, link, fit_star.β, offset; mask = msk,
                            caller = "fit_gp1_gllvm")   # #869
    return GP1Fit(fit_star.β, fit_star.Λ, fit_star.α, link, -fit_star.nll,
                  conv, fit_star.iters, hessian, _stored_offset(offset))
end
