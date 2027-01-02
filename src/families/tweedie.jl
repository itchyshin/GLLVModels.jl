# Tweedie (compound Poisson–Gamma, power 1 < p < 2) family pieces for the
# generic Laplace core (src/families/laplace.jl). Responses y ≥ 0: an exact
# point mass at 0 plus a positive continuous part — the standard model for
# biomass / abundance with true zeros. Mean μ = exp(η) (log link), dispersion
# φ > 0, power p ∈ (1, 2), variance function V(μ) = μ^p (Var = φ μ^p).
#
# Exponential-dispersion form (Dunn & Smyth 2005). The μ-dependent kernel of
# log f is  (1/φ)·[ y·μ^{1-p}/(1-p) − μ^{2-p}/(2-p) ]  (μ-free normaliser aside),
# so the Laplace score/weight wrt η need NO series:
#   score  s = (y − μ) μ^{1-p} / φ · (dμ/dη / μ)            (= (y−μ)μ^{1−p}/φ at log link)
#   weight W = (dμ/dη)² / (φ μ^p)                            (expected info = μ^{2−p}/φ)
# The normalising constant a(y, φ, p) is an infinite series (μ-free); it enters
# only the conditional log-density `_glm_logpdf`.

# A plain marker — NOT a Distributions type — carrying the dispersion φ and the
# power p. Used only by the dedicated Tweedie pieces below.
struct TweedieED
    φ::Float64
    p::Float64
end

_clamp_mu(::TweedieED, μ) = max(μ, 1e-12)

# Score/weight wrt η (log link ⇒ me = dμ/dη = μ). General me forms below.
_glm_score(f::TweedieED, μ, n, me, y) = me * (y - μ) / (f.φ * μ^f.p)
_glm_weight(f::TweedieED, μ, n, me)   = me^2 / (f.φ * μ^f.p)

# Observed conditional curvature for TweedieED/log: −∂²ℓ/∂η² = μ^(1-p)·[(2-p)·μ +
# (p-1)·y] / φ. Derivation: the μ-dependent kernel of log f (see the module header)
# is K(η) = (1/φ)[y·μ^(1-p)/(1-p) − μ^(2-p)/(2-p)], μ = e^η; the normalising series
# `_tweedie_logA(y,φ,p)` is μ-FREE (its arguments are y, φ, p only), so it
# contributes zero η-curvature and the claim reduces to differentiating K twice.
# dK/dη = (y·μ^(1-p) − μ^(2-p))/φ (= _glm_score at me=μ, matching the existing
# slot); d²K/dη² = μ^(1-p)·[y(1-p) − (2-p)μ]/φ, so W_obs = −d²K/dη² as above.
# FD-verified against the FULL `_glm_logpdf` (kernel + series, y > 0 and y = 0
# separately) to ≤ 3e-7 relative gap across φ ∈ {0.4,1,2.5}, p ∈ {1.2,…,1.9},
# η ∈ [-1,2], y ∈ {0,…,12.4} (scratchpad/fd_probe_tweedie_probit.jl, 2026-08-28).
# Symmetry check holds: at y = μ this collapses to μ^(2-p)/φ = _glm_weight
# (since (2-p)+(p-1) = 1). ALWAYS NON-NEGATIVE: μ, φ > 0, p ∈ (1,2) ⇒ (2-p) > 0,
# (p-1) > 0, y ≥ 0, so both summands of the bracket are ≥ 0 — unlike Beta/
# Student-t there is no PD-guard-relevant sign-changing region for this family.
_default_hessian(::TweedieED, ::LogLink) = :observed
_glm_obs_weight(f::TweedieED, μ, n, me, y, link::LogLink, η) =
    μ^(1.0 - f.p) * ((2.0 - f.p) * μ + (f.p - 1.0) * y) / f.φ

# Largest number of terms summed on either side of the mode term. The number needed grows
# like sqrt(j) with j the index of the largest term, so a fixed 5000 cut the sum short at
# small φ and the density came out too low (refs #1177). Retained for the direct-series
# regime and callers checking the cap directly; large-width cases (s0 = sqrt((p-1)*j*) ≥ 100)
# now bypass the sum via `_tweedie_logA_quad_parts`.
_tweedie_series_cap(j::Integer) = clamp(ceil(Int, 10 * sqrt(float(j)) + 100), 5000, 400_000)

# Unwrap scalar ForwardDiff duals (including nested duals) to a Float64 primal.
_tweedie_primal_f64(x::Real) = Float64(x)
_tweedie_primal_f64(x::ForwardDiff.Dual) = _tweedie_primal_f64(ForwardDiff.value(x))

# Switch from the direct Dunn–Smyth sum to the Stirling-factored quadrature when the
# series width s0 = sqrt((p - 1) * j*) >= 100 (or j* >= 1e15, avoiding Int overflow).
# At s0 >= 100 the Euler–Maclaurin discretization error is exp(-2π²·s0²) ≪ eps(Float64)
# and x0 - 12·s0 > 88·s0 > 0 for every p ∈ (1, 2).
@inline function _tweedie_use_quad(y::Float64, φ::Float64, p::Float64)
    jstar = y^(2.0 - p) / (φ * (2.0 - p))
    return isfinite(jstar) && ((p - 1.0) * jstar >= 10_000.0 || jstar >= 1e15)
end

# Stirling remainder R(z) = logΓ(z) - ((z - 0.5)·log(z) - z + 0.5·log(2π)).
# Truncating after the z^-11 term gives error < 7e-16 for z >= 10.
@inline function _tweedie_stirling_rem(z::Real)
    if z >= 10.0
        iz = inv(z)
        iz2 = iz * iz
        return iz * (1/12 + iz2 * (-1/360 + iz2 * (1/1260 + iz2 * (-1/1680 + iz2 * (1/1188 - (691/360360) * iz2)))))
    else
        return loggamma(z) - ((z - 0.5) * log(z) - z + 0.5 * log(2π))
    end
end

# ψ(z) - log(z) = -1/(2z) + R'(z); asymptotic series for z >= 10 matches to < 1e-15.
@inline function _tweedie_digamma_minus_log(z::Float64)
    if z >= 10.0
        iz = inv(z)
        iz2 = iz * iz
        return -0.5 * iz + iz2 * (-1/12 + iz2 * (1/120 + iz2 * (-1/252 + iz2 * (1/240 + iz2 * (-1/132 + (691/32760) * iz2)))))
    else
        return digamma(z) - log(z)
    end
end

# g(t) = t - (1 + t)·log1p(t) = -t²/2 + t³/6 - t⁴/12 + ...; Taylor series avoids
# cancellation near t = 0 (first omitted term t⁹/72 < 2e-20 at |t| = 1e-2).
@inline function _tweedie_g(t::Real)
    if abs(t) < 1e-2
        return t * t * (-0.5 + t * (1/6 + t * (-1/12 + t * (1/20 + t * (-1/30 + t * (1/42 - t / 56))))))
    else
        return t - (1 + t) * log1p(t)
    end
end

# Cancellation-free split of the Dunn–Smyth normaliser:
#   log a(y, φ, p) = N + rem,   where N = j*·(1 + nα) = y^(2-p) / (φ·(p-1)·(2-p)) = -kernel(y, y).
# Substituting Stirling's expansion into logW(x) cancels the O(N) leading term exactly:
#   logW(x) - N = N·g((x - j*)/j*) + 0.5·log(nα) - log(2π) - R(x) - R(x·nα).
# Evaluated by a fixed 97-point composite trapezoidal rule on u ∈ [-12, 12], h = 0.25,
# centered at the Float64 primal (x0, s0) so it is O(1), zero-allocation for Float64,
# and ForwardDiff-compatible for Dual (φ, p) without differentiating the grid itself.
function _tweedie_logA_quad_parts(y::Float64, φ::Real, p::Real)
    nα = (2.0 - p) / (p - 1.0)
    one_plus_nα = inv(p - 1.0)
    jstar = y^(2.0 - p) / (φ * (2.0 - p))
    N = jstar * one_plus_nα
    x0 = _tweedie_primal_f64(jstar)
    pv = _tweedie_primal_f64(p)
    nαv = (2.0 - pv) / (pv - 1.0)
    Nv = x0 / (pv - 1.0)
    s0 = sqrt((pv - 1.0) * x0)
    Δj = jstar - x0 # primal is 0.0; preserves exact AD derivative wrt jstar
    inv_j = inv(jstar)
    h = 0.25
    m = -Inf
    for k in -48:48
        dx = (h * k) * s0
        x = x0 + dx
        t = dx / x0
        fk = Nv * _tweedie_g(t) - _tweedie_stirling_rem(x) - _tweedie_stirling_rem(x * nαv)
        fk > m && (m = fk)
    end
    sum_exp = zero(N)
    for k in -48:48
        dx = (h * k) * s0
        x = x0 + dx
        t = (dx - Δj) * inv_j
        fk = N * _tweedie_g(t) - _tweedie_stirling_rem(x) - _tweedie_stirling_rem(x * nα)
        w = abs(k) == 48 ? 0.5 : 1.0
        sum_exp += w * exp(fk - m)
    end
    rem = -log(y) + 0.5 * log(nα) - log(2π) + log(h * s0) + m + log(sum_exp)
    return N, rem
end

# expm1(u) - u with a Taylor series for |u| < 1e-3 (first omitted term u⁷/5040 < 2e-25).
@inline function _tweedie_expm1_minus_x(u::Real)
    if abs(u) < 1e-3
        return u * u * (0.5 + u * (1/6 + u * (1/24 + u * (1/120 + u / 720))))
    else
        return expm1(u) - u
    end
end

# Cancellation-free kernel(y, μ) + N, where N = -kernel(y, y) = y^(2-p)/(φ(p-1)(2-p)).
# Equals 0 exactly at μ = y and avoids catastrophic O(1/φ) - O(1/φ) subtraction.
# `μ` may be a dual number (`tweedie_logpdf` leaves one alone), so it is not typed `Float64`.
@inline function _tweedie_kernel_plus_N(y::Float64, μ::Real, φ::Float64, p::Float64)
    δ = log(μ / y)
    u1 = (1.0 - p) * δ
    u2 = (2.0 - p) * δ
    return -(y^(2.0 - p) / φ) * (_tweedie_expm1_minus_x(u1) / (p - 1.0) +
                                 _tweedie_expm1_minus_x(u2) / (2.0 - p))
end

# log a(y, φ, p): the μ-free Dunn–Smyth normalising series (1 < p < 2, y > 0).
#   α = (2-p)/(1-p)  (α < 0 here)
#   logW_j = j·[ -α·log y + α·log(p-1) - (1-α)·log φ - log(2-p) ]
#            - logΓ(j+1) - logΓ(-jα)
#   log a  = -log y + logsumexp_j logW_j
# logW_j is concave in j (single mode near j* ≈ y^{2-p} / (φ (2-p))). Single
# allocation-free pass: climb from the j* guess to the true mode, then sum
# outward in both directions until a term falls ≥ 37 below the mode (the old
# implementation rebuilt a doubling window from scratch on every pass, #575).
# When the peak width s0 = sqrt((p - 1)·j*) >= 100, use `_tweedie_logA_quad_parts`
# to avoid series truncation and Float64/Int overflow at tiny φ (#1177).
function _tweedie_logA(y::Float64, φ::Float64, p::Float64)
    if _tweedie_use_quad(y, φ, p)
        N, rem = _tweedie_logA_quad_parts(y, φ, p)
        return N + rem
    end
    α = (2.0 - p) / (1.0 - p)              # < 0 for 1 < p < 2
    a = -α * log(y) + α * log(p - 1.0) - (1.0 - α) * log(φ) - log(2.0 - p)
    nα = -α
    @inline logW(j) = j * a - loggamma(j + 1.0) - loggamma(j * nα)

    jstar = max(1, round(Int, y^(2.0 - p) / (φ * (2.0 - p))))
    # climb to the mode
    j0 = jstar
    w0 = logW(float(j0))
    while true
        wu = logW(float(j0 + 1))
        if wu > w0
            j0 += 1; w0 = wu
        elseif j0 > 1
            wd = logW(float(j0 - 1))
            if wd > w0
                j0 -= 1; w0 = wd
            else
                break
            end
        else
            break
        end
    end
    drop = 37.0
    cap = _tweedie_series_cap(j0)
    s = 1.0                                # sum of exp(logW_j - w0), mode term = 1
    j = j0 + 1
    while j <= j0 + cap
        d = logW(float(j)) - w0
        s += exp(d)
        d < -drop && break
        j += 1
    end
    j = j0 - 1
    while j >= 1 && j >= j0 - cap
        d = logW(float(j)) - w0
        s += exp(d)
        d < -drop && break
        j -= 1
    end
    return -log(y) + w0 + log(s)
end

# The normalising series `_tweedie_logA` is written for Float64. `float(y)` keeps a
# Float32 or BigFloat as it is, so a Float32 response reached that helper and raised a
# MethodError, which the fitters' guard turned into loglik = -Inf. Plain real numbers
# are therefore taken to Float64; anything else (a dual number in μ) is left alone.
_tweedie_f64(x::Union{AbstractFloat, Integer, Rational, AbstractIrrational}) = Float64(x)
_tweedie_f64(x::Real) = float(x)

"""
    tweedie_logpdf(y, μ, φ, p) -> Float64

Scalar Tweedie (compound Poisson–Gamma, power `1 < p < 2`) log-density in the
exponential-dispersion form (Dunn & Smyth 2005), with mean `μ`, dispersion `φ`
and `Var = φ μ^p`. Handles the exact point mass at `y = 0` and the positive
continuous part (the latter via the μ-free normalising series `log a(y,φ,p)`).
"""
function tweedie_logpdf(y::Real, μ::Real, φ::Real, p::Real)
    y = _tweedie_f64(y); μ = _tweedie_f64(μ); φ = _tweedie_f64(φ); p = _tweedie_f64(p)
    μ = max(μ, 1e-12)
    if y == 0.0
        # series term is 0, log a(0) = 0
        return -μ^(2.0 - p) / (φ * (2.0 - p))
    elseif _tweedie_use_quad(y, φ, p)
        _, rem = _tweedie_logA_quad_parts(y, φ, p)
        return _tweedie_kernel_plus_N(y, μ, φ, p) + rem
    else
        kernel = (y * μ^(1.0 - p) / (1.0 - p) - μ^(2.0 - p) / (2.0 - p)) / φ
        return kernel + _tweedie_logA(y, φ, p)
    end
end

_glm_logpdf(f::TweedieED, μ, n, y) = tweedie_logpdf(y, μ, f.φ, f.p)

"""
    tweedie_cdf(y, μ, φ, p) -> Float64

Tweedie (compound Poisson–Gamma, `1 < p < 2`) CDF `P(Y ≤ y)` for `y ≥ 0`: the exact
atom `P(Y = 0) = exp(−μ^{2−p}/(φ(2−p)))` plus, for `y > 0`, the positive-part mass
`P(0 < Y ≤ y)` from the compound Poisson–Gamma representation (a Poisson-weighted sum
of Gamma CDFs). Used by the Dunn–Smyth residual.
"""
function tweedie_cdf(y::Real, μ::Real, φ::Real, p::Real)
    y = float(y); μ = float(μ); φ = float(φ); p = float(p)
    F0 = exp(tweedie_logpdf(0.0, μ, φ, p))
    y <= 0 && return F0
    return clamp(F0 + _tweedie_cdf_pos(y, μ, φ, p), 0.0, 1.0)
end

# Positive-part mass P(0 < Y ≤ y). A Tweedie variable with 1 < p < 2 is a Poisson(λ) sum
# of independent Gamma(shape a, scale γ) jumps,
#   λ = μ^(2−p) / (φ (2−p)),   a = (2−p)/(p−1),   γ = φ (p−1) μ^(p−1)      (λ a γ = μ),
# so  P(0 < Y ≤ y) = Σ_{N ≥ 1} Poisson(N; λ) · P(Gamma(N a, γ) ≤ y).
# The summand has a single peak in N: climb to it from a guess, then add terms on both
# sides until they are exp(−45) of the peak. Every term is a probability, so nothing
# cancels and nothing depends on a grid in y.
#
# This replaces a 200-point composite Simpson rule over (0, y]. That rule was wrong
# whenever the density was narrow against the grid step y/200 (it returned 1.4e-6 at
# y = 1000, μ = 1, φ = 0.1, p = 1.5, where the CDF is 1 to 14 digits) and whenever
# p > 1.5, where the jump shape a is below 1 and the density is unbounded at 0 (0.093
# at y = 0.02, μ = 3, φ = 1, p = 1.6, where the CDF is 0.0272).
function _tweedie_cdf_pos(y::Float64, μ::Float64, φ::Float64, p::Float64)
    μ = max(μ, 1e-12)                          # as in `tweedie_logpdf`
    λ = μ^(2.0 - p) / (φ * (2.0 - p))
    a = (2.0 - p) / (p - 1.0)
    x = y / (φ * (p - 1.0) * μ^(p - 1.0))      # y on the unit-scale Gamma axis
    (isfinite(λ) && λ > 0 && x > 0) || return 0.0
    logλ = log(λ)
    @inline logterm(N) = N * logλ - λ - loggamma(N + 1.0) + logcdf(Gamma(N * a, 1.0), x)

    # Start near the smaller of the Poisson mode and the largest N whose Gamma mean is
    # below y, then climb to the peak of the summand.
    N0 = max(1, round(Int, min(λ, x / a, 1.0e15)))
    w0 = logterm(N0)
    while true
        wu = logterm(N0 + 1)
        if wu > w0
            N0 += 1; w0 = wu
        elseif N0 > 1
            wd = logterm(N0 - 1)
            if wd > w0
                N0 -= 1; w0 = wd
            else
                break
            end
        else
            break
        end
    end
    isfinite(w0) || return 0.0                 # every term underflows: no mass below y
    drop = 45.0
    s = 1.0                                    # Σ exp(logterm − w0), peak term = 1
    N = N0 + 1
    while true
        d = logterm(N) - w0
        d > -drop || break                     # also stops on a NaN term
        s += exp(d)
        N += 1
    end
    N = N0 - 1
    while N >= 1
        d = logterm(N) - w0
        d > -drop || break
        s += exp(d)
        N -= 1
    end
    return min(exp(w0) * s, 1.0)
end

"""
    tweedie_marginal_loglik_laplace(Y, Λ, β, φ, p; mask=nothing, link=LogLink(), kwargs...) -> Float64

Total Laplace log-marginal over the `n` sites (columns) of a Tweedie GLLVM with
dispersion `φ` and power `p ∈ (1,2)` — responses `Y ≥ 0` with a point mass at 0,
mean `μ = exp(η)` (log link), `Var = φ μ^p`. A thin wrapper over the
family-generic `marginal_loglik_laplace` with the `TweedieED(φ, p)` marker.

`mask` (p×n Bool, or `nothing`) marks observed cells — masked (missing) responses
are dropped per site from the marginal (gllvm-style NA handling), so the value is
invariant to whatever placeholder sits in the masked cells of `Y`.
"""
tweedie_marginal_loglik_laplace(Y::AbstractMatrix, Λ::AbstractMatrix, β::AbstractVector,
        φ::Real, p::Real; mask = nothing, link::Link = LogLink(), maxiter::Integer = 100,
        tol::Real = 1e-9, kwargs...) =
    marginal_loglik_laplace(TweedieED(float(φ), float(p)), Y, ones(Int, size(Y)),
                            Λ, β, link; mask = mask, maxiter = maxiter, tol = tol, kwargs...)

# ---------------------------------------------------------------------------
# Fit driver.
# ---------------------------------------------------------------------------

# Value the packed objective returns when the Laplace marginal cannot be
# evaluated. It must be finite so the line search retreats rather than stalling
# on a NaN, but it is a failure marker, not a log-likelihood: `_tweedie_verdict`
# refuses to report a point still sitting on it.
const _TWEEDIE_FAIL_PENALTY = 1e12

# |ξ| beyond this puts the power within ~2e-9 of 1 or 2 — a run that has
# diverged along the (φ, power) ridge, not an estimate on the open interval the
# `TweedieFit` docstring promises. Any genuine Tweedie power (1.1–1.9) sits at
# |ξ| < 2.2, so the bound never fires on a real optimum.
const _TWEEDIE_XI_MAX = 20.0

# Data-scaled offset for the log warm start. Responses have an exact atom at 0,
# and `log(max(y, 1e-6))` maps every structural zero to −13.8 whatever the data
# scale: that drags the intercepts far below the log-mean and inflates the SVD
# loadings, landing the start on a part of the Laplace marginal from which the
# optimiser cannot recover. Offsetting by a fraction of the mean *positive*
# observed response keeps the zeros on the data's own scale.
function _tweedie_log_offset(Yc::AbstractMatrix, msk)
    tot = 0.0
    cnt = 0
    @inbounds for i in eachindex(Yc)
        (msk === nothing || msk[i]) || continue
        Yc[i] > 0 || continue
        tot += Yc[i]
        cnt += 1
    end
    cnt == 0 && return 1e-6
    return 0.1 * (tot / cnt)
end

"""
    _tweedie_verdict(optim_converged, gres, nll, ξ, g_tol) -> (converged, loglik, reason)

Convergence contract for [`fit_tweedie_gllvm`](@ref) and
[`fit_tweedie_gllvm_grouped`](@ref). `Optim`'s own verdict is
necessary but not sufficient here: on this objective it fires `f_converged` on a
relative step test while the gradient residual is still ~1e15 (the optimiser
stalled), and `g_converged` on the flat failure plateau where the
finite-difference gradient is exactly zero. Three additional checks gate the
reported flag, and the failure sentinel is never reported as a log-likelihood:

- `:objective_failed` — the objective at the returned point is still at
  `_TWEEDIE_FAIL_PENALTY`; the marginal was never evaluated successfully.
  `loglik` is `-Inf`, not `-1e12`.
- `:power_at_boundary` — `|ξ| > _TWEEDIE_XI_MAX`, i.e. the power has run to the
  closed end of `(1, 2)`.
- `:gradient_not_small` — the gradient residual is large relative to the
  objective's own scale, so the point is not a stationary point.
"""
function _tweedie_verdict(optim_converged::Bool, gres::Real, nll::Real, ξ::Real, g_tol::Real)
    (isfinite(nll) && nll < _TWEEDIE_FAIL_PENALTY) ||
        return (false, -Inf, :objective_failed)
    abs(ξ) <= _TWEEDIE_XI_MAX || return (false, -float(nll), :power_at_boundary)
    (isfinite(gres) && gres <= max(g_tol, g_tol * abs(nll))) ||
        return (false, -float(nll), :gradient_not_small)
    return (optim_converged, -float(nll), :ok)
end

# The per-species grouped contract has one unconstrained power coordinate per
# response. Reuse the scalar objective/gradient checks, but require every
# coordinate to remain interior; one boundary coordinate makes the whole
# parameter vector an invalid Tweedie estimate.
function _tweedie_verdict(optim_converged::Bool, gres::Real, nll::Real,
                          ξ::AbstractVector, g_tol::Real)
    (isfinite(nll) && nll < _TWEEDIE_FAIL_PENALTY) ||
        return (false, -Inf, :objective_failed)
    all(isfinite, ξ) && all(abs.(ξ) .<= _TWEEDIE_XI_MAX) ||
        return (false, -float(nll), :power_at_boundary)
    (isfinite(gres) && gres <= max(g_tol, g_tol * abs(nll))) ||
        return (false, -float(nll), :gradient_not_small)
    return (optim_converged, -float(nll), :ok)
end

"""
    TweedieFit

Result of [`fit_tweedie_gllvm`](@ref): intercepts `β` (length p), loadings `Λ`
(p×K), the estimated dispersion `φ` and power `p ∈ (1,2)` (`Var = φ μ^p`), the
`link`, the maximised Laplace `loglik`, the optimiser `converged` flag, and
`iterations`. `offset` is the p×n training offset the fit was made with (`nothing` when
it had none).
"""
struct TweedieFit
    β::Vector{Float64}
    Λ::Matrix{Float64}
    φ::Float64
    p::Float64
    link::Link
    loglik::Float64
    converged::Bool
    iterations::Int
    hessian::Symbol   # the Laplace log-det curvature this fit's objective used
    offset::Union{Nothing,Matrix{Float64}}   # training offset (p×n); `nothing` = none
end

# Pre-offset compat tier (9 positional args): no stored training offset.
TweedieFit(β, Λ, φ, p, link, loglik, converged, iterations, hessian::Symbol) =
    TweedieFit(β, Λ, φ, p, link, loglik, converged, iterations, hessian, nothing)

# Positional compatibility constructor (2026-08-28): every pre-existing
# construction site builds a default-curvature fit; the `hessian` field
# records the objective identity so `confint`/bootstrap can rebuild THE
# SAME objective instead of guessing (the audit's confint-consistency class).
TweedieFit(β, Λ, φ, p, link, loglik, converged, iterations) =
    TweedieFit(β, Λ, φ, p, link, loglik, converged, iterations, _default_hessian(TweedieED(1.0, 1.5), link), nothing)

function Base.show(io::IO, f::TweedieFit)
    pp, K = size(f.Λ)
    print(io, "TweedieFit(p=", pp, ", K=", K,
          ", φ=", round(f.φ; sigdigits = 4),
          ", power=", round(f.p; sigdigits = 4),
          ", link=", nameof(typeof(f.link)),
          ", loglik=", round(f.loglik; sigdigits = 7),
          f.converged ? "" : ", NOT CONVERGED", ")")
end

# TweedieED opts into the damped mode-search backtracking (#623). The 2026-08-27
# opt-in was reverted because the merit function evaluated the full log-density,
# whose series normaliser made the "Tweedie engine health" testset take 48m20s.
# The merit now uses only the μ-dependent kernel below: the series term c(y, φ)
# is constant in μ, so it cancels in every q1 >= q0 comparison and the accepted
# steps are the same as with the full density. Undamped, the K = 2 search
# diverged: on the #623 fixture it returned ẑ = [-5.2e10, 8.4e8] where the mode
# is [-1.975, 0.389], and the site's Laplace value was off by 1.35e21.
_laplace_mode_should_backtrack(::TweedieED) = true
function _laplace_mode_merit_term(f::TweedieED, μ, n, y)
    μ = max(μ, 1e-12)                       # as in `tweedie_logpdf`
    return (y * μ^(1 - f.p) / (1 - f.p) - μ^(2 - f.p) / (2 - f.p)) / f.φ
end
_laplace_mode_step_weight(f::TweedieED, μ, n, me, y, link::LogLink, η) =
    ismissing(y) ? _glm_weight(f, μ, n, me) :
    max(_glm_obs_weight(f, μ, n, me, y, link, η), _glm_weight(f, μ, n, me))

"""
    fit_tweedie_gllvm(Y; K, link=LogLink(), φ_init=1.0, p_init=1.5, offset=nothing, …) -> TweedieFit

Fit a Tweedie GLLVM by L-BFGS over `[β; pack_lambda(Λ); log φ; ξ]` on the Laplace
marginal (`tweedie_marginal_loglik_laplace`), jointly estimating the dispersion
`φ` and power `p`. The power is mapped to `(1,2)` by `p = 1 + 1/(1+exp(-ξ))`
(so `ξ = 0 ⇒ p = 1.5`). `Y` is a p×n matrix of non-negative reals (a point mass
at 0 allowed); `K` the latent dimension. Finite-difference gradient; warm start =
log row-means of `Y + c` as intercepts + SVD of row-centred log-`(Y + c)` as
loadings + `logφ₀ = log(φ_init)`, `ξ₀ = logit(p_init − 1)`, where the offset
`c = 0.1 · mean(Y[Y > 0])` keeps the exact zeros on the data's own scale.

`converged` is not `Optim`'s verdict alone: it additionally requires that the
Laplace marginal was evaluated successfully at the returned point, that the
power is strictly interior to `(1, 2)`, and that the gradient residual is small
relative to the objective's scale (see `_tweedie_verdict`). A fit that fails any
of these reports `converged = false` rather than advertising a stalled,
boundary, or unevaluable point as a maximum.

`offset` is a known additive term in `η = β + offset + Λz` (for example log-exposure),
normalised as in [`fit_gllvm`](@ref) (a scalar, a p×n matrix, a 1×n or p×1 matrix, or a
length-p vector). `β` is the offset-free intercept, so a constant offset `c` is absorbed:
the fit with `offset + c` has the same log-likelihood and loadings and intercepts shifted
by `-c`. The fit keeps its training offset in `fit.offset`. `offset = nothing` is the
fit made without one.

Missing data: pass a `mask` (p×n Bool, `false` = unobserved) or simply include
`missing` entries in `Y` — either way the masked cells are dropped from the
marginal *and* from the warm start, so the fit depends only on the observed cells
(it is invariant to whatever sits in the masked positions).

`hessian` selects the Laplace log-det curvature only (`:fisher` expected /
`:observed` joint — TMB's choice); the inner mode search is always
Fisher-scored. Tweedie/log defaults to `:observed` so its Laplace curvature
matches TMB/`gllvmTMB`. Omitting it is exactly the default-path behaviour.

`n_init` (default `1`, a single start; the call is then exactly the fit without the keyword)
fits from `n_init` starts and returns the one with the highest log-likelihood, preferring
converged fits, with the same seeding and selection as `n_init` in [`fit_nb_gllvm`](@ref)
(start 1 is the usual warm start or your `Λ_init`; starts `2:n_init` use seeded
lower-triangular `0.3 * randn` loadings). Fit time is roughly `n_init` times the
single-start time. A start that throws is skipped; if all of starts `2:n_init` fail, the first
fit is returned.
"""
function fit_tweedie_gllvm(Y::AbstractMatrix; K::Integer, n_init::Integer = 1, kwargs...)
    n_init >= 1 || throw(ArgumentError("fit_tweedie_gllvm: n_init must be at least 1; got $n_init"))
    return _best_of_starts(_fit_tweedie_gllvm_start, Y, K, n_init, kwargs)
end

function _fit_tweedie_gllvm_start(Y::AbstractMatrix; K::Integer,
        link::Link = LogLink(), φ_init::Real = 1.0, p_init::Real = 1.5, mask = nothing,
        offset = nothing,
        hessian::Symbol = _default_hessian(TweedieED(1.0, 1.5), link),
        β_init = nothing, Λ_init = nothing,
        g_tol::Real = 1e-5, iterations::Integer = 500,
        newton_maxiter::Integer = 100, newton_tol::Real = 1e-9)
    Y = _ordinary_response(Y; caller = "fit_tweedie_gllvm")
    _check_response_support(:nonneg_real, Y, _resolve_obs_mask(mask, Y); caller = "fit_tweedie_gllvm")
    _check_count_laplace_links(link, "fit_tweedie_gllvm", "Tweedie";
        allow_identity = true, allow_inverse = true)
    p_sp, n = size(Y)
    offset = _normalize_offset(offset, p_sp, n; Y = Y, mask = mask,
                               caller = "fit_tweedie_gllvm")
    rr = rr_theta_len(p_sp, K)
    hessian in (:fisher, :observed) || throw(ArgumentError(
        "fit_tweedie_gllvm: hessian must be :fisher or :observed; got :$hessian"))

    # NA handling: derive the observation mask (explicit `mask`, else from `missing`)
    # and a sanitized response matrix with a safe placeholder (0) in the masked cells.
    msk = _resolve_obs_mask(mask, Y)
    Yc = float.(_sanitize_unobserved(Y, msk, 0))

    Zemp = log.(Yc .+ _tweedie_log_offset(Yc, msk))
    offset === nothing || (Zemp .-= offset)           # offset (η = β + offset + Λz)
    _mask_warmstart!(Zemp, msk)
    β0 = β_init === nothing ? vec(sum(Zemp; dims = 2)) ./ n :
         _rescue_beta_init(collect(float.(β_init)), Zemp, offset; mask = msk,
                           guarded = _eta_cap_guarded(link), caller = "fit_tweedie_gllvm")   # #874
    Λ0 = if Λ_init === nothing
        Zc = Zemp .- β0
        F = svd(Zc)
        kk = min(K, length(F.S))
        L = zeros(p_sp, K)
        @inbounds for j in 1:kk
            L[:, j] = F.U[:, j] .* (F.S[j] / sqrt(n))
        end
        L
    else
        collect(float.(Λ_init))
    end
    _check_dispersion_init(φ_init, "φ_init", "fit_tweedie_gllvm")
    _check_dispersion_init(p_init, "p_init", "fit_tweedie_gllvm"; lo = 1.0, hi = 2.0)
    # Float64 start: a BigFloat or BigInt `φ_init` / `p_init` made the whole parameter vector
    # BigFloat, every objective call then failed into the penalty, and the fit came back
    # `converged = true` at the penalty value.
    logφ0 = Float64(log(float(φ_init)))
    ξ0 = Float64(log((float(p_init) - 1.0) / (2.0 - float(p_init))))   # logit(p_init - 1)

    θ0 = vcat(β0, pack_lambda(Λ0), logφ0, ξ0)
    function negll(θ)
        β = θ[1:p_sp]
        Λ = unpack_lambda(θ[(p_sp + 1):(p_sp + rr)], p_sp, K)
        φ = exp(θ[p_sp + rr + 1])
        ξ = θ[p_sp + rr + 2]
        pw = 1.0 + 1.0 / (1.0 + exp(-ξ))
        _eta_cap_guarded(link) && _eta_above_clamp(β, offset; mask = msk) &&
            return _TWEEDIE_FAIL_PENALTY   # #869: η-clamp plateau
        v = try
            -tweedie_marginal_loglik_laplace(Yc, Λ, β, φ, pw;
                                             hessian = hessian,
                                             mask = msk, link = link, offset = offset,
                                             maxiter = newton_maxiter, tol = newton_tol)
        catch e
            e isa InterruptException && rethrow()
            return _TWEEDIE_FAIL_PENALTY
        end
        return isfinite(v) ? v : _TWEEDIE_FAIL_PENALTY
    end
    ls = Optim.LBFGS(linesearch = Optim.LineSearches.BackTracking(order = 3))
    res = Optim.optimize(negll, θ0, ls, Optim.Options(g_tol = g_tol, iterations = iterations);
                         autodiff = :finite)
    θ̂ = Optim.minimizer(res)
    β̂ = θ̂[1:p_sp]
    Λ̂ = unpack_lambda(θ̂[(p_sp + 1):(p_sp + rr)], p_sp, K)
    φ̂ = exp(θ̂[p_sp + rr + 1])
    ξ̂ = θ̂[p_sp + rr + 2]
    p̂ = 1.0 + 1.0 / (1.0 + exp(-ξ̂))
    conv, loglik, reason = _tweedie_verdict(Optim.converged(res), Optim.g_residual(res),
                                            Optim.minimum(res), ξ̂, g_tol)
    if reason === :objective_failed
        @warn "fit_tweedie_gllvm: the Laplace marginal could not be evaluated at any \
               accepted point; returning converged = false and loglik = -Inf. Try a \
               different `p_init` / `φ_init`, or check `Y` for extreme values."
    elseif reason === :power_at_boundary
        @warn "fit_tweedie_gllvm: the power ran to the boundary of (1, 2) \
               (p̂ = $(p̂), φ̂ = $(φ̂)); the fit is flagged as not converged."
    end
    conv = _eta_cap_verdict(conv, link, β̂, offset; mask = msk, caller = "fit_tweedie_gllvm")
    return TweedieFit(β̂, Λ̂, φ̂, p̂, link, loglik, conv, Optim.iterations(res), hessian,
                      _stored_offset(offset))
end
