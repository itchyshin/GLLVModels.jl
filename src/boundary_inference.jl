# Boundary inference for variance components at the boundary of the parameter space
# (a variance → 0, on the edge of [0, ∞)). Adapted from the DRM-team toolkit
# (cross-pollination) — the honest answer to "is this RE / latent-factor variance 0?",
# where a naive χ²_q reference LRT is conservative because the parameter sits on the
# boundary. Self & Liang (1987) / Stram & Lee (1994): the null LRT follows a χ̄²
# MIXTURE of χ² distributions, not a single χ²_q.
#
# Use cases in GLLVModels.jl: the RE variances (σ_row, the grouped/structured σ_u, the
# random-slope Σ_b diagonals, the Poisson OLRE ψ_t) — all are variances tested against 0.
# Methods-sharing with DRM (MIT/GPL clean).
#
# NOT a valid reference for choosing the number of latent dimensions (K vs K+1). There the
# extra loading column is zero under the null and its direction is unidentified, so the
# problem is not one variance on a boundary: Wilks' theorem fails and the null LRT is not a
# χ̄² mixture (Hayashi, Bentler & Yuan 2007, Struct. Equ. Modeling 14:505–526; Drton 2009,
# Ann. Statist. 37:979–1012 — the limit involves Wishart eigenvalues). Use a parametric
# bootstrap for that test, or an information criterion via `select_lv`. (Corrected
# 2026-09-27, lane auto-d; the line previously listed K-selection as a use case.)

"""
    chibar2_pvalue(LRT, q) -> Float64

p-value of a likelihood-ratio statistic `LRT = 2(ℓ_full − ℓ_reduced)` for the boundary
null that `q` INDEPENDENT variance components are simultaneously 0. The reference is the
χ̄² mixture `Σ_{j=0}^{q} C(q,j) 2^{-q} χ²_j` (Self–Liang case for q independent variances
on the boundary), so

    p = Σ_{j=1}^{q} C(q,j) 2^{-q} · P(χ²_j ≥ LRT)          (the j=0 atom contributes 0 for LRT>0).

For `q = 1` this is the familiar `½ P(χ²_1 ≥ LRT)` (half the naive χ²_1 p-value). Returns
1.0 for `LRT ≤ 0` (no evidence) and 0.0 for positive infinity. Throws `ArgumentError`
for a `NaN` `LRT` — mirroring gllvmTMB's `R/chibar.R`, which refuses a missing/non-numeric
`LRT` rather than silently reporting "no evidence" for it. NOTE: the independent-variances
mixture; a variance that is also correlated with others (a ρ → ±1 boundary) needs the
cone-geometry weights — a documented follow-on.
"""
function chibar2_pvalue(LRT::Real, q::Integer)
    !(q isa Bool) && 1 <= q <= typemax(Int) ||
        throw(ArgumentError("q (number of boundary variances) must be ≥ 1 and representable as Int; got $q"))
    isnan(LRT) && throw(ArgumentError("LRT must be a single, non-missing numeric value; got NaN"))
    LRT > 0 || return 1.0
    isinf(LRT) && return 0.0
    qi = Int(q)
    x = float(LRT)
    # Keep the direct formula for small q. For larger q the central binomial
    # coefficients overflow Int, and even 2.0^(-qi) eventually underflows.
    if qi <= (Sys.WORD_SIZE == 64 ? 66 : 33)
        p = 0.0
        for j in 1:qi
            p += binomial(qi, j) * 2.0^(-qi) * ccdf(Chisq(j), x)
        end
        return clamp(p, 0.0, 1.0)
    end

    # Start at a mode with relative weight 1 and recurse outwards. The
    # normalizer includes the j=0 atom; the positive-LRT numerator does not.
    # All ratios are <= 1, so neither tail needs a large integer coefficient.
    # Stop before accumulating subnormal weights: rounding can otherwise
    # leave the smallest positive subnormal unchanged on successive steps.
    m = qi ÷ 2
    total = 1.0
    tail = ccdf(Chisq(m), x)
    weight = 1.0
    for j in m:-1:1
        weight *= j / (qi - j + 1)
        weight < floatmin(Float64) && break
        total += weight
        j > 1 && (tail += weight * ccdf(Chisq(j - 1), x))
    end
    weight = 1.0
    for j in m:(qi - 1)
        weight *= (qi - j) / (j + 1)
        weight < floatmin(Float64) && break
        total += weight
        tail += weight * ccdf(Chisq(j + 1), x)
    end
    return clamp(tail / total, 0.0, 1.0)
end

# A log-likelihood as `Float64` or wider. `float(::Float32)` stays `Float32`, where
# `2 * (ℓ_full - ℓ_reduced)` can overflow to `Inf` although both inputs and their
# difference are finite; R's `2 * (ll_full - ll_reduced)` is always double precision.
_loglik_float(x::Real) = convert(promote_type(Float64, typeof(float(x))), x)

"""
    variance_lrt(ℓ_full, ℓ_reduced; n_boundary=1) -> NamedTuple

Boundary likelihood-ratio test that `n_boundary` variance components are 0, from the two
maximised log-likelihoods (full model vs the reduced model with those variances fixed at
0). Returns `(LRT, pvalue, n_boundary)` with the χ̄² mixture p-value
([`chibar2_pvalue`](@ref)). The naive `2·ΔlogLik ~ χ²` p-value would OVER-state the
evidence's conservatism (be too large) — the boundary correction halves (q=1) it.
The full log-likelihood must be finite. A reduced log-likelihood of `-Inf` gives the
limiting result `LRT=Inf`, `pvalue=0.0`. Throws `ArgumentError` for other non-finite
inputs or if the statistic overflows for finite inputs.
Both log-likelihoods are widened to at least `Float64` before the subtraction (wider types
such as `BigFloat` are kept), so finite `Float32` or `Float16` inputs cannot overflow the
doubled difference to `Inf`; gllvmTMB computes the same statistic in double precision.
"""
function variance_lrt(ℓ_full::Real, ℓ_reduced::Real; n_boundary::Integer = 1)
    (isnan(ℓ_full) || isnan(ℓ_reduced)) &&
        throw(ArgumentError("ℓ_full and ℓ_reduced must each be a single, non-missing numeric value; got NaN"))
    isfinite(ℓ_full) && (isfinite(ℓ_reduced) || ℓ_reduced == -Inf) ||
        throw(ArgumentError("ℓ_full must be finite and ℓ_reduced must be finite or -Inf"))
    LRT = 2 * (_loglik_float(ℓ_full) - _loglik_float(ℓ_reduced))
    (isfinite(LRT) || (ℓ_reduced == -Inf && LRT == Inf)) ||
        throw(ArgumentError("variance_lrt: likelihood-ratio statistic overflowed"))
    return (LRT = LRT, pvalue = chibar2_pvalue(LRT, n_boundary), n_boundary = n_boundary)
end

# A profile log-likelihood or threshold gap of -Inf is outside the confidence
# set. NaN and +Inf are invalid, not evidence of a sign change.
_valid_profile_value(value) = value isa Real && (isfinite(value) || value == -Inf)

# Bisection requires a genuine sign change; a failed search is not a CI endpoint.
function _bisect_root(g, a::Real, b::Real, tol::Real, maxit::Integer)
    isfinite(a) && isfinite(b) && a <= b ||
        throw(ArgumentError("bisection requires finite, ordered endpoints"))
    isfinite(tol) && tol > 0 || throw(ArgumentError("bisection tol must be positive and finite"))
    maxit > 0 || throw(ArgumentError("bisection maxit must be positive"))
    fa, fb = g(a), g(b)
    _valid_profile_value(fa) && _valid_profile_value(fb) ||
        throw(ArgumentError("bisection requires finite function values or -Inf at both endpoints"))
    iszero(fa) && return float(a)
    iszero(fb) && return float(b)
    sign(fa) != sign(fb) || throw(ArgumentError("bisection endpoints do not bracket a root"))
    for _ in 1:maxit
        m = a / 2 + b / 2
        fm = g(m)
        _valid_profile_value(fm) || throw(ArgumentError("invalid function value during bisection at $m"))
        (abs(fm) < tol || (b - a) < tol) && return m
        (m == a || m == b) &&
            throw(ArgumentError("bisection stalled before reaching the requested tolerance"))
        if sign(fm) == sign(fa)
            a = m; fa = fm
        else
            b = m
        end
    end
    throw(ArgumentError("bisection did not converge within $maxit iterations"))
end

"""
    profile_ci_variance(refit_at, v̂, ℓ_max; level=0.95, lower=0.0, …) -> NamedTuple

Profile-likelihood CI for a variance component at the boundary of `[0, ∞)`. `refit_at(v)`
returns the maximised profile log-likelihood with the variance FIXED at `v` (the other
parameters re-optimised); `v̂` is the MLE, `ℓ_max` the full maximised log-likelihood. Inverts
`2(ℓ_max − ℓ_profile(v)) = χ²₁(level)` by bracket-then-bisect, **clamping the lower edge at
`lower` (0)** — when the profile at the boundary is still within the threshold (a poorly-
identified / near-0 variance), the CI lower bound IS the boundary and `at_boundary=true` (the
honest "this variance is consistent with 0" result, paired with [`chibar2_pvalue`](@ref)).
Returns `(lower, upper, level, at_boundary)`. Requires `0 ≤ lower ≤ v̂`, a finite
`upper_factor > 1`, positive finite `tol` and positive `maxit`. A profile log-likelihood
of `-Inf` denotes a point outside the confidence set, including at zero variance or an
outer bracket. Invalid profile values (including `NaN` and `+Inf`), failure to bracket
the upper limit or failure of bisection to converge raise `ArgumentError` rather than
returning an unverified endpoint.
"""
function profile_ci_variance(refit_at::Function, v̂::Real, ℓ_max::Real;
        level::Real = 0.95, lower::Real = 0.0, upper_factor::Real = 50.0,
        tol::Real = 1e-4, maxit::Integer = 80)
    isfinite(level) && 0 < level < 1 || throw(ArgumentError("profile_ci_variance: level must be in (0, 1); got $level"))
    isfinite(v̂) && v̂ >= 0 ||
        throw(ArgumentError("profile_ci_variance: v̂ must be finite and nonnegative; got $v̂"))
    isfinite(ℓ_max) || throw(ArgumentError("profile_ci_variance: ℓ_max must be finite"))
    isfinite(lower) && 0 <= lower <= v̂ ||
        throw(ArgumentError("profile_ci_variance: lower must be finite and satisfy 0 ≤ lower ≤ v̂"))
    isfinite(upper_factor) && upper_factor > 1 ||
        throw(ArgumentError("profile_ci_variance: upper_factor must be finite and greater than 1"))
    isfinite(tol) && tol > 0 ||
        throw(ArgumentError("profile_ci_variance: tol must be positive and finite"))
    !(maxit isa Bool) && maxit > 0 ||
        throw(ArgumentError("profile_ci_variance: maxit must be a positive integer"))
    thr = quantile(Chisq(1), level) / 2
    isfinite(thr) && thr > 0 ||
        throw(ArgumentError("profile_ci_variance: level must give a positive finite likelihood threshold"))
    # Subtract the log-likelihoods first: forming ℓ_max - thr can round
    # away the entire threshold for a large-magnitude log-likelihood.
    function g(v)
        value = refit_at(v)
        _valid_profile_value(value) ||
            throw(ArgumentError("profile_ci_variance: refit_at($v) must return a finite real log-likelihood or -Inf"))
        # Accept an explicit -Inf, but do not mistake arithmetic overflow
        # in the difference of two finite log-likelihoods for a valid refit.
        value == -Inf && return -Inf
        gap = (_loglik_float(value) - _loglik_float(ℓ_max)) + thr
        isfinite(gap) || throw(ArgumentError("profile_ci_variance: non-finite profile difference at $v"))
        return gap
    end
    g(v̂) >= 0 ||
        throw(ArgumentError("profile_ci_variance: profile at v̂ is below the confidence threshold; check ℓ_max and refit_at"))
    lo = g(lower) ≥ 0 ? float(lower) : _bisect_root(g, lower, v̂, tol, maxit)
    hi_hi = v̂ > 0 ? _loglik_float(v̂) * _loglik_float(upper_factor) : float(upper_factor)
    isfinite(hi_hi) && hi_hi > v̂ ||
        throw(ArgumentError("profile_ci_variance: upper_factor did not produce a finite upper bracket above v̂"))
    while g(hi_hi) > 0
        hi_hi < 1e8 ||
            throw(ArgumentError("profile_ci_variance: could not bracket the upper confidence limit"))
        hi_hi *= 2
        isfinite(hi_hi) || throw(ArgumentError("profile_ci_variance: upper bracket overflowed"))
    end
    hi = _bisect_root(g, v̂, hi_hi, tol, maxit)
    return (lower = lo, upper = hi, level = level, at_boundary = (lo == float(lower)))
end
