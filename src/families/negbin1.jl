# Negative-binomial type-1 (NB1, linear-variance) family pieces for the generic
# Laplace core (src/families/laplace.jl). NB1 has Var = μ(1 + φ) — overdispersion
# that scales LINEARLY with the mean (quasi-Poisson-like), in contrast to NB2's
# Var = μ + μ²/r (quadratic). NB1 is exactly a negative binomial with a
# MEAN-DEPENDENT size r = μ/φ and a constant success probability p = 1/(1+φ):
#
#     y ~ NegativeBinomial(r = μ/φ, p = 1/(1+φ)),   E[y] = μ,  Var = μ(1+φ).
#
# Because the size depends on μ, the score carries digamma terms and the Fisher
# information has NO closed form — it needs E_y[ψ'(y+r)], a convergent sum over the
# NB pmf. We compute the EXACT expected information by that sum (stable pmf
# recursion, truncated at negligible tail mass), so NB1 stays consistent with the
# package's Fisher-scoring-Laplace convention (W = me²·I_μ, expected info ⇒ SPD).
# As φ → 0 (r → ∞) the score → (y−μ)/μ and I_μ → 1/μ, recovering Poisson.
#
# NB1 matches R gllvm's `negative.binomial1` family (its `negative.binomial` is the
# NB2 with quadratic variance); it gives users the linear-variance overdispersion
# model when NB2's quadratic tail is wrong. gllvm parameterises NB1 as Var=μ+μ·φ
# with the SAME φ as here, so the dispersion maps 1:1 across the R↔Julia bridge.

"""
    NB1(φ = 1.0)

Family marker for the negative-binomial type-1 (linear-variance) GLLVM,
`Var = μ(1 + φ)` — R gllvm's `negative.binomial1`. Pass it to
[`fit_gllvm`](@ref) or [`gllvm`](@ref):

```julia
fit_gllvm(Y; family = NB1(), K = 2)     # per-trait φ → NB1GroupedFit
```

The `φ` field is a **tag payload only**: no public route reads it. `φ` is always
estimated — per trait by default, matching gllvmTMB's length-`p`
`log_phi_nbinom1` — and is never used as a starting value. To seed it, pass
`φ_init` to a named fitter ([`fit_nb1_gllvm`](@ref),
[`fit_nb1_gllvm_grouped`](@ref)). Internally the Laplace kernels construct their
own per-iteration `NB1(φ)` markers, which is what the field is for.
"""
struct NB1
    φ::Float64
end

NB1() = NB1(1.0)

# Σ_{k<y} 1/(r+k)² = ψ'(r) − ψ'(r+y), without subtracting nearly equal trigammas when r is
# large: Stirling series for the difference, every term a positive sum (u^m − v^m with
# u = 1/r, v = 1/(r+y) is (u − v)·Σ u^j v^(m−1−j)). Used only for y > 64, r ≥ 20, where
# the next series term is below 1e-19 of the sum.
function _nb1_trigamma_rise(r, y::Integer)
    y <= 64 && return _nb1_trigamma_rise_loop(r, y)
    r < 20 && return trigamma(r) - trigamma(r + y)
    u = inv(r); v = inv(r + y); d = y * u * v    # u − v, formed without cancellation
    pw(m) = (s = zero(u); for j in 0:(m - 1); s += u^j * v^(m - 1 - j); end; d * s)
    return d + pw(2) / 2 + pw(3) / 6 - pw(5) / 30 + pw(7) / 42 - pw(9) / 30 +
           5 * pw(11) / 66 - 691 * pw(13) / 2730
end

# Σ_{k<y} 1/(r+k) = ψ(r+y) − ψ(r) for r ≥ 20, without subtracting nearly equal digammas:
# the asymptotic series ψ(x) = log x − 1/(2x) − 1/(12x²) + 1/(120x⁴) − 1/(252x⁶) + 1/(240x⁸)
# − 1/(132x¹⁰) + 691/(32760x¹²) − …, differenced term by term with u = 1/r, v = 1/(r+y)
# and u^m − v^m = (u − v)·Σ u^j v^(m−1−j) (the same device as `_nb1_trigamma_rise`). The
# leading terms log1p(y/r) + (u − v)/2 are positive and carry the sum; the first omitted
# term is below 1/(12·20¹⁴) ≈ 5e-20.
function _nb1_digamma_rise(r, y::Integer)
    u = inv(r); v = inv(r + y); d = y * u * v    # u − v, formed without cancellation
    pw(m) = (s = zero(u); for j in 0:(m - 1); s += u^j * v^(m - 1 - j); end; d * s)
    return log1p(y * u) + d / 2 + pw(2) / 12 - pw(4) / 120 + pw(6) / 252 - pw(8) / 240 +
           pw(10) / 132 - 691 * pw(12) / 32760
end

function _nb1_trigamma_rise_loop(r, y::Integer)
    S = zero(float(r))
    @inbounds for k in 0:(y - 1)
        S += inv(r + k)^2
    end
    return S
end

# E_y[ Σ_{k<y} 1/(r+k)² ] for y ~ NB(r, p = 1/(1+φ)), summed over ±14 standard deviations of
# the mean (plus 40 (1+φ) on the upper side for the geometric tail of a large φ). The pmf
# recursion starts at the lower end of that window, relative to its value there so nothing
# underflows, and the sum is renormalised by the window's own mass. Returns `nothing` when
# the window would be degenerate or longer than about 2e5 terms.
function _nb1_fisher_mu_window(μ, r, q)
    σ = sqrt(μ * (1 + μ / r))           # = sqrt(μ (1 + φ)); Inf or NaN for a degenerate trial point
    span = 28σ + 40 * (1 + μ / r)
    isfinite(span) || return nothing
    # Cost cap (about 2e5 terms). Past it a smooth pmf (r ≥ 100) is summed on a stride; a
    # degenerate or absurdly overdispersed point keeps the old path.
    if span > 2.0e5
        return r >= 100 && μ < 1.0e15 ? _nb1_fisher_mu_stride(μ, r, q, σ) : nothing
    end
    lo = max(0, floor(Int, μ - 14σ)); hi = ceil(Int, μ + 14σ + 40 * (1 + μ / r))   # + a heavy-tail margin
    P = 1.0                              # pmf relative to its value at `lo`; renormalised below
    S = _nb1_trigamma_rise(r, lo)
    tot = P; E = P * S
    for y in (lo + 1):hi
        S += inv(r + y - 1)^2
        P *= q * (y - 1 + r) / y
        tot += P; E += P * S
    end
    return E / tot
end

# The window expectation of `_nb1_fisher_mu_window` on every h-th count, h = σ/32, for a
# window past the 2e5-term cap. There the caller used to fall through to a path whose
# weight is too large by the factor (1 + φ)/φ (1.5 at μ = 1e8, φ = 2; 101 at μ = 1e9,
# φ = 0.01); the Newton steps of the mode search were that much too short, the search ran
# out of iterations, and the Laplace marginal was evaluated away from the mode
# (−390510.6 where the value is −2442.4, with no error). For r ≥ 100 the pmf and
# Σ_{k<y} 1/(r+k)² vary on the scale of σ, so the stride sum equals the full sum to
# rounding (its aliasing error is below (1 + 2500/r)^(−r)), with about 1000 terms
# whatever the mean. The pmf is taken relative to its value at the rounded mean m:
#   log P(m + d) − log P(m) = d·log q + [lnΓ(m+r+d) − lnΓ(m+r)] − [lnΓ(m+1+d) − lnΓ(m+1)],
# each bracket through the Stirling series with the −d terms cancelled by hand, so no
# two large values are subtracted. Counts below 16 are left out (no mass there when
# r ≥ 100 and the window is this long).
function _nb1_fisher_mu_stride(μ, r, q, σ)
    h = max(1, floor(Int, σ / 32))
    m = round(Int, μ)
    a1 = m + r; a2 = m + 1.0
    klo = floor(Int, min(14σ, m - 16.0) / h)
    khi = ceil(Int, (14σ + 40 * (1 + μ / r)) / h)
    tot = zero(float(r)); E = zero(float(r))
    for k in (-klo):khi
        d = float(k * h)
        b1 = a1 + d; b2 = a2 + d
        logP = d * log(q * b1 / b2) + (a1 - 0.5) * log1p(d / a1) - (a2 - 0.5) * log1p(d / a2) +
               _nb1_stirling_tail(b1) - _nb1_stirling_tail(a1) -
               _nb1_stirling_tail(b2) + _nb1_stirling_tail(a2)
        P = exp(logP)
        tot += P; E += P * _nb1_trigamma_rise(r, m + k * h)
    end
    return E / tot
end

# Stirling series of lnΓ(x) after its leading terms: 1/(12x) − 1/(360x³) + 1/(1260x⁵).
_nb1_stirling_tail(x) = (u = inv(x); u * (1 / 12 - u^2 * (1 / 360 - u^2 / 1260)))

# Expected Fisher information of NB1 w.r.t. the mean μ:
#   I_μ = (1/φ²)[ψ'(r) − E_y ψ'(y+r)],  r = μ/φ,  y ~ NB(r, p = 1/(1+φ)).
# No closed form ⇒ summed over the NB pmf via the stable recursion
#   P₀ = p^r,  P_y = P_{y−1}·(1−p)·(y−1+r)/y,   until the tail mass is negligible.
# Returns max(I_μ, 1e-12) so the working weight is strictly positive (SPD).
# ψ(y + r) − ψ(r) and ψ'(y + r) − ψ'(r) for an integer count y ≥ 0, summed over
# k = 0..y−1 (Σ 1/(r+k) and −Σ 1/(r+k)²). With r = μ/φ these must stay accurate
# toward the Poisson limit φ → 0, where r is huge and differencing digamma or trigamma
# cancels the result away: at φ = 1e-6 the old d logpdf / d log φ was 40 times too
# large, and by φ = 1e-10 it had the wrong size entirely (#615 NB1 follow-up). Above
# y = 10 000 the O(y) loop is replaced by closed forms. The plain differences are used
# only for r < 20, where y/r > 500 and nothing cancels. For r ≥ 20 they are the
# Stirling-series differences `_nb1_digamma_rise` / `_nb1_trigamma_rise`: with r = μ/φ
# far above y, `digamma(y + r) - digamma(r)` is about y/r while each digamma is about
# log r, so the plain difference kept only eps·log(r)·r/y relative accuracy. Measured
# at y = 20 200, μ = 2e4: the NB1 score was 0.35% off at φ = 1e-10 and 10% off at
# φ = 1e-12, and at y = μ = 3e4, φ = 1e-8 it was 2.6e-3 where the exact score is 5e-9.
function _nb1_rise_diffs(r, y::Integer)
    if y > 10_000
        r < 20 && return (digamma(y + r) - digamma(r), trigamma(y + r) - trigamma(r))
        return (_nb1_digamma_rise(r, y), -_nb1_trigamma_rise(r, y))
    end
    d1 = zero(float(r)); d2 = zero(float(r))
    @inbounds for k in 0:(y - 1)
        w = inv(r + k)
        d1 += w
        d2 -= w * w
    end
    return (d1, d2)
end

function _nb1_fisher_mu(μ::Real, φ::Real)
    # For tiny φ, NB1 is in the Poisson-limit regime, I_μ → 1/μ.
    if φ <= 1e-6
        return max(inv(μ * (1 + φ)), 1e-12)
    end
    # I_μ = (1/φ²) E[ψ'(r) − ψ'(y+r)] = (1/φ²) E[Σ_{k<y} 1/(r+k)²]: accumulate the sum
    # directly so no nearly equal trigamma terms are subtracted.
    r = μ / φ
    q = φ / (1 + φ)                      # 1 − p, the NB "failure" probability
    # P(y = 0) = p^r underflows to 0 once r·log(1+φ) > ~745 (μ of a few hundred and up); the
    # recursion below would then stay at 0, sum nothing, and fall through to the tail term,
    # a weight too large by the factor 1 + φ. Sum around the mean in that regime instead.
    if r * log1p(φ) > 600 || μ + 10 * sqrt(μ * (1 + φ)) > 9_000
        w = _nb1_fisher_mu_window(μ, r, q)
        w === nothing || return max(w / φ^2, 1e-12)
    end
    P = exp(-r * log1p(φ))               # P(y = 0) = p^r, without rounding p = 1/(1+φ)
    cum = P
    S = zero(float(r))                   # Σ_{k<y} 1/(r+k)², zero at y = 0
    E = zero(float(r))
    y = 0
    @inbounds while cum < 1 - 1e-12 && y < 10_000
        y += 1
        S += inv(r + y - 1)^2
        P *= q * (y - 1 + r) / y
        E += P * S
        cum += P
    end
    # Mass beyond the y cap (large μ): count it as the old formula did, ψ'(r) − 0 per
    # unit of mass, so that case is unchanged; without it the weight collapses there.
    y >= 10_000 && (E += (1 - cum) * trigamma(r))
    return max(E / φ^2, 1e-12)
end

_clamp_mu(::NB1, μ) = max(μ, 1e-12)
# Score wrt η: me·∂logf/∂μ,  ∂logf/∂μ = (1/φ)[ψ(y+r) − ψ(r) − log(1+φ)],  r = μ/φ.
_glm_score(f::NB1, μ, n, me, y) = me * (first(_nb1_rise_diffs(μ / f.φ, Int(y))) - log1p(f.φ)) / f.φ
# Expected-information working weight wrt η:  me²·I_μ.
_glm_weight(f::NB1, μ, n, me)   = me^2 * _nb1_fisher_mu(μ, f.φ)
# NB1(μ, φ) is NB2 with size r = μ/φ; `_nb2_logpdf_mean` stays accurate as r grows (φ → 0).
_glm_logpdf(f::NB1, μ, n, y)    = _nb2_logpdf_mean(μ, μ / f.φ, Int(y))

"""
    nb1_marginal_loglik_laplace(Y, Λ, β, φ; link=LogLink(), kwargs...) -> Float64

Total Laplace log-marginal over the `n` sites (columns) of a negative-binomial
type-1 (NB1) GLLVM with dispersion `φ` (linear variance `Var = μ(1+φ)`) — a thin
wrapper over the family-generic `marginal_loglik_laplace` with the `NB1(φ)` marker.
`Y` is the p×n integer count matrix; `Λ` p×K; `β` length-p. With `Λ = 0` this
reduces exactly to the independent NB1 log-likelihood; as `φ → 0` it tends to the
Poisson marginal.
"""
nb1_marginal_loglik_laplace(Y::AbstractMatrix, Λ::AbstractMatrix, β::AbstractVector,
        φ::Real; link::Link = LogLink(), kwargs...) =
    marginal_loglik_laplace(NB1(float(φ)), Y, ones(Int, size(Y)), Λ, β, link; kwargs...)

# ---------------------------------------------------------------------------
# Fit driver.
# ---------------------------------------------------------------------------

"""
    NB1Fit

Result of [`fit_nb1_gllvm`](@ref): intercepts `β` (length p), loadings `Λ` (p×K),
the estimated dispersion `φ` (linear variance `Var = μ(1+φ)`), the `link`, the
maximised Laplace `loglik`, the optimiser `converged` flag, and `iterations`.
`offset` is the p×n training offset the fit was made with (`nothing` when it had none);
[`predict`](@ref), [`getLV`](@ref) and `residuals` use it by default.
"""
struct NB1Fit
    β::Vector{Float64}
    Λ::Matrix{Float64}
    φ::Float64
    link::Link
    loglik::Float64
    converged::Bool
    iterations::Int
    hessian::Symbol   # the Laplace log-det curvature this fit's objective used
    offset::Union{Nothing,Matrix{Float64}}   # training offset (p×n); `nothing` = none
end

# Pre-offset compat tier (8 positional args): no stored training offset.
NB1Fit(β, Λ, φ, link, loglik, converged, iterations, hessian) =
    NB1Fit(β, Λ, φ, link, loglik, converged, iterations, hessian, nothing)

# Positional compatibility constructor (2026-08-28): every pre-existing
# construction site builds a default-curvature fit; the `hessian` field
# records the objective identity so `confint`/bootstrap can rebuild THE
# SAME objective instead of guessing (the audit's confint-consistency class).
NB1Fit(β, Λ, φ, link, loglik, converged, iterations) =
    NB1Fit(β, Λ, φ, link, loglik, converged, iterations, _default_hessian(NB1(1.0), link))

function Base.show(io::IO, f::NB1Fit)
    p, K = size(f.Λ)
    print(io, "NB1Fit(p=", p, ", K=", K, ", φ=", round(f.φ; sigdigits = 4),
          ", link=", nameof(typeof(f.link)),
          ", loglik=", round(f.loglik; sigdigits = 7),
          f.converged ? "" : ", NOT CONVERGED", ")")
end

# NB1/log Laplace log-det defaults to the OBSERVED conditional curvature
# (decision A, 2026-08-27 — campaign: estimator preference 90–100% med/strong;
# reported-loglik cost accepted). Delegates to the hand-derived grouped
# formula (the 2026-08-24 NB1 parity fix's weight). No analytic-gradient
# coupling: this fitter is finite-difference only.
_glm_obs_weight(f::NB1, μ, n, me, y, link::LogLink, η) =
    _nb1_grouped_laplace_weight(:observed, f, μ, me, y, link)
_default_hessian(::NB1, ::LogLink) = :observed

# Opt into the damped mode-search backtracking (2026-08-27 audit rider): the
# grouped solver's gate `any(_laplace_mode_should_backtrack, fams)` silently
# no-opped for NB1, leaving its grouped mode search undamped.
_laplace_mode_should_backtrack(::NB1) = true

"""
    fit_nb1_gllvm(Y; K, link=LogLink(), mask=nothing, offset=nothing, φ_init=nothing, …) -> NB1Fit

Fit a negative-binomial type-1 (NB1) GLLVM by L-BFGS over `[β; vec(Λ); log φ]` on
the Laplace marginal ([`nb1_marginal_loglik_laplace`](@ref)), jointly estimating
the linear-variance dispersion `φ` (`Var = μ(1+φ)`). `Y` is a p×n integer count
matrix (may contain `missing`); `K` the latent dimension. Finite-difference
gradient; warm start = empirical log-mean intercepts + an SVD loadings init + a
moderate `φ₀`.

Missing data: pass a `mask` (p×n Bool, `false` = unobserved) or `missing` entries in
`Y`; masked cells are dropped from the marginal and the warm start.

`hessian` selects the Laplace log-det curvature only (`:fisher` expected /
`:observed` joint — TMB's choice); the inner mode search is always
Fisher-scored. Default: NB1/log default `:observed`. Omitting it is exactly the pre-kwarg
behaviour.

`n_init` (default `1`, a single start; the call is then exactly the fit without the keyword)
fits from `n_init` starts and returns the one with the highest log-likelihood, preferring
converged fits, with the same seeding and selection as `n_init` in [`fit_nb_gllvm`](@ref)
(start 1 is the usual warm start or your `Λ_init`; starts `2:n_init` use seeded
lower-triangular `0.3 * randn` loadings). Fit time is roughly `n_init` times the
single-start time. A start that throws is skipped; if all of starts `2:n_init` fail, the first
fit is returned.
"""
function fit_nb1_gllvm(Y::AbstractMatrix; K::Integer, n_init::Integer = 1, kwargs...)
    n_init >= 1 || throw(ArgumentError("fit_nb1_gllvm: n_init must be at least 1; got $n_init"))
    return _best_of_starts(_fit_nb1_gllvm_start, Y, K, n_init, kwargs)
end

function _fit_nb1_gllvm_start(Y::AbstractMatrix; K::Integer,
        link::Link = LogLink(), mask = nothing, offset = nothing,
        hessian::Symbol = _default_hessian(NB1(1.0), link),
        β_init = nothing, Λ_init = nothing, φ_init = nothing,
        g_tol::Real = 1e-5, iterations::Integer = 500,
        newton_maxiter::Integer = 100, newton_tol::Real = 1e-9)
    Y = _ordinary_response(Y; caller = "fit_nb1_gllvm")
    _check_response_support(:count, Y, _resolve_obs_mask(mask, Y); caller = "fit_nb1_gllvm")
    _check_count_laplace_links(link, "fit_nb1_gllvm", "NB1";
        allow_identity = true, allow_inverse = true)
    p, n = size(Y)
    offset = _normalize_offset(offset, p, n; Y = Y, mask = mask,
                               caller = "fit_nb1_gllvm")
    rr = rr_theta_len(p, K)
    hessian in (:fisher, :observed) || throw(ArgumentError(
        "fit_nb1_gllvm: hessian must be :fisher or :observed; got :$hessian"))

    msk = _resolve_obs_mask(mask, Y)
    Yc = Integer.(_sanitize_unobserved(Y, msk, 0))

    Zemp = [linkfun(link, max(Yc[t, i] + 0.5, 1e-4)) for t in 1:p, i in 1:n]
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
                           guarded = _eta_cap_guarded(link), caller = "fit_nb1_gllvm")   # #874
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
    _check_dispersion_init(φ_init, "φ_init", "fit_nb1_gllvm")
    logφ0 = φ_init === nothing ? log(1.0) : log(float(φ_init))

    θ0 = vcat(β0, pack_lambda(Λ0), logφ0)
    function negll(θ)
        β = θ[1:p]
        Λ = unpack_lambda(θ[(p + 1):(p + rr)], p, K)
        φ = exp(θ[p + rr + 1])
        _eta_cap_guarded(link) && _eta_above_clamp(β, offset; mask = msk) && return 1e12   # #869: η-clamp plateau
        v = try
            -nb1_marginal_loglik_laplace(Yc, Λ, β, φ; link = link, mask = msk, offset = offset,
                                         hessian = hessian,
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
    φ̂ = exp(θ̂[p + rr + 1])
    # `Optim.converged` also fires on a zero-length step far from a stationary point; require
    # the gradient test too (#505, as in the grouped fitters).
    ll, conv, iters = _fit_verdict(Optim.minimum(res),
        Optim.converged(res) && _nb1_grouped_g_met(res, g_tol), Optim.iterations(res))
    conv = _eta_cap_verdict(conv, link, β̂, offset; mask = msk, caller = "fit_nb1_gllvm")
    return NB1Fit(β̂, Λ̂, φ̂, link, ll, conv, iters, hessian, _stored_offset(offset))
end
