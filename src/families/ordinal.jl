# Ordinal (ordered categorical, C levels) — proportional-odds cumulative-link
# GLLVM. y ∈ {1,…,C}; latent η = (Λ z)_t with z ~ N(0, I_K); common ordered
# cutpoints τ₁<…<τ_{C-1} (shared across species) absorb the category levels, so
# there is no separate species intercept. Cumulative model (McCullagh 1980),
# with link CDF F (F = logistic for logit, F = Φ for probit):
#   P(y ≤ c | z) = F(τ_c − η),
#   P(y = c | z) = F(τ_c − η) − F(τ_{c-1} − η),   τ₀ = −∞, τ_C = +∞.
# The link is selectable (`LogitLink()` default — gllvm-parity — or `ProbitLink()`);
# only the (F, f) pair changes, the score/weight/mode machinery is link-agnostic.
#
# The "mean" here is a vector of category probabilities, so this family does NOT
# use the scalar-μ generic Laplace core (families/laplace.jl). It carries its own
# per-site Fisher-scoring mode-finder, mirroring that core's normalisation —
# log p(y_s) ≈ ℓ(ẑ) − ½ẑ'ẑ − ½ logdet(Λ'WΛ + I). Per observation, ℓ(η) =
# log P(y=c|η) is the cumulative-link cell probability on the log scale
# (logit: log-logistic CDF / CDF-difference; probit: log Φ / log-Φ difference),
# floored at log(1e-300) — the same tail policy as gllvmTMB's obs loglik.
# score(η) = ∂ℓ/∂η and the weight are the first and negated second η-derivatives
# of that same kernel (so a rare category is not replaced by a flat log(1e-12)
# term whose score still divides by the floor). The weight is clamped at 0 so
# Λ'WΛ+I stays SPD. `_clamp_eta`/`_safe_solve` are reused from families/laplace.jl.

"""
    Ordinal

Family marker for the ordered-categorical (proportional-odds cumulative-logit)
GLLVM. `Distributions` has no ordinal type, so GLLVModels defines its own. Categories
are coded `1:C`; by default the number of levels `C` is inferred from the largest observed
code in each fitter (`maximum(Y)` among observed cells for shared cutpoints; per-trait
`C_t` from the largest observed level on trait `t` for the per-trait routes), and equals
`length(τ) + 1` in the marginal. If the top category of the study scale never appears
(e.g. a 1–5 Likert item with no `5`s), `C` is then set to the largest observed level, the
fit has one fewer cutpoint than the designed scale, and no warning is issued. The lower
cutpoints and the loadings keep their meaning; the fit only cannot give a probability
for the unseen top category. The keyword `C` of the fitters fixes the count instead. An empty category **below** the largest observed code is a
separate case: [`fit_ordinal_gllvm`](@ref) and [`fit_ordinal_gllvm_pertrait`](@ref) warn
about it, because the cutpoints around it are not identified.
"""
struct Ordinal end

default_link(::Ordinal) = LogitLink()

function _check_ordinal_link(link::Link)
    link isa Union{LogitLink, ProbitLink} || throw(ArgumentError(
        "ordinal fitters support only LogitLink or ProbitLink; got $(typeof(link))"))
    return nothing
end

# Observed ordinal levels must be integers in 1:C (#730): the fitters and marginals index
# count vectors and cutpoints by level inside `@inbounds` loops. `C` is the stated
# category count (`length(τ) + 1` in the marginals) or `nothing` where the fitter infers
# it from the data, so only the lower bound can fail there. Masked cells (`obs` false)
# are not checked; categories with no observations are left as they are.
function _check_ordinal_levels(Y::AbstractMatrix, obs; caller::AbstractString = "ordinal",
        C = nothing)
    obs === nothing || size(obs) == size(Y) || throw(DimensionMismatch(
        "$caller: mask is $(size(obs)); Y is $(size(Y)). `mask` must have the shape of Y " *
        "(traits × units, true = observed)."))
    for i in eachindex(Y)
        (obs === nothing || obs[i]) || continue
        y = Y[i]
        ismissing(y) && continue
        Ci = C === nothing ? nothing : (C isa Integer ? C : C[CartesianIndices(Y)[i][1]])
        (y isa Real && isfinite(y) && y == round(y) && y >= 1 && (Ci === nothing || y <= Ci)) ||
            throw(ArgumentError(
                "$caller: Y[$(join(Tuple(CartesianIndices(Y)[i]), ", "))] = $y is not a valid ordinal " *
                "level; observed codes must be integers in 1..$(Ci === nothing ? "C" : Ci) " *
                "(coded from 1, not 0-based)." *
                ". Fix the data, or mark unobserved cells `mask = false`."))
    end
    return nothing
end

# Category count given by the caller (`C` keyword). `nothing` keeps the count inferred from
# the observed cells (`Cobs`). A given count must be at least the largest observed code
# (per trait for the per-trait fitters); a larger count adds categories nobody chose.
function _ordinal_resolve_C(C, Cobs::Integer, caller::AbstractString)
    C === nothing && return Cobs
    C isa Integer || throw(ArgumentError(
        "$caller: `C` must be an integer category count or `nothing`; got $(repr(C))"))
    C >= Cobs || throw(ArgumentError(
        "$caller: `C` = $C is below the largest observed code $Cobs; `C` must be at " *
        "least the largest observed category."))
    return Int(C)
end
function _ordinal_resolve_C(C, Cobs::AbstractVector{<:Integer}, caller::AbstractString)
    C === nothing && return Cobs
    p = length(Cobs)
    Cv = if C isa Integer
        fill(Int(C), p)
    elseif C isa AbstractVector{<:Integer}
        length(C) == p || throw(DimensionMismatch(
            "$caller: `C` has length $(length(C)); it must be one integer or a vector of " *
            "length $p (one category count per trait)."))
        Int.(C)
    else
        throw(ArgumentError(
            "$caller: `C` must be an integer, a length-$p integer vector, or `nothing`; " *
            "got $(repr(C))"))
    end
    for t in 1:p
        Cv[t] >= Cobs[t] || throw(ArgumentError(
            "$caller: `C[$t]` = $(Cv[t]) is below the largest observed code $(Cobs[t]) " *
            "on trait $t; `C` must be at least the largest observed category."))
    end
    return Cv
end

# Float-valued ordinal codes (what `readdlm` or a CSV reader returns). Integer-valued floats
# (3.0) are accepted and passed on as `Int`; a non-integer or non-finite observed cell is an
# `ArgumentError` naming the first such cell. An integer-valued code outside `1:C` (0.0, -1.0)
# is left to `_check_ordinal_levels`, which gives its own out-of-range error (#1191).
function _ordinal_float_to_int(Y::AbstractMatrix{<:AbstractFloat}, mask; caller::AbstractString)
    mask === nothing || size(mask) == size(Y) || throw(DimensionMismatch(
        "$caller: mask is $(size(mask)); Y is $(size(Y))"))
    bad = 0
    first_bad = (0, 0)
    for i in axes(Y, 2), t in axes(Y, 1)
        (mask === nothing || mask[t, i]) || continue
        y = Y[t, i]
        if !(isfinite(y) && y == round(y) && abs(y) < 1e15)
            bad += 1
            bad == 1 && (first_bad = (t, i))
        end
    end
    if bad > 0
        t, i = first_bad
        throw(ArgumentError("$caller: Y[$t, $i] = $(Y[t, i]) is not an integer ordinal level " *
            "($bad observed cell(s) in total). Ordinal codes must be integers coded from 1; " *
            "integer-valued floats such as 3.0 are accepted. Fix the data, or mark unobserved " *
            "cells `mask = false`; NaN and Inf are not valid responses."))
    end
    return Int[(mask === nothing || mask[t, i]) ? Int(Y[t, i]) : 1
               for t in axes(Y, 1), i in axes(Y, 2)]
end

# Twin of gllvmTMB's fit-time warning (gllvmTMB #1397, R/fit-multi.R). A category between 1 and
# the largest observed code that has no observed cell leaves the cutpoint(s) around it
# unidentified: the optimiser sends them to a boundary (and, for a trait with one observed
# level, the intercept with them) while the gradient test still passes, so the fit came back
# with `converged = true` and no message. Warn, naming the empty codes. Cells the mask marks
# unobserved do not count. `C` is the largest observed code, one per trait or one shared, in
# which case the response is read as a whole. The fitters pass it also when the user fixed a
# larger count with their `C` keyword: an unobserved TOP category is then intended, and the
# advice to merge it would undo the request (#1648). Each distinct message is
# shown once per session. The bootstrap refits of the interval adapters (src/confint_family.jl)
# pass `_warn_empty_categories = false`: a resampled response can lose a rare category that
# the user's data has.
function _warn_ordinal_empty_categories(Y::AbstractMatrix, obs, C::AbstractVector{<:Integer},
                                        caller::AbstractString)
    for t in eachindex(C)
        seen = falses(C[t])
        for i in axes(Y, 2)
            obs[t, i] && (seen[Int(Y[t, i])] = true)
        end
        all(seen) || _ordinal_empty_warning(caller, "trait $t has", findall(!, seen), C[t])
    end
    return nothing
end

function _warn_ordinal_empty_categories(Y::AbstractMatrix, obs, C::Integer, caller::AbstractString)
    seen = falses(C)
    for i in eachindex(Y)
        obs[i] && (seen[Int(Y[i])] = true)
    end
    all(seen) || _ordinal_empty_warning(caller, "the response has", findall(!, seen), C)
    return nothing
end

function _ordinal_empty_warning(caller::AbstractString, who::AbstractString, empty, C::Integer)
    cats = length(empty) == 1 ? "category $(empty[1])" : "categories $(join(empty, ", "))"
    msg = "$caller: $who no observations in $cats of 1..$C. The cutpoint(s) around an empty " *
          "category are not identified; the fit can end at a boundary cutpoint and still report " *
          "converged = true. Merge the empty category into a neighbour and recode to " *
          "consecutive integers."
    @warn msg maxlog = 1 _id = Symbol(:ordinal_empty_categories_, hash(msg))
    return nothing
end

function _check_ordinal_trait_observed(obs::AbstractMatrix{Bool}, caller::AbstractString)
    p = size(obs, 1)
    @inbounds for t in 1:p
        any(@view obs[t, :]) || throw(ArgumentError(
            "$caller: trait $t has no observed responses; drop it from `Y` or mark at " *
            "least one cell observed."))
    end
    return nothing
end

"""
    OrdinalLogit

Family marker returned by [`ordinal_logit`](@ref). A distinct type from
[`Ordinal`](@ref) — not merely `Ordinal()` under another name — so that the
link stays pinned to `LogitLink()` regardless of what `Ordinal()`'s own
default link happens to be, and so `fit_gllvm(Y; family = ordinal_logit(),
link = ProbitLink())` is refused rather than silently fitting a probit model
under the logit name. The underlying fit (`fit_ordinal_gllvm_pertrait` /
`fit_ordinal_gllvm_pertrait_cov`) and its result type
([`OrdinalPerTraitFit`](@ref) / `OrdinalPerTraitCovFit`) are exactly the
same as `Ordinal()`'s with `link = LogitLink()`; post-fit, `confint`,
`simulate`, `predict`, and the R bridge all dispatch on that shared result
type, not on this marker, so this type has no other dispatch surface to
maintain beyond [`fit_gllvm`](@ref) / [`gllvm`](@ref) itself.
"""
struct OrdinalLogit end

default_link(::OrdinalLogit) = LogitLink()

# Both the bare `fit_gllvm` entry point and the `@formula` front door
# (`src/formula.jl`) reach this: reject any explicitly supplied non-logit
# `link` up front rather than silently overriding it, since the whole point
# of a distinct marker is that `ordinal_logit()` never quietly becomes a
# probit fit.
function _check_ordinal_logit_link(kwargs)
    haskey(kwargs, :link) && !(kwargs[:link] isa LogitLink) && throw(ArgumentError(
        "ordinal_logit() only supports LogitLink(); got $(typeof(kwargs[:link])). " *
        "Use Ordinal() with link = ProbitLink() for the probit link."))
    return nothing
end

"""
    ordinal_logit(; link::Link = LogitLink())

The Julia twin of `gllvmTMB`'s `ordinal_logit()` response family (`family_id
20`, gllvmTMB ≥ 0.7.1): a cumulative-**logit** threshold model for K ≥ 3
ordered categories, with a per-trait intercept and per-trait cutpoints
(``\\tau_1 = 0`` fixed, ``K_t - 2`` free log-spaced cutpoints). It fits
exactly the same model as [`Ordinal`](@ref) with `link = LogitLink()` — via
[`fit_ordinal_gllvm_pertrait`](@ref) / [`fit_ordinal_gllvm_pertrait_cov`](@ref)
— but returns the distinct [`OrdinalLogit`](@ref) marker, which pins the
link: `fit_gllvm(Y; family = ordinal_logit(), link = ProbitLink())` throws
`ArgumentError` rather than silently fitting a probit model under the logit
name. As in `gllvmTMB`, `link` supports only the logit link and exists for
API symmetry with the family constructor shape; pass anything else and this
throws, naming [`Ordinal`](@ref) with `ProbitLink()` as the alternative —
exactly as R's `ordinal_logit(link = "probit")` names `ordinal_probit()`.

The shared-cutpoint, no-intercept [`fit_ordinal_gllvm`](@ref) route (the
`Ordinal()` marker's other, non-default fitter) has no `gllvmTMB` twin.

# Examples
```julia
fit = fit_gllvm(Y; family = ordinal_logit(), K = 1)
```
"""
function ordinal_logit(; link::Link = LogitLink())
    link isa LogitLink || throw(ArgumentError(
        "ordinal_logit supports only LogitLink(); got $(typeof(link)). " *
        "Use Ordinal() with link = ProbitLink() for the probit link."))
    return OrdinalLogit()
end

# Link CDF F. Probability-scale callers (predict, simulate) still use this.
# The likelihood, score, and curvature do not: they go through `_ord_logprob`.
# Logit (default) keeps the logistic CDF; probit uses the standard-Normal CDF.
# η is clamped by the callers (parity of the mode-finder).
_ord_F(x, ::LogitLink) = inv(one(x) + exp(-_clamp_eta(x)))            # logistic CDF (η-clamped)
_ord_F(x, ::ProbitLink) = cdf(Normal(), _clamp_eta(x))               # Φ (η-clamped for parity)
# Logit default: preserve the original argument-less call sites.
_ord_F(x) = _ord_F(x, LogitLink())

# P(y = c) at linear predictor η with ordered cutpoints τ (length C−1).
@inline function _ord_prob(c::Integer, η, τ::AbstractVector, link::Link = LogitLink())
    C = length(τ) + 1
    Fhi = c == C ? one(η) : _ord_F(τ[c] - η, link)
    Flo = c == 1 ? zero(η) : _ord_F(τ[c - 1] - η, link)
    return Fhi - Flo
end

# gllvmTMB obs-loglik underflow guard: log(1e-300). Below it the contribution
# is the constant `log_tiny`, so its η-derivative is 0 (CppAD CondExpLt).
const _ORD_LOG_TINY = -690.7755278982137

# log(exp(a) + exp(b)). TMB `logspace_add`: the branch on the values is
# continuous, and at a tie both formulas share the derivative of
# log(exp(a)+exp(b)). `max`/`abs` do not — ForwardDiff's subgradient there
# is wrong (a half-probability logit score came out as -1.5 instead of -0.5),
# which sent the Laplace step uphill and stalled the mode search.
@inline function _ord_logaddexp(a, b)
    return a < b ? b + log1p(exp(a - b)) : a + log1p(exp(b - a))
end

# log(1 - exp(log_p)) for log_p <= 0. Input ceiling and series/direct split
# match gllvmTMB `gll_log1mexp` (drmTMB `drm_log1mexp`).
@inline function _ord_log1mexp(log_p)
    ceil_a = oftype(log_p, -1.2e-16)
    ac = log_p > ceil_a ? ceil_a : log_p
    u = -ac
    if u < oftype(u, 1e-6)
        series_arg = u - u * u / oftype(u, 2) + u * u * u / oftype(u, 6)
        return log(series_arg)
    else
        return log(one(ac) - exp(ac))
    end
end

# log F(x) for the logistic CDF. gllvmTMB `gll_log_inv_logit`.
@inline _ord_log_inv_logit(x) = -_ord_logaddexp(zero(x), -x)

# log(F(upper) - F(lower)) for upper > lower. gllvmTMB `gll_log_inv_logit_diff`.
@inline function _ord_log_inv_logit_diff(upper, lower)
    return upper + _ord_log1mexp(lower - upper) -
           _ord_logaddexp(zero(upper), upper) -
           _ord_logaddexp(zero(lower), lower)
end

# log Φ(x). Direct log(Φ) for x >= -20; Mills-ratio expansion below that
# (Abramowitz & Stegun 26.2.12), matching gllvmTMB `gll_log_pnorm`.
@inline function _ord_log_pnorm(x)
    cut = oftype(x, -20)
    if x < cut
        inv2 = inv(x * x)
        series = one(x) - inv2 * (one(x) - oftype(x, 3) * inv2 *
                  (one(x) - oftype(x, 5) * inv2 *
                  (one(x) - oftype(x, 7) * inv2)))
        return -oftype(x, 0.5) * x * x - log(-x) -
               oftype(x, 0.5) * log(oftype(x, 2) * oftype(x, π)) + log(series)
    else
        return log(cdf(Normal(), x))
    end
end

# log(Φ(a) - Φ(b)) for a > b, stable in both tails. gllvmTMB `gll_log_pnorm_diff`.
@inline function _ord_log_pnorm_diff(a, b)
    la = _ord_log_pnorm(a)
    lb = _ord_log_pnorm(b)
    lna = _ord_log_pnorm(-a)
    lnb = _ord_log_pnorm(-b)
    left = la + _ord_log1mexp(lb - la)
    right = lnb + _ord_log1mexp(lna - lnb)
    return (a + b) <= zero(a) ? left : right
end

# log P(y = c | η). Bottom / top / middle branches match gllvmTMB fid 14 and 20.
function _ord_logprob_link(c::Integer, η, τ::AbstractVector, ::LogitLink)
    C = length(τ) + 1
    if c <= 1
        return _ord_log_inv_logit(τ[c] - η)
    elseif c >= C
        return _ord_log_inv_logit(η - τ[c - 1])
    else
        return _ord_log_inv_logit_diff(τ[c] - η, τ[c - 1] - η)
    end
end

function _ord_logprob_link(c::Integer, η, τ::AbstractVector, ::ProbitLink)
    C = length(τ) + 1
    if c <= 1
        return _ord_log_pnorm(τ[c] - η)
    elseif c >= C
        return _ord_log_pnorm(η - τ[c - 1])
    else
        return _ord_log_pnorm_diff(τ[c] - η, τ[c - 1] - η)
    end
end

function _ord_logprob(c::Integer, η, τ::AbstractVector, link::Link = LogitLink())
    # Unsaturated probit cells use the direct difference of CDFs; the log-scale form is for
    # the tails, where that difference loses its digits.
    if link isa ProbitLink
        P = _ord_prob(c, η, τ, link)
        P >= 1e-12 && return log(P)
    end
    logp = _ord_logprob_link(c, η, τ, link)
    tiny = oftype(logp, _ORD_LOG_TINY)
    return logp < tiny ? tiny : logp
end

# Score ∂ℓ/∂η and observed curvature −∂²ℓ/∂η² of `_ord_logprob` (the floored
# log-scale kernel). Differentiating that kernel, rather than (f_lo - f_hi) /
# max(P, 1e-12), keeps the Laplace score equal to the derivative of the
# objective in the tails. Weight clamped at 0 so Λ'WΛ + I stays SPD.
function _ord_score_weight(c::Integer, η, τ::AbstractVector, link::Link = LogitLink())
    f = let c = c, τ = τ, link = link
        x -> _ord_logprob(c, x, τ, link)
    end
    g = x -> ForwardDiff.derivative(f, x)
    score = g(η)
    W = -ForwardDiff.derivative(g, η)
    return score, max(W, zero(W))
end

# Penalised site log-posterior ℓ(z) − ‖z‖²/2 of the shared-cutpoint model, used by the
# damped mode search below (the per-trait twin is `_ordinal_site_logpost_pertrait`).
function _ordinal_site_logpost(y, Λ, τ, link, z, mask, offset)
    η = offset === nothing ? _clamp_eta.(Λ * z) : _clamp_eta.(Λ * z .+ offset)
    ℓ = 0.0
    @inbounds for t in eachindex(η)
        (mask !== nothing && !mask[t]) && continue
        ℓ += _ord_logprob(Int(y[t]), η[t], τ, link)
    end
    return ℓ - 0.5 * dot(z, z)
end

# Per-site Laplace mode ẑ (Newton on the observed curvature); η = Λ z (no intercept).
# The step is halved until the penalised site log-posterior does not decrease, as in
# `_ordinal_laplace_mode_pertrait` (#574): the undamped loop overshot at moderate
# loadings, oscillated to `maxiter` and returned a point that is not a mode (7 of 400
# random logit sites at loading scale 3, |∂q/∂z| up to 15.6), which the marginal then
# used as the Laplace centre. A full step that already improves is taken unchanged. Sites
# the old loop solved give the same z up to about 6e-7 with the logit link and 8e-6 with
# the probit link (most are identical): a last tiny step can be refused when its gain is
# below the rounding error of the log-posterior. If no halved step improves, the last
# accepted z is kept. A cell with a tiny probability needs no exception: the log-posterior
# and its score come from the same log-scale kernel (`_ord_logprob`), so a step towards the
# mode shows as a gain there too.
function _ordinal_laplace_mode(y::AbstractVector, Λ::AbstractMatrix, τ::AbstractVector,
        link::Link = LogitLink(); mask = nothing, offset = nothing,
        maxiter::Integer = 100, tol::Real = 1e-9)
    p, K = size(Λ)
    z = zeros(K)
    s = Vector{Float64}(undef, p)
    W = Vector{Float64}(undef, p)
    for _ in 1:maxiter
        η = offset === nothing ? _clamp_eta.(Λ * z) : _clamp_eta.(Λ * z .+ offset)
        @inbounds for t in 1:p
            if mask !== nothing && !mask[t]
                s[t] = 0.0; W[t] = 0.0          # masked (missing) ⇒ no contribution
            else
                st, wt = _ord_score_weight(Int(y[t]), η[t], τ, link)
                s[t] = st; W[t] = wt
            end
        end
        A = Symmetric(Λ' * (W .* Λ) + I)
        Δ = _safe_solve(A, Λ' * s .- z)
        (Δ === nothing || !all(isfinite, Δ)) && break
        q0 = _ordinal_site_logpost(y, Λ, τ, link, z, mask, offset)
        α = 1.0
        znew = z .+ Δ
        accepted = false
        for _ in 1:30
            q1 = _ordinal_site_logpost(y, Λ, τ, link, znew, mask, offset)
            if isfinite(q1) && q1 >= q0 - 1e-12
                accepted = true
                break
            end
            α /= 2
            znew = z .+ α .* Δ
        end
        accepted || break
        z = znew
        maximum(abs, α .* Δ) < tol && break
    end
    return z
end

"""
    ordinal_loglik_site(y, Λ, τ; maxiter=100, tol=1e-9) -> Float64

Laplace log-marginal for one site of a cumulative-logit ordinal GLLVM:
`ℓ(ẑ) − ½ẑ'ẑ − ½logdet(Λ'WΛ + I)`. `y` length-p ordinal responses (`1:C`),
`Λ` p×K, `τ` the `C−1` ordered cutpoints.
"""
function ordinal_loglik_site(y::AbstractVector, Λ::AbstractMatrix, τ::AbstractVector,
        link::Link = LogitLink(); mask = nothing, offset = nothing,
        maxiter::Integer = 100, tol::Real = 1e-9)
    p = size(Λ, 1)
    z = _ordinal_laplace_mode(y, Λ, τ, link;
                              mask = mask, offset = offset,
                              maxiter = maxiter, tol = tol)
    η = offset === nothing ? _clamp_eta.(Λ * z) : _clamp_eta.(Λ * z .+ offset)
    W = Vector{Float64}(undef, p)
    ℓ = 0.0
    @inbounds for t in 1:p
        if mask !== nothing && !mask[t]
            W[t] = 0.0                          # masked ⇒ dropped from logdet, no logpdf
        else
            ℓ += _ord_logprob(Int(y[t]), η[t], τ, link)
            _, wt = _ord_score_weight(Int(y[t]), η[t], τ, link)
            W[t] = wt
        end
    end
    A = Symmetric(Λ' * (W .* Λ) + I)
    return ℓ - 0.5 * dot(z, z) - 0.5 * _laplace_logdet(A)
end

"""
    ordinal_marginal_loglik_laplace(Y, Λ, τ; link=LogitLink(), kwargs...) -> Float64

Total Laplace log-marginal over the `n` sites (columns) of a proportional-odds
cumulative ordinal GLLVM. `Y` is the p×n matrix of ordinal responses coded
`1:C`; `Λ` p×K; `τ` the `C−1` ordered cutpoints (shared across species). `link`
selects the cumulative-link CDF `F` (`LogitLink()` default, `ProbitLink()`). With
`Λ = 0` (η ≡ 0) the latent variable drops out and this reduces to the exact
independent cumulative-link log-likelihood `Σ log(F(τ_c) − F(τ_{c−1}))`.
"""
function ordinal_marginal_loglik_laplace(Y::AbstractMatrix, Λ::AbstractMatrix,
        τ::AbstractVector; link::Link = LogitLink(), mask = nothing,
        offset = nothing, _ordered_cutpoints::Bool = true, kwargs...)
    # The site loop below runs under `@inbounds` and takes its trait count from `Λ`, so
    # every shape is checked here: fewer `Λ` rows than `Y` rows dropped the extra traits
    # with no message, and more rows, or an `offset` with fewer columns, read past the
    # end of an array.
    p, n = size(Y)
    size(Λ, 1) == p || throw(DimensionMismatch(
        "ordinal_marginal_loglik_laplace: Λ has $(size(Λ, 1)) rows; Y has $p (traits × units)"))
    offset === nothing || size(offset) == (p, n) || throw(DimensionMismatch(
        "ordinal_marginal_loglik_laplace: offset is $(size(offset)); Y is ($p, $n)"))
    # The interval code passes `_ordered_cutpoints = false`: its finite-difference steps can
    # move one cutpoint past a neighbour when an empty category puts the two almost together.
    # A category no cell holds adds nothing to the sum, so the value there is still smooth.
    (!any(isnan, τ) && (!_ordered_cutpoints || issorted(τ))) || throw(ArgumentError(
        "ordinal_marginal_loglik_laplace: the cutpoints τ must be non-decreasing and not NaN; got $τ"))
    _check_ordinal_levels(Y, mask; caller = "ordinal_marginal_loglik_laplace",
                          C = length(τ) + 1)
    acc = 0.0
    @inbounds for s in axes(Y, 2)
        mcol = mask === nothing ? nothing : view(mask, :, s)
        ocol = offset === nothing ? nothing : view(offset, :, s)
        acc += ordinal_loglik_site(view(Y, :, s), Λ, τ, link;
                                   mask = mcol, offset = ocol, kwargs...)
    end
    return acc
end

# Per-trait cutpoint variant. Native gllvmTMB estimates cutpoints separately for
# each ordinal response; the shared-cutpoint fitter above is kept for Julia-side
# experiments and backward compatibility.
@inline function _trait_cutpoints(τ::AbstractMatrix, C::AbstractVector{<:Integer}, t::Integer)
    return view(τ, t, 1:(C[t] - 1))
end

# Per-site mode ẑ with per-trait cutpoints. If no halved step improves the site
# log-posterior, the last accepted z is kept (#1750). `failed[]` is then set to `true`, unless
# the refused step was so small that z is the mode up to rounding.
function _ordinal_laplace_mode_pertrait(y::AbstractVector, Λ::AbstractMatrix,
        β::AbstractVector, τ::AbstractMatrix, C::AbstractVector{<:Integer},
        link::Link = LogitLink();
        mask = nothing, offset = nothing, maxiter::Integer = 100, tol::Real = 1e-9,
        failed::Base.RefValue{Bool} = Ref(false))
    p, K = size(Λ)
    length(β) == p || throw(ArgumentError("ordinal intercept length must equal p"))
    z = zeros(K)
    s = Vector{Float64}(undef, p)
    W = Vector{Float64}(undef, p)
    for _ in 1:maxiter
        η = offset === nothing ? _clamp_eta.(β .+ Λ * z) :
            _clamp_eta.(β .+ offset .+ Λ * z)
        @inbounds for t in 1:p
            if mask !== nothing && !mask[t]
                s[t] = 0.0
                W[t] = 0.0
            else
                τt = _trait_cutpoints(τ, C, t)
                st, wt = _ord_score_weight(Int(y[t]), η[t], τt, link)
                s[t] = st
                W[t] = wt
            end
        end
        A = Symmetric(Λ' * (W .* Λ) + I)
        Δ = _safe_solve(A, Λ' * s .- z)
        (Δ === nothing || !all(isfinite, Δ)) && break
        # #574: undamped Newton can overshoot and land in a different, far worse
        # site mode, making the marginal jump by tens of logLik units under a 1e-5
        # parameter change (a cliff that stalls L-BFGS with converged = true).
        # Halve the step until the penalised site log-posterior does not decrease.
        # A full step that already improves it is taken unchanged.
        q0 = _ordinal_site_logpost_pertrait(y, Λ, β, τ, C, link, z, mask, offset)
        α = 1.0
        znew = z .+ Δ
        accepted = false
        for _ in 1:30
            q1 = _ordinal_site_logpost_pertrait(y, Λ, β, τ, C, link, znew, mask, offset)
            accepted = isfinite(q1) && q1 >= q0 - 1e-12
            accepted && break
            α /= 2
            znew = z .+ α .* Δ
        end
        if !accepted
            failed[] = maximum(abs, Δ) > 1e-6 * (1 + maximum(abs, z))
            break
        end
        z = znew
        maximum(abs, α .* Δ) < tol && break
    end
    return z
end

# Sites at which the mode search failed at the fitted values. The Laplace log-likelihood is then
# not taken at a mode there, so the fit is not reported as converged (#1750).
function _ordinal_mode_verdict(conv::Bool, caller::AbstractString, Y, Λ, β, τ, C, link;
        mask = nothing, offset = nothing, maxiter::Integer = 100, tol::Real = 1e-9)
    conv || return conv
    n_failed = count(axes(Y, 2)) do s
        failed = Ref(false)
        _ordinal_laplace_mode_pertrait(view(Y, :, s), Λ, β, τ, C, link;
            mask = mask === nothing ? nothing : view(mask, :, s),
            offset = offset === nothing ? nothing : view(offset, :, s),
            maxiter = maxiter, tol = tol, failed = failed)
        failed[]
    end
    n_failed == 0 && return conv
    @warn string(caller, ": the search for the latent scores failed at ", n_failed, " of ",
        size(Y, 2), " sites, so the log-likelihood is not reliable there. The estimates are ",
        "kept and the fit is reported as not converged. Very large loadings are the usual ",
        "cause.")
    return false
end

# Penalised site log-posterior ℓ(z) − ‖z‖²/2 used by the damped mode search (#574).
function _ordinal_site_logpost_pertrait(y, Λ, β, τ, C, link, z, mask, offset)
    η = offset === nothing ? _clamp_eta.(β .+ Λ * z) :
        _clamp_eta.(β .+ offset .+ Λ * z)
    ℓ = 0.0
    @inbounds for t in eachindex(η)
        (mask !== nothing && !mask[t]) && continue
        ℓ += _ord_logprob(Int(y[t]), η[t], _trait_cutpoints(τ, C, t), link)
    end
    return ℓ - 0.5 * dot(z, z)
end

function ordinal_loglik_site_pertrait(y::AbstractVector, Λ::AbstractMatrix,
        β::AbstractVector, τ::AbstractMatrix, C::AbstractVector{<:Integer},
        link::Link = LogitLink();
        mask = nothing, offset = nothing, maxiter::Integer = 100, tol::Real = 1e-9)
    p = size(Λ, 1)
    z = _ordinal_laplace_mode_pertrait(y, Λ, β, τ, C, link;
                                       mask = mask, offset = offset,
                                       maxiter = maxiter, tol = tol)
    η = offset === nothing ? _clamp_eta.(β .+ Λ * z) :
        _clamp_eta.(β .+ offset .+ Λ * z)
    W = Vector{Float64}(undef, p)
    ℓ = 0.0
    @inbounds for t in 1:p
        if mask !== nothing && !mask[t]
            W[t] = 0.0
        else
            τt = _trait_cutpoints(τ, C, t)
            c = Int(y[t])
            1 <= c <= C[t] || throw(ArgumentError(
                "ordinal response category $c is outside 1:$(C[t]) for trait $t"))
            ℓ += _ord_logprob(c, η[t], τt, link)
            _, wt = _ord_score_weight(c, η[t], τt, link)
            W[t] = wt
        end
    end
    A = Symmetric(Λ' * (W .* Λ) + I)
    return ℓ - 0.5 * dot(z, z) - 0.5 * _laplace_logdet(A)
end

function ordinal_marginal_loglik_laplace_pertrait(Y::AbstractMatrix,
        Λ::AbstractMatrix, β::AbstractVector, τ::AbstractMatrix,
        C::AbstractVector{<:Integer};
        link::Link = LogitLink(), mask = nothing, offset = nothing,
        _ordered_cutpoints::Bool = true, kwargs...)
    # Shapes are checked here because the site loop runs under `@inbounds` and takes its
    # trait count from `Λ` (see `ordinal_marginal_loglik_laplace`). A trait's `C[t] − 1`
    # cutpoints must lie in the stored columns of `τ` and exclude its `NaN` padding.
    p, n = size(Y)
    who = "ordinal_marginal_loglik_laplace_pertrait"
    size(Λ, 1) == p || throw(DimensionMismatch(
        "$who: Λ has $(size(Λ, 1)) rows; Y has $p (traits × units)"))
    length(β) == p || throw(DimensionMismatch("$who: β has length $(length(β)); Y has $p traits"))
    length(C) == p || throw(DimensionMismatch("$who: C has length $(length(C)); Y has $p traits"))
    size(τ, 1) == p || throw(DimensionMismatch("$who: τ has $(size(τ, 1)) rows; Y has $p traits"))
    offset === nothing || size(offset) == (p, n) || throw(DimensionMismatch(
        "$who: offset is $(size(offset)); Y is ($p, $n)"))
    for t in 1:p
        1 <= C[t] <= size(τ, 2) + 1 || throw(ArgumentError(
            "$who: trait $t has C = $(C[t]) categories but τ stores $(size(τ, 2)) cutpoint column(s)"))
        τt = view(τ, t, 1:(C[t] - 1))
        (!any(isnan, τt) && (!_ordered_cutpoints || issorted(τt))) || throw(ArgumentError(
            "$who: the $(C[t] - 1) cutpoint(s) of trait $t must be non-decreasing and not NaN; got $(collect(τt))"))
    end
    _check_ordinal_levels(Y, mask; caller = who, C = C)
    acc = 0.0
    @inbounds for s in axes(Y, 2)
        mcol = mask === nothing ? nothing : view(mask, :, s)
        ocol = offset === nothing ? nothing : view(offset, :, s)
        acc += ordinal_loglik_site_pertrait(view(Y, :, s), Λ, β, τ, C, link;
                                            mask = mcol, offset = ocol, kwargs...)
    end
    return acc
end

ordinal_marginal_loglik_laplace_pertrait(Y::AbstractMatrix, Λ::AbstractMatrix,
        τ::AbstractMatrix, C::AbstractVector{<:Integer}; kwargs...) =
    ordinal_marginal_loglik_laplace_pertrait(Y, Λ, zeros(eltype(Λ), size(Λ, 1)),
                                             τ, C; kwargs...)

# ---------------------------------------------------------------------------
# Fit driver (Ordinal family slice 2).
# ---------------------------------------------------------------------------

"""
    OrdinalFit

Result of [`fit_ordinal_gllvm`](@ref): loadings `Λ` (p×K), the `C−1` ordered
cutpoints `τ`, the number of categories `C`, the `link`, the maximised Laplace
`loglik`, the optimiser `converged` flag, and `iterations`. Fits using `X_lv`
also retain `alpha_lv`, the raw latent-axis coefficients for the
predictor-informed score mean. There is no species intercept; the common
cutpoints carry the category levels.

`gradient_norm` is the largest absolute gradient of the optimiser's objective at the
returned estimate: near 0 at an optimum, `Inf` when the search failed, `NaN` when not
recorded. It is for information and does not enter `converged`.
"""
struct OrdinalFit
    Λ::Matrix{Float64}
    τ::Vector{Float64}
    C::Int
    link::Link
    loglik::Float64
    converged::Bool
    iterations::Int
    alpha_lv::Union{Nothing, Matrix{Float64}}
    theta_packed::Vector{Float64}
    gradient_norm::Float64   # max |gradient| of the optimiser objective at the optimum; `NaN` = not recorded
end

# Pre-gradient_norm compat tier (9 positional args): `gradient_norm` defaults to `NaN`.
OrdinalFit(Λ::Matrix{Float64}, τ::Vector{Float64}, C::Int, link::Link,
           loglik::Float64, converged::Bool, iterations::Int,
           alpha_lv::Union{Nothing, Matrix{Float64}}, theta_packed::Vector{Float64}) =
    OrdinalFit(Λ, τ, C, link, loglik, converged, iterations, alpha_lv, theta_packed, NaN)
OrdinalFit(Λ::Matrix{Float64}, τ::Vector{Float64}, C::Int, link::Link,
           loglik::Float64, converged::Bool, iterations::Int) =
    OrdinalFit(Λ, τ, C, link, loglik, converged, iterations, nothing, Float64[])

"""
    OrdinalPerTraitFit

Ordinal GLLVM fit with trait-specific ordered cutpoints. `τ` is a
`p × max(C_t - 1)` matrix padded with `NaN` after each trait's last cutpoint, and
`C` is the per-trait category count. This is the native `gllvmTMB` parity shape
used by the R bridge; [`OrdinalFit`](@ref) remains the shared-cutpoint shape.
`gradient_norm` is described at [`OrdinalFit`](@ref).
"""
struct OrdinalPerTraitFit
    Λ::Matrix{Float64}
    β::Vector{Float64}
    τ::Matrix{Float64}
    C::Vector{Int}
    link::Link
    loglik::Float64
    converged::Bool
    iterations::Int
    gradient_norm::Float64   # max |gradient| of the optimiser objective at the optimum; `NaN` = not recorded
end
# Before `gradient_norm` (8 positional arguments): not recorded.
OrdinalPerTraitFit(Λ, β, τ, C, link, loglik, converged, iterations) =
    OrdinalPerTraitFit(Λ, β, τ, C, link, loglik, converged, iterations, NaN)

function Base.show(io::IO, f::OrdinalFit)
    p, K = size(f.Λ)
    print(io, "OrdinalFit(p=", p, ", K=", K, ", C=", f.C,
          ", link=", nameof(typeof(f.link)),
          f.alpha_lv === nothing ? "" : ", X_lv=true",
          ", loglik=", round(f.loglik; sigdigits = 7),
          f.converged ? "" : ", NOT CONVERGED", ")")
end

# Ordered cutpoints from unconstrained ψ: τ₁ = ψ₁, τ_c = τ_{c-1} + exp(ψ_c).
function _unpack_cutpoints(ψ::AbstractVector)
    m = length(ψ)
    τ = Vector{float(eltype(ψ))}(undef, m)
    τ[1] = ψ[1]
    @inbounds for c in 2:m
        τ[c] = τ[c - 1] + exp(ψ[c])
    end
    return τ
end

function _unpack_cutpoints_pertrait(ψ::AbstractVector, C::AbstractVector{<:Integer})
    p = length(C)
    Cmax = maximum(C)
    τ = fill(NaN, p, Cmax - 1)
    pos = 1
    @inbounds for t in 1:p
        m = C[t] - 1
        τ[t, 1] = 0.0
        for c in 2:m
            τ[t, c] = τ[t, c - 1] + exp(ψ[pos])
            pos += 1
        end
    end
    return τ
end

_ord_quantile(p, ::LogitLink) = log(p / (1 - p))
_ord_quantile(p, ::ProbitLink) = quantile(Normal(), p)

function _pack_initial_ordinal_pertrait(Y::AbstractMatrix, obs::AbstractMatrix,
                                        C::AbstractVector{<:Integer}, link::Link)
    p = size(Y, 1)
    β0 = zeros(Float64, p)
    pieces = Vector{Float64}[]
    @inbounds for t in 1:p
        counts = zeros(Int, C[t])
        for i in axes(Y, 2)
            obs[t, i] && (counts[Int(Y[t, i])] += 1)
        end
        total = sum(counts)
        total > 0 || throw(ArgumentError("ordinal response trait $t has no observed cells"))
        cum = cumsum(counts ./ total)
        τ0 = [_ord_quantile(clamp(cum[c], 1e-3, 1 - 1e-3), link)
              for c in 1:(C[t] - 1)]
        β0[t] = -τ0[1]
        ψ0 = Float64[]
        for c in 2:(C[t] - 1)
            push!(ψ0, log(max(τ0[c] - τ0[c - 1], 1e-3)))
        end
        push!(pieces, ψ0)
    end
    return β0, reduce(vcat, pieces; init = Float64[])
end

"""
    ordinal_lv_nll_packed(params, Y, p, K, link, C; X_lv, q_lv, kwargs...) -> Real

Negative Laplace log-likelihood for the predictor-informed latent-score ordinal
model. Parameter layout:

- first `q_lv * K` entries = `alpha_lv`, reshaped as `q_lv × K`;
- next entries = packed reduced-rank loadings `Λ`;
- final `C - 1` entries = unconstrained shared cutpoint increments.

The conditional latent variable is the zero-mean innovation. The predictor mean
enters the ordinal Laplace core as the parameter-dependent link-scale offset
`Λ * alpha_lv' * X_lv[s, :]`.
"""
function ordinal_lv_nll_packed(params::AbstractVector, Y::AbstractMatrix,
        p::Integer, K::Integer, link::Link, C::Integer;
        X_lv::AbstractMatrix, q_lv::Integer,
        mask = nothing, maxiter::Integer = 100, tol::Real = 1e-9)
    size(Y, 1) == p ||
        throw(ArgumentError("Y first dim ($(size(Y, 1))) must equal p ($p)"))
    n = size(Y, 2)
    size(X_lv, 1) == n ||
        throw(ArgumentError("X_lv first dim ($(size(X_lv, 1))) must equal n_sites ($n)"))
    size(X_lv, 2) == q_lv ||
        throw(ArgumentError("X_lv second dim ($(size(X_lv, 2))) must equal q_lv ($q_lv)"))
    q_lv > 0 || throw(ArgumentError("q_lv must be positive"))

    rr = rr_theta_len(p, K)
    n_expected = q_lv * K + rr + C - 1
    length(params) == n_expected || throw(ArgumentError(
        "params length ($(length(params))) must equal $n_expected " *
        "(alpha_lv=$(q_lv * K) + rr=$rr + cutpoints=$(C - 1))"))

    cursor = 0
    alpha_vec = @view params[(cursor + 1):(cursor + q_lv * K)]
    alpha_lv = reshape(alpha_vec, q_lv, K)
    cursor += q_lv * K
    θ_rr = @view params[(cursor + 1):(cursor + rr)]
    Λ = unpack_lambda(θ_rr, p, K)
    cursor += rr
    τ = _unpack_cutpoints(@view params[(cursor + 1):(cursor + C - 1)])

    lv_offset = _lv_mean_eta(Λ, X_lv, alpha_lv)
    return -ordinal_marginal_loglik_laplace(Y, Λ, τ;
                                            link = link, mask = mask,
                                            offset = lv_offset,
                                            maxiter = maxiter, tol = tol)
end

"""
    fit_ordinal_gllvm(Y; K, link=LogitLink(), X_lv=nothing, alpha_lv_init=nothing, C=nothing, …) -> OrdinalFit

Fit a proportional-odds cumulative ordinal GLLVM by L-BFGS over
`[vec(Λ); ψ]`, where the `C−1` ordered cutpoints are the unconstrained increments
`τ₁ = ψ₁, τ_c = τ_{c-1} + exp(ψ_c)` (so ordering holds for free) and the marginal
is [`ordinal_marginal_loglik_laplace`](@ref). `link` selects the cumulative-link
CDF (`LogitLink()` default, `ProbitLink()`). `Y` is a p×n matrix of ordinal
responses coded `1:C`. By default `C` is the largest observed level among observed cells
(respecting `mask`; `maximum(Y)` for a fully observed matrix). If the highest category
on the study scale is never observed, `C` then shrinks to that maximum with no warning:
the lower cutpoints and `Λ` keep their meaning, and the fit only cannot give a
probability for the unseen top category. The keyword `C` (an integer, at least the
largest observed code, else `ArgumentError`) fixes the count instead, so a top category
that nobody chose still gets a cutpoint (same cutpoints as a fit on data that include
it). A category with no observation is weakly identified: an unobserved top category has
its cutpoint estimated at the boundary of the search, and the fit may then fail to
converge (check `converged`). An empty category below the largest observed code gives a
warning, whatever `C` is. `converged` is checked by the finite-difference gradient and
Hessian of the Laplace objective, and is `false` for a runaway (Heywood) loading. A fit
with an unobserved category or coinciding cutpoints keeps the optimiser's verdict; see
[`convergence_status`](@ref). With `X_lv`, the fitted latent-score
mean is `X_lv * alpha_lv`, `alpha_lv_init` can seed that q×K coefficient matrix,
and [`extract_lv_effects`](@ref) / [`confint_lv_effects`](@ref) target the
rotation-stable `B_lv = Λ * alpha_lv'` product. The optimiser works on columns of `X_lv`
divided by their root mean square, so `converged` does not depend on a covariate's units;
`alpha_lv` and `theta_packed` are returned in the units of `X_lv`. Finite-difference gradient; warm
start = empirical cumulative-proportion cutpoints + a normal-scores SVD loadings
init. Unsupported links throw `ArgumentError` before response access. `Y` may also be a
`Union{Missing, Float64}` matrix: the mask is derived from `missing`, and whole-valued floats
(3.0) are converted to `Int`; a non-whole or non-finite observed cell is an `ArgumentError`.
`mask` goes through the shared `_resolve_obs_mask`, as in the other families.

A `Y` with an abstract element type (`Matrix{Any}`, `Matrix{Real}`) that holds real numbers is narrowed to its concrete type first; a cell that is not a number (a `String`, `nothing`, `missing`) is an `ArgumentError` naming the cell.

`n_init` (default `1`, a single start; the call is then exactly the fit without the keyword)
fits from `n_init` starts and returns the one with the highest log-likelihood, preferring
converged fits, with the same seeding and selection as `n_init` in [`fit_nb_gllvm`](@ref)
(start 1 is the usual warm start or your `Λ_init`; starts `2:n_init` use seeded
lower-triangular `0.3 * randn` loadings). Fit time is roughly `n_init` times the
single-start time. A start that throws is skipped; if all of starts `2:n_init` fail, the first
fit is returned.
"""
function fit_ordinal_gllvm(Y::AbstractMatrix{<:Integer}; K::Integer, n_init::Integer = 1, kwargs...)
    n_init >= 1 || throw(ArgumentError("fit_ordinal_gllvm: n_init must be at least 1; got $n_init"))
    return _best_of_starts(_fit_ordinal_gllvm_start, Y, K, n_init, kwargs)
end

function _fit_ordinal_gllvm_start(Y::AbstractMatrix{<:Integer}; K::Integer,
        link::Link = LogitLink(), Λ_init = nothing, mask = nothing,
        X_lv::Union{Nothing, AbstractMatrix} = nothing,
        alpha_lv_init = nothing, C::Union{Nothing, Integer} = nothing,
        g_tol::Real = 1e-5, iterations::Integer = 500,
        newton_maxiter::Integer = 100, newton_tol::Real = 1e-9,
        _warn_empty_categories::Bool = true)
    Y = _ordinary_response(Y; caller = "fit_ordinal_gllvm")
    _check_ordinal_link(link)
    mask = _resolve_obs_mask(mask, Y)   # shared resolver, as the other families
    p, n = size(Y)
    obs = mask === nothing ? trues(p, n) : mask
    _check_ordinal_trait_observed(obs, "fit_ordinal_gllvm")
    _check_ordinal_levels(Y, obs; caller = "fit_ordinal_gllvm")
    # Category count and warm starts use OBSERVED cells only, so a masked cell's
    # (arbitrary) value never leaks into the fit.
    Cobs = 0
    @inbounds for i in eachindex(Y)
        obs[i] && (Cobs = max(Cobs, Int(Y[i])))
    end
    C = _ordinal_resolve_C(C, Cobs, "fit_ordinal_gllvm")
    C ≥ 2 || throw(ArgumentError("ordinal response needs ≥ 2 observed categories; got $C"))
    _warn_empty_categories && _warn_ordinal_empty_categories(Y, obs, Cobs, "fit_ordinal_gllvm")
    rr = rr_theta_len(p, K)
    q_lv = 0
    X_lv_fit = nothing
    if X_lv !== nothing
        K > 0 || throw(ArgumentError("X_lv requires a positive latent dimension K"))
        size(X_lv, 1) == n ||
            throw(ArgumentError("X_lv first dim ($(size(X_lv, 1))) must equal n_sites ($n)"))
        q_lv = size(X_lv, 2)
        q_lv > 0 || throw(ArgumentError("X_lv must have at least one predictor column"))
        _check_finite_covariates(X_lv, "fit_ordinal_gllvm"; unit = :site, name = "X_lv")
        X_lv_fit = Matrix{Float64}(X_lv)
        # Optimise and judge `converged` on columns of unit root mean square, so that the
        # verdict does not depend on a covariate's units (#1290). The columns are not
        # centred: with shared cutpoints the fit depends on the covariate's origin.
        x_scale = map(eachcol(X_lv_fit)) do x
            r = norm(x) / sqrt(n)
            r > 0 ? r : 1.0
        end
        X_lv_fit ./= x_scale'
        if alpha_lv_init !== nothing
            size(alpha_lv_init, 1) == q_lv ||
                throw(ArgumentError(
                    "alpha_lv_init first dim ($(size(alpha_lv_init, 1))) must equal size(X_lv, 2) ($q_lv)"))
            size(alpha_lv_init, 2) == K ||
                throw(ArgumentError(
                    "alpha_lv_init second dim ($(size(alpha_lv_init, 2))) must equal K ($K)"))
        end
    elseif alpha_lv_init !== nothing
        throw(ArgumentError("alpha_lv_init requires X_lv"))
    end
    # Sanitise masked cells to a valid category for the warm starts only.
    Ys = mask === nothing ? Y : [obs[t, i] ? Int(Y[t, i]) : 1 for t in 1:p, i in 1:n]

    # Loadings warm start: SVD of a row-centred normal-scores latent proxy.
    Zproxy = [quantile(Normal(), clamp((Ys[t, i] - 0.5) / C, 1e-3, 1 - 1e-3))
              for t in 1:p, i in 1:n]
    Λ0 = if Λ_init === nothing
        Zc = Zproxy .- (sum(Zproxy; dims = 2) ./ n)
        F = svd(Zc); kk = min(K, length(F.S))
        L = zeros(p, K)
        @inbounds for j in 1:kk
            L[:, j] = F.U[:, j] .* (F.S[j] / sqrt(n))
        end
        L
    else
        collect(float.(Λ_init))
    end
    Zc = Zproxy .- (sum(Zproxy; dims = 2) ./ n)
    alpha0 = if X_lv_fit === nothing
        nothing
    elseif alpha_lv_init === nothing
        F = svd(Zc)
        kk = min(K, length(F.S))
        scores0 = zeros(Float64, n, K)
        @inbounds for j in 1:kk
            scores0[:, j] = sqrt(n) .* F.V[:, j]
        end
        X_lv_fit \ scores0
    else
        Matrix{Float64}(alpha_lv_init) .* x_scale
    end

    # Cutpoint warm start: τ_c = logit(empirical P(y ≤ c)); to ψ increments.
    counts = zeros(Int, C)
    @inbounds for i in eachindex(Ys)
        obs[i] && (counts[Int(Ys[i])] += 1)
    end
    cum = cumsum(counts ./ sum(counts))
    τ0 = [log(clamp(cum[c], 1e-3, 1 - 1e-3) / (1 - clamp(cum[c], 1e-3, 1 - 1e-3)))
          for c in 1:(C - 1)]
    ψ0 = similar(τ0)
    ψ0[1] = τ0[1]
    @inbounds for c in 2:(C - 1)
        ψ0[c] = log(max(τ0[c] - τ0[c - 1], 1e-3))
    end

    θ0 = vcat(pack_lambda(Λ0), ψ0)
    function negll(θ)
        Λ = unpack_lambda(θ[1:rr], p, K)
        τ = _unpack_cutpoints(θ[(rr + 1):(rr + C - 1)])
        v = try
            -ordinal_marginal_loglik_laplace(Y, Λ, τ; link = link, mask = mask,
                                             maxiter = newton_maxiter, tol = newton_tol)
        catch e
            e isa InterruptException && rethrow()
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    ls = Optim.LBFGS(linesearch = Optim.LineSearches.BackTracking(order = 3))
    opts = Optim.Options(g_tol = g_tol, iterations = iterations)
    res = if X_lv_fit !== nothing
        θ0_lv = vcat(vec(alpha0), pack_lambda(Λ0), ψ0)
        negll_lv = θ -> begin
            v = try
                ordinal_lv_nll_packed(θ, Y, p, K, link, C;
                                      X_lv = X_lv_fit, q_lv = q_lv,
                                      mask = mask, maxiter = newton_maxiter,
                                      tol = newton_tol)
            catch e
                e isa InterruptException && rethrow()
                return 1e12
            end
            return isfinite(v) ? v : 1e12
        end
        Optim.optimize(negll_lv, θ0_lv, ls, opts; autodiff = :finite)
    else
        Optim.optimize(negll, θ0, ls, opts; autodiff = :finite)
    end
    θ̂ = Optim.minimizer(res)
    if X_lv_fit !== nothing
        cursor = 0
        # `alpha_lv` and `theta_packed` are returned in the units of `X_lv`.
        alpha_hat = reshape(collect(θ̂[(cursor + 1):(cursor + q_lv * K)]), q_lv, K) ./ x_scale
        cursor += q_lv * K
        Λ̂ = unpack_lambda(@view(θ̂[(cursor + 1):(cursor + rr)]), p, K)
        cursor += rr
        τ̂ = _unpack_cutpoints(@view(θ̂[(cursor + 1):(cursor + C - 1)]))
        _warn_runaway_loadings(Λ̂, "Ordinal")
        return OrdinalFit(Λ̂, τ̂, C, link,
                          _ordinal_shared_verdict(res, negll_lv, g_tol, Λ̂, τ̂, Y, C, mask)...,
                          alpha_hat, vcat(vec(alpha_hat), θ̂[(q_lv * K + 1):end]),
                          _fit_gradient_norm(res))
    else
        Λ̂ = unpack_lambda(θ̂[1:rr], p, K)
        τ̂ = _unpack_cutpoints(θ̂[(rr + 1):(rr + C - 1)])
        _warn_runaway_loadings(Λ̂, "Ordinal")
        return OrdinalFit(Λ̂, τ̂, C, link,
                          _ordinal_shared_verdict(res, negll, g_tol, Λ̂, τ̂, Y, C, mask)...,
                          nothing, Float64[], _fit_gradient_norm(res))
    end
end

# Shared-cutpoint, per-trait-covariate and phylo X_lv ordinal routes follow the
# interior-optimum rule (#1290): finite-difference gradient and Hessian of the
# Laplace objective, with bound and Heywood fits kept off `converged`.
# ForwardDiff through the ordinal Laplace code returns a zero gradient and a
# zero Hessian, so the verdict uses the finite-difference helpers directly.
function _ordinal_unobserved_category_params(Y::AbstractMatrix, C::Integer, mask)
    p, n = size(Y)
    obs = mask === nothing ? trues(p, n) : mask
    seen = falses(C)
    @inbounds for i in 1:n, t in 1:p
        obs[t, i] || continue
        yi = Int(Y[t, i])
        1 <= yi <= C && (seen[yi] = true)
    end
    return ["category[$c]:unobserved" for c in 1:C if !seen[c]]
end

function _ordinal_unobserved_category_params(Y::AbstractMatrix, C::AbstractVector{<:Integer}, mask)
    p, n = size(Y)
    obs = mask === nothing ? trues(p, n) : mask
    params = String[]
    @inbounds for t in 1:p
        seen = falses(C[t])
        for i in 1:n
            obs[t, i] || continue
            yi = Int(Y[t, i])
            1 <= yi <= C[t] && (seen[yi] = true)
        end
        for c in 1:C[t]
            seen[c] || push!(params, "category[$t,$c]:unobserved")
        end
    end
    return params
end

# The same cutpoint bound as `boundary_params` (#1833), as names.
_ordinal_cutpoint_boundary_params(τ) = String[b.name for b in _ordinal_boundary_params(τ)]

function _ordinal_boundary_params(Λ::AbstractMatrix, τ, Y::AbstractMatrix, C, mask;
        sigma2_phy = nothing)
    params = String[]
    for t in _binomial_runaway_loadings(Λ)
        push!(params, "loading[$t]:heywood")
    end
    append!(params, _ordinal_cutpoint_boundary_params(τ))
    append!(params, _ordinal_unobserved_category_params(Y, C, mask))
    # A variance that is small but not zero depends on the units of the tree's branch lengths;
    # the phylo route judges it against tree height (`_phylo_variance_at_zero`).
    if sigma2_phy !== nothing && !isfinite(sigma2_phy)
        push!(params, "sigma2_phy:boundary")
    end
    return params
end

_ordinal_fd_diagnostics(res, objective, g_tol::Real; boundary_params = String[]) =
    _ordinal_fd_diagnostics_at(Optim.minimizer(res), Optim.converged(res), objective, g_tol;
        boundary_params = boundary_params)

# The same check at a given point, for a route whose search does not return an `Optim` result.
function _ordinal_fd_diagnostics_at(θ̂::AbstractVector, optimizer_finished::Bool, objective,
        g_tol::Real; boundary_params = String[], hessian_step::Float64 = 1e-4)
    nll = try
        objective(θ̂)
    catch e
        e isa InterruptException && rethrow()
        Inf
    end
    failed = !(nll isa Real) || _nll_failed(nll)
    ll = failed ? -Inf : -Float64(nll)
    gradient = failed ? fill(NaN, length(θ̂)) : _fit_fd_gradient(objective, θ̂)
    hessian = failed ? fill(NaN, length(θ̂), length(θ̂)) : _fit_fd_hessian(objective, θ̂; step = hessian_step)
    tol = Float64(g_tol)
    isfinite(tol) && tol > 0 || (tol = 1e-5)
    return _fit_convergence(optimizer_finished = optimizer_finished,
        objective = ll, logLik = ll, gradient = gradient, hessian = hessian,
        boundary_params = boundary_params, boundary_check_available = true,
        relative_gradient_tol = tol)
end

# `flag` is the optimiser verdict of the route. A runaway loading is never an interior
# optimum. Cutpoints at a bound keep `flag`, so that `convergence_status` names the fit
# `:boundary` and its Wald intervals stay available (#1833). Every other fit is judged by
# the finite-difference gradient and Hessian.
function _ordinal_interior_verdict(res, flag::Bool, objective, g_tol, Λ, τ, Y, C, mask)
    ll, conv, iters = _fit_verdict(Optim.minimum(res), flag, Optim.iterations(res))
    isempty(_binomial_runaway_loadings(Λ)) || return ll, false, iters
    isempty(_ordinal_cutpoint_boundary_params(τ)) &&
        isempty(_ordinal_unobserved_category_params(Y, C, mask)) || return ll, conv, iters
    diagnostics = _ordinal_fd_diagnostics(res, objective, g_tol)
    return ll, diagnostics.status === :converged && isfinite(ll), iters
end

_ordinal_shared_verdict(res, objective, g_tol, Λ, τ, Y, C, mask) =
    _ordinal_interior_verdict(res, Optim.converged(res) && _nb1_grouped_g_met(res, g_tol),
        objective, g_tol, Λ, τ, Y, C, mask)

"""
    fit_ordinal_gllvm_pertrait(Y; K, link=LogitLink(), C=nothing, …) -> OrdinalPerTraitFit

Fit a cumulative ordinal GLLVM with one ordered cutpoint vector per trait. The
cutpoint contribution to the degrees of freedom is `sum(C_t - 1)`, matching the
native `gllvmTMB` ordinal bridge target. By default each `C_t` is the largest observed
code on trait `t`. If the top level of the study scale is absent for that trait, `C_t` is
then smaller than intended with no warning: the trait's lower cutpoints and its loadings
keep their meaning, and the fit only cannot give a probability for the unseen top
category. The keyword `C` (one integer, or a length-`p` vector of per-trait counts; each
at least the largest observed code on that trait, else `ArgumentError`) fixes the counts
instead, so a rare top category absent from the data still gets cutpoints;
`confint(...; method = :bootstrap)` passes the fit's own `C` to every replicate for this
reason. A category with no observation is weakly identified: an unobserved top category
has its cutpoint estimated at the boundary of the search, and the fit may then fail to
converge (check `converged`). An empty category below the largest observed code of a
trait gives a warning, whatever `C` is. Only `LogitLink()` and `ProbitLink()`
are supported; other links throw `ArgumentError` before response access. The shared-cutpoint
[`fit_ordinal_gllvm`](@ref) is preserved for experiments and old tests. `Y` may also be a `Union{Missing, Float64}` matrix (mask from `missing`; whole-valued floats
are converted to `Int`; a non-whole or non-finite observed cell is an `ArgumentError`).

A `Y` with an abstract element type (`Matrix{Any}`, `Matrix{Real}`) that holds real numbers is narrowed to its concrete type first; a cell that is not a number (a `String`, `nothing`, `missing`) is an `ArgumentError` naming the cell.

`n_init` (default `1`, a single start; the call is then exactly the fit without the keyword)
fits from `n_init` starts and returns the one with the highest log-likelihood, preferring
converged fits, with the same seeding and selection as `n_init` in [`fit_nb_gllvm`](@ref)
(start 1 is the usual warm start or your `Λ_init`; starts `2:n_init` use seeded
lower-triangular `0.3 * randn` loadings). Fit time is roughly `n_init` times the
single-start time. A start that throws is skipped; if all of starts `2:n_init` fail, the first
fit is returned.
"""
function fit_ordinal_gllvm_pertrait(Y::AbstractMatrix{<:Integer}; K::Integer, n_init::Integer = 1, kwargs...)
    n_init >= 1 || throw(ArgumentError("fit_ordinal_gllvm_pertrait: n_init must be at least 1; got $n_init"))
    return _best_of_starts(_fit_ordinal_gllvm_pertrait_start, Y, K, n_init, kwargs)
end

function _fit_ordinal_gllvm_pertrait_start(Y::AbstractMatrix{<:Integer}; K::Integer,
        link::Link = LogitLink(), Λ_init = nothing, mask = nothing,
        C::Union{Nothing, Integer, AbstractVector{<:Integer}} = nothing,
        g_tol::Real = 1e-5, iterations::Integer = 500,
        newton_maxiter::Integer = 100, newton_tol::Real = 1e-9,
        _warn_empty_categories::Bool = true)
    _check_ordinal_link(link)
    mask = _resolve_obs_mask(mask, Y)   # shared resolver, as the other families
    p, n = size(Y)
    obs = mask === nothing ? trues(p, n) : mask
    _check_ordinal_trait_observed(obs, "fit_ordinal_gllvm_pertrait")
    _check_ordinal_levels(Y, obs; caller = "fit_ordinal_gllvm_pertrait")
    Cobs = zeros(Int, p)
    @inbounds for t in 1:p, i in 1:n
        obs[t, i] && (Cobs[t] = max(Cobs[t], Int(Y[t, i])))
    end
    C = _ordinal_resolve_C(C, Cobs, "fit_ordinal_gllvm_pertrait")
    all(>=(2), C) || throw(ArgumentError(
        "ordinal response needs >= 2 observed categories for every trait; got $C"))
    _warn_empty_categories &&
        _warn_ordinal_empty_categories(Y, obs, Cobs, "fit_ordinal_gllvm_pertrait")
    rr = rr_theta_len(p, K)
    Ys = mask === nothing ? Y : [obs[t, i] ? Int(Y[t, i]) : 1 for t in 1:p, i in 1:n]

    Zproxy = [quantile(Normal(), clamp((Ys[t, i] - 0.5) / C[t], 1e-3, 1 - 1e-3))
              for t in 1:p, i in 1:n]
    Λ0 = if Λ_init === nothing
        Zc = Zproxy .- (sum(Zproxy; dims = 2) ./ n)
        F = svd(Zc); kk = min(K, length(F.S))
        L = zeros(p, K)
        @inbounds for j in 1:kk
            L[:, j] = F.U[:, j] .* (F.S[j] / sqrt(n))
        end
        L
    else
        collect(float.(Λ_init))
    end

    β0, ψ0 = _pack_initial_ordinal_pertrait(Ys, obs, C, link)
    θ0 = vcat(β0, pack_lambda(Λ0), ψ0)
    ncut = sum(C .- 2)
    function negll(θ)
        β = @view θ[1:p]
        Λ = unpack_lambda(@view(θ[(p + 1):(p + rr)]), p, K)
        τ = _unpack_cutpoints_pertrait(@view(θ[(p + rr + 1):(p + rr + ncut)]), C)
        v = try
            -ordinal_marginal_loglik_laplace_pertrait(Y, Λ, β, τ, C;
                link = link, mask = mask, maxiter = newton_maxiter, tol = newton_tol)
        catch e
            e isa InterruptException && rethrow()
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    ls = Optim.LBFGS(linesearch = Optim.LineSearches.BackTracking(order = 3))
    res = Optim.optimize(negll, θ0, ls, Optim.Options(g_tol = g_tol, iterations = iterations);
                         autodiff = :finite)
    θ̂ = Optim.minimizer(res)
    β̂ = collect(@view θ̂[1:p])
    Λ̂ = unpack_lambda(@view(θ̂[(p + 1):(p + rr)]), p, K)
    τ̂ = _unpack_cutpoints_pertrait(@view(θ̂[(p + rr + 1):(p + rr + ncut)]), C)
    _warn_runaway_loadings(Λ̂, "Ordinal")
    # `Optim.converged` also fires on a zero-length step far from a stationary point;
    # require the gradient test too, as scalar NB1 does (#505, `_nb1_grouped_g_met`).
    # `gradient_norm` is recorded beside that verdict and does not enter it (refs #1050).
    ll, conv, iters = _fit_verdict(Optim.minimum(res),
        Optim.converged(res) && _nb1_grouped_g_met(res, g_tol), Optim.iterations(res))
    conv = _ordinal_mode_verdict(conv, "fit_ordinal_gllvm_pertrait", Y, Λ̂, β̂, τ̂, C, link;
                                 mask = mask, maxiter = newton_maxiter, tol = newton_tol)
    return OrdinalPerTraitFit(Λ̂, β̂, τ̂, C, link, ll, conv, iters, _fit_gradient_norm(res))
end

"""
    OrdinalPerTraitCovFit

Result of [`fit_ordinal_gllvm_pertrait_cov`](@ref): per-trait intercepts `β`,
shared covariate coefficients `γ` (with `γ_fixed` zero mask), loadings `Λ`,
per-trait ordered cutpoints `τ` (`p × max(C_t−1)`, τ₁=0 fixed), per-trait
category counts `C`, `link`, maximised Laplace `loglik`, `converged`, and
`iterations`. Linear predictor `η = β + Xγ + Λz` with twin cutpoint packing
(τ₁=0 / K−2 free log-spacings). Shared-cutpoint [`OrdinalFit`](@ref) remains
the Julia-side comparator and is **not** the public X default. `gradient_norm` is described at
[`OrdinalFit`](@ref); here it refers to the centred and scaled covariates the optimiser
works on.
"""
struct OrdinalPerTraitCovFit
    β::Vector{Float64}
    γ::Vector{Float64}
    γ_fixed::Vector{Bool}
    Λ::Matrix{Float64}
    τ::Matrix{Float64}
    C::Vector{Int}
    link::Link
    loglik::Float64
    converged::Bool
    iterations::Int
    gradient_norm::Float64   # max |gradient| of the optimiser objective at the optimum; `NaN` = not recorded
    coefficient_names::Vector{String}   # names from `gllvm(@formula...)`; empty otherwise (#1189)
    species_names::Vector{String}       # species labels of a long-table formula fit; empty otherwise
end
# Compat tiers. Positional order: ..., iterations, gradient_norm, coefficient_names, species_names.
OrdinalPerTraitCovFit(β, γ, γ_fixed, Λ, τ, C, link, loglik, converged, iterations) =
    OrdinalPerTraitCovFit(β, γ, γ_fixed, Λ, τ, C, link, loglik, converged, iterations, NaN, String[], String[])
OrdinalPerTraitCovFit(β, γ, γ_fixed, Λ, τ, C, link, loglik, converged, iterations, gradient_norm::Real) =
    OrdinalPerTraitCovFit(β, γ, γ_fixed, Λ, τ, C, link, loglik, converged, iterations, gradient_norm, String[], String[])

function Base.show(io::IO, f::OrdinalPerTraitCovFit)
    p, K = size(f.Λ); q = length(f.γ)
    print(io, "OrdinalPerTraitCovFit(p=", p, ", q=", q, ", K=", K,
          ", C=", f.C, ", link=", nameof(typeof(f.link)),
          ", loglik=", round(f.loglik; sigdigits = 7),
          f.converged ? "" : ", NOT CONVERGED", ")")
end

"""
    fit_ordinal_gllvm_pertrait_cov(Y; X, K, link=LogitLink(), mask=nothing,
                                   γ_fixed=nothing, C=nothing, …) -> OrdinalPerTraitCovFit

Fit a cumulative ordinal GLLVM with **per-trait cutpoints** (τ₁=0 fixed; K−2
free log-spacings per trait) and **shared site covariates** `X` (`p×n×q`).
Working vector `[β; γ_free; pack(Λ); ψ]` with ψ the unconstrained per-trait
log-spacings; offset `O = Xγ` enters the per-trait Laplace marginal as
`η = β + O + Λz`. Public / bridge / `@formula` default under X for Ordinal
(twin API B; decision 2026-08-03). Keep shared-cutpoint
[`fit_ordinal_gllvm`](@ref) as an explicit comparator — do not route public X
through shared cutpoints. The keyword `C` (one integer or a length-`p` vector; default
`nothing` = largest observed code per trait, with no warning when the top category of the
study scale is never observed) fixes the category counts exactly as in
[`fit_ordinal_gllvm_pertrait`](@ref), which also describes what an unobserved category
means for the fit. This fitter does not warn about an empty lower category either.
Only `LogitLink()` and `ProbitLink()` are supported;
other links throw `ArgumentError` before response access. `Y` may also be a
`Union{Missing, Float64}` matrix (mask from `missing`; whole-valued floats are converted to
`Int`; a non-whole or non-finite observed cell is an `ArgumentError`).
`converged` is checked by the finite-difference gradient and Hessian of the Laplace
objective, and is `false` for a runaway (Heywood) loading. A fit with an unobserved
category or coinciding cutpoints keeps the optimiser's verdict; see
[`convergence_status`](@ref).

The optimiser works on a centred and scaled copy of `X` and the estimates are
transformed back, so the fit does not depend on the units or origin of a covariate;
`β` and `γ` are reported for `X` as supplied.

A `Y` with an abstract element type (`Matrix{Any}`, `Matrix{Real}`) that holds real numbers is narrowed to its concrete type first; a cell that is not a number (a `String`, `nothing`, `missing`) is an `ArgumentError` naming the cell.
"""
function fit_ordinal_gllvm_pertrait_cov(Y::AbstractMatrix{<:Integer};
        X::AbstractArray{<:Real, 3}, K::Integer,
        link::Link = LogitLink(), Λ_init = nothing, mask = nothing,
        γ_fixed = nothing,
        C::Union{Nothing, Integer, AbstractVector{<:Integer}} = nothing,
        g_tol::Real = 1e-5, iterations::Integer = 500,
        newton_maxiter::Integer = 100, newton_tol::Real = 1e-9)
    _check_ordinal_link(link)
    mask = _resolve_obs_mask(mask, Y)   # shared resolver, as the other families
    p, n = size(Y)
    size(X, 1) == p && size(X, 2) == n ||
        throw(DimensionMismatch("X must be (p, n, q) = ($p, $n, q); got $(size(X))"))
    q_full = size(X, 3)
    γ_fixed_mask = _fixed_zero_mask(γ_fixed, q_full, "γ_fixed")
    X_fit, _ = _slice_fixed_X(X, γ_fixed_mask)
    q = size(X_fit, 3)
    obs = mask === nothing ? trues(p, n) : mask
    _check_ordinal_trait_observed(obs, "fit_ordinal_gllvm_pertrait_cov")
    _check_ordinal_levels(Y, obs; caller = "fit_ordinal_gllvm_pertrait_cov")
    _check_finite_covariates(X, "fit_ordinal_gllvm_pertrait_cov"; obs = obs)
    # With γ on the raw scale of a covariate recorded in large units (mean 1500, sd 300)
    # the L-BFGS search stopped unconverged 1.8 to 3.9 log-likelihood units below the
    # maximum; see `_standardise_cov_design`.
    X_std, x_centre, x_scale = _standardise_cov_design(X_fit, obs)
    Cobs = zeros(Int, p)
    @inbounds for t in 1:p, i in 1:n
        obs[t, i] && (Cobs[t] = max(Cobs[t], Int(Y[t, i])))
    end
    C = _ordinal_resolve_C(C, Cobs, "fit_ordinal_gllvm_pertrait_cov")
    all(>=(2), C) || throw(ArgumentError(
        "ordinal response needs >= 2 observed categories for every trait; got $C"))
    rr = rr_theta_len(p, K)
    ncut = sum(C .- 2)
    Ys = mask === nothing ? Y : [obs[t, i] ? Int(Y[t, i]) : 1 for t in 1:p, i in 1:n]

    Zproxy = [quantile(Normal(), clamp((Ys[t, i] - 0.5) / C[t], 1e-3, 1 - 1e-3))
              for t in 1:p, i in 1:n]
    Λ0 = if Λ_init === nothing
        Zc = Zproxy .- (sum(Zproxy; dims = 2) ./ n)
        F = svd(Zc); kk = min(K, length(F.S))
        L = zeros(p, K)
        @inbounds for j in 1:kk
            L[:, j] = F.U[:, j] .* (F.S[j] / sqrt(n))
        end
        L
    else
        collect(float.(Λ_init))
    end

    β0, ψ0 = _pack_initial_ordinal_pertrait(Ys, obs, C, link)
    θ0 = vcat(β0, zeros(q), pack_lambda(Λ0), ψ0)
    function negll(θ)
        β = @view θ[1:p]
        γ = @view θ[(p + 1):(p + q)]
        Λ = unpack_lambda(@view(θ[(p + q + 1):(p + q + rr)]), p, K)
        τ = _unpack_cutpoints_pertrait(@view(θ[(p + q + rr + 1):(p + q + rr + ncut)]), C)
        O = _build_offset(X_std, γ)
        v = try
            -ordinal_marginal_loglik_laplace_pertrait(Y, Λ, β, τ, C;
                link = link, mask = mask, offset = O,
                maxiter = newton_maxiter, tol = newton_tol)
        catch e
            e isa InterruptException && rethrow()
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    ls = Optim.LBFGS(linesearch = Optim.LineSearches.BackTracking(order = 3))
    res = Optim.optimize(negll, θ0, ls, Optim.Options(g_tol = g_tol, iterations = iterations);
                         autodiff = :finite)
    θ̂ = Optim.minimizer(res)
    # Back to the scale of `X` as supplied.
    γ̂_free = θ̂[(p + 1):(p + q)] ./ x_scale
    β̂ = θ̂[1:p] .- x_centre * γ̂_free
    γ̂ = collect(Float64, _expand_fixed_zero(γ̂_free, γ_fixed_mask))
    Λ̂ = unpack_lambda(@view(θ̂[(p + q + 1):(p + q + rr)]), p, K)
    τ̂ = _unpack_cutpoints_pertrait(@view(θ̂[(p + q + rr + 1):(p + q + rr + ncut)]), C)
    _warn_runaway_loadings(Λ̂, "Ordinal")
    ll, conv, iters = _ordinal_interior_verdict(res, _fit_verdict(res)[2], negll, g_tol,
        Λ̂, τ̂, Y, C, mask)
    conv = _ordinal_mode_verdict(conv, "fit_ordinal_gllvm_pertrait_cov", Y, Λ̂,
        θ̂[1:p], τ̂, C, link; mask = mask, offset = _build_offset(X_std, @view(θ̂[(p + 1):(p + q)])),
        maxiter = newton_maxiter, tol = newton_tol)
    return OrdinalPerTraitCovFit(β̂, γ̂, collect(Bool, γ_fixed_mask), Λ̂, τ̂, C, link,
                                 ll, conv, iters, _fit_gradient_norm(res))
end

# ---- Coinciding cutpoints: a limit of the ordinal models (#1120) ----
# The cutpoints are τ₁ and then τ_c = τ_{c-1} + exp(ψ_c). When exp(ψ_c) is almost zero, two
# neighbouring cutpoints coincide, as they do when the category between them was never observed.
# The Hessian can still look positive definite there, with a very large standard error. The
# cut-off is gllvmTMB's: a gap below 1e-4, the same as for its standard deviations.
const _ORDINAL_LOG_INCREMENT_FLOOR = log(1e-4)

# True when any finite adjacent cutpoint gap has log below the floor. A zero or negative gap
# (log -Inf or NaN) counts as collapsed; NaN padding in per-trait matrices is skipped.
function _ordinal_collapsed_rows(τ::AbstractMatrix)
    rows = Int[]
    for t in axes(τ, 1)
        r = filter(isfinite, τ[t, :])
        any(c -> !(r[c] > r[c-1]) || log(r[c] - r[c-1]) < _ORDINAL_LOG_INCREMENT_FLOOR,
            2:length(r)) && push!(rows, t)
    end
    return rows
end

_ordinal_boundary_params(τ::AbstractVector) =
    isempty(_ordinal_collapsed_rows(reshape(τ, 1, :))) ? NamedTuple{(:name, :kind),Tuple{String,Symbol}}[] :
    [(name = "ordinal cutpoints", kind = :ordinal_cutpoint)]
_ordinal_boundary_params(τ::AbstractMatrix) =
    [(name = string("trait ", t, " ordinal cutpoints"), kind = :ordinal_cutpoint)
     for t in _ordinal_collapsed_rows(τ)]

const _OrdinalAnyFit = Union{OrdinalFit, OrdinalPerTraitFit, OrdinalPerTraitCovFit}

"""
    boundary_params(fit::Union{OrdinalFit, OrdinalPerTraitFit, OrdinalPerTraitCovFit})

Cutpoints of an ordinal fit that coincide (neighbours less than 1e-4 apart, or out of order):
one `(name, kind = :ordinal_cutpoint)` for a fit with shared cutpoints, or one for each trait
that has them. Empty when there is none.
"""
boundary_params(fit::_OrdinalAnyFit) = _ordinal_boundary_params(fit.τ)

"""
    convergence_status(fit::Union{OrdinalFit, OrdinalPerTraitFit, OrdinalPerTraitCovFit}) -> Symbol

`:not_converged` when `fit.converged` is `false` or the log-likelihood is not finite, then
`:boundary` when two cutpoints coincide ([`boundary_params`](@ref) names them), else
`:converged`. The curvature is not checked for these fits.

`fit.converged` itself does not look at the cutpoints, so it can be `true` in a fit whose
status is `:boundary`. The fitters warn about an empty category, the usual cause.
"""
function convergence_status(fit::_OrdinalAnyFit)
    (fit.converged && isfinite(fit.loglik)) || return :not_converged
    isempty(boundary_params(fit)) || return :boundary
    return :converged
end

# `Union{Missing,Integer}` matrices (e.g. from CSV reads) and `missing` in Y: derive a mask and
# sanitize to `Matrix{Int}` before the integer-typed fitters, as on the Poisson Laplace route (#1191).
function _ordinal_resolve_integer_y(Y::AbstractMatrix, mask, caller::AbstractString;
                                    resolve = _resolve_obs_mask)
    msk = if mask !== nothing
        resolve(mask, Y)
    elseif any(ismissing, Y)
        @info "$caller: derived the observation mask from missing entries in Y" maxlog=1
        observed_mask(Y)
    else
        nothing
    end
    Yint = Matrix{Int}(_sanitize_unobserved(Y, msk, 1))
    return Yint, msk
end

# Post-fit `predict` / `fitted` / `residuals` / `getLV` use the same Y eltypes and conversions
# as the ordinal fitters (#1191, #1432, #1973). The parameters are already fitted, so a trait
# with no observed cell in `Y` (new units) is fine here: `_resolve_obs_mask_cells`.
_ordinal_prepare_postfit_y(Y::AbstractMatrix{<:Integer}, mask, caller::AbstractString) =
    (Y, _resolve_obs_mask_cells(mask, Y))
function _ordinal_prepare_postfit_y(Y::AbstractMatrix{<:AbstractFloat}, mask, caller::AbstractString)
    return (_ordinal_float_to_int(Y, mask; caller = caller), mask)
end
function _ordinal_prepare_postfit_y(Y::AbstractMatrix{<:Union{Missing, Integer}}, mask, caller::AbstractString)
    return _ordinal_resolve_integer_y(Y, mask, caller; resolve = _resolve_obs_mask_cells)
end
function _ordinal_prepare_postfit_y(Y::AbstractMatrix{<:Union{Missing, AbstractFloat}}, mask, caller::AbstractString)
    return _ordinal_resolve_float_missing_y(Y, mask, caller; resolve = _resolve_obs_mask_cells)
end
# Every cell `missing`: both methods above apply, so take the integer one, as the fitters do.
_ordinal_prepare_postfit_y(Y::AbstractMatrix{<:Missing}, mask, caller::AbstractString) =
    _ordinal_prepare_postfit_y(_ordinal_all_missing_y(Y), mask, caller)

function fit_ordinal_gllvm(Y::AbstractMatrix{<:Union{Missing, Integer}}; mask = nothing, kwargs...)
    Yint, msk = _ordinal_resolve_integer_y(Y, mask, "fit_ordinal_gllvm")
    return fit_ordinal_gllvm(Yint; mask = msk, kwargs...)
end
function fit_ordinal_gllvm_pertrait(Y::AbstractMatrix{<:Union{Missing, Integer}}; mask = nothing, kwargs...)
    Yint, msk = _ordinal_resolve_integer_y(Y, mask, "fit_ordinal_gllvm_pertrait")
    return fit_ordinal_gllvm_pertrait(Yint; mask = msk, kwargs...)
end
function fit_ordinal_gllvm_pertrait_cov(Y::AbstractMatrix{<:Union{Missing, Integer}}; mask = nothing, kwargs...)
    Yint, msk = _ordinal_resolve_integer_y(Y, mask, "fit_ordinal_gllvm_pertrait_cov")
    return fit_ordinal_gllvm_pertrait_cov(Yint; mask = msk, kwargs...)
end

# Every cell `missing`: both the `Union{Missing, Integer}` and the `Union{Missing, AbstractFloat}`
# methods apply, so take the integer one, which refuses a trait with no observed cell by name.
_ordinal_all_missing_y(Y::AbstractMatrix) = Matrix{Union{Missing, Int}}(Y)
fit_ordinal_gllvm(Y::AbstractMatrix{<:Missing}; kwargs...) =
    fit_ordinal_gllvm(_ordinal_all_missing_y(Y); kwargs...)
fit_ordinal_gllvm_pertrait(Y::AbstractMatrix{<:Missing}; kwargs...) =
    fit_ordinal_gllvm_pertrait(_ordinal_all_missing_y(Y); kwargs...)
fit_ordinal_gllvm_pertrait_cov(Y::AbstractMatrix{<:Missing}; kwargs...) =
    fit_ordinal_gllvm_pertrait_cov(_ordinal_all_missing_y(Y); kwargs...)

# Integer-valued float codes: convert once, then run the integer method (#1191).
fit_ordinal_gllvm(Y::AbstractMatrix{<:AbstractFloat}; mask = nothing, kwargs...) =
    fit_ordinal_gllvm(_ordinal_float_to_int(Y, mask; caller = "fit_ordinal_gllvm");
                      mask = mask, kwargs...)
fit_ordinal_gllvm_pertrait(Y::AbstractMatrix{<:AbstractFloat}; mask = nothing, kwargs...) =
    fit_ordinal_gllvm_pertrait(_ordinal_float_to_int(Y, mask; caller = "fit_ordinal_gllvm_pertrait");
                               mask = mask, kwargs...)
fit_ordinal_gllvm_pertrait_cov(Y::AbstractMatrix{<:AbstractFloat}; mask = nothing, kwargs...) =
    fit_ordinal_gllvm_pertrait_cov(_ordinal_float_to_int(Y, mask; caller = "fit_ordinal_gllvm_pertrait_cov");
                                   mask = mask, kwargs...)

# `Union{Missing, AbstractFloat}` matrices: mask from `missing`, then whole-valued floats to Int
# through `_ordinal_float_to_int` (a non-whole or non-finite observed cell is its named error).
function _ordinal_resolve_float_missing_y(Y::AbstractMatrix, mask, caller::AbstractString;
                                          resolve = _resolve_obs_mask)
    msk = if mask !== nothing
        resolve(mask, Y)
    elseif any(ismissing, Y)
        @info "$caller: derived the observation mask from missing entries in Y" maxlog=1
        observed_mask(Y)
    else
        nothing
    end
    Yf = Matrix{Float64}(_sanitize_unobserved(Y, msk, 1.0))
    return _ordinal_float_to_int(Yf, msk; caller = caller), msk
end

function fit_ordinal_gllvm(Y::AbstractMatrix{<:Union{Missing, AbstractFloat}}; mask = nothing, kwargs...)
    Yint, msk = _ordinal_resolve_float_missing_y(Y, mask, "fit_ordinal_gllvm")
    return fit_ordinal_gllvm(Yint; mask = msk, kwargs...)
end
function fit_ordinal_gllvm_pertrait(Y::AbstractMatrix{<:Union{Missing, AbstractFloat}}; mask = nothing, kwargs...)
    Yint, msk = _ordinal_resolve_float_missing_y(Y, mask, "fit_ordinal_gllvm_pertrait")
    return fit_ordinal_gllvm_pertrait(Yint; mask = msk, kwargs...)
end
function fit_ordinal_gllvm_pertrait_cov(Y::AbstractMatrix{<:Union{Missing, AbstractFloat}}; mask = nothing, kwargs...)
    Yint, msk = _ordinal_resolve_float_missing_y(Y, mask, "fit_ordinal_gllvm_pertrait_cov")
    return fit_ordinal_gllvm_pertrait_cov(Yint; mask = msk, kwargs...)
end
