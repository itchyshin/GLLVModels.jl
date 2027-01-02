# Ordination-score uncertainty — per-site latent-score intervals for biplots.
#
# A fitted GLLVM places each SITE at a latent score ẑ_s = the per-site Laplace
# mode (or Gaussian posterior mean) given that site's response y_s and the fitted
# parameters (Λ, β, link, dispersion); see `getLV`. The score is a point estimate,
# but a biplot usually wants the *spread* around each point — the CI ellipse you
# draw around a site.
#
# We quantify that spread with a CONDITIONAL (posterior-predictive) parametric
# bootstrap of the scores, holding the fitted parameters fixed:
#
#   1. fitted means       μ̂ = predict(fit, Y; type=:response)      (p×n)
#      — μ̂[:, s] encodes site s's estimated latent position ẑ_s.
#   2. for b = 1..B: resample each cell y*_{ts} ~ family(μ̂_{ts}; fitted disp)
#      and recompute the score matrix S*_b = getLV(fit, Y*_b; rotate) under the
#      SAME fitted loadings. Every replicate is therefore already in the
#      reference frame: `rotate=false` is the native loading frame, and
#      `rotate=true` applies the one rotation fixed by the fitted Λ to all of
#      them. No replicate-wise centring or alignment is applied — the fitted
#      parameters are frozen, so there is no rotation ambiguity to remove, and
#      centring a replicate across sites would erase the very shifts in site
#      position that this bootstrap measures (W7G-12).
#   3. per site s and axis k: SE = std of the replicate scores,
#      interval = empirical quantiles at level α.
#
# The per-site identity is preserved (replicate site s always maps to original
# site s, because each y*_s is drawn at site s's own fitted mean), so the
# returned intervals are genuinely per-site. This is the score analogue of the
# parametric bootstrap already used for parameters (`confint_bootstrap.jl`); here
# the fitted parameters are frozen and only the data — hence the modes — vary.
#
# Scope: the single-`Y` ordination fits whose `getLV(fit, Y; rotate)` /
# `predict(fit, Y; type=:response)` take just the response matrix and which expose
# a fitted family + dispersion via `_sim_family` (Poisson, NB, Beta, Gamma,
# Exponential) or are `BinomialFit`. This is the headline ordination point cloud.
#
# Gaussian `GllvmFit` has two routes. The default call returns the closed-form
# conditional posterior covariance `(I + Λ' Σ_ε^{-1} Λ)^{-1}` in the native
# unrotated (`rotate = :none`) orientation. The default `parm_uncertainty = true`
# adds a delta-method term for uncertainty in the fitted parameters, as gllvmTMB
# always does. That path does not resample and does not apply a post-hoc
# rotation. Passing bootstrap keywords (`n_boot` and/or `rng`) uses the same
# conditional parametric bootstrap as the non-Gaussian families, resampling
# Normal noise at the fitted means with the fitted residual SDs.

using Random: AbstractRNG, default_rng

# Procrustes alignment of A (n×K) onto reference B (n×K): centre both, find the
# best orthogonal R (R'R = I) minimising ‖Ac R − Bc‖_F (Schönemann 1966), and
# return the aligned, RE-CENTRED-TO-B coordinates Ac R .+ mean(B). Not used by
# `ordination_uncertainty`, whose replicates already share the fitted frame (#1756); kept
# for the coverage tests that call it directly.
function _procrustes_align(A::AbstractMatrix, B::AbstractMatrix)
    μA = mean(A; dims = 1)
    μB = mean(B; dims = 1)
    Ac = A .- μA
    Bc = B .- μB
    F = svd(Bc' * Ac)            # K×K
    R = F.V * F.U'               # orthogonal: aligns Ac onto Bc
    return (Ac * R) .+ μB
end

# Conditional per-cell resampler: draw a fresh response matrix at the FIXED fitted
# means μ̂ (p×n), using the fit's family marker + dispersion. Mirrors the samplers
# in simulate_fit.jl / covariates.jl but conditions on μ̂ rather than drawing fresh
# latent z — that is what keeps the per-site identity.
function _resample_at_mean(fit::_ScalarMuFit, μ̂::AbstractMatrix, rng::AbstractRNG)
    fam, _ = _sim_family(fit)
    p, n = size(μ̂)
    Y = Matrix{_sim_eltype(fam)}(undef, p, n)
    @inbounds for s in 1:n, t in 1:p
        Y[t, s] = _cov_sample(fam, μ̂[t, s], 1, rng)
    end
    return Y
end

# Grouped-shape Gamma: trait t is redrawn with its own shape α[group[t]].
function _resample_at_mean(fit::GammaGroupedFit, μ̂::AbstractMatrix, rng::AbstractRNG)
    fams = [Gamma(fit.α[g], 1.0) for g in fit.group]
    p, n = size(μ̂)
    Y = Matrix{Float64}(undef, p, n)
    @inbounds for s in 1:n, t in 1:p
        Y[t, s] = _cov_sample(fams[t], μ̂[t, s], 1, rng)
    end
    return Y
end

function _resample_at_mean(fit::BinomialFit, μ̂::AbstractMatrix, Nm::AbstractMatrix,
                           rng::AbstractRNG)
    p, n = size(μ̂)
    Y = Matrix{Int}(undef, p, n)
    @inbounds for s in 1:n, t in 1:p
        Y[t, s] = rand(rng, Binomial(Nm[t, s], clamp(μ̂[t, s], 1e-12, 1 - 1e-12)))
    end
    return Y
end

# Gaussian conditional resampler: y*_{ts} ~ N(μ̂_{ts}, ψ_t) at the fitted means,
# with ψ_t the residual variance of trait t (σ²_eps, plus σ²_B + σ²_W when
# has_diag). Fitted parameters stay frozen, matching the non-Gaussian bootstrap.
function _resample_at_mean(fit::GllvmFit, μ̂::AbstractMatrix, rng::AbstractRNG)
    ψ = _gaussian_ou_residual_variances(fit)
    p, n = size(μ̂)
    Y = Matrix{Float64}(undef, p, n)
    @inbounds for s in 1:n, t in 1:p
        Y[t, s] = μ̂[t, s] + sqrt(ψ[t]) * randn(rng)
    end
    return Y
end

"""
    ordination_uncertainty(fit, Y; n_boot=200, level=0.95, rotate=true,
                           rng=Random.default_rng(), N=nothing)
        -> NamedTuple

Per-site latent-score uncertainty for a fitted GLLVM, by a conditional
(posterior-predictive) parametric bootstrap of the ordination scores. The fitted
parameters `(Λ, β, link, dispersion)` are held fixed; for each of `n_boot`
replicates the response matrix is resampled at the fitted means
`μ̂ = predict(fit, Y; type=:response)` and the per-site scores are recomputed
(`getLV`) under the same fitted loadings, so every replicate is already in the
reference frame and none is centred or re-aligned. Per site and axis we then
report the bootstrap standard error and an empirical quantile interval of each
site's absolute position — the spread you draw as a CI / ellipse on a biplot.

`Y` (the `p×n` response matrix) must match the fitting call — the fit does not
store the data. `rotate=true` (default) reports the scores and intervals in the
canonical principal orientation (the same orientation as `getLV(fit, Y)` /
`ordination(fit, Y).sites`): the one rotation fixed by the fitted loadings is
applied to every replicate. `rotate=false` keeps the native loading frame.
`N` supplies Binomial trial counts (default: those of the fit, see [`getLV`](@ref)). Returns a `NamedTuple`:

- `scores` — `n×K` reference site scores (`getLV(fit, Y; rotate)`).
- `se`     — `n×K` bootstrap standard error per site/axis.
- `lower`  — `n×K` lower interval bound (quantile `(1−level)/2`).
- `upper`  — `n×K` upper interval bound (quantile `1−(1−level)/2`).
- `level`  — the requested coverage level.
- `n_boot` — the number of successful bootstrap replicates used.

Supported fits: the single-`Y` ordination fits — `PoissonFit`, `NBFit`,
`BetaFit`, `GammaFit`, `GammaGroupedFit`, `ExponentialFit`, and `BinomialFit`. A Gaussian
`GllvmFit` uses this same bootstrap when `n_boot` or `rng` is supplied; the
default Gaussian call is the closed-form method documented below.

```julia
fit = fit_poisson_gllvm(Y; K = 2)
u   = ordination_uncertainty(fit, Y; n_boot = 200)
# u.scores[s, :]  -> site s point;  u.lower/u.upper[s, :] -> its CI box per axis
```
"""
function ordination_uncertainty(fit::Union{_ScalarMuFit, BinomialFit, GammaGroupedFit},
        Y::AbstractMatrix; n_boot::Integer = 200, level::Real = 0.95,
        rotate::Bool = true, rng::AbstractRNG = default_rng(),
        N::Union{Nothing, AbstractMatrix} = nothing, kw...)
    haskey(kw, :seed) && throw(ArgumentError(
        "ordination_uncertainty does not accept `seed`; pass `rng = Random.MersenneTwister(seed)` " *
        "for reproducible bootstrap replicates."))
    isempty(kw) || throw(ArgumentError(
        "ordination_uncertainty does not accept unknown keyword(s) " *
        join(("`" * String(k) * "`" for k in sort(collect(keys(kw)))), ", ")))
    0 < level < 1 || throw(ArgumentError("level must be in (0, 1); got $level"))
    n_boot ≥ 2 || throw(ArgumentError("n_boot must be ≥ 2; got $n_boot"))

    # The replicates are resampled as a complete `Y`, which would understate the spread of a site
    # with unobserved cells. `getLV` takes `missing` for these two Laplace fits, so refuse it here.
    # An AGHQ fit keeps its training mask and applies it to every replicate of the training size.
    (fit isa Union{GammaFit, GammaGroupedFit} ||
     (fit isa BinomialFit && !_is_binomial_aghq(fit))) &&
        any(ismissing, Y) && throw(ArgumentError(
        "ordination_uncertainty: `Y` has `missing` cells, which the bootstrap for " *
        "$(nameof(typeof(fit))) does not take"))

    isbin = fit isa BinomialFit
    Nm = isbin ? _binomial_trials(fit, size(Y, 2), N, "ordination_uncertainty") : nothing

    # Reference scores (the point cloud) and fitted means (the resampling targets).
    S0 = isbin ? getLV(fit, Y; N = Nm, rotate = rotate) : getLV(fit, Y; rotate = rotate)
    μ̂  = isbin ? predict(fit, Y; N = Nm, type = :response) :
                 predict(fit, Y; type = :response)
    n, K = size(S0)

    # Accumulate replicate scores: n×K×B (only successful replicates kept).
    boots = Array{Float64}(undef, n, K, n_boot)
    nok = 0
    for _ in 1:n_boot
        Yb = isbin ? _resample_at_mean(fit, μ̂, Nm, rng) :
                     _resample_at_mean(fit, μ̂, rng)
        Sb = try
            isbin ? getLV(fit, Yb; N = Nm, rotate = rotate) :
                    getLV(fit, Yb; rotate = rotate)
        catch caught_err
            caught_err isa InterruptException && rethrow()
            continue
        end
        (Sb === nothing || !all(isfinite, Sb)) && continue
        nok += 1
        boots[:, :, nok] = Sb
    end
    nok ≥ 2 || error("ordination_uncertainty: fewer than 2 usable bootstrap replicates")

    se    = Matrix{Float64}(undef, n, K)
    lower = Matrix{Float64}(undef, n, K)
    upper = Matrix{Float64}(undef, n, K)
    αlo = (1 - level) / 2
    αhi = 1 - αlo
    @inbounds for k in 1:K, s in 1:n
        col = @view boots[s, k, 1:nok]
        se[s, k]    = std(col)
        lower[s, k] = quantile(col, αlo)
        upper[s, k] = quantile(col, αhi)
    end

    return (scores = S0, se = se, lower = lower, upper = upper,
            level = float(level), n_boot = nok)
end

# ---------------------------------------------------------------------------
# Gaussian GllvmFit: exact conditional posterior covariance of the latent
# scores, in the native (unrotated) orientation. Optional delta-method
# propagation of fixed-parameter uncertainty.
# ---------------------------------------------------------------------------

function _gaussian_ou_rotate(rotate)
    (rotate === :none || rotate == "none" || rotate === false) && return nothing
    throw(ArgumentError(
        "ordination_uncertainty(::GllvmFit) reports per-site score covariance in the native " *
        "rotate = :none orientation only; got rotate = $(repr(rotate)). " *
        "Post-hoc rotations (rotate = true, :varimax, :promax) are not supported."))
end

function _gaussian_ou_level(level)
    (level === :unit || level === :B ||
        (level isa AbstractString && level in ("unit", "B"))) && return :unit
    throw(ArgumentError(
        "ordination_uncertainty(::GllvmFit) supports level = :unit (alias :B) only " *
        "(between-unit latent scores); got level = $(repr(level))."))
end

# Diagonal residual covariance Σ_ε of y | z: σ²_eps, plus σ²_B + σ²_W when
# has_diag is on. The unit-tier conditional covariance does not depend on the
# mean, so it does not depend on X.
function _gaussian_ou_residual_variances(fit::GllvmFit)
    p = fit.model.p
    σ2 = fit.pars.σ_eps^2
    (isfinite(σ2) && σ2 > 0) || throw(ArgumentError(
        "ordination_uncertainty: σ_eps^2 must be finite and positive; got $σ2."))
    ψ = fill(Float64(σ2), p)
    if fit.model.has_diag
        σB = fit.pars.σ²_B
        σW = fit.pars.σ²_W
        (σB isa AbstractVector && σW isa AbstractVector &&
            length(σB) == p && length(σW) == p) || throw(ArgumentError(
            "ordination_uncertainty: a has_diag fit must store length-p σ²_B and σ²_W."))
        ψ .+= σB
        ψ .+= σW
    end
    all(t -> isfinite(t) && t > 0, ψ) || throw(ArgumentError(
        "ordination_uncertainty: residual variances σ²_eps + σ²_B + σ²_W must be finite and positive."))
    return ψ
end

# (I + Λ' Σ_ε^{-1} Λ)^{-1}. Σ_ε = Diagonal(ψ).
function _gaussian_ou_conditional_cov(Λ::AbstractMatrix, ψ::AbstractVector)
    K = size(Λ, 2)
    ΨiΛ = Λ ./ ψ
    M = Λ' * ΨiΛ
    @inbounds for k in 1:K
        M[k, k] += 1.0
    end
    return Matrix(Symmetric(inv(cholesky(Symmetric(M)))))
end

# Free-β design matching `_confint_reconstruct_nll`: θ_packed holds only the
# free coefficients, and fixed-at-zero columns of X are dropped.
function _gaussian_ou_theta_design(fit::GllvmFit, y::AbstractMatrix,
                                   X::Union{Nothing, AbstractArray{<:Real, 3}})
    Xuse = _mean_X(fit, X, size(y, 2))
    q_full = fit.pars.β === nothing ? 0 : length(fit.pars.β)
    β_fixed = _pars_fixed_mask(fit.pars, :β_fixed, q_full)
    β_free = _free_coeff_indices(β_fixed)
    X_free = Xuse === nothing || isempty(β_free) ? nothing :
             Array{Float64, 3}(Xuse[:, :, β_free])
    spec = (q = length(β_free), p = fit.model.p, K = fit.model.K,
            has_diag = fit.model.has_diag)
    n_expected = spec.q + 1 + (spec.has_diag ? 2 * spec.p : 0) +
                 rr_theta_len(spec.p, spec.K)
    length(fit.pars.θ_packed) == n_expected || throw(ArgumentError(
        "ordination_uncertainty: θ_packed has length $(length(fit.pars.θ_packed)); " *
        "expected $n_expected for this Gaussian fit. " *
        "Phylogenetic and within-unit blocks are not supported on this route."))
    return spec, X_free
end

# Site-major, axis-fastest conditional posterior means m_s(θ), length n*K.
# AD-safe: used as the map whose Jacobian propagates parameter uncertainty.
function _gaussian_ou_site_means(θ::AbstractVector, y::AbstractMatrix, X_free, spec)
    p = spec.p
    K = spec.K
    q = spec.q
    n = size(y, 2)
    T = eltype(θ)
    μ = zeros(T, p, n)
    cursor = 0
    if q > 0
        β = @view θ[(cursor + 1):(cursor + q)]
        cursor += q
        @inbounds for s in 1:n, t in 1:p, k in 1:q
            μ[t, s] += X_free[t, s, k] * β[k]
        end
    end
    logσ = θ[cursor + 1]
    cursor += 1
    ψ = fill(exp(2 * logσ), p)
    if spec.has_diag
        logB = @view θ[(cursor + 1):(cursor + p)]
        cursor += p
        logW = @view θ[(cursor + 1):(cursor + p)]
        cursor += p
        @inbounds for t in 1:p
            ψ[t] += exp(2 * logB[t]) + exp(2 * logW[t])
        end
    end
    Λ = unpack_lambda(@view(θ[(cursor + 1):end]), p, K)
    ΨiΛ = Λ ./ ψ
    M = Λ' * ΨiΛ
    @inbounds for k in 1:K
        M[k, k] += one(T)
    end
    Z = inv(M) * (ΨiΛ' * (y .- μ))    # K × n
    out = Vector{T}(undef, n * K)
    @inbounds for s in 1:n, k in 1:K
        out[(s - 1) * K + k] = Z[k, s]
    end
    return out
end

function _gaussian_ou_symmetrise_cov!(cov::AbstractArray{<:Real, 3})
    K, _, n = size(cov)
    @inbounds for s in 1:n
        for j in 1:K, i in 1:j
            v = (cov[i, j, s] + cov[j, i, s]) / 2
            cov[i, j, s] = v
            cov[j, i, s] = v
        end
        for k in 1:K
            d = cov[k, k, s]
            if isfinite(d) && d < 0 && d > -1e-12
                cov[k, k, s] = 0.0
            end
        end
    end
    return cov
end

function _gaussian_ou_se(cov::AbstractArray{<:Real, 3})
    K, _, n = size(cov)
    se = Matrix{Float64}(undef, n, K)
    @inbounds for s in 1:n, k in 1:K
        d = cov[k, k, s]
        se[s, k] = (isfinite(d) && d >= 0) ? sqrt(d) : NaN
    end
    return se
end

# Identified parameters of a has_diag fit: (β, log ψ_t, θ_rr) with
# ψ_t = σ²_eps + σ²_B[t] + σ²_W[t]. `expand` rebuilds a packed vector with the
# same marginal likelihood by putting all of ψ_t in σ²_B[t].
function _gaussian_ou_identified(fit::GllvmFit, spec)
    q, p = spec.q, spec.p
    θ̂ = collect(Float64, fit.pars.θ_packed)
    logψ = log.(_gaussian_ou_residual_variances(fit))
    η = vcat(θ̂[1:q], logψ, θ̂[(q + 2 + 2p):end])
    expand = e -> vcat(e[1:q], fill(oftype(e[1], -20), 1), e[(q + 1):(q + p)] ./ 2,
                       fill(oftype(e[1], -20), p), e[(q + p + 1):end])
    return η, expand
end

# V_s + J_s Σ_θ J_s'. Σ_θ is the marginal observed-information covariance
# (without has_diag, the same Hessian `confint` inverts). A
# non-positive-definite Hessian yields NaN blocks, matching the Gaussian Wald
# path's refusal to invent SEs.
function _gaussian_ou_parm_cov(fit::GllvmFit, y::AbstractMatrix,
                               X::Union{Nothing, AbstractArray{<:Real, 3}},
                               Vcond::AbstractMatrix)
    n = size(y, 2)
    K = size(Vcond, 1)
    spec, X_free = _gaussian_ou_theta_design(fit, y, X)
    y64 = Matrix{Float64}(y)
    if spec.has_diag
        # Only the sum σ²_eps + σ²_B + σ²_W is identified (K_W = 0), so the
        # information of the full packed vector is singular. Work in the
        # identified parameters (β, log total residual variance, loadings).
        η, expand = _gaussian_ou_identified(fit, spec)
        nll = _confint_reconstruct_nll(fit, y64, _mean_X(fit, X, n), nothing)
        H = ForwardDiff.hessian(e -> nll(expand(e)), η)
        Σθ, _, pd = _gaussian_wald_covariance_from_hessian(H, length(η))
    else
        η, _, _, Σθ, _, pd = _confint_gaussian_wald_covariance(fit, y, X, nothing)
        expand = identity
    end
    cov = Array{Float64}(undef, K, K, n)
    if !pd || !(Σθ isa AbstractMatrix) || !all(isfinite, Σθ)
        @warn "ordination_uncertainty: the observed information is not positive definite, so parameter uncertainty cannot be propagated. Returning NaN score covariance."
        fill!(cov, NaN)
        return cov
    end
    J = ForwardDiff.jacobian(e -> _gaussian_ou_site_means(expand(e), y64, X_free, spec), collect(Float64, η))
    @inbounds for s in 1:n
        Js = J[((s - 1) * K + 1):(s * K), :]
        extra = Js * Σθ * Js'
        block = Vcond + extra
        cov[:, :, s] = (block .+ transpose(block)) ./ 2
    end
    return _gaussian_ou_symmetrise_cov!(cov)
end

"""
    ordination_uncertainty(fit::GllvmFit, y; X=nothing, rotate=nothing,
                           level=nothing, parm_uncertainty=true, n_boot=nothing,
                           rng=nothing) -> NamedTuple

Conditional (posterior) uncertainty of the per-site latent scores of a
Gaussian [`GllvmFit`](@ref), in the native `rotate = :none` orientation.

The estimand is ``u_s \\mid y``: the covariance of site ``s``'s latent score
given the observed responses. With the fitted parameters held fixed, that
covariance is the exact Gaussian conditional

```math
(I + \\Lambda^{\\mathsf T} \\Sigma_\\varepsilon^{-1} \\Lambda)^{-1},
```

where ``\\Sigma_\\varepsilon`` is diagonal with entries
``\\sigma^2_\\varepsilon`` (`has_diag = false`) or
``\\sigma^2_\\varepsilon + \\sigma^2_B + \\sigma^2_W`` (`has_diag = true`).
That matrix does not depend on the site when every cell is observed.

`parm_uncertainty = true` (the default) adds the delta-method variance of the
conditional posterior mean under the marginal observed information of the
fixed parameters (without `has_diag`, the Hessian [`confint`](@ref) uses).
gllvmTMB's `ordination_uncertainty` always includes parameter uncertainty, so
this is the setting that corresponds to R. The result is at least as large, in the
positive semi-definite sense, as the fixed-parameter covariance when that
information is positive definite. If the Cholesky factorization of the
Hessian fails, `se` and `cov` are filled with `NaN` and the call warns. That
check is numerical. A model that is not identified, such as four traits with
`K = 2` and `has_diag = true`, has a singular Hessian that can pass it by
rounding; the standard errors are then arbitrary and often very large, with no
warning. A fit that did not converge gets no message here either, so check
`fit.converged`. In a `has_diag` fit only the sum
``\\sigma^2_\\varepsilon + \\sigma^2_B + \\sigma^2_W`` is identified, so the
information is taken in the mean coefficients, the log of that sum and the
loadings. A fit made with a finite `loading_ridge` is a penalised estimate, and
the parameter-uncertainty part throws an `ArgumentError` for it. This is not a bootstrap and it does not
rebuild a TMB joint-precision factorisation.

`parm_uncertainty = false` holds the fitted parameters fixed and returns the
conditional covariance above for every site. The square roots of its diagonal
are what [`latent_score_sd`](@ref) reports at `rotate = false`. It does not
match gllvmTMB's `ordination_uncertainty`: its standard errors are smaller
than R's.

`scores` are the conditional posterior means, identical to
`getLV(fit, y; X, rotate = false)`. `se[s, k] = sqrt(cov[k, k, s])`.
`level` is the random-effect tier, `:unit`.

`y` is the `p × n` response matrix passed to the fitter (the fit does not
store it). Pass the same `X` when the fit estimated fixed effects. A
`fit_gllvm(..., family = Normal())` intercept-only fit supplies its own
intercept design when `X` is omitted.

The default call is the closed-form covariance above. Passing `n_boot` or
`rng` switches to the same conditional bootstrap used by the non-Gaussian
families and returns `(scores, se, lower, upper, level, n_boot)`. On that
bootstrap route, omitted `rotate` / `level` use the non-Gaussian defaults
(`rotate = true`, `level = 0.95`), `n_boot` defaults to 200 when only `rng`
is supplied, and `parm_uncertainty` is ignored because the fitted parameters
stay fixed.

Throws `ArgumentError` for `K = 0`, a `K_W` tier, a phylogenetic block, a
masked/offset/AGHQ Gaussian-record fit, or a predictor-informed (`X_lv`) fit.
The closed-form route also throws for `rotate` other than `:none` / `"none"` /
`false` and `level` other than `:unit` / `"unit"` (or gllvmTMB's older name `:B` / `"B"`,
which is returned as `:unit`). The bootstrap route throws
for `n_boot < 2`, `level` outside `(0, 1)`, `seed=`, or unknown keywords.

`rng` is accepted so that a call written for the bootstrap method of the other families
also runs here. It is not used: the result is a formula and nothing is drawn, so it is the
same for every `rng`.

```julia
fit = fit_gaussian_gllvm(Y; K = 2)
u = ordination_uncertainty(fit, Y)
u.cov[:, :, 1]   # covariance of site 1's score
ub = ordination_uncertainty(fit, Y; n_boot = 200, rng = Random.MersenneTwister(1))
ub.lower         # n×K bootstrap lower score interval
```
"""
function ordination_uncertainty(fit::GllvmFit, y::AbstractMatrix;
        X::Union{Nothing, AbstractArray{<:Real, 3}} = nothing,
        rotate = nothing,
        level = nothing,
        parm_uncertainty::Bool = true,
        n_boot::Union{Nothing, Integer} = nothing,
        rng::Union{Nothing, AbstractRNG} = nothing,
        N = nothing,
        kw...)
    haskey(kw, :seed) && throw(ArgumentError(
        "ordination_uncertainty does not accept `seed`; pass `rng = Random.MersenneTwister(seed)` " *
        "for reproducible bootstrap replicates."))
    isempty(kw) || throw(ArgumentError(
        "ordination_uncertainty does not accept unknown keyword(s) " *
        join(("`" * String(k) * "`" for k in sort(collect(keys(kw)))), ", ")))
    N === nothing || throw(ArgumentError(
        "ordination_uncertainty(::GllvmFit) does not take N; trial counts apply to Binomial fits."))

    fit.model.K == 0 && throw(ArgumentError(
        "ordination_uncertainty requires K ≥ 1 latent axis; this Gaussian fit has K = 0."))
    fit.model.K_W > 0 && throw(ArgumentError(
        "ordination_uncertainty is not implemented for a Gaussian fit with a K_W " *
        "(within-unit) latent tier. With one observation per unit the unit and " *
        "within-unit scores are not separately identified."))
    (fit.model.K_phy > 0 || fit.model.has_phy_unique) && throw(ArgumentError(
        "ordination_uncertainty is not implemented for a Gaussian fit with a phylogenetic " *
        "block (K_phy > 0 or has_phy_unique = true); that effect is shared across sites."))
    _has_gaussian_record(fit) && throw(ArgumentError(
        "ordination_uncertainty is not implemented for masked, offset, or AGHQ " *
        "Gaussian-record fits."))
    _has_lv_predictor(fit) && throw(ArgumentError(
        "ordination_uncertainty is not implemented for predictor-informed (X_lv) Gaussian " *
        "fits; uncertainty in the latent-mean coefficients is not propagated."))
    size(y, 1) == fit.model.p || throw(ArgumentError(
        "ordination_uncertainty: y has $(size(y, 1)) traits; the fit has p = $(fit.model.p)."))
    size(y, 2) > 0 || throw(ArgumentError("ordination_uncertainty: y has no sites."))

    want_boot = n_boot !== nothing || rng !== nothing
    if want_boot
        rotate_b = rotate === nothing ? true : rotate
        level_b = level === nothing ? 0.95 : level
        return _gaussian_ou_bootstrap(fit, y; X = X, rotate = rotate_b, level = level_b,
                                      n_boot = n_boot === nothing ? 200 : n_boot,
                                      rng = rng === nothing ? default_rng() : rng)
    end

    rotate_cf = rotate === nothing ? :none : rotate
    level_cf = level === nothing ? :unit : level
    _gaussian_ou_rotate(rotate_cf)
    level_out = _gaussian_ou_level(level_cf)

    scores = getLV(fit, y; X = X, rotate = false)
    Vcond = _gaussian_ou_conditional_cov(fit.pars.Λ, _gaussian_ou_residual_variances(fit))
    n, K = size(scores)
    cov = Array{Float64}(undef, K, K, n)
    if parm_uncertainty
        cov = _gaussian_ou_parm_cov(fit, y, X, Vcond)
    else
        for s in 1:n
            cov[:, :, s] = Vcond
        end
    end
    return (scores = scores, se = _gaussian_ou_se(cov), cov = cov,
            level = level_out, parm_uncertainty = parm_uncertainty)
end

function _gaussian_ou_boot_rotate(rotate)
    rotate === true && return true
    rotate === false && return false
    (rotate === :none || rotate == "none") && return false
    throw(ArgumentError(
        "ordination_uncertainty(::GllvmFit) bootstrap rotate must be true, false, " *
        ":none, or \"none\"; got rotate = $(repr(rotate))."))
end

# (coverage probability for quantiles, value returned in the named tuple)
function _gaussian_ou_boot_level(level)
    if level isa Real && !(level isa Bool)
        0 < level < 1 || throw(ArgumentError("level must be in (0, 1); got $level"))
        l = float(level)
        return (l, l)
    end
    (level === :unit || level == "unit") && return (0.95, :unit)
    throw(ArgumentError(
        "ordination_uncertainty(::GllvmFit) bootstrap level must be a coverage " *
        "probability in (0, 1) or :unit / \"unit\"; got level = $(repr(level))."))
end

function _gaussian_ou_bootstrap(fit::GllvmFit, y::AbstractMatrix;
        X, rotate, level, n_boot::Integer, rng::AbstractRNG)
    n_boot ≥ 2 || throw(ArgumentError("n_boot must be ≥ 2; got $n_boot"))
    rotate_b = _gaussian_ou_boot_rotate(rotate)
    level_prob, level_out = _gaussian_ou_boot_level(level)

    S0 = getLV(fit, y; X = X, rotate = rotate_b)
    μ̂ = predict(fit, y; X = X, type = :response)
    n, K = size(S0)

    boots = Array{Float64}(undef, n, K, n_boot)
    nok = 0
    for _ in 1:n_boot
        Yb = _resample_at_mean(fit, μ̂, rng)
        Sb = try
            getLV(fit, Yb; X = X, rotate = rotate_b)
        catch e
            e isa InterruptException && rethrow()
            continue
        end
        (Sb === nothing || !all(isfinite, Sb)) && continue
        nok += 1
        boots[:, :, nok] = Sb
    end
    nok ≥ 2 || error("ordination_uncertainty: fewer than 2 usable bootstrap replicates")

    se    = Matrix{Float64}(undef, n, K)
    lower = Matrix{Float64}(undef, n, K)
    upper = Matrix{Float64}(undef, n, K)
    αlo = (1 - level_prob) / 2
    αhi = 1 - αlo
    @inbounds for k in 1:K, s in 1:n
        col = @view boots[s, k, 1:nok]
        se[s, k]    = std(col)
        lower[s, k] = quantile(col, αlo)
        upper[s, k] = quantile(col, αhi)
    end

    return (scores = S0, se = se, lower = lower, upper = upper,
            level = level_out, n_boot = nok)
end
