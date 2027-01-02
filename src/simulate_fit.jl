# simulate(fit, …) — draw a fresh response matrix from a fitted non-Gaussian GLLVM.
# Reuses the per-family samplers (`_cov_sample`, `families/covariates.jl`): draws a
# new per-site latent `z_s ~ N(0, I_K)`, forms `η`, and samples each response. The
# shared `laplace.jl` core is untouched.

using Random: AbstractRNG, default_rng

# (family marker carrying the fitted dispersion, link) for each scalar-μ fit.
_sim_family(fit::PoissonFit)     = (Poisson(), fit.link)
_sim_family(fit::NBFit)          = (NegativeBinomial(fit.r, 0.5), fit.link)
_sim_family(fit::BetaFit)        = (Beta(fit.φ, 1.0), fit.link)
_sim_family(fit::GammaFit)       = (Gamma(fit.α, 1.0), fit.link)
_sim_family(fit::ExponentialFit) = (Exponential(1.0), fit.link)

const _ScalarMuFit = Union{PoissonFit, NBFit, BetaFit, GammaFit, ExponentialFit}

# Element type of a simulated matrix: continuous families → Float64, else Int.
_sim_eltype(fam) = fam isa Union{Beta, Gamma, Exponential} ? Float64 : Int

# The offset a Laplace fit's simulator adds to η = β + offset + Λz. An explicit `offset`
# wins and must be a p×n matrix (DimensionMismatch otherwise; non-finite cells are refused).
# With no keyword the rule is `_laplace_prediction_offset`'s (src/postfit.jl): a fit with no
# offset (or an all-zero one) adds nothing; `n` equal to the training site count uses the
# stored training offset; any other `n` is refused, because the stored offset has no column
# for a new site and reading it as zero draws from a different model.
function _sim_offset(fit, n::Integer, offset)
    p = fit isa Union{DeltaLogNormalFit, DeltaGammaFit} ? size(fit.Λc, 1) : size(fit.Λ, 1)
    if offset !== nothing
        (offset isa AbstractMatrix && size(offset) == (p, n)) || throw(DimensionMismatch(
            "simulate: offset must be a $(p)×$(n) matrix (traits × sites); got " *
            (offset isa AbstractArray ? "size $(size(offset))" : "a $(typeof(offset))")))
        all(isfinite, offset) || throw(ArgumentError(
            "simulate: offset must be finite at every cell"))
        return offset
    end
    stored = fit.offset
    stored === nothing && return nothing
    any(v -> isfinite(v) && !iszero(v), stored) || return nothing
    size(stored, 2) == n || throw(ArgumentError(
        "simulate: this fit was made with an offset, and n ($n) differs from the training " *
        "site count ($(size(stored, 2))), so the stored training offset does not apply. " *
        "Pass offset = a $(p)×$(n) matrix."))
    all(isfinite, stored) || throw(ArgumentError(
        "simulate: the stored training offset is non-finite at some cells (the unobserved " *
        "cells of a masked fit), so those cells cannot be simulated. " *
        "Pass offset = a $(p)×$(n) matrix."))
    return stored
end

"""
    simulate(fit, n; rng=Random.default_rng(), offset=nothing) -> p×n matrix

Simulate a fresh response matrix (`p` species × `n` sites) from a fitted
non-Gaussian GLLVM (`PoissonFit`, `NBFit`, `BetaFit`, `GammaFit`,
`ExponentialFit`). A new latent `z_s ~ N(0, I_K)` is drawn per site, `η = β + Λ z`,
and each response sampled from the fitted family at `μ = linkinv(link, η)`. Pass a
fixed `rng` to reproduce. (For `BinomialFit` pass `N`; for a covariate
`GllvmCovFit` use the `X` method below.)

A Laplace fit made with an `offset` (`NBFit`, `GammaFit`, `BetaFit`, `ExponentialFit`,
`BinomialFit`, `DeltaLogNormalFit`, `DeltaGammaFit`, `LognormalFit`) is simulated with
`η = β + offset + Λ z`. The keyword `offset` (a p×n matrix for the `n` being simulated)
wins when given; a wrongly shaped one throws a `DimensionMismatch` and a non-finite one an
`ArgumentError`. With no keyword the stored training offset is used when `n` is the
training site count; any other `n` on an offset fit throws an `ArgumentError` asking for
`offset`. The `simulate` methods of those types document the same keyword.

The `ExponentialFit` method takes `offset` as the other Laplace methods do (see below).

A `GammaGroupedFit` takes the same `rng` and `offset` keywords, and draws trait `t` with
its own shape `α[group[t]]`.
"""
function simulate(fit::_ScalarMuFit, n::Integer; rng::AbstractRNG = default_rng(),
                  offset = nothing)
    fam, link = _sim_family(fit)
    p, K = size(fit.Λ)
    off = _sim_offset(fit, n, offset)
    Y = Matrix{_sim_eltype(fam)}(undef, p, n)
    @inbounds for s in 1:n
        η = fit.β .+ fit.Λ * randn(rng, K)
        off === nothing || (η .+= view(off, :, s))
        for t in 1:p
            μ = linkinv(link, _clamp_eta(link, η[t]))
            Y[t, s] = _cov_sample(fam, μ, 1, rng)
        end
    end
    return Y
end

"""
    simulate(fit::BinomialFit, n; N=nothing, X_lv=nothing,
             rng=Random.default_rng(), offset=nothing) -> p×n matrix

Binomial simulation. Pass trial counts as `N` (p×n) to override the fit. Without
`N`, the draws use the trial counts of the fit: the training matrix when `n` is the
training number of sites, and at another `n` each trait's own count when that count is
the same at every training site (so a fit with one trial per cell draws 0s and 1s at
any `n`). When the counts differ between sites and `n` is not the training number, `N`
is needed (`ArgumentError`). An AGHQ fit reuses the trials in its integration data at
the training `n`; at another `n` it needs `N` unless every count is one.
For fits that used `X_lv`, pass the matching `n×q_lv` predictor matrix; the
simulator draws `z_total = X_lv * alpha_lv + z` with `z ~ N(0, I_K)`.

`offset` is a known additive term in `η` (p×n). On a Laplace fit it replaces the stored
training offset (wrong shape: `DimensionMismatch`; non-finite: `ArgumentError`); with no
`offset`, the stored training offset is used when `n` is the training site count, and any
other `n` on a Laplace offset fit throws an `ArgumentError`. On an AGHQ fit with a
non-zero stored offset, simulating a different number of sites than the fit needs an
explicit `offset` (`ArgumentError`), and a non-finite or wrongly shaped `offset` is
refused.
"""
function simulate(fit::BinomialFit, n::Integer;
                  N::Union{Nothing, AbstractMatrix} = nothing,
                  X_lv::Union{Nothing, AbstractMatrix} = nothing,
                  rng::AbstractRNG = default_rng(),offset=nothing)
    if _is_binomial_aghq(fit)
        X_lv===nothing || throw(ArgumentError("AGHQ loadings-only simulation does not use X_lv"))
        return _binomial_aghq_simulate(fit,n;N=N,rng=rng,offset=offset)
    end
    p, K = size(fit.Λ)
    Nm = _binomial_trials(fit, n, N, "simulate")
    Zmean = if fit.alpha_lv === nothing
        X_lv === nothing || throw(ArgumentError(
            "this BinomialFit was not made with X_lv; do not pass X_lv to simulate"))
        zeros(Float64, n, K)
    else
        X_lv === nothing && throw(ArgumentError(
            "this BinomialFit used X_lv; pass the matching X_lv to simulate"))
        size(X_lv, 1) == n ||
            throw(ArgumentError("X_lv first dim ($(size(X_lv, 1))) must equal n ($n)"))
        size(X_lv, 2) == size(fit.alpha_lv, 1) ||
            throw(ArgumentError(
                "X_lv second dim ($(size(X_lv, 2))) must equal fitted alpha_lv rows ($(size(fit.alpha_lv, 1)))"))
        _lv_score_mean(X_lv, fit.alpha_lv)
    end
    off = _sim_offset(fit, n, offset)
    Y = Matrix{Int}(undef, p, n)
    @inbounds for s in 1:n
        z_total = Zmean[s, :] .+ randn(rng, K)
        η = fit.β .+ fit.Λ * z_total
        off === nothing || (η .+= view(off, :, s))
        for t in 1:p
            μ = clamp(linkinv(fit.link, _clamp_eta(η[t])), 1e-12, 1 - 1e-12)
            Y[t, s] = rand(rng, Binomial(Nm[t, s], μ))
        end
    end
    return Y
end

function _laplace_poisson_simulation_offset(fit::PoissonFit, n::Integer, offset)
    p = size(fit.Λ, 1)
    stored = fit.offset
    if offset !== nothing
        return Matrix{Float64}(_normalize_offset(offset, p, n; caller = "simulate"))
    end
    stored === nothing && return nothing
    any(v -> isfinite(v) && !iszero(v), stored) || return nothing
    if size(stored, 2) == n
        # A masked fit may hold a non-finite offset at an unobserved cell; refuse it, as
        # `_laplace_prediction_offset` does, rather than draw from a NaN mean.
        all(isfinite, stored) || throw(ArgumentError(
            "simulate: the stored training offset is non-finite at some cells (the unobserved " *
            "cells of a masked fit), so those cells cannot be simulated. " *
            "Pass simulate(fit, n; offset = O), O a finite $(p)×$(n) matrix."))
        return stored
    end
    # Homogeneous training offset (e.g. fill(η₀, p, n)): reuse on any site count.
    if all(isfinite, stored) && all(stored .== stored[1, 1])
        return fill(stored[1, 1], p, n)
    end
    throw(ArgumentError(
        "simulate: this fit was made with an offset, and n ($n) differs from the training " *
        "site count ($(size(stored, 2))), so the stored training offset does not apply. " *
        "Pass simulate(fit, n; offset = O), O a $(p)×$(n) matrix."))
end

"""
    simulate(fit::PoissonFit, n; X_lv=nothing, rng=Random.default_rng(),
             offset=nothing) -> p×n matrix

Poisson simulation. For fits that used `X_lv`, pass the matching n×`q_lv` predictor
matrix; the simulator draws `z_total = X_lv * alpha_lv + z` with `z ~ N(0, I_K)`.
Without `X_lv` this reduces to the ordinary scalar-μ Poisson draw (identical RNG
stream).

`offset` is a known additive term in `η` (p×n). On a Laplace fit made with an
offset, `simulate(fit, n)` at the training site count uses the stored training offset
(the same term as [`predict`](@ref)); a constant one is reused at any `n`. Otherwise pass
an explicit `offset` (p×n), which always replaces the stored one; without it, another `n`
or a stored non-zero offset that is non-finite at masked cells throws an `ArgumentError`. On an
AGHQ fit with a non-zero stored offset, simulating a different number of sites than the
fit needs an explicit `offset` (`ArgumentError`). A non-finite or wrongly shaped `offset`
is refused.
"""
function simulate(fit::PoissonFit, n::Integer;
                  X_lv::Union{Nothing, AbstractMatrix} = nothing,
                  rng::AbstractRNG = default_rng(),offset=nothing)
    if _is_poisson_aghq(fit)
        X_lv===nothing || throw(ArgumentError("AGHQ loadings-only simulation does not use X_lv"))
        return _poisson_aghq_simulate(fit,n;rng=rng,offset=offset)
    end
    off = _laplace_poisson_simulation_offset(fit, n, offset)
    fam, link = _sim_family(fit)
    p, K = size(fit.Λ)
    Zmean = if fit.alpha_lv === nothing
        X_lv === nothing || throw(ArgumentError(
            "this PoissonFit was not made with X_lv; do not pass X_lv to simulate"))
        zeros(Float64, n, K)
    else
        X_lv === nothing && throw(ArgumentError(
            "this PoissonFit used X_lv; pass the matching X_lv to simulate"))
        size(X_lv, 1) == n ||
            throw(ArgumentError("X_lv first dim ($(size(X_lv, 1))) must equal n ($n)"))
        size(X_lv, 2) == size(fit.alpha_lv, 1) ||
            throw(ArgumentError(
                "X_lv second dim ($(size(X_lv, 2))) must equal fitted alpha_lv rows ($(size(fit.alpha_lv, 1)))"))
        _lv_score_mean(X_lv, fit.alpha_lv)
    end
    Y = Matrix{_sim_eltype(fam)}(undef, p, n)
    @inbounds for s in 1:n
        z_total = Zmean[s, :] .+ randn(rng, K)
        η = fit.β .+ fit.Λ * z_total
        off !== nothing && (η .+= view(off, :, s))
        for t in 1:p
            μ = linkinv(link, _clamp_eta(link, η[t]))
            Y[t, s] = _cov_sample(fam, μ, 1, rng)
        end
    end
    return Y
end

"""
    simulate(fit::NBFit, n; X_lv=nothing, rng=Random.default_rng(),
             offset=nothing) -> p×n matrix

Negative-binomial (NB2) simulation. For fits that used `X_lv`, pass the matching
n×`q_lv` predictor matrix; `z_total = X_lv * alpha_lv + z`. Without `X_lv` this
reduces to the ordinary scalar-μ NB2 draw (identical RNG stream).

`offset` (optional, p×n) is a known additive term in `η`, replacing the stored training
offset of a fit made with one; with none given, a fit made with an offset is simulated at
its training site count only (`ArgumentError` otherwise). Wrong shape: `DimensionMismatch`.
"""
function simulate(fit::NBFit, n::Integer;
                  X_lv::Union{Nothing, AbstractMatrix} = nothing,
                  rng::AbstractRNG = default_rng(), offset = nothing)
    fam, link = _sim_family(fit)
    p, K = size(fit.Λ)
    Zmean = if fit.alpha_lv === nothing
        X_lv === nothing || throw(ArgumentError(
            "this NBFit was not made with X_lv; do not pass X_lv to simulate"))
        zeros(Float64, n, K)
    else
        X_lv === nothing && throw(ArgumentError(
            "this NBFit used X_lv; pass the matching X_lv to simulate"))
        size(X_lv, 1) == n ||
            throw(ArgumentError("X_lv first dim ($(size(X_lv, 1))) must equal n ($n)"))
        size(X_lv, 2) == size(fit.alpha_lv, 1) ||
            throw(ArgumentError(
                "X_lv second dim ($(size(X_lv, 2))) must equal fitted alpha_lv rows ($(size(fit.alpha_lv, 1)))"))
        _lv_score_mean(X_lv, fit.alpha_lv)
    end
    off = _sim_offset(fit, n, offset)
    Y = Matrix{_sim_eltype(fam)}(undef, p, n)
    @inbounds for s in 1:n
        z_total = Zmean[s, :] .+ randn(rng, K)
        η = fit.β .+ fit.Λ * z_total
        off === nothing || (η .+= view(off, :, s))
        for t in 1:p
            μ = linkinv(link, _clamp_eta(link, η[t]))
            Y[t, s] = _cov_sample(fam, μ, 1, rng)
        end
    end
    return Y
end

"""
    simulate(fit::GammaFit, n; X_lv=nothing, rng=Random.default_rng(),
             offset=nothing) -> p×n matrix

Gamma simulation (positive continuous). For fits that used `X_lv`, pass the
matching n×`q_lv` predictor matrix; `z_total = X_lv * alpha_lv + z`. Without `X_lv`
this reduces to the ordinary scalar-μ Gamma draw (identical RNG stream).

`offset` (optional, p×n) is a known additive term in `η`, replacing the stored training
offset of a fit made with one; with none given, a fit made with an offset is simulated at
its training site count only (`ArgumentError` otherwise). Wrong shape: `DimensionMismatch`.
"""
function simulate(fit::GammaFit, n::Integer;
                  X_lv::Union{Nothing, AbstractMatrix} = nothing,
                  rng::AbstractRNG = default_rng(), offset = nothing)
    fam, link = _sim_family(fit)
    p, K = size(fit.Λ)
    Zmean = if fit.alpha_lv === nothing
        X_lv === nothing || throw(ArgumentError(
            "this GammaFit was not made with X_lv; do not pass X_lv to simulate"))
        zeros(Float64, n, K)
    else
        X_lv === nothing && throw(ArgumentError(
            "this GammaFit used X_lv; pass the matching X_lv to simulate"))
        size(X_lv, 1) == n ||
            throw(ArgumentError("X_lv first dim ($(size(X_lv, 1))) must equal n ($n)"))
        size(X_lv, 2) == size(fit.alpha_lv, 1) ||
            throw(ArgumentError(
                "X_lv second dim ($(size(X_lv, 2))) must equal fitted alpha_lv rows ($(size(fit.alpha_lv, 1)))"))
        _lv_score_mean(X_lv, fit.alpha_lv)
    end
    off = _sim_offset(fit, n, offset)
    Y = Matrix{_sim_eltype(fam)}(undef, p, n)
    @inbounds for s in 1:n
        z_total = Zmean[s, :] .+ randn(rng, K)
        η = fit.β .+ fit.Λ * z_total
        off === nothing || (η .+= view(off, :, s))
        for t in 1:p
            μ = linkinv(link, _clamp_eta(link, η[t]))
            Y[t, s] = _cov_sample(fam, μ, 1, rng)
        end
    end
    return Y
end

# Grouped-shape Gamma (the fit of `gllvm(@formula(y ~ 1), ...; family = Gamma())`, #2332): the
# `GammaFit` draw with trait t's shape `α[group[t]]`, on the same RNG stream.
function simulate(fit::GammaGroupedFit, n::Integer; rng::AbstractRNG = default_rng(),
                  offset = nothing)
    p, K = size(fit.Λ)
    link = fit.link
    fams = [Gamma(fit.α[g], 1.0) for g in fit.group]
    off = _sim_offset(fit, n, offset)
    Y = Matrix{Float64}(undef, p, n)
    @inbounds for s in 1:n
        η = fit.β .+ fit.Λ * randn(rng, K)
        off === nothing || (η .+= view(off, :, s))
        for t in 1:p
            μ = linkinv(link, _clamp_eta(link, η[t]))
            Y[t, s] = _cov_sample(fams[t], μ, 1, rng)
        end
    end
    return Y
end

"""
    simulate(fit::BetaFit, n; X_lv=nothing, rng=Random.default_rng(),
             offset=nothing) -> p×n matrix

Beta simulation (proportions in (0,1)). For fits that used `X_lv`, pass the
matching n×`q_lv` predictor matrix; `z_total = X_lv * alpha_lv + z`. Without `X_lv`
this reduces to the ordinary scalar-μ Beta draw (identical RNG stream).

`offset` (optional, p×n) is a known additive term in `η`, replacing the stored training
offset of a fit made with one; with none given, a fit made with an offset is simulated at
its training site count only (`ArgumentError` otherwise). Wrong shape: `DimensionMismatch`.
"""
function simulate(fit::BetaFit, n::Integer;
                  X_lv::Union{Nothing, AbstractMatrix} = nothing,
                  rng::AbstractRNG = default_rng(), offset = nothing)
    fam, link = _sim_family(fit)
    p, K = size(fit.Λ)
    Zmean = if fit.alpha_lv === nothing
        X_lv === nothing || throw(ArgumentError(
            "this BetaFit was not made with X_lv; do not pass X_lv to simulate"))
        zeros(Float64, n, K)
    else
        X_lv === nothing && throw(ArgumentError(
            "this BetaFit used X_lv; pass the matching X_lv to simulate"))
        size(X_lv, 1) == n ||
            throw(ArgumentError("X_lv first dim ($(size(X_lv, 1))) must equal n ($n)"))
        size(X_lv, 2) == size(fit.alpha_lv, 1) ||
            throw(ArgumentError(
                "X_lv second dim ($(size(X_lv, 2))) must equal fitted alpha_lv rows ($(size(fit.alpha_lv, 1)))"))
        _lv_score_mean(X_lv, fit.alpha_lv)
    end
    off = _sim_offset(fit, n, offset)
    Y = Matrix{_sim_eltype(fam)}(undef, p, n)
    @inbounds for s in 1:n
        z_total = Zmean[s, :] .+ randn(rng, K)
        η = fit.β .+ fit.Λ * z_total
        off === nothing || (η .+= view(off, :, s))
        for t in 1:p
            μ = linkinv(link, _clamp_eta(link, η[t]))
            Y[t, s] = _cov_sample(fam, μ, 1, rng)
        end
    end
    return Y
end

"""
    simulate(fit::OrdinalFit, n; X_lv=nothing, rng=Random.default_rng()) -> p×n matrix

Ordinal simulation from a shared-cutpoint cumulative-link fit. For fits that
used `X_lv`, pass the matching n×`q_lv` predictor matrix; the simulator draws
`z_total = X_lv * alpha_lv + z` with `z ~ N(0, I_K)`.
"""
function simulate(fit::OrdinalFit, n::Integer;
                  X_lv::Union{Nothing, AbstractMatrix} = nothing,
                  rng::AbstractRNG = default_rng())
    p, K = size(fit.Λ)
    Zmean = if fit.alpha_lv === nothing
        X_lv === nothing || throw(ArgumentError(
            "this OrdinalFit was not made with X_lv; do not pass X_lv to simulate"))
        zeros(Float64, n, K)
    else
        X_lv === nothing && throw(ArgumentError(
            "this OrdinalFit used X_lv; pass the matching X_lv to simulate"))
        size(X_lv, 1) == n ||
            throw(ArgumentError("X_lv first dim ($(size(X_lv, 1))) must equal n ($n)"))
        size(X_lv, 2) == size(fit.alpha_lv, 1) ||
            throw(ArgumentError(
                "X_lv second dim ($(size(X_lv, 2))) must equal fitted alpha_lv rows ($(size(fit.alpha_lv, 1)))"))
        _lv_score_mean(X_lv, fit.alpha_lv)
    end
    Y = Matrix{Int}(undef, p, n)
    @inbounds for s in 1:n
        z_total = Zmean[s, :] .+ randn(rng, K)
        η = fit.Λ * z_total
        for t in 1:p
            probs = [_ord_prob(c, η[t], fit.τ, fit.link) for c in 1:fit.C]
            Y[t, s] = rand(rng, Categorical(probs ./ sum(probs)))
        end
    end
    return Y
end

"""
    simulate(fit::OrdinalPerTraitFit, n; rng=Random.default_rng()) -> p×n matrix

Ordinal simulation with per-trait cutpoints: draw `z ~ N(0, I_K)` per site,
`η = β + Λ z`, and sample each trait's category from its cumulative-link
probabilities.
"""
function simulate(fit::OrdinalPerTraitFit, n::Integer; rng::AbstractRNG = default_rng())
    p, K = size(fit.Λ)
    C = fit.C
    Y = Matrix{Int}(undef, p, n)
    @inbounds for s in 1:n
        η = fit.β .+ fit.Λ * randn(rng, K)
        for t in 1:p
            τt = _trait_cutpoints(fit.τ, C, t)
            u = rand(rng)
            cum = 0.0
            cat = C[t]
            for c in 1:C[t]
                cum += _ord_prob(c, η[t], τt, fit.link)
                if u <= cum
                    cat = c
                    break
                end
            end
            Y[t, s] = cat
        end
    end
    return Y
end

"""
    simulate(fit::MultinomialFit, n; rng=Random.default_rng()) -> 1×n matrix

Simulate integer categories `1:K` i.i.d. from the fitted intercept-only FE softmax
(`η₁≡0` at the covariate reference `x = 0`). Covariate fits are refused: new sites
need covariate values that `simulate(fit, n)` does not accept.
"""
function simulate(fit::MultinomialFit, n::Integer; rng::AbstractRNG = default_rng())
    p_cov = size(fit.γ, 2)
    p_cov > 0 && throw(ArgumentError(
        "simulate(fit::MultinomialFit, n) applies to intercept-only fits; " *
        "this fit used site covariates (new-unit simulation needs covariate values " *
        "not accepted on this route)"))
    probs = _multinomial_category_probs(fit.β, fit.γ, Float64[])
    n >= 1 || throw(ArgumentError("simulate: n must be ≥ 1 (got $n)"))
    Y = Matrix{Int}(undef, 1, n)
    d = Distributions.Categorical(probs)
    @inbounds for i in 1:n
        Y[1, i] = rand(rng, d)
    end
    return Y
end

"""
    simulate(fit::StudentTFit, n; rng=Random.default_rng()) -> p×n matrix

Simulate from a fitted Student-t GLLVM (heavy-tailed continuous, fixed `ν`,
identity link): a new latent `z_s ~ N(0, I_K)` per site, `η = β + Λ z`, location
`μ = η` (identity link), and each response drawn as `μ + σ · t`, `t ~ TDist(ν)` —
the exact sampling inverse of the location–scale t density. Pass a fixed `rng` to
reproduce.
"""
function simulate(fit::StudentTFit, n::Integer; rng::AbstractRNG = default_rng())
    p, K = size(fit.Λ)
    Y = Matrix{Float64}(undef, p, n)
    @inbounds for s in 1:n
        η = fit.β .+ fit.Λ * randn(rng, K)
        for t in 1:p
            μ = linkinv(fit.link, _clamp_eta(fit.link, η[t]))
            σ_t = fit.σ isa Real ? fit.σ : fit.σ[t]
            ν_t = fit.ν isa Real ? fit.ν : fit.ν[t]
            Y[t, s] = μ + σ_t * rand(rng, TDist(ν_t))
        end
    end
    return Y
end

# One Tweedie (compound Poisson–Gamma, 1 < p < 2) draw at mean μ, dispersion φ,
# power p: N ~ Poisson(λ), λ = μ^{2−p}/(φ(2−p)); y = 0 if N = 0, else
# y ~ Gamma(N·α, scale = φ(p−1)μ^{p−1}), α = (2−p)/(p−1).
function _tweedie_sample(μ::Real, φ::Real, p::Real, rng::AbstractRNG)
    μ = max(float(μ), 1e-12); φ = float(φ); p = float(p)
    λ = μ^(2.0 - p) / (φ * (2.0 - p))
    N = rand(rng, Poisson(λ))
    N == 0 && return 0.0
    α = (2.0 - p) / (p - 1.0)
    scale = φ * (p - 1.0) * μ^(p - 1.0)
    return rand(rng, Gamma(N * α, scale))
end

"""
    simulate(fit::COMPoissonFit, n; rng=Random.default_rng()) -> p×n matrix

Simulate a fresh `p×n` integer count matrix from a fitted Conway–Maxwell–Poisson
GLLVM: a new latent `z_s ~ N(0, I_K)` per site, `η = β + Λ z`, and each trait
count drawn from the CMP at rate `λ = exp(η)` and fitted dispersion `ν` (inversion
on the truncated normalised pmf shared with the likelihood, or on the counts around
the mode when that mode is near or above the likelihood's 10,000-term cap). A count
distribution too wide to enumerate raises an `ArgumentError`. Pass a fixed `rng`
to reproduce.
"""
function simulate(fit::COMPoissonFit, n::Integer; rng::AbstractRNG = default_rng())
    p, K = size(fit.Λ)
    Y = Matrix{Int}(undef, p, n)
    @inbounds for s in 1:n
        η = fit.β .+ fit.Λ * randn(rng, K)
        for t in 1:p
            Y[t, s] = _compoisson_sample(rng, η[t], fit.ν)
        end
    end
    return Y
end

"""
    simulate(fit::LognormalFit, n; rng=Random.default_rng(), offset=nothing) -> p×n matrix

Draw fresh positive responses from the fitted one-part Lognormal GLLVM,
`log y = β + offset + Λ z + ε`.

`offset` (optional, p×n) is a known additive term in `η`, replacing the stored training
offset of a fit made with one; with none given, a fit made with an offset is simulated at
its training site count only (`ArgumentError` otherwise). Wrong shape: `DimensionMismatch`.
"""
function simulate(fit::LognormalFit, n::Integer; rng::AbstractRNG = default_rng(),
                  offset = nothing)
    p, K = size(fit.Λ)
    off = _sim_offset(fit, n, offset)
    Y = Matrix{Float64}(undef, p, n)
    σ = fit.σ
    @inbounds for s in 1:n
        η = fit.β .+ fit.Λ * randn(rng, K)
        off === nothing || (η .+= view(off, :, s))
        for t in 1:p
            Y[t, s] = rand(rng, LogNormal(η[t], σ))
        end
    end
    return Y
end

"""
    simulate(fit::OrderedBetaFit, n; rng=Random.default_rng()) -> p×n matrix

Draw a fresh `p×n` ordered-beta response matrix: per site, draw `z ~ N(0,I_K)`,
form `η = β + Λ z`, then sample each trait's `0`, interior `Beta`, or `1` mass
from the fitted cutpoints and precision.
"""
function simulate(fit::OrderedBetaFit, n::Integer; rng::AbstractRNG = default_rng())
    p, K = size(fit.Λ)
    Y = Matrix{Float64}(undef, p, n)
    @inbounds for s in 1:n
        z = randn(rng, K)
        η = fit.β .+ fit.Λ * z
        for t in 1:p
            Y[t, s] = _ob_sample(1.0, η[t], fit.c0, fit.c1, fit.φ, rng)
        end
    end
    return Y
end

"""
    simulate(fit::DeltaLogNormalFit, n; rng=Random.default_rng(), offset=nothing) -> p×n matrix

`offset` (optional, p×n) is a known additive term in `η`, replacing the stored training
offset of a fit made with one; with none given, a fit made with an offset is simulated at
its training site count only (`ArgumentError` otherwise). Wrong shape: `DimensionMismatch`.
"""
function simulate(fit::DeltaLogNormalFit, n::Integer; rng::AbstractRNG = default_rng(),
                  offset = nothing)
    p, K = size(fit.Λc)
    off = _sim_offset(fit, n, offset)
    Y = Matrix{Float64}(undef, p, n)
    @inbounds for s in 1:n
        ηc = fit.βc .+ fit.Λc * randn(rng, K)
        off === nothing || (ηc .+= view(off, :, s))
        π = _delta_occurrence(fit, reshape(ηc, p, 1))
        for t in 1:p
            if rand(rng) > π[t]
                Y[t, s] = 0.0
            else
                σt = fit.σ isa Real ? fit.σ : fit.σ[t]
                Y[t, s] = rand(rng, LogNormal(ηc[t], σt))
            end
        end
    end
    return Y
end

"""
    simulate(fit::DeltaGammaFit, n; rng=Random.default_rng(), offset=nothing) -> p×n matrix

`offset` (optional, p×n) is a known additive term in `η`, replacing the stored training
offset of a fit made with one; with none given, a fit made with an offset is simulated at
its training site count only (`ArgumentError` otherwise). Wrong shape: `DimensionMismatch`.
"""
function simulate(fit::DeltaGammaFit, n::Integer; rng::AbstractRNG = default_rng(),
                  offset = nothing)
    p, K = size(fit.Λc)
    off = _sim_offset(fit, n, offset)
    Y = Matrix{Float64}(undef, p, n)
    @inbounds for s in 1:n
        ηc = fit.βc .+ fit.Λc * randn(rng, K)
        off === nothing || (ηc .+= view(off, :, s))
        π = _delta_occurrence(fit, reshape(ηc, p, 1))
        for t in 1:p
            if rand(rng) > π[t]
                Y[t, s] = 0.0
            else
                αt = fit.α isa Real ? fit.α : fit.α[t]
                μ = exp(ηc[t])
                Y[t, s] = rand(rng, Gamma(αt, μ / αt))
            end
        end
    end
    return Y
end

"""
    simulate(fit::ZiFit, n; rng=Random.default_rng()) -> p×n matrix

Parametric simulation for a gllvmTMB-style `zi_*` fit: structural zero with
probability `zi_t`, otherwise a draw from the active count family at `η^c`.
For `zi_binomial`, trial counts cycle the columns of the fitted `trials` matrix.
"""
function simulate(fit::ZiFit, n::Integer; rng::AbstractRNG = default_rng())
    p, K = size(fit.Λ)
    Y = Matrix{Int}(undef, p, n)
    ncol = fit.trials === nothing ? 1 : size(fit.trials, 2)
    @inbounds for s in 1:n
        col = mod1(s, ncol)
        ηc = fit.β .+ fit.Λ * randn(rng, K)
        for t in 1:p
            π = fit.zi[t]
            if rand(rng) < π
                Y[t, s] = 0
            elseif fit.family === :zi_poisson
                Y[t, s] = rand(rng, Poisson(exp(ηc[t])))
            elseif fit.family === :zi_nbinom2
                φ = fit.phi[t]
                μ = exp(ηc[t])
                Y[t, s] = rand(rng, _nb2_sampler(μ, φ))
            else
                Nt = fit.trials[t, col]
                μ = inv(1 + exp(-ηc[t]))
                Y[t, s] = rand(rng, Binomial(Nt, μ))
            end
        end
    end
    return Y
end

"""
    simulate(fit::TweedieFit, n; rng=Random.default_rng(), offset=nothing) -> p×n matrix

Simulate a fresh response matrix from a fitted Tweedie GLLVM (compound Poisson–
Gamma, power `1 < p < 2`): a new latent `z_s ~ N(0, I_K)` per site, `η = β + Λ z`,
`μ = linkinv(link, η)`, and each response drawn from the compound Poisson–Gamma at
`(μ, φ, p)` — a point mass at `0` plus a positive continuous part. Pass a fixed
`rng` to reproduce.

On a fit made with an `offset`, `η = β + offset + Λ z`: the stored training offset when
`n` is the training number of sites, otherwise the `offset` you pass (a different `n`
without one is an `ArgumentError`).
"""
function simulate(fit::TweedieFit, n::Integer; rng::AbstractRNG = default_rng(),
                  offset = nothing)
    p, K = size(fit.Λ)
    O = _laplace_prediction_offset(fit.offset, zeros(p, n), offset, nothing, "simulate")
    Y = Matrix{Float64}(undef, p, n)
    @inbounds for s in 1:n
        η = fit.β .+ fit.Λ * randn(rng, K)
        O === nothing || (η .+= view(O, :, s))
        for t in 1:p
            μ = linkinv(fit.link, _clamp_eta(fit.link, η[t]))
            Y[t, s] = _tweedie_sample(μ, fit.φ, fit.p, rng)
        end
    end
    return Y
end

# Count offset on two-part fits (`HurdleNBFit`, `HurdlePoissonFit`, `ZIPFit`, `ZINBFit`,
# `ZIBFit`): only the stored p×n training matrix applies, and `n` must match its site count.
function _twopart_sim_offset(fit, n::Integer)
    off = fit.offset
    off === nothing && return nothing
    p = size(fit.Λc, 1)
    (size(off, 1) == p && size(off, 2) == n) ||
        throw(ArgumentError(
            "stored training offset is $(p)×$(size(off, 2)); simulate with n=$(size(off, 2)) or refit without an offset"))
    return off
end

"""
    simulate(fit::HurdleNBFit, n; rng=Random.default_rng()) -> p×n matrix

Hurdle-NB simulation: `π_t = logistic(β^z_t)`; on occurrence, sample from a
zero-truncated NB2 at `exp(η^c_t)` (otherwise `0`). Uses the training count offset
when the fit stored one (`n` must match that matrix). Pass a fixed `rng` to reproduce.
"""
function simulate(fit::HurdleNBFit, n::Integer; rng::AbstractRNG = default_rng())
    offset = _twopart_sim_offset(fit, n)
    p, K = size(fit.Λc)
    Y = zeros(Int, p, n)
    r = fit.r
    @inbounds for s in 1:n
        ηc = fit.βc .+ fit.Λc * randn(rng, K) .+ _ci_offcol(offset, s)
        for t in 1:p
            π = inv(1 + exp(-fit.βz[t]))
            rand(rng) < π && (Y[t, s] = _rand_ztnb(rng, r, exp(ηc[t])))
        end
    end
    return Y
end

"""
    simulate(fit::BetaBinomialGroupedFit, n; N=nothing,
             rng=Random.default_rng()) -> p×n matrix

Beta–binomial (grouped dispersion) simulation at trial counts `N` (default all-ones).
Per site draw `z ~ N(0, I_K)`, form `η = β + Λ z`, draw species success probability
from `Beta(μ φ_g, (1−μ) φ_g)` with `φ_g = φ[group[t]]`, then `Binomial(N, p)`.
"""
function simulate(fit::BetaBinomialGroupedFit, n::Integer;
                  N::Union{Nothing, AbstractMatrix} = nothing,
                  rng::AbstractRNG = default_rng())
    p, K = size(fit.Λ)
    link = fit.link
    group = fit.group
    Nm = N === nothing ? fill(1, p, n) : N
    size(Nm) == (p, n) ||
        throw(ArgumentError("N must be p×n ($(p)×$(n)); got $(size(Nm))"))
    Y = Matrix{Int}(undef, p, n)
    @inbounds for s in 1:n
        η = fit.β .+ fit.Λ * randn(rng, K)
        for t in 1:p
            μ = clamp(linkinv(link, _clamp_eta(η[t])), 1e-12, 1 - 1e-12)
            φ = fit.φ[group[t]]
            pdraw = clamp(rand(rng, Beta(μ * φ, (1 - μ) * φ)), 1e-12, 1 - 1e-12)
            Y[t, s] = rand(rng, Binomial(Nm[t, s], pdraw))
        end
    end
    return Y
end

"""
    simulate(fit::ZIPFit, n; rng=Random.default_rng()) -> p×n matrix

Zero-inflated Poisson simulation: per site draw `z ~ N(0, I_K)`, form the count
linear predictor `η^c = β^c + Λ^c z` (plus the stored training offset when
present), structural zero with probability `π_t = logistic(β^z_t)`, otherwise
`Poisson(exp(η^c_t))`. Pass a fixed `rng` to reproduce.
"""
function simulate(fit::ZIPFit, n::Integer; rng::AbstractRNG = default_rng())
    offset = _twopart_sim_offset(fit, n)
    p, K = size(fit.Λc)
    Y = zeros(Int, p, n)
    @inbounds for s in 1:n
        ηc = fit.βc .+ fit.Λc * randn(rng, K) .+ _ci_offcol(offset, s)
        for t in 1:p
            π = inv(1 + exp(-fit.βz[t]))
            Y[t, s] = rand(rng) < π ? 0 : rand(rng, Poisson(exp(ηc[t])))
        end
    end
    return Y
end

"""
    simulate(fit::ZINBFit, n; rng=Random.default_rng()) -> p×n matrix

Zero-inflated NB2 simulation. As [`simulate(::ZIPFit, …)`](@ref), with count draws
`NegativeBinomial(r, r/(r+μ))` at `μ = exp(η^c_t)` (`Poisson(μ)` at the Poisson limit of `r`).
"""
function simulate(fit::ZINBFit, n::Integer; rng::AbstractRNG = default_rng())
    offset = _twopart_sim_offset(fit, n)
    p, K = size(fit.Λc)
    Y = zeros(Int, p, n)
    r = fit.r
    @inbounds for s in 1:n
        ηc = fit.βc .+ fit.Λc * randn(rng, K) .+ _ci_offcol(offset, s)
        for t in 1:p
            π = inv(1 + exp(-fit.βz[t]))
            μ = exp(ηc[t])
            Y[t, s] = rand(rng) < π ? 0 :
                      rand(rng, _nb2_sampler(μ, r))
        end
    end
    return Y
end

"""
    simulate(fit::HurdlePoissonFit, n; rng=Random.default_rng()) -> p×n matrix

Hurdle-Poisson simulation: `π_t = logistic(β^z_t)`; if the occurrence draw passes,
sample from a zero-truncated Poisson at `exp(η^c_t)` (otherwise `0`). Pass a fixed
`rng` to reproduce.
"""
function simulate(fit::HurdlePoissonFit, n::Integer; rng::AbstractRNG = default_rng())
    offset = _twopart_sim_offset(fit, n)
    p, K = size(fit.Λc)
    Y = zeros(Int, p, n)
    @inbounds for s in 1:n
        ηc = fit.βc .+ fit.Λc * randn(rng, K) .+ _ci_offcol(offset, s)
        for t in 1:p
            π = inv(1 + exp(-fit.βz[t]))
            rand(rng) < π && (Y[t, s] = _rand_ztpois(rng, exp(ηc[t])))
        end
    end
    return Y
end

"""
    simulate(fit::ZIBFit, n; rng=Random.default_rng()) -> p×n matrix

Zero-inflated binomial simulation at `N` trials per cell (from the fit): structural
zero with probability `π_t = logistic(β^z_t)`, otherwise `Binomial(N, logistic(η^c_t))`.
Uses the stored training offset when present. Pass a fixed `rng` to reproduce.
"""
function simulate(fit::ZIBFit, n::Integer; rng::AbstractRNG = default_rng())
    offset = _twopart_sim_offset(fit, n)
    p, K = size(fit.Λc)
    Ntr = fit.N
    Y = zeros(Int, p, n)
    @inbounds for s in 1:n
        ηc = fit.βc .+ fit.Λc * randn(rng, K) .+ _ci_offcol(offset, s)
        for t in 1:p
            π = inv(1 + exp(-fit.βz[t]))
            μ = inv(1 + exp(-ηc[t]))
            Y[t, s] = rand(rng) < π ? 0 : rand(rng, Binomial(Ntr, μ))
        end
    end
    return Y
end

# Recover the right-censoring rule stored in `fit.Nc` (`0` = exact count, `C ≥ 1`
# = right-censored at `C`), with `fit.Yc` holding the exact counts. A limit is a
# threshold of its trait only when every exact count of that trait is below it;
# otherwise the limits belong to single cells. A single positive limit is applied
# to every trait, unless some trait without a censored cell has an exact count at
# or above it. Distinct per-trait limits are kept per trait; a trait with no
# censored training cell then stays uncensored. Per-cell limits cannot be mapped
# onto a new site count.
function _censpois_recover_limits(Nc::AbstractMatrix{<:Integer}, Yc::AbstractMatrix{<:Integer})
    p, ntrain = size(Nc)
    Ct = zeros(Int, p)
    mixed_trait = false
    positives = Int[]
    @inbounds for t in 1:p
        seen = 0
        for s in 1:ntrain
            C = Int(Nc[t, s])
            C == 0 && continue
            C ≥ 1 || throw(ArgumentError(
                "simulate: stored censoring limit must be 0 or C ≥ 1; got $C at trait $t"))
            push!(positives, C)
            if seen == 0
                seen = C
            elseif seen != C
                mixed_trait = true
            end
        end
        Ct[t] = seen
        seen == 0 && continue
        for s in 1:ntrain
            Nc[t, s] == 0 && Yc[t, s] ≥ seen && (mixed_trait = true)
        end
    end
    isempty(positives) && return (:none, Ct)
    mixed_trait && return (:cell, Ct)
    uniq = unique(positives)
    if length(uniq) == 1 && all(s -> Nc[s] != 0 || Yc[s] < uniq[1], eachindex(Nc, Yc))
        fill!(Ct, uniq[1])
        return (:scalar, Ct)
    end
    return (:trait, Ct)
end

function _censpois_check_N(N::AbstractMatrix, p::Integer, n::Integer)
    size(N) == (p, n) || throw(DimensionMismatch(
        "simulate: N must be $(p)×$(n); got $(size(N))"))
    Nm = Matrix{Int}(N)
    @inbounds for s in 1:n, t in 1:p
        ni = Nm[t, s]
        (ni == 0 || ni ≥ 1) || throw(ArgumentError(
            "simulate: N must be 0 (uncensored) or C ≥ 1 (right-censored); got $ni at ($t,$s)"))
    end
    return Nm
end

function _censpois_sim_design(fit::CensoredPoissonFit, n::Integer; N = nothing, censored = nothing)
    p = size(fit.Λ, 1)
    ntrain = size(fit.Nc, 2)
    N !== nothing && censored !== nothing && throw(ArgumentError(
        "simulate: pass either N or censored, not both"))
    N !== nothing && return _censpois_check_N(N, p, n)

    kind, Ct = _censpois_recover_limits(fit.Nc, fit.Yc)
    if censored !== nothing
        size(censored) == (p, n) || throw(DimensionMismatch(
            "simulate: censored must be $(p)×$(n); got $(size(censored))"))
        if kind === :cell && n != ntrain
            throw(ArgumentError(
                "simulate: this fit has per-site censoring limits that cannot be mapped " *
                "onto $n sites (training site count is $ntrain). Pass N = a $(p)×$(n) " *
                "matrix of limits (0 = uncensored, C ≥ 1 = right-censored at C)."))
        end
        out = zeros(Int, p, n)
        @inbounds for s in 1:n, t in 1:p
            censored[t, s] || continue
            C = (kind === :cell) ? Int(fit.Nc[t, s]) : Ct[t]
            C < 1 && throw(ArgumentError(
                "simulate: right-censored C ≥ 1 required; got C=$C at ($t,$s)"))
            out[t, s] = C
        end
        return out
    end

    kind === :none && return zeros(Int, p, n)
    if kind === :cell
        n == ntrain && return copy(fit.Nc)
        throw(ArgumentError(
            "simulate: this fit has per-site censoring limits that cannot be mapped " *
            "onto $n sites (training site count is $ntrain). Pass N = a $(p)×$(n) " *
            "matrix of limits (0 = uncensored, C ≥ 1 = right-censored at C)."))
    end
    Nm = Matrix{Int}(undef, p, n)
    @inbounds for s in 1:n, t in 1:p
        Nm[t, s] = Ct[t]
    end
    return Nm
end

"""
    simulate(fit::CensoredPoissonFit, n; rng=Random.default_rng(), offset=nothing,
             N=nothing, censored=nothing) -> p×n matrix

Draw a fresh `p×n` count matrix from a fitted right-censored Poisson GLLVM.
A new latent `z_s ~ N(0, I_K)` is drawn per site, `η = β + offset + Λ z`, and
each trait is drawn from `Poisson(exp(η))`. A latent count at or above the
censoring limit `C` is recorded as `C`.

The limits come from `N` (`0` = uncensored, `C ≥ 1` = right-censored at `C`),
from a Boolean `censored` matrix together with the recovered training limits,
or from the fit itself:

- a limit counts as a threshold only when every exact training count of the
  trait is below it;
- one shared threshold in `fit.Nc` is applied to every trait and every
  requested site, including when `n` differs from the training site count;
- otherwise a trait with one threshold keeps it at any `n`; a trait with no
  censored training cell stays uncensored;
- otherwise (mixed limits within a trait, or exact counts at or above the
  limit) the limits are per-site. At the training site count the stored
  `fit.Nc` is reused. Any other `n` throws an `ArgumentError` unless `N` is
  given: those limits cannot be mapped onto new sites, and the draw is not
  silently left uncensored.

`offset` follows the other Laplace simulators: an explicit p×n matrix wins;
with none given, a fit made with an offset is simulated at its training site
count only. Pass a fixed `rng` to reproduce.
"""
function simulate(fit::CensoredPoissonFit, n::Integer; rng::AbstractRNG = default_rng(),
                  offset = nothing, N = nothing, censored = nothing)
    n ≥ 1 || throw(ArgumentError("simulate: n must be a positive integer; got n=$n"))
    p, K = size(fit.Λ)
    Nm = _censpois_sim_design(fit, n; N = N, censored = censored)
    off = _sim_offset(fit, n, offset)
    Y = Matrix{Int}(undef, p, n)
    @inbounds for s in 1:n
        η = fit.β .+ fit.Λ * randn(rng, K)
        off === nothing || (η .+= view(off, :, s))
        for t in 1:p
            μ = linkinv(fit.link, _clamp_eta(fit.link, η[t]))
            y_latent = rand(rng, Poisson(μ))
            C = Nm[t, s]
            Y[t, s] = (C ≥ 1 && y_latent ≥ C) ? C : y_latent
        end
    end
    return Y
end

"""
    simulate(fit::GllvmCovFit, X; N=nothing, rng=Random.default_rng()) -> p×n matrix

Simulate from a fitted covariate model at the design `X` (`(p, n, q)`), with the
fixed-effect offset: `η = β + Xγ + Λ z`. `n` is taken from `size(X, 2)`. For a
Binomial fit, `N` defaults to the trial counts stored on the fit (one trial when
none were stored); an explicit `N` wins. If `X` has a different number of sites
from the stored `N` and no `N` is given, an `ArgumentError` asks for `N`.

`N` must be `p×n` (else `DimensionMismatch`). For a Binomial fit it must also hold
finite non-negative integers (else `ArgumentError`); other families do not use
its values.
"""
function simulate(fit::GllvmCovFit, X::AbstractArray{<:Real, 3};
                  N::Union{Nothing, AbstractMatrix} = nothing, rng::AbstractRNG = default_rng())
    p, K = size(fit.Λ); n = size(X, 2)
    fam = _cov_family(fit.family, fit.dispersion)
    Nm = N === nothing ? _cov_default_trials(fit, p, n) : N
    size(Nm) == (p, n) || throw(DimensionMismatch("N must be $(p)×$(n)"))
    fit.family isa Binomial && (Nm = _sim_cov_trials(Nm))
    O = _build_offset(X, fit.γ)
    Y = Matrix{_sim_eltype(fit.family)}(undef, p, n)
    @inbounds for s in 1:n
        η = fit.β .+ view(O, :, s) .+ fit.Λ * randn(rng, K)
        for t in 1:p
            μ = linkinv(fit.link, _clamp_eta(fit.link, η[t]))
            Y[t, s] = _cov_sample(fam, μ, Nm[t, s], rng)
        end
    end
    return Y
end

# Trial counts for a Binomial covariate simulation: finite non-negative integers
# (integer-valued floats accepted), returned as Int. The caller has checked the shape.
function _sim_cov_trials(N::AbstractMatrix)
    all(v -> v isa Real && isfinite(v) && isinteger(v) && 0 <= v <= 2.0^53, N) ||
        throw(ArgumentError(
            "simulate: N must hold finite non-negative integer trial counts"))
    return Matrix{Int}(N)
end
