# residuals (Dunn-Smyth and Pearson) for the beta-binomial fits (issue #1149):
# `BetaBinomialFit` (`fit_beta_binomial_gllvm`), `BetaBinomialGroupedFit`
# (`fit_beta_binomial_gllvm_grouped`) and `BetaBinomialGroupedCovFit`
# (`fit_beta_binomial_gllvm_grouped_cov`), which already have `getLV` and `predict`.
#
# The linear predictor is the one `predict(...; type = :link)` returns, `η = β (+ Xγ) + Λẑ`
# at the Laplace mode of each site (`getLV`), and the cell distribution is the package's own
# beta-binomial pmf, `betabinomial_logp` (`a = μφ`, `b = (1 − μ)φ`). gllvmTMB computes the
# same quantity in `residuals(type = "randomized_quantile")`: a cumulative sum of the pmf
# gives the interval `[F(y − 1), F(y)]`.

function _bb_check_residual_counts(y, N)
    N isa Real && isfinite(N) && isinteger(N) && 0 < N <= typemax(Int) ||
        throw(ArgumentError("residuals: beta-binomial trial counts must be positive integers representable as Int; got $N"))
    y isa Real && isfinite(y) && isinteger(y) && 0 <= y <= N ||
        throw(ArgumentError("residuals: beta-binomial response must be an integer in 0:$N; got $y"))
    return nothing
end

function _bb_check_residual_parameters(η, φ)
    η isa Real && isfinite(η) || throw(ArgumentError(
        "residuals: beta-binomial linear predictor must be finite; got $η"))
    φ isa Real && isfinite(φ) && φ > 0 || throw(ArgumentError(
        "residuals: beta-binomial precision must be finite and positive; got $φ"))
    return nothing
end

# One cell. The lower tail is summed upwards from 0 and the upper tail downwards from N, so
# each end keeps its relative accuracy (`_ds_z` reads the complementary interval for u > 1/2).
function _bb_residual_cell(y::Integer, η::Real, N::Integer, φ::Real, link::Link,
                           type::Symbol, rng::AbstractRNG)
    _nb_grouped_check_residual_type(type)
    _bb_check_residual_counts(y, N)
    _bb_check_residual_parameters(η, φ)
    # Use signed indices for the tail ranges even when the supplied counts are unsigned.
    y, N = Int(y), Int(N)
    if type === :pearson
        μ = linkinv(link, _clamp_eta(η))
        isfinite(μ) && 0 < μ < 1 || throw(ArgumentError(
            "residuals: beta-binomial Pearson residuals require a fitted probability strictly between 0 and 1; got $μ"))
        return (y - N * μ) / sqrt(N * μ * (1 - μ) * (1 + (N - 1) / (1 + φ)))
    end
    lo = 0.0
    for k in 0:(y - 1)
        lo += exp(betabinomial_logp(k, η, N, φ; link = link))
    end
    chi = 0.0
    if y < N
        for k in N:-1:(y + 1)
            chi += exp(betabinomial_logp(k, η, N, φ; link = link))
        end
    end
    lm = betabinomial_logp(y, η, N, φ; link = link)
    m = exp(lm)
    return _ds_z(lo, lo + m, chi + m, chi, rand(rng); lmass = lm)
end

# Observed responses must be integer counts in 0:N, as the fitters require. A trait with no
# observed cell is fine here (new units; the parameters are already fitted), so the mask is
# read as `getLV` reads it, not with the fitters' `_resolve_obs_mask`.
function _bb_check_residual_input(Y, N, mask)
    if N !== nothing
        N isa AbstractMatrix && size(N) == size(Y) || throw(ArgumentError(
            "residuals: N must be a matrix with the same dimensions as Y ($(size(Y)))"))
    end
    observed = _resolve_obs_mask_cells(mask, Y)
    for s in axes(Y, 2), t in axes(Y, 1)
        observed !== nothing && !observed[t, s] && continue
        _bb_check_residual_counts(Y[t, s], N === nothing ? 1 : N[t, s])
    end
    return _check_response_support(:binomial, Y, observed; caller = "residuals", N = N)
end

# Shared kernel. `η` is the p×n linear predictor, `φvec` the per-species precision. Cells
# with `mask[t, s] == false` are NaN, are not read, and consume no random draw.
function _bb_residuals(Y::AbstractMatrix, N, η::AbstractMatrix, φvec::AbstractVector,
                       link::Link, type::Symbol, rng::AbstractRNG, mask)
    _nb_grouped_check_residual_type(type)
    p, n = size(Y)
    size(η) == size(Y) || throw(ArgumentError(
        "residuals: linear predictor must have the same dimensions as Y; got $(size(η)) and $(size(Y))"))
    length(φvec) == p || throw(ArgumentError(
        "residuals: expected one precision per trait; got $(length(φvec)) for $p traits"))
    if N !== nothing
        N isa AbstractMatrix && size(N) == size(Y) || throw(ArgumentError(
            "residuals: N must be a matrix with the same dimensions as Y ($(size(Y)))"))
    end
    mask = _resolve_obs_mask_cells(mask, Y)
    # Validate before converting counts or consuming random draws. In particular, a
    # masked placeholder need not be finite or convertible to an integer.
    for s in 1:n, t in 1:p
        mask !== nothing && !mask[t, s] && continue
        _bb_check_residual_counts(Y[t, s], N === nothing ? 1 : N[t, s])
        _bb_check_residual_parameters(η[t, s], φvec[t])
    end
    R = Matrix{Float64}(undef, p, n)
    @inbounds for s in 1:n, t in 1:p
        if mask !== nothing && !mask[t, s]
            R[t, s] = NaN
        else
            Nts = N === nothing ? 1 : Int(N[t, s])
            R[t, s] = _bb_residual_cell(Int(Y[t, s]), η[t, s], Nts, φvec[t], link, type, rng)
        end
    end
    return R
end

"""
    residuals(fit::BetaBinomialFit, Y; N=nothing, type=:dunnsmyth,
              rng=Random.default_rng()) -> p×n matrix

Conditional residuals for a beta-binomial fit. `:dunnsmyth` returns Dunn-Smyth randomized
quantile residuals, `Φ⁻¹(u)` with `u` uniform on `[F(y−1), F(y)]` under the beta-binomial
with `N` trials and shapes `a = μφ`, `b = (1−μ)φ`; they are approximately N(0,1) under a
correct model (pass a fixed `rng` to reproduce). `:pearson` returns
`(Y − Nμ) / √(Nμ(1−μ)(1 + (N−1)/(1+φ)))`. `μ` is the success probability at the Laplace
mode of each site (see [`predict`](@ref)); `N` is the p×n matrix of trial counts given to
the fitter (default all ones).
"""
function residuals(fit::BetaBinomialFit, Y::AbstractMatrix{<:Real};
                   N::Union{Nothing, AbstractMatrix{<:Real}} = nothing,
                   type::Symbol = :dunnsmyth, rng::AbstractRNG = Random.default_rng())
    _nb_grouped_check_residual_type(type)
    _bb_check_residual_input(Y, N, nothing)
    η = predict(fit, Y; N = N, type = :link)
    return _bb_residuals(Y, N, η, fill(fit.φ, size(Y, 1)), fit.link, type, rng, nothing)
end

"""
    residuals(fit::BetaBinomialGroupedFit, Y; N=nothing, type=:dunnsmyth,
              rng=Random.default_rng(), mask=nothing) -> p×n matrix

As [`residuals(::BetaBinomialFit, Y)`](@ref) for a grouped-precision beta-binomial fit:
species `t` uses the precision `φ[group[t]]`. Pass the `mask` given to
[`fit_beta_binomial_gllvm_grouped`](@ref): the latent mode depends on it, and cells with
`mask[t, s] == false` are `NaN`.
"""
function residuals(fit::BetaBinomialGroupedFit, Y::AbstractMatrix{<:Real};
                   N::Union{Nothing, AbstractMatrix{<:Real}} = nothing,
                   type::Symbol = :dunnsmyth, rng::AbstractRNG = Random.default_rng(),
                   mask = nothing)
    _nb_grouped_check_residual_type(type)
    _bb_check_residual_input(Y, N, mask)
    Z = getLV(fit, Y; N = N, rotate = false, mask = mask)
    η = fit.β .+ fit.Λ * Z'
    return _bb_residuals(Y, N, η, fit.φ[fit.group], fit.link, type, rng, mask)
end

"""
    residuals(fit::BetaBinomialGroupedCovFit, Y, X; N=nothing, type=:dunnsmyth,
              rng=Random.default_rng(), mask=nothing) -> p×n matrix

As [`residuals(::BetaBinomialGroupedFit, Y)`](@ref) for the fit with covariates: the linear
predictor is `η = β + Xγ + Λẑ`, with `X` the `(p, n, q)` design given to
[`fit_beta_binomial_gllvm_grouped_cov`](@ref).
"""
function residuals(fit::BetaBinomialGroupedCovFit, Y::AbstractMatrix{<:Real},
                   X::AbstractArray{<:Real, 3};
                   N::Union{Nothing, AbstractMatrix{<:Real}} = nothing,
                   type::Symbol = :dunnsmyth, rng::AbstractRNG = Random.default_rng(),
                   mask = nothing)
    _nb_grouped_check_residual_type(type)
    _bb_check_residual_input(Y, N, mask)
    Z = getLV(fit, Y, X; N = N, rotate = false, mask = mask)
    η = fit.β .+ _build_offset(X, fit.γ) .+ fit.Λ * Z'
    return _bb_residuals(Y, N, η, fit.φ[fit.group], fit.link, type, rng, mask)
end
