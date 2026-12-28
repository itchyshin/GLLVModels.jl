# residuals (Dunn-Smyth and Pearson) for the row-effect fits (issue #1149):
# `RowEffectFit` (`fit_roweffect_gllvm`, fixed per-site intercepts) and `RowRandomFit`
# (`fit_row_random_gllvm`, random per-site intercepts), which already have `getLV` and
# `predict`. The fitted mean is the one `predict` returns, `μ = linkinv(β + ρ_s + Λẑ)` at
# the Laplace mode of each site (for the random fit `ρ_s` is the predicted row effect), and
# each cell uses the formula of the single-family fit of `fit.family` (src/postfit.jl:
# `PoissonFit`, `BinomialFit`, `NBFit`, `GammaFit`, `BetaFit`) with the fit's one dispersion.

# One cell: `μ` the fitted mean (success probability for Binomial), `N` the trial count,
# `d` the dispersion (NB2 size r, Gamma shape α, Beta precision φ). A discrete family draws
# one uniform from `rng` for `:dunnsmyth`; a continuous family draws none.
function _row_residual_cell(::Poisson, y, μ, N, d, type::Symbol, rng)
    type === :pearson && return (y - μ) / sqrt(μ)
    return _ds_z_discrete(Poisson(μ), y, rand(rng))
end

function _row_residual_cell(::Binomial, y, μ, N, d, type::Symbol, rng)
    type === :pearson && return (y - N * μ) / sqrt(N * μ * (1 - μ))
    return _ds_z_discrete(Binomial(Int(N), μ), y, rand(rng))
end

function _row_residual_cell(::NegativeBinomial, y, μ, N, d, type::Symbol, rng)
    type === :pearson && return (y - μ) / sqrt(μ + μ^2 / d)
    return _ds_z_discrete(_NB2Mean(μ, d), y, rand(rng))   # as `residuals(::NBFit)`
end

function _row_residual_cell(::NB1, y, μ, N, d, type::Symbol, rng)
    type === :pearson && return (y - μ) / sqrt(μ * (1 + d))
    return _ds_z_discrete(_NB2Mean(μ, μ / d), y, rand(rng))   # as `residuals(::NB1Fit)`
end

function _row_residual_cell(::Gamma, y, μ, N, d, type::Symbol, rng)
    type === :pearson && return (y - μ) / sqrt(μ^2 / d)
    return _ds_z_continuous(Gamma(d, μ / d), max(float(y), 1e-300))
end

function _row_residual_cell(::Beta, y, μ, N, d, type::Symbol, rng)
    type === :pearson && return (y - μ) / sqrt(μ * (1 - μ) / (1 + d))
    return _ds_z_continuous(Beta(μ * d, (1 - μ) * d), clamp(float(y), 1e-12, 1 - 1e-12))
end

_row_residual_cell(family, y, μ, N, d, type::Symbol, rng) = throw(ArgumentError(
    "residuals for a row-effect fit are available for the Poisson, Binomial, " *
    "NegativeBinomial, NB1, Gamma and Beta families; got $(nameof(typeof(family)))"))

"""
    residuals(fit::RowEffectFit, Y; type=:dunnsmyth, rng=Random.default_rng(), N=nothing) -> p×n matrix
    residuals(fit::RowRandomFit, Y; type=:dunnsmyth, rng=Random.default_rng(), N=nothing) -> p×n matrix

Conditional residuals for a fit with a community row effect, fixed (`RowEffectFit`) or
random (`RowRandomFit`). `:dunnsmyth` returns randomized quantile residuals `Φ⁻¹(u)`: for
a Poisson, NegativeBinomial, NB1 or Binomial fit `u` is uniform on `[F(y−1), F(y)]` (pass
a fixed `rng` to reproduce); for a Gamma or Beta fit the CDF is continuous and `u = F(y)`
with no draw. They are approximately N(0,1) under a correct model. `:pearson` returns
`(y − E[y]) / √Var[y]`.

The fitted means are those of [`predict`](@ref): `η = β + ρ_s + Λẑ` at the Laplace mode of
each site, where `ρ_s` is the fitted row effect of a `RowEffectFit` and the predicted one
(see [`row_effects`](@ref)) of a `RowRandomFit`. `Y` is the training response for a
`RowEffectFit`, whose row effects belong to the training sites. `N` is the p×n matrix of
Binomial trial counts given to the fitter (default all ones).
"""
function residuals(fit::Union{RowEffectFit, RowRandomFit}, Y::AbstractMatrix{<:Real};
                   type::Symbol = :dunnsmyth,
                   rng::AbstractRNG = Random.default_rng(),
                   N::Union{Nothing, AbstractMatrix} = nothing)
    type in (:dunnsmyth, :pearson) ||
        throw(ArgumentError("type must be :dunnsmyth or :pearson; got :$type"))
    _check_family_response_support(fit.family, Y, nothing; caller = "residuals", N = N)
    p, n = size(Y)
    μ = predict(fit, Y; type = :response, N = N)
    R = Matrix{Float64}(undef, p, n)
    @inbounds for s in 1:n, t in 1:p
        R[t, s] = _row_residual_cell(fit.family, Y[t, s], μ[t, s],
                                     N === nothing ? 1 : N[t, s], fit.dispersion, type, rng)
    end
    return R
end
