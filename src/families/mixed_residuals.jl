# residuals (Dunn-Smyth and Pearson) for the mixed-family fit (issue #1149).
# `MixedFamilyFit` (`fit_mixed_gllvm`) already has `getLV` and `predict`; each trait's
# residual uses the formula of the single-family fit of its own family (src/postfit.jl):
# `GllvmFit` (Normal), `PoissonFit`, `BinomialFit`, `NBFit`, `GammaFit` and `BetaFit`, with
# the trait's own dispersion `fit.dispersion[t]` (Normal σ, NB2 size r, Gamma shape α,
# Beta precision φ).

# One cell: `μ` the fitted mean (success probability for Binomial), `N` the trial count,
# `d` the trait's dispersion. A discrete family draws one uniform from `rng` for
# `:dunnsmyth`; a continuous family draws none.
_mixed_residual_cell(::Normal, y, μ, N, d, type::Symbol, rng) = (y - μ) / d

function _mixed_residual_cell(::Poisson, y, μ, N, d, type::Symbol, rng)
    type === :pearson && return (y - μ) / sqrt(μ)
    return _ds_z_discrete(Poisson(μ), y, rand(rng))
end

function _mixed_residual_cell(::Binomial, y, μ, N, d, type::Symbol, rng)
    type === :pearson && return (y - N * μ) / sqrt(N * μ * (1 - μ))
    return _ds_z_discrete(Binomial(Int(N), μ), y, rand(rng))
end

function _mixed_residual_cell(::NegativeBinomial, y, μ, N, d, type::Symbol, rng)
    type === :pearson && return (y - μ) / sqrt(μ + μ^2 / d)
    return _ds_z_discrete(_NB2Mean(μ, d), y, rand(rng))   # exact at a large size, as for NBFit
end

function _mixed_residual_cell(::Gamma, y, μ, N, d, type::Symbol, rng)
    type === :pearson && return (y - μ) / sqrt(μ^2 / d)
    return _ds_z_continuous(Gamma(d, μ / d), max(float(y), 1e-300))
end

function _mixed_residual_cell(::Beta, y, μ, N, d, type::Symbol, rng)
    type === :pearson && return (y - μ) / sqrt(μ * (1 - μ) / (1 + d))
    return _ds_z_continuous(Beta(μ * d, (1 - μ) * d), clamp(float(y), 1e-12, 1 - 1e-12))
end

"""
    residuals(fit::MixedFamilyFit, Y; type=:dunnsmyth, rng=Random.default_rng(),
              N=nothing, offset=nothing) -> p×n matrix

Conditional residuals for a mixed-family fit, trait by trait with the formula of that
trait's family. `:dunnsmyth` returns randomized quantile residuals `Φ⁻¹(u)`: for a count
or binomial trait `u` is uniform on `[F(y−1), F(y)]` (pass a fixed `rng` to reproduce); for
a Normal, Gamma or Beta trait the CDF is continuous and `u = F(y)` with no draw. They are
approximately N(0,1) under a correct model. `:pearson` returns `(y − E[y]) / √Var[y]`. For
a Normal trait both types are `(y − μ) / σ`.

The fitted means are those of [`predict`](@ref), at the Laplace mode of each site, and
include the fit's offset by the same rule. `N` is the p×n matrix of trial counts; by
default the one given to [`fit_mixed_gllvm`](@ref) (all ones if none was), as in `predict`. A `missing` cell of `Y` is `NaN` and consumes
no random draw.
"""
function residuals(fit::MixedFamilyFit, Y::AbstractMatrix;
                   type::Symbol = :dunnsmyth,
                   rng::AbstractRNG = Random.default_rng(),
                   N::Union{Nothing, AbstractMatrix} = nothing, offset = nothing)
    type in (:dunnsmyth, :pearson) ||
        throw(ArgumentError("type must be :dunnsmyth or :pearson; got :$type"))
    # One trial-count matrix for the support check, the fitted mean and the residual: the
    # given `N`, else the fit's own, by the same rule as `predict`.
    N = _mixed_resolve_N(fit, N, Y, "residuals")
    _check_mixed_response_support(fit.families, Y, N; caller = "residuals")
    p, n = size(Y)
    μ = predict(fit, Y; type = :response, N = N, offset = offset)
    R = Matrix{Float64}(undef, p, n)
    @inbounds for s in 1:n, t in 1:p
        y = Y[t, s]
        R[t, s] = ismissing(y) ? NaN :
            _mixed_residual_cell(fit.families[t], y, μ[t, s], N[t, s],
                                 fit.dispersion[t], type, rng)
    end
    return R
end
