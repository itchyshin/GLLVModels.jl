# residuals (Dunn-Smyth and Pearson) for the row-effect fits (issue #1149):
# `RowEffectFit` (`fit_roweffect_gllvm`, fixed per-site intercepts) and `RowRandomFit`
# (`fit_row_random_gllvm`, random per-site intercepts), which already have `getLV` and
# `predict`. The fitted mean is the one `predict` returns, `μ = linkinv(β + ρ_s + Λẑ)` at
# the Laplace mode of each site (for the random fit `ρ_s` is the predicted row effect), and
# each cell uses the formula of the single-family fit of `fit.family` (src/postfit.jl:
# `PoissonFit`, `BinomialFit`, `NBFit`, `GammaFit`, `BetaFit`) with the fit's one dispersion.

# Shared by the row and mixed-family residual kernels. Poisson and Binomial fits
# legitimately use NaN for their unused dispersion.
function _row_check_residual_dispersion(family, d)
    if family isa Union{Normal, NegativeBinomial, Gamma, Beta}
        d isa Real && isfinite(d) && d > 0 || throw(ArgumentError(
            "residuals: $(nameof(typeof(family))) dispersion must be finite and positive; got $d"))
    end
    return nothing
end

function _row_check_residual_trials(N)
    N isa Real && isfinite(N) && isinteger(N) && 0 < N <= typemax(Int) ||
        throw(ArgumentError("residuals: trial counts must be positive integers representable as Int; got $N"))
    return nothing
end

function _row_check_residual_mean(μ, probability::Bool, pearson::Bool)
    valid = μ isa Real && isfinite(μ) && μ >= 0 && (!probability || μ <= 1)
    valid || throw(ArgumentError("residuals: invalid fitted $(probability ? "probability" : "mean") $μ"))
    if pearson && (iszero(μ) || (probability && μ == 1))
        throw(ArgumentError("residuals: Pearson residuals require positive variance; got fitted mean $μ"))
    end
    return nothing
end

# One cell: `μ` the fitted mean (success probability for Binomial), `N` the trial count,
# `d` the dispersion (NB2 size r, Gamma shape α, Beta precision φ). A discrete family draws
# one uniform from `rng` for `:dunnsmyth`; a continuous family draws none.
function _row_residual_cell(::Poisson, y, μ, N, d, type::Symbol, rng)
    _row_check_residual_mean(μ, false, type === :pearson)
    type === :pearson && return (y - μ) / sqrt(μ)
    return _ds_z_discrete(Poisson(μ), y, rand(rng))
end

function _row_residual_cell(::Binomial, y, μ, N, d, type::Symbol, rng)
    _row_check_residual_trials(N)
    _row_check_residual_mean(μ, true, type === :pearson)
    type === :pearson && return (y - N * μ) / sqrt(N * μ * (1 - μ))
    return _ds_z_discrete(Binomial(Int(N), μ), y, rand(rng))
end

function _row_residual_cell(family::NegativeBinomial, y, μ, N, d, type::Symbol, rng)
    _row_check_residual_dispersion(family, d)
    _row_check_residual_mean(μ, false, type === :pearson)
    # Avoid overflowing μ^2 when the standard deviation is still representable.
    type === :pearson && return (y - μ) / hypot(sqrt(μ), μ / sqrt(d))
    return _ds_z_discrete(_NB2Mean(μ, d), y, rand(rng))   # as `residuals(::NBFit)`
end

function _row_residual_cell(family::Gamma, y, μ, N, d, type::Symbol, rng)
    _row_check_residual_dispersion(family, d)
    isfinite(μ) && μ > 0 || throw(ArgumentError(
        "residuals: Gamma fitted mean must be finite and positive; got $μ"))
    # Form the standard deviation directly, without squaring a very large or small μ.
    type === :pearson && return (y - μ) / (μ / sqrt(d))
    scale = μ / d
    isfinite(scale) && scale > 0 || throw(ArgumentError(
        "residuals: Gamma scale must be finite and positive; got $scale"))
    return _ds_z_continuous(Gamma(d, scale), max(float(y), 1e-300))
end

function _row_residual_cell(family::Beta, y, μ, N, d, type::Symbol, rng)
    _row_check_residual_dispersion(family, d)
    isfinite(μ) && 0 < μ < 1 || throw(ArgumentError(
        "residuals: Beta fitted mean must be finite and strictly between 0 and 1; got $μ"))
    type === :pearson && return (y - μ) / (sqrt(μ * (1 - μ)) / sqrt(1 + d))
    a, b = μ * d, (1 - μ) * d
    a > 0 && b > 0 || throw(ArgumentError("residuals: Beta shape parameters must be positive"))
    return _ds_z_continuous(Beta(a, b), clamp(float(y), 1e-12, 1 - 1e-12))
end

_row_residual_cell(family, y, μ, N, d, type::Symbol, rng) = throw(ArgumentError(
    "residuals for a row-effect fit are available for the Poisson, Binomial, " *
    "NegativeBinomial, Gamma and Beta families; got $(nameof(typeof(family)))"))

"""
    residuals(fit::RowEffectFit, Y; type=:dunnsmyth, rng=Random.default_rng(), N=nothing) -> p×n matrix
    residuals(fit::RowRandomFit, Y; type=:dunnsmyth, rng=Random.default_rng(), N=nothing) -> p×n matrix

Conditional residuals for a fit with a community row effect, fixed (`RowEffectFit`) or
random (`RowRandomFit`). `:dunnsmyth` returns randomized quantile residuals `Φ⁻¹(u)`: for
a Poisson, NegativeBinomial or Binomial fit `u` is uniform on `[F(y−1), F(y)]` (pass a fixed
`rng` to reproduce); for a Gamma or Beta fit the CDF is continuous and `u = F(y)` with no
draw. They are approximately N(0,1) under a correct model. `:pearson` returns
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
    if N !== nothing
        size(N) == size(Y) || throw(ArgumentError(
            "residuals: N must have the same dimensions as Y; got $(size(N)) and $(size(Y))"))
        fit.family isa Binomial && foreach(_row_check_residual_trials, N)
    end
    all(isfinite, Y) || throw(ArgumentError("residuals: Y must contain only finite responses"))
    _row_check_residual_dispersion(fit.family, fit.dispersion)
    _check_family_response_support(fit.family, Y, nothing; caller = "residuals", N = N)
    p, n = size(Y)
    μ = predict(fit, Y; type = :response, N = N)
    size(μ) == size(Y) || throw(ArgumentError("residuals: fitted means must have the same dimensions as Y"))
    R = Matrix{Float64}(undef, p, n)
    @inbounds for s in 1:n, t in 1:p
        R[t, s] = _row_residual_cell(fit.family, Y[t, s], μ[t, s],
                                     N === nothing ? 1 : N[t, s], fit.dispersion, type, rng)
    end
    return R
end
