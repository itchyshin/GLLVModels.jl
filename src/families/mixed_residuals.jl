# residuals (Dunn-Smyth and Pearson) for the mixed-family fit (issue #1149).
# `MixedFamilyFit` (`fit_mixed_gllvm`) already has `getLV` and `predict`; each trait's
# residual uses the formula of the single-family fit of its own family (src/postfit.jl):
# `GllvmFit` (Normal), `PoissonFit`, `BinomialFit`, `NBFit`, `GammaFit` and `BetaFit`, with
# the trait's own dispersion `fit.dispersion[t]` (Normal σ, NB2 size r, Gamma shape α,
# Beta precision φ).

# One cell: `μ` the fitted mean (success probability for Binomial), `N` the trial count,
# `d` the trait's dispersion. A discrete family draws one uniform from `rng` for
# `:dunnsmyth`; a continuous family draws none.
function _mixed_residual_cell(family::Normal, y, μ, N, d, type::Symbol, rng)
    _row_check_residual_dispersion(family, d)
    isfinite(μ) || throw(ArgumentError("residuals: Normal fitted mean must be finite; got $μ"))
    return (y - μ) / d
end

# These families have exactly the same conditional distributions as the row fits.
# Keep the fitted-parameter guards, tail calculations and RNG consumption identical.
function _mixed_residual_cell(family::Union{Poisson, Binomial, NegativeBinomial, Gamma, Beta},
                              y, μ, N, d, type::Symbol, rng)
    return _row_residual_cell(family, y, μ, N, d, type, rng)
end

function _mixed_check_residual_inputs(families, dispersion, Y, N)
    p, n = size(Y)
    length(families) == p || throw(ArgumentError(
        "residuals: Y has $p traits but the fit has $(length(families)) families"))
    length(dispersion) == p || throw(ArgumentError(
        "residuals: expected one dispersion per trait; got $(length(dispersion)) for $p traits"))
    size(N) == size(Y) || throw(ArgumentError(
        "residuals: N must have the same dimensions as Y; got $(size(N)) and $(size(Y))"))
    for t in 1:p
        family = families[t]
        _row_check_residual_dispersion(family, dispersion[t])
        for s in 1:n
            y = Y[t, s]
            ismissing(y) && continue
            y isa Real && isfinite(y) || throw(ArgumentError(
                "residuals: observed Y[$t, $s] must be a finite real response; got $y"))
            family isa Binomial && _row_check_residual_trials(N[t, s])
        end
    end
    return nothing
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
    _mixed_check_residual_inputs(fit.families, fit.dispersion, Y, N)
    _check_mixed_response_support(fit.families, Y, N; caller = "residuals")
    p, n = size(Y)
    μ = predict(fit, Y; type = :response, N = N, offset = offset)
    size(μ) == size(Y) || throw(ArgumentError("residuals: fitted means must have the same dimensions as Y"))
    R = Matrix{Float64}(undef, p, n)
    @inbounds for s in 1:n, t in 1:p
        y = Y[t, s]
        R[t, s] = ismissing(y) ? NaN :
            _mixed_residual_cell(fit.families[t], y, μ[t, s], N[t, s],
                                 fit.dispersion[t], type, rng)
    end
    return R
end
