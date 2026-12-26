# Post-fit methods for the per-species / grouped-dispersion NB2 fits (issue #555):
# `predict`, `fitted`, `residuals` (Dunn-Smyth and Pearson) and `getResidualCor` for
# `NBGroupedFit` (`fit_nb_gllvm_grouped`) and `NBGroupedCovFit`
# (`fit_nb_gllvm_grouped_cov`).
#
# These mirror the shared-dispersion `NBFit` methods (src/postfit.jl) and the covariate
# analogue `GllvmSpeciesCovFit` (src/families/species_covariates.jl). The only
# difference is the NB2 size: species `t` uses `r_group[group[t]]`, not one scalar `r`.
# Fitted values are conditional on the Laplace mode of each site's latent vector,
# exactly as in `getLV` (the posterior mode of the same objective the fit maximised).

# Per-species NB2 size, r[t] = r_group[group[t]].
_nb_grouped_rvec(fit::Union{NBGroupedFit, NBGroupedCovFit}) = fit.r_group[fit.group]

# Conditional distribution of a count with mean μ and NB2 size r (Var = μ + μ²/r).
# As r grows NB2 collapses to Poisson(μ). The package flags r > 1e6 as the Poisson
# limit and fitted groups do land there (r from 1e9 to 1e24). The Distributions.jl NB2
# CDF loses accuracy from about r = 1e12, and once r / (r + μ) rounds to 1 (r above
# about 1e16 μ) it returns 1 for every count, which would saturate every residual of
# the group at the clamp. The Poisson CDF is used once μ / r < 1e-6: there the NB2 and
# Poisson CDFs differ by about √μ / r, below 1e-6.
_nb_grouped_dist(μ::Real, r::Real) =
    r >= 1e6 * max(μ, 1.0) ? Poisson(μ) : NegativeBinomial(r, r / (r + μ))

# Shared residual kernel. `μ` is the p×n conditional mean, `rvec` the per-species size.
# Cells with `mask[t, s] == false` are NaN and consume no random draw.
function _nb_grouped_residuals(Y::AbstractMatrix, μ::AbstractMatrix, rvec::AbstractVector,
                               type::Symbol, rng::AbstractRNG, mask)
    p, n = size(Y)
    R = Matrix{Float64}(undef, p, n)
    @inbounds for s in 1:n, t in 1:p
        if mask !== nothing && !mask[t, s]
            R[t, s] = NaN
        elseif type === :pearson
            m = μ[t, s]
            R[t, s] = (Y[t, s] - m) / sqrt(m + m^2 / rvec[t])
        else
            d = _nb_grouped_dist(μ[t, s], rvec[t])
            R[t, s] = _ds_z_discrete(d, Y[t, s], rand(rng))
        end
    end
    return R
end

function _nb_grouped_check_type(type::Symbol)
    type in (:response, :mean, :link) ||
        throw(ArgumentError("type must be :response, :mean, or :link; got :$type"))
    return nothing
end

function _nb_grouped_check_residual_type(type::Symbol)
    type in (:dunnsmyth, :pearson) ||
        throw(ArgumentError("type must be :dunnsmyth or :pearson; got :$type"))
    return nothing
end

# ---------------------------------------------------------------------------
# NBGroupedFit
# ---------------------------------------------------------------------------

"""
    predict(fit::NBGroupedFit, Y; type=:response, N=nothing, mask=nothing, offset=nothing,
            modes=:refit) -> p×n matrix

In-sample fitted values of a grouped-dispersion NB2 fit at the Laplace mode `ẑ`
(see [`getLV`](@ref)): `type=:link` returns `η = β + offset + Λẑ`; `type=:response`
(= `:mean`) returns the inverse-link fitted means `μ = linkinv(link, η)`, `exp(η)` for
the default log link. Pass the same `mask` given to [`fit_nb_gllvm_grouped`](@ref): the
latent mode, and so the prediction, depends on it.

On a fit made with an `offset`, `η` and the latent mode include it: the stored training
offset (`fit.offset`) when `Y` has the training size, otherwise the `offset` you pass (a
p×n matrix, a scalar or a length-p vector). New units from an offset fit without an
`offset` are refused, as gllvmTMB refuses `newdata` that lacks the offset variable.

The response-scale value is computed from `η` clamped to [-30, 30]; gllvmTMB returns the unclamped inverse link, so the two differ only when |η| > 30.

`Y` may hold `missing`, as given to the fitter; the mask is derived from it (combined with
an explicit `mask`), as in [`getLV`](@ref).
"""
function predict(fit::NBGroupedFit, Y::AbstractMatrix{<:Union{Missing, Real}};
                 type::Symbol = :response,
                 N::Union{Nothing, AbstractMatrix{<:Integer}} = nothing,
                 mask = nothing, offset = nothing, modes::Symbol = :refit)
    _nb_grouped_check_type(type)
    Y, mask = _postfit_counts(Y, mask, "predict")
    O = _grouped_prediction_offset(fit, Y, offset, mask, "predict")
    Omode = _prediction_mode_offset(fit, Y, O, modes)
    Z = getLV(fit, Y; N = N, rotate = false, mask = mask, offset = Omode)
    η = fit.β .+ fit.Λ * Z'
    O === nothing || (η = η .+ O)
    type === :link && return η
    return linkinv.(Ref(fit.link), _clamp_eta.(η))
end

# predict for the other grouped-dispersion fits the public `fit_gllvm(Y; family, disp_group)`
# route returns (BetaGroupedFit, GammaGroupedFit, NB1GroupedFit; #832): the same rule as
# `predict(::NBGroupedFit)` and the per-family `BetaFit`/`GammaFit`/`NB1Fit` methods. The
# stored training offset (or an explicit `offset`) enters η, and `modes = :training` keeps the
# training units' modes searched at the stored offset (`_prediction_mode_offset`).
function _grouped_glm_predict(fit, Y::AbstractMatrix, type::Symbol, mask, offset,
                              modes::Symbol, getlv_kwargs, placeholder; counts::Bool = false)
    type in (:link, :response) ||
        throw(ArgumentError("type must be :link or :response; got :$type"))
    Y, mask = counts ? _postfit_counts(Y, mask, "predict") :
              _postfit_observed(Y, mask, placeholder)
    O = _grouped_prediction_offset(fit, Y, offset, mask, "predict")
    Omode = _prediction_mode_offset(fit, Y, O, modes)
    Z = getLV(fit, Y; getlv_kwargs..., rotate = false, mask = mask, offset = Omode)
    η = fit.β .+ fit.Λ * Z'
    O === nothing || (η = η .+ O)
    type === :link && return η
    return linkinv.(Ref(fit.link), η)
end

"""
    predict(fit::BetaGroupedFit, Y; type=:response, mask=nothing, offset=nothing,
            modes=:refit) -> p×n matrix

In-sample fitted values of a grouped-dispersion Beta fit at the Laplace mode: `type=:link`
returns `η = β + offset + Λẑ`, `type=:response` the inverse-link mean. On a fit made with an
`offset`, `η` and the latent mode include it: the stored training offset (`fit.offset`) when
`Y` has the training size, otherwise the `offset` you pass; new units from an offset fit
without an `offset` are refused. `modes = :training` keeps the training units' modes and swaps
in the new `offset` (see `predict(::BetaFit)`); `Y` must then be the training response.

`Y` may hold `missing`, as given to the fitter; the mask is derived from it (combined with
an explicit `mask`), as in [`getLV`](@ref).
"""
predict(fit::BetaGroupedFit, Y::AbstractMatrix{<:Union{Missing, Real}}; type::Symbol = :response,
        mask = nothing, offset = nothing, modes::Symbol = :refit) =
    _grouped_glm_predict(fit, Y, type, mask, offset, modes, (;), 0.5)

"""
    predict(fit::GammaGroupedFit, Y; type=:response, mask=nothing, offset=nothing,
            modes=:refit) -> p×n matrix

As [`predict(::BetaGroupedFit, Y)`](@ref) for a grouped-dispersion Gamma fit.

`Y` may hold `missing`, as given to the fitter; the mask is derived from it (combined with
an explicit `mask`), as in [`getLV`](@ref).
"""
predict(fit::GammaGroupedFit, Y::AbstractMatrix{<:Union{Missing, Real}}; type::Symbol = :response,
        mask = nothing, offset = nothing, modes::Symbol = :refit) =
    _grouped_glm_predict(fit, Y, type, mask, offset, modes, (;), 1.0)

"""
    predict(fit::NB1GroupedFit, Y; type=:response, N=nothing, mask=nothing, offset=nothing,
            modes=:refit) -> p×n matrix

As [`predict(::BetaGroupedFit, Y)`](@ref) for a grouped-dispersion NB1 fit.

`Y` may hold `missing`, as given to the fitter; the mask is derived from it (combined with
an explicit `mask`), as in [`getLV`](@ref).
"""
predict(fit::NB1GroupedFit, Y::AbstractMatrix{<:Union{Missing, Real}}; type::Symbol = :response,
        N::Union{Nothing, AbstractMatrix{<:Integer}} = nothing,
        mask = nothing, offset = nothing, modes::Symbol = :refit) =
    _grouped_glm_predict(fit, Y, type, mask, offset, modes, (; N = N), 0; counts = true)

"""
    predict(fit::TweedieGroupedFit, Y; type=:response, mask=nothing, offset=nothing,
            modes=:refit) -> p×n matrix

In-sample fitted values of a grouped-dispersion Tweedie fit at the Laplace mode:
`type=:link` returns `η = β + offset + Λẑ`; `type=:response` the inverse-link mean.
The `offset` and `modes` rules are those of `predict(::BetaGroupedFit)`.

`Y` may hold `missing`, as given to the fitter; the mask is derived from it (combined with
an explicit `mask`), as in [`getLV`](@ref).
"""
predict(fit::TweedieGroupedFit, Y::AbstractMatrix{<:Union{Missing, Real}}; type::Symbol = :response,
        mask = nothing, offset = nothing, modes::Symbol = :refit) =
    _grouped_glm_predict(fit, Y, type, mask, offset, modes, (;), 1e-6)

"""
    predict(fit::TweediePerTraitPowerFit, Y; type=:response, mask=nothing, offset=nothing,
            modes=:refit) -> p×n matrix

As `predict(::TweedieGroupedFit, Y)`, for a Tweedie fit with one power per species.
`Y` may hold `missing`, as there.
"""
predict(fit::TweediePerTraitPowerFit, Y::AbstractMatrix{<:Union{Missing, Real}};
        type::Symbol = :response, mask = nothing, offset = nothing, modes::Symbol = :refit) =
    _grouped_glm_predict(fit, Y, type, mask, offset, modes, (;), 1e-6)

"""
    residuals(fit::NBGroupedFit, Y; type=:dunnsmyth, rng=Random.default_rng(),
              N=nothing, mask=nothing, offset=nothing) -> p×n matrix

Conditional residuals for a grouped-dispersion NB2 fit, with the per-species size
`r_group[group[t]]`. `:dunnsmyth` returns Dunn-Smyth randomized quantile residuals,
`Φ⁻¹(u)` with `u` uniform on `[F(y−1), F(y)]` under `NegativeBinomial(r, r/(r+μ))`;
they are approximately N(0,1) under a correct model (pass a fixed `rng` to reproduce).
A group whose fitted `r` is at the Poisson limit uses the Poisson CDF. `:pearson`
returns `(Y − μ) / √(μ + μ²/r)`. Cells with `mask[t, s] == false` are `NaN`. The fitted
means `μ` include the fit's offset by the rule of [`predict`](@ref).

`Y` may hold `missing`, as given to the fitter: those cells are unobserved, so the
residual there is `NaN` (as R returns `NA`).
"""
function residuals(fit::NBGroupedFit, Y::AbstractMatrix{<:Union{Missing, Real}};
                   type::Symbol = :dunnsmyth,
                   rng::AbstractRNG = Random.default_rng(),
                   N::Union{Nothing, AbstractMatrix{<:Integer}} = nothing,
                   mask = nothing, offset = nothing)
    _nb_grouped_check_residual_type(type)
    Y, mask = _postfit_counts(Y, mask, "residuals")
    μ = predict(fit, Y; type = :response, N = N, mask = mask, offset = offset)
    return _nb_grouped_residuals(Y, μ, _nb_grouped_rvec(fit), type, rng, mask)
end

# residuals for the other grouped-dispersion fits (BetaGroupedFit, GammaGroupedFit,
# NB1GroupedFit; #1149). The cell formulas are those of the shared-dispersion `BetaFit`,
# `GammaFit` and `NB1Fit` methods (src/postfit.jl); the only difference is the dispersion:
# species `t` uses its own group's value, `dvec[t]`. `cell(y, μ, d)` returns one residual.
# Cells with `mask[t, s] == false` are NaN, are not read, and consume no random draw.
function _grouped_glm_residuals(cell, Y::AbstractMatrix, μ::AbstractMatrix,
                                dvec::AbstractVector, mask)
    p, n = size(Y)
    R = Matrix{Float64}(undef, p, n)
    @inbounds for s in 1:n, t in 1:p
        R[t, s] = mask !== nothing && !mask[t, s] ? NaN : cell(Y[t, s], μ[t, s], dvec[t])
    end
    return R
end

"""
    residuals(fit::BetaGroupedFit, Y; type=:dunnsmyth, mask=nothing, offset=nothing) -> p×n matrix

Conditional residuals for a grouped-dispersion Beta fit, with the per-species precision
`φ[group[t]]`. The Beta CDF is continuous, so the `:dunnsmyth` randomized quantile residual
is the deterministic `Φ⁻¹(F(y))` under `Beta(μφ, (1−μ)φ)`, approximately N(0,1) under a
correct model. `:pearson` returns `(Y − μ) / √(μ(1−μ)/(1+φ))`. Cells with
`mask[t, s] == false` are `NaN`. The fitted means `μ` are those of [`predict`](@ref), at the
Laplace mode of each site, and include the fit's offset by the same rule.

`Y` may hold `missing`, as given to the fitter: those cells are unobserved, so the
residual there is `NaN` (as R returns `NA`).
"""
function residuals(fit::BetaGroupedFit, Y::AbstractMatrix{<:Union{Missing, Real}};
                   type::Symbol = :dunnsmyth, mask = nothing, offset = nothing)
    _nb_grouped_check_residual_type(type)
    Y, mask = _postfit_observed(Y, mask, 0.5)
    μ = predict(fit, Y; type = :response, mask = mask, offset = offset)
    cell = type === :pearson ?
        ((y, m, φ) -> (y - m) / sqrt(m * (1 - m) / (1 + φ))) :
        ((y, m, φ) -> _ds_z_continuous(Beta(m * φ, (1 - m) * φ),
                                       clamp(float(y), 1e-12, 1 - 1e-12)))
    return _grouped_glm_residuals(cell, Y, μ, fit.φ[fit.group], mask)
end

"""
    residuals(fit::GammaGroupedFit, Y; type=:dunnsmyth, mask=nothing, offset=nothing) -> p×n matrix

Conditional residuals for a grouped-dispersion Gamma fit, with the per-species shape
`α[group[t]]`. `:dunnsmyth` is the deterministic `Φ⁻¹(F(y))` under `Gamma(α, μ/α)` (a
continuous CDF, as in the Beta case); `:pearson` returns `(Y − μ) / √(μ²/α)`. Cells with
`mask[t, s] == false` are `NaN`. The fitted means `μ` are those of [`predict`](@ref) and
include the fit's offset by the same rule.

`Y` may hold `missing`, as given to the fitter: those cells are unobserved, so the
residual there is `NaN` (as R returns `NA`).
"""
function residuals(fit::GammaGroupedFit, Y::AbstractMatrix{<:Union{Missing, Real}};
                   type::Symbol = :dunnsmyth, mask = nothing, offset = nothing)
    _nb_grouped_check_residual_type(type)
    Y, mask = _postfit_observed(Y, mask, 1.0)
    μ = predict(fit, Y; type = :response, mask = mask, offset = offset)
    cell = type === :pearson ?
        ((y, m, α) -> (y - m) / sqrt(m^2 / α)) :
        ((y, m, α) -> _ds_z_continuous(Gamma(α, m / α), max(float(y), 1e-300)))
    return _grouped_glm_residuals(cell, Y, μ, fit.α[fit.group], mask)
end

"""
    residuals(fit::NB1GroupedFit, Y; type=:dunnsmyth, rng=Random.default_rng(),
              N=nothing, mask=nothing, offset=nothing) -> p×n matrix

Conditional residuals for a grouped-dispersion NB1 fit, with the per-species
overdispersion `φ[group[t]]` (`Var = μ(1+φ)`). `:dunnsmyth` returns Dunn-Smyth randomized
quantile residuals, `Φ⁻¹(u)` with `u` uniform on `[F(y−1), F(y)]` under
`NegativeBinomial(μ/φ, 1/(1+φ))`; they are approximately N(0,1) under a correct model
(pass a fixed `rng` to reproduce). `:pearson` returns `(Y − μ) / √(μ(1+φ))`. Cells with
`mask[t, s] == false` are `NaN`. The fitted means `μ` include the fit's offset by the rule
of [`predict`](@ref).

`Y` may hold `missing`, as given to the fitter: those cells are unobserved, so the
residual there is `NaN` (as R returns `NA`).
"""
function residuals(fit::NB1GroupedFit, Y::AbstractMatrix{<:Union{Missing, Real}};
                   type::Symbol = :dunnsmyth,
                   rng::AbstractRNG = Random.default_rng(),
                   N::Union{Nothing, AbstractMatrix{<:Integer}} = nothing,
                   mask = nothing, offset = nothing)
    _nb_grouped_check_residual_type(type)
    Y, mask = _postfit_counts(Y, mask, "residuals")
    μ = predict(fit, Y; type = :response, N = N, mask = mask, offset = offset)
    cell = type === :pearson ?
        ((y, m, φ) -> (y - m) / sqrt(m * (1 + φ))) :
        ((y, m, φ) -> _ds_z_discrete(_NB2Mean(m, m / φ), y, rand(rng)))
    return _grouped_glm_residuals(cell, Y, μ, fit.φ[fit.group], mask)
end

# ---------------------------------------------------------------------------
# NBGroupedCovFit
# ---------------------------------------------------------------------------

"""
    predict(fit::NBGroupedCovFit, Y, X; type=:response, mask=nothing) -> p×n matrix

In-sample fitted values of a grouped-dispersion NB2 fit with covariates at the Laplace
mode `ẑ` (see [`getLV`](@ref)): `type=:link` returns `η = β + Xγ + Λẑ`; `type=:response`
(= `:mean`) returns `μ = linkinv(link, η)`. `X` is the `(p, n, q)` design given to
[`fit_nb_gllvm_grouped_cov`](@ref) (a coefficient fixed at zero in `γ` ignores its
covariate).

The response-scale value is computed from `η` clamped to [-30, 30]; gllvmTMB returns the unclamped inverse link, so the two differ only when |η| > 30.

`Y` may hold `missing`, as given to the fitter; the mask is derived from it (combined with
an explicit `mask`), as in [`getLV`](@ref).
"""
function predict(fit::NBGroupedCovFit, Y::AbstractMatrix{<:Union{Missing, Real}},
                 X::AbstractArray{<:Real, 3};
                 type::Symbol = :response, mask = nothing)
    _nb_grouped_check_type(type)
    Y, mask = _postfit_counts(Y, mask, "predict")
    Z = getLV(fit, Y, X; rotate = false, mask = mask)
    O = _build_offset(X, fit.γ)
    η = fit.β .+ O .+ fit.Λ * Z'
    type === :link && return η
    return linkinv.(Ref(fit.link), _clamp_eta.(η))
end

"""
    fitted(fit::NBGroupedCovFit, Y, X; mask=nothing) -> p×n matrix of fitted means.
"""
fitted(fit::NBGroupedCovFit, Y::AbstractMatrix{<:Union{Missing, Real}}, X::AbstractArray{<:Real, 3};
       mask = nothing) =
    predict(fit, Y, X; type = :response, mask = mask)

"""
    residuals(fit::NBGroupedCovFit, Y, X; type=:dunnsmyth, rng=Random.default_rng(),
              mask=nothing) -> p×n matrix

Conditional residuals for a grouped-dispersion NB2 fit with covariates, with the
per-species size `r_group[group[t]]` and the mean `μ = exp(β + Xγ + Λẑ)`. `:dunnsmyth`
returns Dunn-Smyth randomized quantile residuals (approximately N(0,1) under a correct
model; pass a fixed `rng` to reproduce), `:pearson` returns `(Y − μ) / √(μ + μ²/r)`.
A group whose fitted `r` is at the Poisson limit uses the Poisson CDF. Cells with
`mask[t, s] == false` are `NaN`.

`Y` may hold `missing`, as given to the fitter: those cells are unobserved, so the
residual there is `NaN` (as R returns `NA`).
"""
function residuals(fit::NBGroupedCovFit, Y::AbstractMatrix{<:Union{Missing, Real}},
                   X::AbstractArray{<:Real, 3};
                   type::Symbol = :dunnsmyth,
                   rng::AbstractRNG = Random.default_rng(),
                   mask = nothing)
    _nb_grouped_check_residual_type(type)
    Y, mask = _postfit_counts(Y, mask, "residuals")
    μ = predict(fit, Y, X; type = :response, mask = mask)
    return _nb_grouped_residuals(Y, μ, _nb_grouped_rvec(fit), type, rng, mask)
end

# ---------------------------------------------------------------------------
# getResidualCor (both fits)
# ---------------------------------------------------------------------------

"""
    getResidualCor(fit::Union{NBGroupedFit, NBGroupedCovFit}; level=:unit) -> p×p matrix

Implied species correlation `cov2cor(ΛΛᵀ)` of a grouped-dispersion NB2 fit. This is the
latent-scale correlation without a link-implicit residual, the same matrix as gllvmTMB's
`getResidualCor()` (`extract_Sigma(link_residual = "none")`, with no unique variance in
these fits). It does not depend on the dispersion, the covariates or the loadings'
rotation. The diagonal is exactly 1; a species whose loadings row is zero has no
latent variance, and its row and column are `NaN`. These fits have a single latent tier,
so only `level = :unit` (or its alias `:B`) is accepted.
"""
function getResidualCor(fit::Union{NBGroupedFit, NBGroupedCovFit}; level::Symbol = :unit)
    lvl = _canonical_level(level)
    lvl === :unit || throw(ArgumentError(
        "getResidualCor(::$(nameof(typeof(fit)))) has a single latent tier, level = :unit " *
        "(or the alias :B); got :$level"))
    return _latent_correlation(_latent_sigma(fit.Λ, zeros(size(fit.Λ, 1))))
end

"""
    getResidualCor(fit::Union{PoissonFit, NBFit}; level=:unit) -> p×p matrix
    getResidualCor(fit::Union{PoissonFit, NBFit}, Y; mask=nothing, level=:unit) -> p×p matrix

Implied species correlation `cov2cor(ΛΛᵀ)` of a Laplace Poisson or NB2 fit: the latent part
only, as in gllvmTMB's `getResidualCor()` (`extract_Sigma(link_residual = "none")`). The two
match for an R fit with `latent(..., unique = FALSE)`. R's default `latent()` also adds a
unique variance per species, which these fits do not have. `Y` and `mask` are accepted so that a call written for [`correlation`](@ref) also works; they do not
change the result. `correlation(fit, Y)` is a different matrix: it adds the link-implicit
residual to the diagonal before scaling.

With `K = 1` every off-diagonal entry is `+1` or `-1`, because one latent variable carries
all of the covariance. A species whose loadings row is zero has a `NaN` row and column.
"""
function getResidualCor(fit::Union{PoissonFit, NBFit}; level::Symbol = :unit)
    lvl = _canonical_level(level)
    lvl === :unit || throw(ArgumentError(
        "getResidualCor(::$(nameof(typeof(fit)))) has a single latent tier, level = :unit " *
        "(or the alias :B); got :$level"))
    return _latent_correlation(_latent_sigma(fit.Λ, zeros(size(fit.Λ, 1))))
end
getResidualCor(fit::Union{PoissonFit, NBFit}, Y::AbstractMatrix; mask = nothing,
               level::Symbol = :unit) = getResidualCor(fit; level = level)
