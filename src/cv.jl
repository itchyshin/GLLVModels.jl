# Cross-Validation (CV) Engine for GLLVModels.jl
#
# Implements K-fold cross-validation supporting:
#   - Random entry-wise (cell-level) split
#   - Site-level block split (leave out entire site columns)
#   - Species-level block split (leave out entire species rows)
#
# Evaluates out-of-sample:
#   - Log-likelihood (plug-in: cell log-densities at an estimated latent score, not integrated over it;
#     a held-out species has no latent term)
#   - Mean Squared Error (MSE)
#   - Dunn–Smyth randomized quantile residuals (their spread is usually above 1, also for a correct model; see `CVResult`)
#
# References:
#   - Warton et al. 2015 (So many variables: Joint species distribution modelling)
#   - Niku et al. 2019 (gllvm: Fast analysis of multivariate abundance data)
#   - Dunn & Smyth 1996 (Randomized quantile residuals)

using Random
using LinearAlgebra
using Statistics
using Printf

@doc raw"""
    CVResult

Summary container holding out-of-sample cross-validation evaluation results.

Fields:
- `k_folds::Int`: number of folds ($K$)
- `split::Symbol`: split strategy (`:random`, `:site`, or `:species`)
- `loglik::Float64`: total out-of-sample plug-in log-density, summed across all test cells. Each cell is
  scored at the fold's estimates. Under `:random` and `:site` the site's latent score is set to one
  value: its posterior mode given the site's training cells, or 0 when the site has none (every cell
  under `:site`). Under `:species` a held-out species has no loadings, so its cells are scored at the
  mean intercept of the training species (with `X`, at the mean from `X`), with no latent term. The
  latent score is not integrated out, so this is not the marginal (predictive) log-density of the
  held-out cells.
- `mse::Float64`: overall out-of-sample Mean Squared Error
- `residual_mean::Float64`: sample mean of out-of-sample Dunn–Smyth randomized quantile residuals (target ≈ 0)
- `residual_std::Float64`: sample standard deviation of out-of-sample randomized quantile residuals.
  Do not use 1 as its target: held-out cells are scored at estimated values, so it is usually above 1
  even when the fitted model is the correct one. Binary (0/1) data are an exception: there the `:site`
  and `:species` splits often give values close to 1, or slightly below. The reason depends on `split`:
    - `:random`: the latent score of a site is estimated from that site's other observed cells (and set
      to 0 if it has none), and the parameters from the fold's training cells only. A held-out cell
      therefore differs from its prediction by its own noise plus the error of those estimates.
      The value depends on the loadings, on `p` and on `n`, so there is no fixed upper limit for a
      correct model. Examples from five-fold runs on data simulated from the fitted model, `n` = 80
      and 200: Gaussian with `σ` = 0.6, `K` = 2 and normal loadings of SD 0.8 gave 1.18 to 1.61 at
      `p` = 8 and 1.09 to 1.16 at `p` = 20. Poisson with `K` = 1 and 2 and loadings of absolute size 0.2 to
      1.3 gave 1.07 to 1.98 at `p` = 8 and 1.01 to 1.16 at `p` = 20. Stronger loadings, fewer traits
      or fewer sites can give larger values.
    - `:site`: a held-out site is scored at latent score 0. For the Gaussian family with all traits
      observed equally often, `residual_std` is about `sqrt(1 + sum(abs2, Λ) / (p * σ²))`, that is,
      the squared loadings summed over the `K` latent variables for each trait, then averaged over traits.
    - `:species`: a held-out species has no fitted intercept or loadings, so it is scored at the mean
      intercept of the training species, without a latent term. For the Gaussian family without `X`,
      `residual_std` is about `sqrt(1 + (sum(abs2, Λ) + sum(abs2, d)) / (p * σ²))`, where `d[t]` is
      the intercept of species `t` minus that mean.
- `fold_logliks::Vector{Float64}`: the same plug-in log-density for each fold
- `fold_mses::Vector{Float64}`: out-of-sample MSE for each fold
- `fold_residual_means::Vector{Float64}`: mean of quantile residuals per fold
- `fold_residual_stds::Vector{Float64}`: standard deviation of quantile residuals per fold
- `predictions::Matrix{Float64}`: $p \times n$ matrix of out-of-sample predicted response values $\hat{\mu}$ (for `Binomial` with trial counts `N`, the expected count $N\hat{\mu}$, on the scale of `Y`)
- `residuals::Matrix{Float64}`: $p \times n$ matrix of out-of-sample Dunn–Smyth randomized quantile residuals
- `fits::Vector{Any}`: fitted model objects from each training fold
"""
struct CVResult
    k_folds::Int
    split::Symbol
    loglik::Float64
    mse::Float64
    residual_mean::Float64
    residual_std::Float64
    fold_logliks::Vector{Float64}
    fold_mses::Vector{Float64}
    fold_residual_means::Vector{Float64}
    fold_residual_stds::Vector{Float64}
    predictions::Matrix{Float64}
    residuals::Matrix{Float64}
    fits::Vector{Any}
end

# StatsAPI extractors
StatsAPI.loglikelihood(res::CVResult) = res.loglik
StatsAPI.residuals(res::CVResult; type::Symbol = :dunnsmyth) = res.residuals
StatsAPI.predict(res::CVResult) = res.predictions
StatsAPI.fitted(res::CVResult) = res.predictions

function Base.show(io::IO, ::MIME"text/plain", res::CVResult)
    println(io, "GLLVModels $(res.k_folds)-Fold Cross-Validation ($(res.split) split)")
    println(io, "  Out-of-sample logLik: ", @sprintf("%.4f", res.loglik))
    println(io, "  Out-of-sample MSE:    ", @sprintf("%.6f", res.mse))
    println(io, "  Residual Mean:        ", @sprintf("%.4f", res.residual_mean), " (target ≈ 0)")
    println(io, "  Residual Std:         ", @sprintf("%.4f", res.residual_std),
            " (usually above 1, also for a correct model)")
    println(io, "\nFold breakdown:")
    println(io, "  Fold     logLik        MSE   Resid.Mean   Resid.Std")
    for k in 1:res.k_folds
        @printf(io, "   %3d  %10.4f  %10.6f  %10.4f  %10.4f\n",
                k, res.fold_logliks[k], res.fold_mses[k],
                res.fold_residual_means[k], res.fold_residual_stds[k])
    end
end

function Base.show(io::IO, res::CVResult)
    print(io, "CVResult($(res.k_folds)-fold $(res.split), logLik=", round(res.loglik, digits=2), ", MSE=", round(res.mse, digits=4), ")")
end

# -----------------------------------------------------------------------------
# Parameter extraction & helper dispatch
# -----------------------------------------------------------------------------

function _cv_extract_params(fit)
    if fit isa GllvmFit
        p_fit = size(fit.pars.Λ, 1)
        β = (fit.pars.β === nothing || isempty(fit.pars.β)) ? zeros(Float64, p_fit) : fit.pars.β
        return (fit.pars.Λ, β, IdentityLink())
    elseif hasfield(typeof(fit), :Λ) && hasfield(typeof(fit), :β) && hasfield(typeof(fit), :link)
        return (fit.Λ, fit.β, fit.link)
    elseif hasfield(typeof(fit), :Λ) && hasfield(typeof(fit), :β)
        return (fit.Λ, fit.β, IdentityLink())
    elseif hasfield(typeof(fit), :pars)
        Λ = haskey(fit.pars, :Λ) ? fit.pars.Λ : fit.pars.Λ_B
        p_fit = size(Λ, 1)
        β = (haskey(fit.pars, :β) && fit.pars.β !== nothing && !isempty(fit.pars.β)) ? fit.pars.β : zeros(Float64, p_fit)
        return (Λ, β, IdentityLink())
    else
        throw(ArgumentError("Cannot extract parameters from fitted model of type $(typeof(fit))"))
    end
end

# Fixed-effect mean `X[t, s, :] ⋅ β` of a Gaussian fold fit; 0 when it has no β.
function _cv_gaussian_mean(fit::GllvmFit, X, t::Int, s::Int)
    β = fit.pars.β
    (β === nothing || isempty(β)) && return 0.0
    X === nothing && _has_intercept_design(fit) && return _intercept_mean(fit)[t]   # intercepts (#519)
    return dot(view(X, t, s, :), β)
end

function _cv_site_mode(fit::GllvmFit, family::Normal, Y::AbstractMatrix, s::Int, mask_s, N_mat, train_species::Vector{Int};
                       X = nothing)
    p_fit = size(fit.pars.Λ, 1)
    K = size(fit.pars.Λ, 2)

    obs_in_train = [i for (i, t) in enumerate(train_species) if mask_s === nothing || mask_s[t]]
    isempty(obs_in_train) && return zeros(Float64, K)

    Λ_obs = fit.pars.Λ[obs_in_train, :]
    # `Y` may be `Union{Missing,Float64}`. The mask has already dropped those
    # cells; materialise the observed responses so the score does not see Missing.
    y_obs = Float64.(Y[train_species[obs_in_train], s])
    Xs = X === nothing ? nothing : X[train_species, s:s, :]
    μ_obs = _fitted_mean(fit, view(Y, train_species, s:s), Xs)[obs_in_train, 1]

    σ_eps = fit.pars.σ_eps
    Ψ_obs = (σ_eps^2) * I(length(obs_in_train))
    ΨiΛ = Ψ_obs \ Λ_obs
    M = Symmetric(I(K) + Λ_obs' * ΨiΛ)
    z = M \ (ΨiΛ' * (y_obs .- μ_obs))
    return z
end

function _cv_site_mode(fit, family, Y::AbstractMatrix, s::Int, mask_s, N_mat, train_species::Vector{Int};
                       X = nothing)
    Λ, β, link = _cv_extract_params(fit)
    K = size(Λ, 2)
    p_fit = size(Λ, 1)

    obs_in_train = [i for (i, t) in enumerate(train_species) if mask_s === nothing || mask_s[t]]
    isempty(obs_in_train) && return zeros(Float64, K)

    n_train = length(train_species)
    y_sub = Y[train_species, s]
    n_sub = N_mat === nothing ? fill(1, n_train) : N_mat[train_species, s]
    mask_sub = [mask_s === nothing ? true : mask_s[t] for t in train_species]
    # Non-Normal :species folds fit all p rows with held-out species masked, so
    # Λ and β stay length p while y_sub drops those rows. Score the site mode
    # with the matching training-species loading layout (#768).
    if p_fit == n_train
        Λ_sub, β_sub = Λ, β
    elseif p_fit >= maximum(train_species)
        Λ_sub = Λ[train_species, :]
        β_sub = length(β) == p_fit ? β[train_species] : β
    else
        throw(DimensionMismatch("cv site mode: loadings have $p_fit rows; cannot score $(n_train) training species"))
    end

    rows = p_fit == n_train ? (1:n_train) : train_species
    return _cv_laplace_mode(fit, family, y_sub, n_sub, Λ_sub, β_sub, link, mask_sub, rows)
end

# Dispersion fields of a fold fit, per family, as `_cv_cell_eval` reads them.
_cv_disp_fields(::NegativeBinomial) = (:r, :rvec, :r_group)
_cv_disp_fields(::Beta) = (:φ, :φvec)
_cv_disp_fields(::Gamma) = (:α, :αvec)
_cv_disp_fields(family) = ()

# Family marker carrying dispersion `d`, in the layout the Laplace mode solvers read.
_cv_with_disp(::NegativeBinomial, d) = NegativeBinomial(d, 0.5; check_args = false)
_cv_with_disp(::Beta, d) = Beta(d, 1.0; check_args = false)
_cv_with_disp(::Gamma, d) = Gamma(d, 1.0; check_args = false)

# Site-mode solve at the fold fit's own dispersion. `family` is the marker the caller passed
# (`NegativeBinomial()` has r = 1, `Gamma()` shape 1, `Beta()` precision 1) and says nothing
# about the fitted value, but the mode of z depends on it: the score and curvature of the
# NB2, Gamma and Beta log-densities scale with the dispersion. `rows` are the rows of the
# fit that hold the training species. A fit with no dispersion field keeps the marker.
function _cv_laplace_mode(fit, family, y, n, Λ, β, link, mask, rows)
    names = _cv_disp_fields(family)
    any(nm -> hasfield(typeof(fit), nm), names) ||
        return _laplace_mode(family, y, n, Λ, β, link; mask = mask)
    d = [_cv_disp(fit, names, 1.0, i, false) for i in rows]
    all(==(first(d)), d) &&
        return _laplace_mode(_cv_with_disp(family, first(d)), y, n, Λ, β, link; mask = mask)
    fams = [_cv_with_disp(family, di) for di in d]
    return _grouped_getLV_mode(fams, y, n, Λ, β, link; mask = mask)
end

# -----------------------------------------------------------------------------
# Out-of-sample cell-level evaluation (log-likelihood + Dunn–Smyth residual)
# -----------------------------------------------------------------------------

# Continuous cell: u = F(y), no jitter (lo = hi). The log tail goes to `_ds_z` so an upper (or lower)
# tail below floatmin, where `ccdf` underflows to 0, still gives a finite residual that keeps growing
# with y (#767). `v` is 1 on the lower side and 0 on the upper side so that `lmass` is used unscaled.
function _cv_ds_z_continuous(d, y)
    F = cdf(d, y)
    S = ccdf(d, y)
    lower = F <= 0.5
    return _ds_z(F, F, S, S, lower ? 1.0 : 0.0;
                 lmass = lower ? logcdf(d, y) : Distributions.logccdf(d, y))
end

# Fitted dispersion of species `t` for the cell density. Grouped fits (`disp_group`) store one
# value per group plus `group` (species -> group index), so the value is `raw[group[t]]`; other
# vector fits are per species. `heldout = true` (a species the training fit never saw, so it has
# no dispersion of its own) keeps the earlier lookup unchanged: `t` is `1` there, the grouped
# NB2 field is not read and its constant default applies. Which dispersion a held-out species
# should get is an open design question.
function _cv_disp(fit, names::Tuple, default::Float64, t::Int, heldout::Bool)
    raw = default
    for nm in names
        if hasfield(typeof(fit), nm)
            raw = getfield(fit, nm)
            break
        end
    end
    raw isa AbstractVector || return Float64(raw)
    i = (!heldout && hasfield(typeof(fit), :group)) ? fit.group[t] : min(t, length(raw))
    return Float64(raw[i])
end

function _cv_cell_eval(fit, family::Normal, y::Real, μ::Real, t::Int, s::Int, N_mat, rng::AbstractRNG; heldout::Bool = false)
    σ = if fit isa GllvmFit
        fit.pars.σ_eps
    elseif hasfield(typeof(fit), :σ_eps)
        fit.σ_eps
    elseif hasfield(typeof(fit), :pars) && haskey(fit.pars, :σ_eps)
        fit.pars.σ_eps
    else
        1.0
    end
    d = Normal(μ, max(σ, 1e-12))
    ll = logpdf(d, y)
    r = (y - μ) / max(σ, 1e-12)
    return (ll, r)
end

function _cv_cell_eval(fit, family::Poisson, y::Real, μ::Real, t::Int, s::Int, N_mat, rng::AbstractRNG; heldout::Bool = false)
    μ_c = max(Float64(μ), 1e-12)
    d = Poisson(μ_c)
    yi = round(Int, y)
    ll = logpdf(d, yi)
    r = _ds_z_discrete(d, yi, rand(rng))
    return (ll, r)
end

function _cv_cell_eval(fit, family::Binomial, y::Real, μ::Real, t::Int, s::Int, N_mat, rng::AbstractRNG; heldout::Bool = false)
    μ_c = clamp(Float64(μ), 1e-12, 1.0 - 1e-12)
    N = N_mat === nothing ? 1 : Int(N_mat[t, s])
    d = Binomial(N, μ_c)
    yi = round(Int, y)
    ll = logpdf(d, yi)
    r = _ds_z_discrete(d, yi, rand(rng))
    return (ll, r)
end

function _cv_cell_eval(fit, family::NegativeBinomial, y::Real, μ::Real, t::Int, s::Int, N_mat, rng::AbstractRNG; heldout::Bool = false)
    μ_c = max(Float64(μ), 1e-12)
    r_disp = _cv_disp(fit, heldout ? (:r, :rvec) : (:r, :rvec, :r_group), 1.0, t, heldout)
    # Accurate at the Poisson limit, for the score and the residual. The mean is capped at 1e12
    # times the size (success probability 1e-12), so a predicted mean that overflows to Inf still
    # gives a finite score.
    d = _NB2Mean(min(μ_c, 1e12 * r_disp), r_disp)
    yi = round(Int, y)
    ll = logpdf(d, yi)
    r = _ds_z_discrete(d, yi, rand(rng))
    return (ll, r)
end

function _cv_cell_eval(fit, family::Beta, y::Real, μ::Real, t::Int, s::Int, N_mat, rng::AbstractRNG; heldout::Bool = false)
    μ_c = clamp(Float64(μ), 1e-6, 1.0 - 1e-6)
    φ = _cv_disp(fit, (:φ, :φvec), 10.0, t, heldout)
    d = Beta(μ_c * φ, (1.0 - μ_c) * φ)
    yc = clamp(Float64(y), 1e-6, 1.0 - 1e-6)
    ll = _beta_logpdf(μ_c * φ, (1.0 - μ_c) * φ, yc)
    r = _cv_ds_z_continuous(d, yc)
    return (ll, r)
end

function _cv_cell_eval(fit, family::Gamma, y::Real, μ::Real, t::Int, s::Int, N_mat, rng::AbstractRNG; heldout::Bool = false)
    μ_c = max(Float64(μ), 1e-12)
    α = _cv_disp(fit, (:α, :αvec), 1.0, t, heldout)
    θ = μ_c / α
    d = Gamma(α, θ)
    yc = max(Float64(y), 1e-12)
    ll = _gamma_logpdf(α, μ_c, yc)
    r = _cv_ds_z_continuous(d, yc)
    return (ll, r)
end

function _cv_cell_eval(fit, family::Exponential, y::Real, μ::Real, t::Int, s::Int, N_mat, rng::AbstractRNG; heldout::Bool = false)
    μ_c = max(Float64(μ), 1e-12)
    d = Exponential(μ_c)
    yc = max(Float64(y), 1e-12)
    ll = logpdf(d, yc)
    r = _cv_ds_z_continuous(d, yc)
    return (ll, r)
end

# Per-species keyword arguments for a fit on the training species only: `weights` given as a
# p-row matrix and `disp_group` given as a length-p vector are subset to `ts`; scalars, symbols,
# per-unit vectors and everything else pass through unchanged.
function _cv_species_subset_kwargs(kwargs, ts::Vector{Int}, p::Int)
    kw = NamedTuple(kwargs)
    if haskey(kw, :weights) && kw.weights isa AbstractMatrix && size(kw.weights, 1) == p
        kw = merge(kw, (weights = kw.weights[ts, :],))
    end
    if haskey(kw, :disp_group) && kw.disp_group isa AbstractVector && length(kw.disp_group) == p
        kw = merge(kw, (disp_group = kw.disp_group[ts],))
    end
    return kw
end

# `mask` keyword for a Gaussian :site / :species fold fit on the training block. Empty when
# every cell of the block is observed, so a complete block is fitted exactly as before.
_cv_block_mask_kw(block_mask) = all(block_mask) ? NamedTuple() : (mask = block_mask,)

# -----------------------------------------------------------------------------
# Main cv_gllvm entry point
# -----------------------------------------------------------------------------

@doc raw"""
    cv_gllvm(Y::AbstractMatrix;
             k_folds::Integer = 5,
             split::Symbol = :random,
             family = Normal(),
             K::Integer = 1,
             num_lv::Union{Nothing, Integer} = nothing,
             rng::AbstractRNG = Random.default_rng(),
             mask = nothing,
             N = nothing,
             kwargs...) -> CVResult

Run $K$-fold cross-validation on community response matrix `Y` ($p \times n$,
species/traits $\times$ sites/observations).

Supported `split` strategies:
- `:random` (or `:cell`, `:entry`): random entry-wise split across all observed cells.
- `:site` (or `:site_block`, `:site_level`, `:column`): site-level block cross-validation holding out entire site columns.
- `:species` (or `:species_block`, `:species_level`, `:row`): species-level block cross-validation holding out entire species rows.

For the Gaussian family, a fixed-effect design `X` (a `p×n×q` array, as for
[`fit_gaussian_gllvm`](@ref)) may be passed as `X = X`; it is subset with each
fold's training data, and held-out cells are predicted at `X[t, s, :] ⋅ β̂`.
On a `:random` split that Gaussian fold is the observed-cell fit: held-out
cells, and cells already missing in `Y` or marked `false` in `mask`, do not
enter the fold likelihood. A mean imputation of those cells is only a starting
value inside [`fit_gaussian_gllvm`](@ref).
Other families reject `X`. `offset`, `X_lv` and `row_eff` are not supported and are
rejected: the fold fits would use them but the held-out predictions would not. For the
Gaussian family `pervar = true` and `disp_group` are rejected as well.

Only `Normal`, `Poisson`, `Binomial`, `NegativeBinomial`, `Beta`, `Gamma` and
`Exponential` can be scored; any other `family` throws an `ArgumentError`.

Returns a [`CVResult`](@ref) containing the out-of-sample plug-in log-density
(at an estimated latent score, not integrated over it; for a held-out species at
the mean intercept, with no latent term), MSE,
Dunn–Smyth randomized quantile residuals, predictions, and per-fold metrics.

# Examples
```julia
using GLLVModels, Random
using Distributions: Poisson

# 5-fold random cell-level CV on count data
Y = rand(0:10, 6, 40)
cv_res = cv_gllvm(Y; k_folds = 5, split = :random, family = Poisson(), K = 2)
cv_res.mse
cv_res.loglik

# 4-fold site-block CV
cv_site = cv_gllvm(Y; k_folds = 4, split = :site, family = Poisson(), K = 1)
```
"""
function cv_gllvm(Y::AbstractMatrix;
                  k_folds::Integer = 5,
                  split::Symbol = :random,
                  family = Normal(),
                  K::Integer = 1,
                  num_lv::Union{Nothing, Integer} = nothing,
                  rng::AbstractRNG = Random.default_rng(),
                  mask = nothing,
                  N = nothing,
                  kwargs...)
    p, n = size(Y)
    family isa Binomial &&
        _validate_binomial_family_trials(family, Y; N = N, mask = mask, caller = "cv_gllvm")
    K_actual = num_lv === nothing ? K : num_lv
    k_folds >= 2 || throw(ArgumentError("k_folds must be ≥ 2; got $k_folds"))

    # Canonicalize split symbol
    split_mode = if split in (:random, :cell, :entry)
        :random
    elseif split in (:site, :site_block, :site_level, :column)
        :site
    elseif split in (:species, :species_block, :species_level, :row)
        :species
    else
        throw(ArgumentError("Unknown split :$split. Supported: :random, :site, :species"))
    end

    # Only families with a `_cv_cell_eval` method have an out-of-sample density and
    # Dunn–Smyth residual; refuse the rest before any fit (#773).
    family isa Union{Normal, Poisson, Binomial, NegativeBinomial, Beta, Gamma, Exponential} ||
        throw(ArgumentError(
            "cv_gllvm cannot score family $(family): it has no out-of-sample log-density " *
            "or Dunn–Smyth residual. Supported families: Normal, Poisson, Binomial, " *
            "NegativeBinomial, Beta, Gamma, Exponential."))
    _refuse_reml_route("cv_gllvm", kwargs)
    haskey(kwargs, :offset) && throw(ArgumentError(
        "cv_gllvm does not support `offset`: the fold fits would use it but the held-out " *
        "predictions would not, which inflates CV error (#772)."))
    # Same for a latent-variable predictor and a row effect: the scoring below reads only β, Λ,
    # the link and the dispersion of each fold fit, so the site scores would be centred at 0
    # instead of `X_lv * alpha_lv` and the row effect would be left out of every held-out mean.
    get(kwargs, :X_lv, nothing) === nothing || throw(ArgumentError(
        "cv_gllvm does not support `X_lv`: the fold fits would use it but the held-out " *
        "predictions would not (the site scores are centred at 0, not at X_lv * alpha_lv), " *
        "so the score does not describe the fitted model."))
    get(kwargs, :row_eff, :none) === :none || throw(ArgumentError(
        "cv_gllvm does not support `row_eff`: the fold fits would estimate a row effect but " *
        "the held-out predictions would leave it out, so the score does not describe " *
        "the fitted model."))
    if family isa Normal
        get(kwargs, :pervar, false) === false || throw(ArgumentError(
            "cv_gllvm does not support `pervar = true`: the Gaussian fold fits and the " *
            "held-out density use one shared residual SD."))
        get(kwargs, :disp_group, nothing) === nothing || throw(ArgumentError(
            "cv_gllvm does not support `disp_group` for the Gaussian family: the fold fits " *
            "and the held-out density use one shared residual SD."))
    end

    # A Gaussian fixed-effect design X (p×n×q) is subset alongside each fold's data.
    X = get(kwargs, :X, nothing)
    # `fit_kw` goes to the Gaussian fold fits, which are not routed through `fit_gllvm`; the
    # dispatcher's keywords are checked above and only their neutral values reach this point.
    fit_kw = Base.structdiff(values(kwargs), NamedTuple{(:X, :X_lv, :row_eff, :pervar, :disp_group)})
    if X !== nothing
        family isa Normal || throw(ArgumentError(
            "cv_gllvm supports a fixed-effect design X only for the Gaussian family"))
        (X isa AbstractArray{<:Real, 3} && size(X, 1) == p && size(X, 2) == n) ||
            throw(ArgumentError("X must be a p×n×q array matching Y ($p×$n); got size $(size(X))"))
    end

    # Determine base observation mask (ignoring missing values)
    base_mask = trues(p, n)
    @inbounds for s in 1:n, t in 1:p
        if ismissing(Y[t, s])
            base_mask[t, s] = false
        end
    end
    if mask !== nothing
        base_mask .&= mask
    end

    n_obs = count(base_mask)
    n_obs > 0 || throw(ArgumentError("No observed cells in response matrix Y"))

    # `missing` cells are already out of `base_mask`, and the Gaussian fold fits subset or
    # impute them. The other families hand `Y` itself to `fit_gllvm(...; mask = train_mask)`
    # and to the site-mode solver, where a column of `Union{Missing, T}` stopped with a raw
    # `MethodError` although the same data with the cells marked by `mask` ran. Those cells
    # get a placeholder inside the family's support, as in the fitters (`_sanitize_unobserved`);
    # no fold fit and no score reads it, because every use of `Y` below is behind a mask.
    if !(family isa Normal) && Missing <: eltype(Y) && any(ismissing, Y)
        Y = _sanitize_unobserved(Y, base_mask, family isa Beta ? 0.5 :
                                 family isa Union{Gamma, Exponential} ? 1.0 : 0)
    end

    # Partitioning into K folds
    test_cell_groups = Vector{Vector{Tuple{Int, Int}}}(undef, k_folds)

    if split_mode === :random
        k_folds <= n_obs || throw(ArgumentError("k_folds ($k_folds) cannot exceed number of observed cells ($n_obs)"))
        valid_cells = Tuple{Int, Int}[]
        sizehint!(valid_cells, n_obs)
        @inbounds for s in 1:n, t in 1:p
            if base_mask[t, s]
                push!(valid_cells, (t, s))
            end
        end
        shuffled = Random.shuffle(rng, valid_cells)
        for k in 1:k_folds
            test_cell_groups[k] = Tuple{Int, Int}[]
        end
        for (i, cell) in enumerate(shuffled)
            fold_idx = mod1(i, k_folds)
            push!(test_cell_groups[fold_idx], cell)
        end
    elseif split_mode === :site
        k_folds <= n || throw(ArgumentError("k_folds ($k_folds) cannot exceed number of sites ($n)"))
        sites = Random.shuffle(rng, collect(1:n))
        site_groups = [Int[] for _ in 1:k_folds]
        for (i, s) in enumerate(sites)
            push!(site_groups[mod1(i, k_folds)], s)
        end
        for k in 1:k_folds
            test_cell_groups[k] = Tuple{Int, Int}[]
            for s in site_groups[k]
                for t in 1:p
                    if base_mask[t, s]
                        push!(test_cell_groups[k], (t, s))
                    end
                end
            end
        end
    elseif split_mode === :species
        k_folds <= p || throw(ArgumentError("k_folds ($k_folds) cannot exceed number of species ($p)"))
        species = Random.shuffle(rng, collect(1:p))
        species_groups = [Int[] for _ in 1:k_folds]
        for (i, t) in enumerate(species)
            push!(species_groups[mod1(i, k_folds)], t)
        end
        for k in 1:k_folds
            test_cell_groups[k] = Tuple{Int, Int}[]
            for t in species_groups[k]
                for s in 1:n
                    if base_mask[t, s]
                        push!(test_cell_groups[k], (t, s))
                    end
                end
            end
        end
    end

    predictions = fill(NaN, p, n)
    residuals_mat = fill(NaN, p, n)
    fits = Vector{Any}(undef, k_folds)

    fold_logliks = zeros(Float64, k_folds)
    fold_mses    = zeros(Float64, k_folds)
    fold_res_means = zeros(Float64, k_folds)
    fold_res_stds  = zeros(Float64, k_folds)

    all_sq_errs = Float64[]
    all_resids  = Float64[]
    total_ll    = 0.0

    for k in 1:k_folds
        test_cells = test_cell_groups[k]
        train_mask = copy(base_mask)
        for (t, s) in test_cells
            train_mask[t, s] = false
        end

        # Fit model on training fold
        fit_k = if family isa Normal
            if all(train_mask)
                X === nothing ? _fit_gaussian_trait_intercepts(Y; K = K_actual, fit_kw...) :
                                fit_gaussian_gllvm(Y; K = K_actual, X = X, fit_kw...)
            elseif split_mode === :site
                train_sites = findall(s -> any(view(train_mask, :, s)), 1:n)
                Xk = X === nothing ? nothing : X[:, train_sites, :]
                # Training sites can still hold unobserved cells (`mask = false` or `missing`):
                # the fold fit must not read them as data.
                mk = _cv_block_mask_kw(train_mask[:, train_sites])
                Xk === nothing ? _fit_gaussian_trait_intercepts(view(Y, :, train_sites); K = K_actual, mk..., fit_kw...) :
                                 fit_gaussian_gllvm(view(Y, :, train_sites); K = K_actual, X = Xk, mk..., fit_kw...)
            elseif split_mode === :species
                train_species = findall(t -> any(view(train_mask, t, :)), 1:p)
                Xk = X === nothing ? nothing : X[train_species, :, :]
                mk = _cv_block_mask_kw(train_mask[train_species, :])
                Xk === nothing ? _fit_gaussian_trait_intercepts(view(Y, train_species, :); K = K_actual, mk..., fit_kw...) :
                                 fit_gaussian_gllvm(view(Y, train_species, :); K = K_actual, X = Xk, mk..., fit_kw...)
            else
                # Random cell split. Fit p(Y_train | θ) on the observed cells.
                # Held-out cells and cells already missing in Y stay masked, so
                # they add nothing to the fold likelihood. `fit_gaussian_gllvm`
                # mean-imputes those cells only as a warm start, then refits the
                # masked marginal (G18-F1). A second fit of the imputed matrix
                # as if those cells were observed shrinks the fold toward its
                # own predictions.
                if X === nothing
                    _fit_gaussian_trait_intercepts(Y; K = K_actual, mask = train_mask, fit_kw...)
                else
                    fit_gaussian_gllvm(Y; K = K_actual, X = X, mask = train_mask, fit_kw...)
                end
            end
        else
            if split_mode === :species
                # Fit the training species only: a held-out species has no observed cell
                # in this fold, and a trait with no observed cell is refused by the
                # fitters. `_cv_site_mode` reads the n_train-row fit directly.
                ts = findall(t -> any(view(train_mask, t, :)), 1:p)
                kw_k = _cv_species_subset_kwargs(kwargs, ts, p)
                if N !== nothing
                    fit_gllvm(Y[ts, :]; family = family, K = K_actual, mask = train_mask[ts, :], N = N[ts, :], kw_k...)
                else
                    fit_gllvm(Y[ts, :]; family = family, K = K_actual, mask = train_mask[ts, :], kw_k...)
                end
            elseif N !== nothing
                fit_gllvm(Y; family = family, K = K_actual, mask = train_mask, N = N, kwargs...)
            else
                fit_gllvm(Y; family = family, K = K_actual, mask = train_mask, kwargs...)
            end
        end
        fits[k] = fit_k

        Λ, β, link = _cv_extract_params(fit_k)
        p_fit = size(Λ, 1)

        train_spec_vec = split_mode === :species ? findall(t -> any(view(train_mask, t, :)), 1:p) : collect(1:p)

        # Precompute per-site conditional latent scores using training observations
        Z_hat = zeros(Float64, n, size(Λ, 2))
        for s in 1:n
            Z_hat[s, :] = _cv_site_mode(fit_k, family, Y, s, view(train_mask, :, s), N, train_spec_vec; X = X)
        end

        fold_ll = 0.0
        fold_errs = Float64[]
        fold_rvec = Float64[]

        for (t, s) in test_cells
            y_val = Y[t, s]
            z_s = @view Z_hat[s, :]

            # For species-block split, map to fitted row or use average
            t_idx = findfirst(==(t), train_spec_vec)
            β_t = if fit_k isa GllvmFit && X !== nothing
                _cv_gaussian_mean(fit_k, X, t, s)   # β is a covariate vector, not per-species
            else
                (t_idx !== nothing && t_idx <= length(β)) ? β[t_idx] : (isempty(β) ? 0.0 : mean(β))
            end
            Λ_t_dot_z = (t_idx !== nothing && t_idx <= size(Λ, 1)) ? dot(@view(Λ[t_idx, :]), z_s) : 0.0
            η = β_t + Λ_t_dot_z
            μ = linkinv(link, η)

            # Binomial with trial counts: `y` is a count out of N[t, s], so the
            # prediction is the expected count N * μ, not the probability (#769).
            # `_cv_cell_eval` below keeps μ: its log-density takes (N, μ).
            pred = (family isa Binomial && N !== nothing) ? Float64(N[t, s]) * Float64(μ) : Float64(μ)
            predictions[t, s] = pred
            sq_err = (Float64(y_val) - pred)^2
            push!(fold_errs, sq_err)
            push!(all_sq_errs, sq_err)

            # The Binomial density reads the trial count N[t, s], so it needs the original
            # species row `t`. `t_idx` is a position among the training species (and `1` for a
            # held-out species), which picked the wrong trial count under `split = :species`.
            t_eval = family isa Binomial ? t : (t_idx !== nothing ? t_idx : 1)
            cell_ll, cell_res = _cv_cell_eval(fit_k, family, y_val, μ, t_eval, s, N, rng;
                                              heldout = t_idx === nothing)
            residuals_mat[t, s] = cell_res
            fold_ll += cell_ll
            push!(fold_rvec, cell_res)
            push!(all_resids, cell_res)
        end

        fold_logliks[k] = fold_ll
        total_ll += fold_ll
        fold_mses[k] = isempty(fold_errs) ? 0.0 : mean(fold_errs)
        fold_res_means[k] = isempty(fold_rvec) ? 0.0 : mean(fold_rvec)
        fold_res_stds[k]  = length(fold_rvec) > 1 ? std(fold_rvec) : 0.0
    end

    overall_mse = isempty(all_sq_errs) ? 0.0 : mean(all_sq_errs)
    overall_res_mean = isempty(all_resids) ? 0.0 : mean(all_resids)
    overall_res_std  = length(all_resids) > 1 ? std(all_resids) : 0.0

    return CVResult(
        Int(k_folds),
        split_mode,
        total_ll,
        overall_mse,
        overall_res_mean,
        overall_res_std,
        fold_logliks,
        fold_mses,
        fold_res_means,
        fold_res_stds,
        predictions,
        residuals_mat,
        fits
    )
end
