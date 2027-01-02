# Post-fit ordination extraction for fitted GLLVMs.
#
# Loadings come from the fit; the canonical rotation is the right-singular-
# vector matrix V of Λ (SVD), sign-fixed so each rotated loading column's
# largest-magnitude entry is non-negative and columns are ordered by
# decreasing singular value. Rotating loadings (Λ → Λ V) and scores
# (Z → Z V) by the same V leaves Λ Zᵀ — hence Σ_y — unchanged.

const AnyGllvmFit = Union{
    GllvmFit, GllvmCovFit, GllvmSpeciesCovFit, FourthCornerFit, RRRFit,
    ConstrainedOrdinationFit, RowEffectFit, RowRandomFit, PoissonRandomSlopeFit,
    GaussianRandomSlopeFit, TwoLevelFit, GaussianREMLFit, PhyloGaussianFit,
    GaussianPerVarFit, SPDEGaussianFit, SPDELatentFit, PhyloGLMFit,
    CoevolutionGLMFit, EMPhyloFit, BranchREFit, RelaxedClockFit, PoissonFit,
    BinomialFit, NBFit, BetaFit, GammaFit, OrdinalFit, OrdinalPerTraitFit,
    OrdinalPerTraitCovFit, TweedieFit, StudentTFit, ExponentialFit, LognormalFit,
    MultinomialFit, TruncatedPoissonFit, TruncatedNegBin2Fit, TruncatedNegBin2PerTraitFit,
    TruncatedNegBin1Fit, CensoredPoissonFit, GP1Fit, NB1Fit, COMPoissonFit, BetaBinomialFit,
    BetaBinomialGroupedFit, BetaBinomialGroupedCovFit, BetaHurdleFit,
    DeltaLogNormalFit, HurdlePoissonFit, HurdleNBFit, DeltaGammaFit,
    ZIPFit, ZIPCovFit, ZINBFit, ZINBCovFit, ZIBFit, ZIBCovFit, ZiFit,
    NBGroupedFit, NBGroupedCovFit, BetaGroupedFit, BetaGroupedCovFit,
    GammaGroupedFit, GammaGroupedCovFit, NB1GroupedFit, NB1GroupedCovFit,
    TweedieGroupedFit, TweediePerTraitPowerFit, OrderedBetaFit
}

# `missing` cells of a Laplace binomial post-fit call become masked placeholders, as in the Poisson
# methods. A `Y` with no `missing` is passed through as it is, so its checks do not change.
function _binomial_missing_postfit(Y::AbstractMatrix, mask, caller::AbstractString)
    any(ismissing, Y) || return Y, mask
    _require_integer_responses(_sanitize_missing(Y, 0), caller)
    return _laplace_count_postfit(Y; mask = mask)
end

# The same for Gamma, with a positive placeholder. Only a `Y` whose eltype allows `missing` is
# touched.
function _gamma_missing_postfit(Y::AbstractMatrix, mask)
    Missing <: eltype(Y) || return Y, mask
    m = _resolve_obs_mask_cells(mask, Y)
    return Float64.(_sanitize_unobserved(Y, m, 1.0)), m
end

# Loadings accessor — dispatches over the fitted types.
_loadings(fit::GllvmFit)    = fit.pars.Λ
_loadings(fit::BinomialFit) = fit.Λ

function _loadings(fit)
    if hasfield(typeof(fit), :Λ)
        return fit.Λ
    elseif hasfield(typeof(fit), :Λc)
        return fit.Λc
    elseif hasfield(typeof(fit), :pars) && haskey(fit.pars, :Λ)
        return fit.pars.Λ
    else
        throw(ArgumentError("_loadings not supported for $(typeof(fit))"))
    end
end

# The offset a Laplace post-fit call (getLV / predict / residuals) adds to
# η = β + offset + Λz, for the Poisson, NB2, binomial and hurdle-Poisson fits, which keep
# their training offset in `fit.offset`. The rule follows gllvmTMB's `predict`: training
# rows use the stored training offset; new rows need their own offset, and a missing one
# is refused rather than read as zero (R aborts when `newdata` lacks the offset variable).
# In the matrix API "training rows" means a `Y` of the training size.
# - `offset` given: it is used (scalar, vector or matrix, normalised as at fit time).
# - otherwise, a fit with no offset (or an all-zero one): no offset.
# - otherwise, `Y` of the training size: the stored training offset.
# - otherwise: ArgumentError (new data from an offset fit needs an explicit offset).
function _laplace_prediction_offset(stored, Y::AbstractMatrix, offset, mask,
                                    caller::AbstractString; maskable::Bool = true)
    p, n = size(Y)
    _check_postfit_yn(p, n; mask = mask, caller = caller)     # every caller indexes `mask` next
    if offset !== nothing
        offset === stored && return stored     # already resolved by the calling predict
        return Matrix{Float64}(_normalize_offset(offset, p, n; Y = Y, mask = mask,
                                                 caller = caller, maskable = maskable))
    end
    stored === nothing && return nothing
    if size(stored) == (p, n)
        # A masked fit may hold a non-finite offset at an unobserved cell (the engine never
        # reads it). Without the mask that cell is read as observed: its site gets a zero latent
        # score and the other traits wrong predictions (#788). Refuse rather than return those.
        maskable && mask === nothing && !all(isfinite, stored) && throw(ArgumentError(
            "$caller: the stored training offset is non-finite at some cells (the unobserved " *
            "cells of a masked fit), so it cannot be used without the mask. Pass the fit's " *
            "observation mask (mask = M, where $caller takes one), or an explicit finite " *
            "offset = O."))
        return stored
    end
    any(v -> isfinite(v) && !iszero(v), stored) || return nothing
    throw(ArgumentError(
        "$caller: this fit was made with an offset, and Y ($(p)×$(n)) is not the training " *
        "data ($(size(stored, 1))×$(size(stored, 2))), so the training offset does not apply " *
        "to it. Pass the offset for these units: $caller(fit, Y; offset = O), O a $(p)×$(n) " *
        "matrix (or a scalar, or a length-$(p) vector)."))
end

# Post-fit `Y` / `mask` for the Laplace NB, NB1, GP-1, Beta and Gamma fits (#1971; the ordinal
# fits have `_ordinal_prepare_postfit_y`). The mask is derived from `missing` cells of `Y` and
# combined with an explicit `mask` as the fitters do (`_resolve_obs_mask_cells`). Every unobserved
# cell is then overwritten with `placeholder`, so neither `missing` nor a NaN or fractional value
# stored there reaches the typed `getLV`; the mask keeps those cells out of every contribution.
# Complete `Y` with `mask = nothing` returns `(Y, nothing)` untouched.
function _postfit_Y_mask(Y::AbstractMatrix, mask, placeholder)
    msk = _resolve_obs_mask_cells(mask, Y)
    msk === nothing || return _sanitize_unobserved(Y, msk, placeholder), msk
    # No `missing` cell, but the element type may still allow one.
    Missing <: eltype(Y) && (Y = convert(AbstractMatrix{nonmissingtype(eltype(Y))}, Y))
    return Y, nothing
end

# Offset for the latent-mode search of a Laplace `predict` (DATA-OFF-PREDICT, maintainer ruling
# 2026-10-05, vault D-319, option (b)). `modes = :refit` (the default) re-solves the modes at the
# prediction offset `O`, as before. `modes = :training` keeps the training units' modes, searched at
# the stored training offset, while η still uses `O`: η = β + O_new + Λ ẑ_train. This is gllvmTMB's
# `predict(fit, newdata)` on the training units, which re-evaluates the stored offset expression on
# `newdata` and keeps the fitted modes. `Y` must then be the training response. Only its size can be
# checked: against the stored offset (p×n) on an offset fit; a fit without an offset stores no
# training unit count, so there only the response count p (rows of Λ) is checked.
_check_prediction_modes(modes::Symbol) = modes in (:refit, :training) ||
    throw(ArgumentError("predict: modes must be :refit or :training; got :$modes"))

# Response support for the Laplace `predict` (hence `fitted` and `residuals`): the observed
# cells must satisfy the fitter's own rule (#730). The mode search has no such check, so a
# negative count or more successes than trials gave finite, meaningless fitted values. AGHQ
# fits do not come here: they validate the response, with their stored mask and trials.
function _check_predict_response_support(fit::PoissonFit, Y::AbstractMatrix, mask)
    observed = _resolve_obs_mask_cells(mask, Y)
    W = fit.weights
    if W !== nothing && size(W) == size(Y)       # zero weight drops the cell, as in the fitter
        observed = observed === nothing ? W .> 0 : observed .& (W .> 0)
    end
    return _check_response_support(:count, Y, observed; caller = "predict")
end

function _check_predict_response_support(fit::BinomialFit, Y::AbstractMatrix, mask, N)
    N === nothing || size(N) == size(Y) || throw(DimensionMismatch(
        "predict: N is $(size(N)); Y is $(size(Y)). `N` must hold one trial count for each " *
        "cell of Y."))
    Nm = size(Y, 1) == size(fit.Λ, 1) ? _binomial_trials(fit, size(Y, 2), N, "predict") : N
    hint = N !== nothing ? "" : fit.trials === nothing ?
        " `N` was not given, so one trial per cell is assumed: if the fit " *
        "was made with trial counts, pass them to `predict` as `N`." :
        " `N` was not given, so the trial counts of the fit are used: if Y has other trial " *
        "counts, pass them to `predict` as `N`."
    return _check_response_support(:binomial, Y, _resolve_obs_mask_cells(mask, Y);
                                   caller = "predict", N = Nm, hint = hint)
end

function _prediction_mode_offset(fit, Y::AbstractMatrix, O, modes::Symbol)
    _check_prediction_modes(modes)
    modes === :refit && return O
    stored = fit.offset
    ptrain = size(fit.Λ, 1)
    trainsize = stored === nothing ? "$(ptrain)×n" : "$(size(stored, 1))×$(size(stored, 2))"
    ok = stored === nothing ? size(Y, 1) == ptrain : size(stored) == size(Y)
    ok || throw(ArgumentError(
        "predict: modes = :training keeps the training units' latent modes, so Y must be the " *
        "training data ($trainsize); got $(size(Y, 1))×$(size(Y, 2))."))
    return stored
end

# Offset column for site `s`: the data offset plus the X_lv latent-mean term, either may be absent.
function _site_offset(O, lv_offset, s::Integer)
    O === nothing && return lv_offset === nothing ? nothing : view(lv_offset, :, s)
    lv_offset === nothing && return view(O, :, s)
    return view(O, :, s) .+ view(lv_offset, :, s)
end

# Canonical sign-fixed right-singular-vector rotation of Λ (p×K) -> K×K.
function _svd_rotation(Λ::AbstractMatrix)
    F = svd(Λ)                      # Λ = U S Vᵀ ; columns of V order by S↓
    V = Matrix(F.V)                 # K×K
    ΛV = Λ * V
    @inbounds for k in 1:size(V, 2)
        idx = argmax(abs.(@view ΛV[:, k]))
        if ΛV[idx, k] < 0
            @views V[:, k] .= .-V[:, k]
        end
    end
    return V
end

"""
    rotation(fit) -> K×K orthogonal matrix

Loading-based canonical rotation `R` (sign-fixed SVD of the loadings Λ):
`getLoadings(fit; rotate=true) == getLoadings(fit; rotate=false) * R` and
`getLV(fit, y; rotate=true) == getLV(fit, y; rotate=false) * R`. `R'R == I`.

Pair [`getLV`](@ref) with [`getLoadings`](@ref) for biplots. [`ordination`](@ref)
uses a different default rotation (principal axes of centred site scores); use
`ordination(...).sites` with `ordination(...).species` there.
"""
rotation(fit) = _svd_rotation(_loadings(fit))

function _normalise_loading_level(level::Union{Symbol, AbstractString})
    s = level isa AbstractString ? Symbol(level) : level
    (s === :unit || s === :B) && return :unit
    (s === :unit_obs || s === :W) && return :unit_obs
    throw(ArgumentError("level must be :unit (:B) or :unit_obs (:W); got $(repr(level))"))
end

function _resolve_loading_rotation(Λ::AbstractMatrix, rotate::Union{Bool, Symbol, AbstractString})
    if rotate isa Bool
        if rotate
            R = _svd_rotation(Λ)
            return Λ * R, R, true
        end
        K = size(Λ, 2)
        return copy(Λ), Matrix{Float64}(I, K, K), true
    end
    rsym = rotate isa AbstractString ? Symbol(rotate) : rotate
    if rsym === :none
        K = size(Λ, 2)
        return copy(Λ), Matrix{Float64}(I, K, K), true
    elseif rsym === :varimax
        Λr, T = _varimax_rotation(Λ)
        return Λr, T, true
    elseif rsym === :promax
        Λr, T = _promax_rotation(Λ)
        return Λr, T, false
    end
    throw(ArgumentError(
        "rotate must be true, false, :none, :varimax, or :promax (or string equivalents); got $(repr(rotate))"))
end

"""
    getLoadings(fit; rotate=true, level=:unit) -> p×K matrix

Species loadings. `rotate=true` (default) returns `Λ R` where `R` is the loading
SVD rotation from [`rotation`](@ref) (columns ordered by decreasing variance in
Λ, signs fixed); `rotate=false` returns the raw fitted `Λ`. Rotation leaves
`Λ Λᵀ` (and `Σ_y`) unchanged.

`rotate` may also be `:none` (the raw `Λ`), `:varimax` or `:promax`, as a `Symbol` or a
`String`. These two are the plain rotations, with no reordering or sign change of the axes;
[`rotate_loadings`](@ref) offers both. `level = :unit_obs` returns the within-unit loadings
of a two-level fit and is refused for other fits.

Use with [`getLV`](@ref) for biplots. [`ordination`](@ref) applies a different
default rotation to both sites and species.
"""
function getLoadings(fit; rotate::Union{Bool, Symbol, AbstractString} = true,
                     level::Union{Symbol, AbstractString} = :unit)
    lvl = _normalise_loading_level(level)
    Λ = if lvl === :unit
        _loadings(fit)
    elseif fit isa TwoLevelFit
        fit.Λ_W
    else
        throw(ArgumentError(
            "getLoadings: level = :unit_obs is only available for TwoLevelFit; got $(typeof(fit))"))
    end
    Λr, _, _ = _resolve_loading_rotation(Λ, rotate)
    return Λr
end

# Fitted mean μ (p×n): X·β when fixed effects are present, the per-trait
# intercepts β when the fit estimated them without X, else zeros.
function _fitted_mean(fit::GllvmFit, y::AbstractMatrix,
                      X::Union{Nothing, AbstractArray{<:Real, 3}})
    p, n = size(y)
    β = fit.pars.β
    X === nothing && _has_intercept_design(fit) && return repeat(_intercept_mean(fit), 1, n)
    if β === nothing || length(β) == 0
        return zeros(Float64, p, n)
    end
    X === nothing && throw(ArgumentError(
        "this fit estimated fixed effects β; provide the same X to getLV, predict, fitted, or residuals"))
    μ = zeros(Float64, p, n)
    q = size(X, 3)
    @inbounds for s in 1:n, t in 1:p, k in 1:q
        μ[t, s] += X[t, s, k] * β[k]
    end
    return μ
end

_has_lv_predictor(fit::GllvmFit) =
    haskey(fit.pars, :alpha_lv) && fit.pars.alpha_lv !== nothing
_has_lv_predictor(fit::BinomialFit) = fit.alpha_lv !== nothing
_has_lv_predictor(fit::PoissonFit) = fit.alpha_lv !== nothing
_has_lv_predictor(fit::NBFit) = fit.alpha_lv !== nothing
_has_lv_predictor(fit::GammaFit) = fit.alpha_lv !== nothing
_has_lv_predictor(fit::BetaFit) = fit.alpha_lv !== nothing
_has_lv_predictor(fit::OrdinalFit) = fit.alpha_lv !== nothing

function _lv_score_mean_for_fit(fit::GllvmFit, y::AbstractMatrix,
                                X_lv::Union{Nothing, AbstractMatrix})
    _, n = size(y)
    if !_has_lv_predictor(fit)
        return zeros(Float64, n, fit.model.K)
    end
    X_lv === nothing && throw(ArgumentError(
        "this fit used X_lv; provide the same X_lv to getLV, predict, fitted, or residuals"))
    size(X_lv, 1) == n ||
        throw(ArgumentError("X_lv first dim ($(size(X_lv, 1))) must equal n_sites ($n)"))
    size(X_lv, 2) == size(fit.pars.alpha_lv, 1) ||
        throw(ArgumentError(
            "X_lv second dim ($(size(X_lv, 2))) must equal fitted alpha_lv rows ($(size(fit.pars.alpha_lv, 1)))"))
    return _lv_score_mean(X_lv, fit.pars.alpha_lv)
end

function _lv_score_mean_for_fit(fit::BinomialFit, y::AbstractMatrix,
                                X_lv::Union{Nothing, AbstractMatrix})
    _, n = size(y)
    K = size(fit.Λ, 2)
    if !_has_lv_predictor(fit)
        return zeros(Float64, n, K)
    end
    X_lv === nothing && throw(ArgumentError(
        "this fit used X_lv; provide the same X_lv to getLV, predict, fitted, or residuals"))
    size(X_lv, 1) == n ||
        throw(ArgumentError("X_lv first dim ($(size(X_lv, 1))) must equal n_sites ($n)"))
    size(X_lv, 2) == size(fit.alpha_lv, 1) ||
        throw(ArgumentError(
            "X_lv second dim ($(size(X_lv, 2))) must equal fitted alpha_lv rows ($(size(fit.alpha_lv, 1)))"))
    return _lv_score_mean(X_lv, fit.alpha_lv)
end

function _lv_score_mean_for_fit(fit::Union{PoissonFit, NBFit, GammaFit, BetaFit, OrdinalFit},
                                y::AbstractMatrix,
                                X_lv::Union{Nothing, AbstractMatrix})
    _, n = size(y)
    K = size(fit.Λ, 2)
    if !_has_lv_predictor(fit)
        return zeros(Float64, n, K)
    end
    X_lv === nothing && throw(ArgumentError(
        "this fit used X_lv; provide the same X_lv to getLV, predict, fitted, or residuals"))
    size(X_lv, 1) == n ||
        throw(ArgumentError("X_lv first dim ($(size(X_lv, 1))) must equal n_sites ($n)"))
    size(X_lv, 2) == size(fit.alpha_lv, 1) ||
        throw(ArgumentError(
            "X_lv second dim ($(size(X_lv, 2))) must equal fitted alpha_lv rows ($(size(fit.alpha_lv, 1)))"))
    return _lv_score_mean(X_lv, fit.alpha_lv)
end

"""
    getLV(fit::GllvmFit, y; X=nothing, X_lv=nothing,
          component=:total, rotate=true, level=:unit, mask=nothing, offset=nothing) -> n×K matrix

Conditional latent-variable scores (site ordination): the Gaussian posterior
mean `mₛ = (I + Λᵀ Ψ⁻¹ Λ)⁻¹ Λᵀ Ψ⁻¹ (yₛ − μₛ)`, with residual covariance
`Ψ = Σ_y − ΛΛᵀ` and `μ` the fitted mean (`X·β`, or 0 when there are no fixed
effects). `y` (and `X`, when the fit used fixed effects) must match what was
passed to `fit_gaussian_gllvm` — the fit does not store the data.

For fits with `X_lv`, `component` chooses which latent-score layer to return:
`:mean` is `X_lv * alpha_lv`, `:innovation` is the zero-mean posterior latent
score, and `:total` is their sum. `rotate=true` applies the loading SVD
[`rotation`](@ref) to whichever component is returned (pair with
[`getLoadings`](@ref); [`ordination`](@ref) uses principal rotation of centred
scores instead).

These are scores for the unit-tier loadings `Λ` only; with a W tier,
`Λ_W Λ_Wᵀ` is part of `Ψ`. With `K_W > 0`, each column of `y` is one unit
observed once, so the data do not identify how the covariance splits
between `Λ` and `Λ_W` (#135), and these scores depend on the starting
values. A single-tier fit with `K + K_W` axes has the same likelihood and
gives scores for the whole identified block.

`mask` (a p×n Bool matrix, `true` = observed cell) and `offset` (a known additive
term in `η`: a p×n matrix, a scalar or a length-p vector) are accepted only by
Gaussian fits that retained their integration data; on any other `GllvmFit` they
throw an `ArgumentError` ("mask/offset postfit requires retained Gaussian
integration data"). On a retained fit, `Y` of the training size reuses the stored
mask and offset, while new units from a fit made with a non-zero offset need an
explicit `offset` (`ArgumentError`: "new-data Gaussian prediction requires explicit
offset"). `X_lv` is refused on such a fit (`ArgumentError`).

A fit without retained data was made on complete data. A `missing` cell in `y` is then
refused (`ArgumentError`) for any number of axes; leave out the sites that have one.

`rotate` may also be `:none`, `:varimax` or `:promax`; the scores then match the loadings
`getLoadings(fit; rotate)` with the same value, so their product is unchanged. Only
`level = :unit` is available.
"""
function getLV(fit::GllvmFit, y::AbstractMatrix;
               X::Union{Nothing, AbstractArray{<:Real, 3}} = nothing,
               X_lv::Union{Nothing, AbstractMatrix} = nothing,
               component::Symbol = :total,
               rotate::Union{Bool, Symbol, AbstractString} = true,
               level::Union{Symbol, AbstractString} = :unit,
               mask=nothing, offset=nothing)
    component in (:total, :innovation, :mean) ||
        throw(ArgumentError("component must be :total, :innovation, or :mean; got :$component"))
    _normalise_loading_level(level) === :unit || throw(ArgumentError(
        "getLV(::GllvmFit) supports level = :unit (:B) only; got $(repr(level))"))
    Λ = fit.pars.Λ
    _, T, is_orth = _resolve_loading_rotation(Λ, rotate)
    apply_rot(Zmat) = rotate === false || rotate === :none || rotate == "none" ? Zmat :
                      is_orth ? Zmat * T : Zmat * inv(T)'
    if _has_gaussian_record(fit)
        X_lv===nothing || throw(ArgumentError("ordinary Gaussian integration does not use X_lv"))
        if rotate isa Bool
            return _gaussian_record_predict(fit,y;X=X,mask=mask,offset=offset,component=component,rotate=rotate,scores=true)
        end
        Zraw = _gaussian_record_predict(fit,y;X=X,mask=mask,offset=offset,component=component,rotate=false,scores=true)
        return apply_rot(Zraw)
    end
    (mask===nothing && offset===nothing) || throw(ArgumentError("mask/offset postfit requires retained Gaussian integration data"))
    K = size(Λ, 2)
    Σ = sigma_y_site(fit)
    Ψ = Σ - Λ * Λ'
    Zmean = _lv_score_mean_for_fit(fit, y, X_lv)
    if component === :mean
        return apply_rot(Zmean)
    end
    μ = _fitted_mean(fit, y, X)
    # With two or more axes a `missing` cell ended in a `MethodError` from the solve below; with
    # one axis it went through and the site's score, prediction and residuals were `missing`.
    if Missing <: eltype(y) && any(ismissing, y)
        bad = findall(ismissing, y)
        throw(ArgumentError("getLV: `y` holds $(length(bad)) missing cell(s), first at " *
            "(row, column) = ($(bad[1][1]), $(bad[1][2])). This fit was made on complete data and " *
            "keeps no mask, so it cannot score a site with a gap. Leave those sites out: " *
            "keep = [!any(ismissing, c) for c in eachcol(y)]; y[:, keep] (and the same sites of " *
            "X or X_lv). A fit made from a y with missing cells does score such sites."))
    end
    R = y .- μ .- Λ * Zmean'
    ΨiΛ = Ψ \ Λ
    M = Symmetric(I + Λ' * ΨiΛ)
    Z = M \ (ΨiΛ' * R)                  # K×n
    Zt = permutedims(Z)                 # n×K
    Zout = component === :innovation ? Zt : Zmean .+ Zt
    return apply_rot(Zout)
end

"""
    getLV(fit::BinomialFit, Y; N=nothing, X_lv=nothing,
          component=:total, rotate=true, mask=nothing, offset=nothing) -> n×K matrix

Conditional latent-variable scores: the per-site Laplace mode `ẑₛ` (the inner
Fisher-scoring solve of the marginal). `Y` is the p×n integer response matrix;
`N` the trial counts, with the values [`fit_binomial_gllvm`](@ref) accepts.

Without `N`, the trial counts of the fit (`fit.trials`) are used: the training matrix
when `Y` has the training number of sites, and for another number of sites each trait's
own count when it is the same at every training site (one trial per cell is such a
case). When the counts differ between sites and `Y` has another number of sites, `N` is
needed (`ArgumentError`). [`predict`](@ref), [`residuals`](@ref), [`simulate`](@ref),
[`confint`](@ref) and [`ordination`](@ref) follow the same rule.

For fits with `X_lv`, `component` chooses which latent-score layer to return:
`:mean` is `X_lv * alpha_lv`, `:innovation` is the zero-mean Laplace mode, and
`:total` is their sum. `rotate=true` applies the loading SVD [`rotation`](@ref)
to whichever component is returned (pair with [`getLoadings`](@ref);
[`ordination`](@ref) uses principal rotation of centred scores).

On a fit made with an `offset` the mode search uses it (η = β + offset + Λz): the
stored training offset (`fit.offset`) when `Y` has the training size, otherwise the
`offset` you pass (as at fit time: a p×n matrix, a scalar or a length-p vector).
New units from an offset fit without an `offset` are refused, as gllvmTMB refuses
`newdata` that lacks the offset variable (`ArgumentError`).

`mask` is the p×n Bool matrix of observed cells (`true` = observed); unobserved
cells are left out of the mode search. A `missing` cell of `Y` is unobserved whether
or not `mask` is given. A supplied `offset` must be finite at every observed cell
(`ArgumentError` otherwise).
"""
function getLV(fit::BinomialFit, Y::AbstractMatrix;
               N::Union{Nothing, AbstractMatrix} = nothing,
               X_lv::Union{Nothing, AbstractMatrix} = nothing,
               component::Symbol = :total,
               rotate::Bool = true, mask = nothing,offset=nothing)
    component in (:total, :innovation, :mean) ||
        throw(ArgumentError("component must be :total, :innovation, or :mean; got :$component"))
    N = _whole_trials(N, Y, mask; caller = "getLV")
    if _is_binomial_aghq(fit)
        X_lv===nothing || throw(ArgumentError("AGHQ loadings-only prediction does not use X_lv"))
        if component===:mean
            _binomial_aghq_problem(fit,Y;N=N,mask=mask,offset=offset)
            return zeros(size(Y,2),size(fit.Λ,2))
        end
        return _binomial_aghq_scores(fit,Y;N=N,rotate=rotate,mask=mask,offset=offset)
    end
    Y, mask = _binomial_missing_postfit(Y, mask, "Laplace binomial getLV")
    _require_integer_responses(Y, "Laplace binomial getLV")
    p, n = size(Y)
    _check_postfit_yn(p, n; N = N, caller = "getLV")
    O = _laplace_prediction_offset(fit.offset, Y, offset, mask, "getLV")
    Nm = _binomial_trials(fit, n, N, "getLV")
    K = size(fit.Λ, 2)
    Zmean = _lv_score_mean_for_fit(fit, Y, X_lv)
    if component === :mean
        return rotate ? Zmean * _svd_rotation(fit.Λ) : Zmean
    end
    lv_offset = _has_lv_predictor(fit) ? fit.Λ * Zmean' : nothing
    Z = Matrix{Float64}(undef, K, n)
    @inbounds for s in 1:n
        mi = mask === nothing ? nothing : view(mask, :, s)
        oi = _site_offset(O, lv_offset, s)
        Z[:, s] = _laplace_mode(view(Y, :, s), view(Nm, :, s), fit.Λ, fit.β, fit.link;
                                mask = mi, offset = oi)
    end
    Zt = permutedims(Z)                 # n×K
    Zout = component === :innovation ? Zt : Zmean .+ Zt
    return rotate ? Zout * _svd_rotation(fit.Λ) : Zout
end

"""
    predict(fit::GllvmFit, y; type=:response, X=nothing, X_lv=nothing,
            mask=nothing, offset=nothing) -> p×n matrix

In-sample fitted values at the conditional latent scores `ẑ` (see [`getLV`](@ref)):
`type=:link` returns the linear predictor `η = μ + Λ ẑ` (`μ` the fixed-effect
mean, `0` when the fit has no fixed effects); `type=:response` applies the inverse
link (identity for the Gaussian family, so both types coincide). No `newdata` — `y`
(and `X`) must match the fit; a fit that estimated `β` throws when `X` is omitted.

`mask` and `offset` follow the same rules as in [`getLV`](@ref): only Gaussian fits
that retained their integration data accept them, and any other `GllvmFit` throws an
`ArgumentError`; new units from a fit made with a non-zero offset need an explicit
`offset`.
"""
function predict(fit::GllvmFit, y::AbstractMatrix;
                 type::Symbol = :response,
                 X::Union{Nothing, AbstractArray{<:Real, 3}} = nothing,
                 X_lv::Union{Nothing, AbstractMatrix} = nothing,mask=nothing,offset=nothing)
    type in (:link, :response) ||
        throw(ArgumentError("type must be :link or :response; got :$type"))
    if _has_gaussian_record(fit)
        X_lv===nothing || throw(ArgumentError("ordinary Gaussian integration does not use X_lv"))
        return _gaussian_record_predict(fit,y;X=X,mask=mask,offset=offset)
    end
    (mask===nothing && offset===nothing) || throw(ArgumentError("mask/offset postfit requires retained Gaussian integration data"))
    Z = getLV(fit, y; X = X, X_lv = X_lv, component = :total, rotate = false) # n×K
    η = _fitted_mean(fit, y, X) .+ fit.pars.Λ * Z'   # p×n
    return η                                          # identity link
end

"""
    predict(fit::BinomialFit, Y; type=:response, N=nothing, X_lv=nothing,
            mask=nothing, offset=nothing, modes=:refit) -> p×n matrix

In-sample fitted values at the Laplace conditional mode `ẑ` (see [`getLV`](@ref)):
`type=:link` returns `η = β + Λ ẑ`; `type=:response` returns the inverse-link
fitted probabilities `linkinv(link, η)`.

On a fit made with an `offset`, `η` includes it: the stored training offset
(`fit.offset`) when `Y` has the training size, otherwise the `offset` you pass.
New units from an offset fit without an `offset` are refused (see [`getLV`](@ref)).
`modes = :training` keeps the training units' latent modes and swaps in the new `offset`
(`η = β + O_new + Λ ẑ_train`, gllvmTMB's `predict(newdata)` on the training units); `Y` must
be the training response. The default `modes = :refit` re-solves the modes (see the
`PoissonFit` method).

`mask` and `offset` follow the rules in [`getLV`](@ref): `mask` marks the observed
cells (a `missing` cell of `Y` is unobserved whether or not `mask` is given), and an
`offset` is required for new units from an offset fit (`ArgumentError` otherwise).
`modes` other than `:refit` or `:training` throws an `ArgumentError`, and
`modes = :training` is refused on AGHQ fits.
"""
function predict(fit::BinomialFit, Y::AbstractMatrix;
                 type::Symbol = :response,
                 N::Union{Nothing, AbstractMatrix} = nothing,
                 X_lv::Union{Nothing, AbstractMatrix} = nothing,mask=nothing,offset=nothing,
                 modes::Symbol = :refit)
    type in (:link, :response) ||
        throw(ArgumentError("type must be :link or :response; got :$type"))
    N = _whole_trials(N, Y, mask; caller = "predict")
    if _is_binomial_aghq(fit)
        X_lv===nothing || throw(ArgumentError("AGHQ loadings-only prediction does not use X_lv"))
        _check_prediction_modes(modes)
        modes === :refit || throw(ArgumentError("predict: modes = :training is available on the Laplace path only, not for AGHQ fits"))
        z=_binomial_aghq_scores(fit,Y;N=N,rotate=false,mask=mask,offset=offset)
        eta=fit.β .+ fit.Λ*z' .+ _aghq_prediction_offset(fit,Y,offset)
        return type===:link ? eta : _binomial_aghq_probability.(eta,Ref(fit.link))
    end
    Y, mask = _binomial_missing_postfit(Y, mask, "Laplace binomial getLV")
    _check_predict_response_support(fit, Y, mask, N)
    O = _laplace_prediction_offset(fit.offset, Y, offset, mask, "predict")
    Omode = _prediction_mode_offset(fit, Y, O, modes)
    Z = getLV(fit, Y; N = N, X_lv = X_lv, component = :total,
              rotate = false,mask=mask,offset=Omode)          # n×K
    η = fit.β .+ fit.Λ * Z'                           # p×n
    O === nothing || (η .+= O)
    type === :link && return η
    return linkinv.(Ref(fit.link), η)
end

"""
    fitted(fit, data; kwargs...) -> p×n matrix

Response-scale in-sample fitted values — `predict(fit, data; type=:response, kwargs...)`.
"""
StatsAPI.fitted(fit::AnyGllvmFit, data; kwargs...) = predict(fit, data; type = :response, kwargs...)

# ---------------------------------------------------------------------------
# Dunn–Smyth randomized quantile residuals: tail-safe normal quantile (#767)
#
# The residual is z = Φ⁻¹(u) with u = lo + (hi - lo)·v, v ~ U(0, 1), where [lo, hi] is
# the CDF interval of the observed cell. Forming u from `cdf` and clamping it to
# [1e-12, 1 - 1e-12] capped |z| at 7.034 for every cell whose tail probability fell
# below 1e-12: a count of 40 and a count of 100000 under a mean near 1 received the
# same residual. `_ds_z` takes the complementary interval [clo, chi] = [1 - lo, 1 - hi]
# too, from `ccdf` (so it keeps full relative precision in the upper tail), and computes
# the quantile in whichever tail is nearer, so no clamp is needed. When even the tail
# probability underflows (below `floatmin`), the tail is taken as `lmass`, the log mass
# of the observed cell, plus the jitter, and the quantile is found on the log scale
# (`_norm_upper_z`). Since P(Y ≥ y) ≥ P(Y = y) with near equality this far out, the
# residual stays finite and increases with the observation. Continuous families
# (`lmass = -Inf`) have no such fallback and are floored at `floatmin`, |z| ≈ 37.5.
# ---------------------------------------------------------------------------

# z > 0 with log Q(z) = lt, Q(z) = P(N(0, 1) > z); finite for any lt < 0, including
# lt below log(floatmin) where exp(lt) underflows. For those, the fixed point of the
# asymptotic log Q(z) = -z²/2 - log z - ½log(2π) + log1p(-1/z²) (error O(z⁻⁴)).
function _norm_upper_z(lt::Real)
    lt >= log(floatmin(Float64)) && return -quantile(Normal(), exp(lt))
    z = sqrt(-2 * lt)
    for _ in 1:100
        zn = sqrt(-2 * (lt + log(z) + 0.5 * log(2π) - log1p(-inv(z * z))))
        abs(zn - z) <= 1e-14 * zn && return zn
        z = zn
    end
    return z
end

# Φ⁻¹ of u = lo + (hi - lo)·v, with the complementary interval [clo, chi] (clo = 1 - lo,
# chi = 1 - hi, each computed from an upper-tail CDF) and `lmass` the log mass of the cell.
function _ds_z(lo::Real, hi::Real, clo::Real, chi::Real, v::Real; lmass::Real = -Inf)
    u = lo + (hi - lo) * v
    isnan(u) && return NaN
    if u <= 0.5
        u > 0 && return quantile(Normal(), u)
        lmass == -Inf && return quantile(Normal(), floatmin(Float64))
        return -_norm_upper_z(lmass + log(max(v, eps())))
    end
    uc = chi + (clo - chi) * (1 - v)
    isnan(uc) && return NaN
    uc > 0 && return -quantile(Normal(), uc)
    lmass == -Inf && return -quantile(Normal(), floatmin(Float64))
    return _norm_upper_z(lmass + log(max(1 - v, eps())))
end

# Plain discrete distribution (a Distributions.jl object with `cdf`/`ccdf`/`logpdf`).
_ds_z_discrete(d, y, v) =
    _ds_z(cdf(d, y - 1), cdf(d, y), ccdf(d, y - 1), ccdf(d, y), v; lmass = logpdf(d, y))

# Continuous distribution: u = F(y), no jitter (v = 1).
_ds_z_continuous(d, y) = _ds_z(0.0, cdf(d, y), 1.0, ccdf(d, y), 1.0)

# NB2 count distribution by its mean μ and size r, for the Dunn–Smyth CDFs.
# `NegativeBinomial(r, r/(r+μ))` keeps only the rounded success probability p, so the tail
# weight 1 − p = μ/(r+μ) is lost as r grows: the CDF is off by 2e-5 at r = 1e12 and 1e-4 at
# r = 1e13 (sizes an NB2 fit to Poisson-like data reaches), wrong in the first digit at 1e16,
# a point mass at 0 from 1e18, and a DomainError at r = Inf. Here 1 − p is formed directly
# and the CDF is the regularised incomplete beta at it, P(Y > k) = I_{1−p}(k + 1, r); when
# 1 − p > 1/2 (small r, large μ) p is the small exact one and the Distributions form is kept.
# r = Inf is the Poisson limit. The log mass is the fitter's own `_nb2_logpdf_mean`.
struct _NB2Mean
    μ::Float64
    r::Float64
end
function _nb2_tails(d::_NB2Mean, k::Real)          # (P(Y ≤ k), P(Y > k))
    k < 0 && return (0.0, 1.0)
    μ, r = d.μ, d.r
    # The incomplete beta below does not return at a size near floatmax (seen at r = 3e307).
    r < 1e100 || return (cdf(Poisson(μ), k), ccdf(Poisson(μ), k))
    x = μ / (r + μ)
    if x <= 0.5
        b = Beta(floor(k) + 1, r)
        return (ccdf(b, x), cdf(b, x))
    end
    nb = NegativeBinomial(r, r / (r + μ))
    return (cdf(nb, k), ccdf(nb, k))
end
Distributions.cdf(d::_NB2Mean, k::Real) = _nb2_tails(d, k)[1]
Distributions.ccdf(d::_NB2Mean, k::Real) = _nb2_tails(d, k)[2]
Distributions.logpdf(d::_NB2Mean, k::Real) =
    isfinite(d.r) ? _nb2_logpdf_mean(d.μ, d.r, Int(k)) : logpdf(Poisson(d.μ), k)

# Conditional SD of y given the latent scores: sqrt(diag(Σ_y_site − ΛΛ')), summed without the
# ΛΛ' term so that nothing cancels when the residual is small. Equals σ_eps on a plain fit.
function _gaussian_cond_sd(fit::GllvmFit)
    P = fit.pars
    u = (σ_eps = P.σ_eps, σ²_B = P.σ²_B, σ²_W = P.σ²_W, Λ_B = zero(P.Λ), Λ_W = P.Λ_W)
    return sqrt.(diag(_sigma_y_site_from_unpacked(u, _derived_spec(fit))))
end

"""
    residuals(fit::GllvmFit, y; type=:dunnsmyth, X=nothing, X_lv=nothing,
              mask=nothing, offset=nothing) -> p×n matrix

Conditional residuals at the predicted latent scores. For the Gaussian family the
Dunn–Smyth randomized quantile residual reduces (continuous CDF) to the
standardized residual `(y − μ) / s`, which also equals the `:pearson`
residual. `μ` is the conditional fitted mean (see [`predict`](@ref)) and
`s = sqrt(diag(Σ_y_site − Λ Λ'))` is the conditional SD of `y` given the latent
scores that `predict` and [`getLV`](@ref) condition on (`Σ_y_site` is
[`sigma_y_site`](@ref), `Λ` the loadings of the scores). On a plain fit (no
`has_diag`, `K_W`, ...) `s` equals `σ_eps`, so the residual is `(y − μ) / σ_eps`.
With `has_diag = true` or `K_W > 0`, `s` also contains the unique and W-tier
variances, which `μ` does not remove, so dividing by `σ_eps` alone would
over-state the residual spread.

gllvmTMB standardises differently: its fitted mean already includes the
unit-level (unique) effects, so it divides by `σ_eps`. Here those effects stay in
the residual and the scale is the conditional SD instead. Residuals from the
two packages therefore differ on `has_diag` / `K_W` fits.

Unobserved (masked) cells come back as `NaN`.

`mask` and `offset` follow the same rules as in [`getLV`](@ref): only Gaussian fits
that retained their integration data accept them, and any other `GllvmFit` throws an
`ArgumentError`; new units from a fit made with a non-zero offset need an explicit
`offset`.
"""
function residuals(fit::GllvmFit, y::AbstractMatrix;
                   type::Symbol = :dunnsmyth,
                   X::Union{Nothing, AbstractArray{<:Real, 3}} = nothing,
                   X_lv::Union{Nothing, AbstractMatrix} = nothing,mask=nothing,offset=nothing)
    type in (:dunnsmyth, :pearson) ||
        throw(ArgumentError("type must be :dunnsmyth or :pearson; got :$type"))
    if _has_gaussian_record(fit)
        q,_=_gaussian_record_problem(fit,y;X=X,mask=mask,offset=offset)
        mu=predict(fit,y;X=X,X_lv=X_lv,mask=mask,offset=offset)
        return ifelse.(q.data.mask,(q.data.responses.-mu)./_gaussian_cond_sd(fit),NaN)
    end
    (mask===nothing && offset===nothing) || throw(ArgumentError("mask/offset postfit requires retained Gaussian integration data"))
    μ = predict(fit, y; type = :response, X = X, X_lv = X_lv)
    return (y .- μ) ./ _gaussian_cond_sd(fit)
end

function _normalise_lv_effects_args(type::Union{Nothing, Symbol, AbstractString},
                                    level::Union{Symbol, AbstractString},
                                    r_defaults::Bool)
    _normalise_loading_level(level) === :unit || throw(ArgumentError(
        "extract_lv_effects currently supports level = :unit (:B) only; got $(repr(level))"))
    eff_type = type === nothing ? (r_defaults ? :axis_effect : :trait_effect) :
               (type isa AbstractString ? Symbol(type) : type)
    eff_type in (:trait_effect, :axis_effect) ||
        throw(ArgumentError("type must be :trait_effect or :axis_effect; got :$eff_type"))
    return eff_type
end

function _extract_lv_effects_ci(fit, eff_type::Symbol,
                                method::Union{Symbol, AbstractString},
                                conf_level::Real, Y, X_lv, ci_kwargs)
    eff_type === :trait_effect || throw(ArgumentError(
        "extract_lv_effects: confidence interval tables (method = $(repr(method))) are " *
        "currently implemented for type = :trait_effect via confint_lv_effects, not :$eff_type"))
    (Y !== nothing && X_lv !== nothing) || throw(ArgumentError(
        "extract_lv_effects: method = $(repr(method)) requires Y and X_lv keyword arguments " *
        "(because the fit does not store the response or predictor matrices)"))
    m_sym = method isa AbstractString ? Symbol(method) : method
    return confint_lv_effects(fit, Y, X_lv; level = conf_level, method = m_sym, ci_kwargs...)
end

"""
    extract_lv_effects(fit; type=:trait_effect, level=:unit, r_defaults=false,
                       method=nothing, conf_level=0.95, Y=nothing, X_lv=nothing, ...)

Extract predictor-informed latent-score effects from a
`fit_gaussian_gllvm(...; X_lv=...)` or
`fit_binomial_gllvm(...; X_lv=...)` fit.

- `type=:trait_effect` returns the rotation-stable `p × q_lv` matrix
  `B_lv = Λ * alpha_lv'`, the effect of each `X_lv` predictor on each trait's
  linear predictor.
- `type=:axis_effect` returns the raw `q_lv × K` `alpha_lv` matrix. These
  coefficients are the familiar constrained-ordination / CLV-style view, but
  they are latent-axis and rotation dependent unless a loading constraint or
  rotation convention is declared.

Uncertainty from `confint_lv_effects` targets only the induced trait-scale
product `B_lv = Λ * alpha_lv'`. Axis-effect SEs are not currently returned;
they need a declared rotation/constraint convention before they can be
interpreted honestly. Broader non-Gaussian / structured-source extensions remain
separate validation gates.

`r_defaults = true` makes `:axis_effect` the default type, as in gllvmTMB. With `method`
(for example `:wald`), `Y` and `X_lv` the function returns the interval table of
[`confint_lv_effects`](@ref) at `conf_level`, for `type = :trait_effect` only; further
keywords go to that function. Only `level = :unit` is available.
"""
function extract_lv_effects(fit::GllvmFit;
                            type::Union{Nothing, Symbol, AbstractString} = nothing,
                            level::Union{Symbol, AbstractString} = :unit,
                            r_defaults::Bool = false,
                            conf_level::Real = 0.95,
                            method::Union{Nothing, Symbol, AbstractString} = nothing,
                            Y = nothing, X_lv = nothing, ci_kwargs...)
    _has_lv_predictor(fit) || throw(ArgumentError(
        "extract_lv_effects requires a fit from fit_gaussian_gllvm(...; X_lv=...)"))
    eff_type = _normalise_lv_effects_args(type, level, r_defaults)
    if method !== nothing
        return _extract_lv_effects_ci(fit, eff_type, method, conf_level, Y, X_lv, ci_kwargs)
    end
    isempty(ci_kwargs) || throw(ArgumentError(
        "extract_lv_effects: unknown keyword(s) " * join(string.(keys(ci_kwargs)), ", ") *
        " (pass method = :wald | :wald_t_unit | :bootstrap with Y and X_lv for CI tables)"))
    eff_type === :axis_effect && return copy(fit.pars.alpha_lv)
    return fit.pars.Λ * fit.pars.alpha_lv'
end

"""
    lv_effects(fit; type = :trait_effect)

Short name for [`extract_lv_effects`](@ref), with the same keyword arguments and the same
return value. Methods exist for the fit types that carry a latent-variable predictor
(`GllvmFit`, `BinomialFit`, `PoissonFit`, `NBFit`, `GammaFit`, `BetaFit`, `OrdinalFit`).
"""
lv_effects(fit::GllvmFit; kwargs...) = extract_lv_effects(fit; kwargs...)

function extract_lv_effects(fit::BinomialFit;
                            type::Union{Nothing, Symbol, AbstractString} = nothing,
                            level::Union{Symbol, AbstractString} = :unit,
                            r_defaults::Bool = false,
                            conf_level::Real = 0.95,
                            method::Union{Nothing, Symbol, AbstractString} = nothing,
                            Y = nothing, X_lv = nothing, ci_kwargs...)
    _has_lv_predictor(fit) || throw(ArgumentError(
        "extract_lv_effects requires a fit from fit_binomial_gllvm(...; X_lv=...)"))
    eff_type = _normalise_lv_effects_args(type, level, r_defaults)
    if method !== nothing
        return _extract_lv_effects_ci(fit, eff_type, method, conf_level, Y, X_lv, ci_kwargs)
    end
    isempty(ci_kwargs) || throw(ArgumentError(
        "extract_lv_effects: unknown keyword(s) " * join(string.(keys(ci_kwargs)), ", ") *
        " (pass method = :wald | :bootstrap with Y and X_lv for CI tables)"))
    eff_type === :axis_effect && return copy(fit.alpha_lv)
    return fit.Λ * fit.alpha_lv'
end

lv_effects(fit::BinomialFit; kwargs...) = extract_lv_effects(fit; kwargs...)

function extract_lv_effects(fit::PoissonFit;
                            type::Union{Nothing, Symbol, AbstractString} = nothing,
                            level::Union{Symbol, AbstractString} = :unit,
                            r_defaults::Bool = false,
                            conf_level::Real = 0.95,
                            method::Union{Nothing, Symbol, AbstractString} = nothing,
                            Y = nothing, X_lv = nothing, ci_kwargs...)
    _has_lv_predictor(fit) || throw(ArgumentError(
        "extract_lv_effects requires a fit from fit_poisson_gllvm(...; X_lv=...)"))
    eff_type = _normalise_lv_effects_args(type, level, r_defaults)
    if method !== nothing
        return _extract_lv_effects_ci(fit, eff_type, method, conf_level, Y, X_lv, ci_kwargs)
    end
    isempty(ci_kwargs) || throw(ArgumentError(
        "extract_lv_effects: unknown keyword(s) " * join(string.(keys(ci_kwargs)), ", ") *
        " (pass method = :wald | :bootstrap with Y and X_lv for CI tables)"))
    eff_type === :axis_effect && return copy(fit.alpha_lv)
    return fit.Λ * fit.alpha_lv'
end

lv_effects(fit::PoissonFit; kwargs...) = extract_lv_effects(fit; kwargs...)

function extract_lv_effects(fit::NBFit;
                            type::Union{Nothing, Symbol, AbstractString} = nothing,
                            level::Union{Symbol, AbstractString} = :unit,
                            r_defaults::Bool = false,
                            conf_level::Real = 0.95,
                            method::Union{Nothing, Symbol, AbstractString} = nothing,
                            Y = nothing, X_lv = nothing, ci_kwargs...)
    _has_lv_predictor(fit) || throw(ArgumentError(
        "extract_lv_effects requires a fit from fit_nb_gllvm(...; X_lv=...)"))
    eff_type = _normalise_lv_effects_args(type, level, r_defaults)
    if method !== nothing
        return _extract_lv_effects_ci(fit, eff_type, method, conf_level, Y, X_lv, ci_kwargs)
    end
    isempty(ci_kwargs) || throw(ArgumentError(
        "extract_lv_effects: unknown keyword(s) " * join(string.(keys(ci_kwargs)), ", ") *
        " (pass method = :wald | :bootstrap with Y and X_lv for CI tables)"))
    eff_type === :axis_effect && return copy(fit.alpha_lv)
    return fit.Λ * fit.alpha_lv'
end

lv_effects(fit::NBFit; kwargs...) = extract_lv_effects(fit; kwargs...)

function extract_lv_effects(fit::GammaFit;
                            type::Union{Nothing, Symbol, AbstractString} = nothing,
                            level::Union{Symbol, AbstractString} = :unit,
                            r_defaults::Bool = false,
                            conf_level::Real = 0.95,
                            method::Union{Nothing, Symbol, AbstractString} = nothing,
                            Y = nothing, X_lv = nothing, ci_kwargs...)
    _has_lv_predictor(fit) || throw(ArgumentError(
        "extract_lv_effects requires a fit from fit_gamma_gllvm(...; X_lv=...)"))
    eff_type = _normalise_lv_effects_args(type, level, r_defaults)
    if method !== nothing
        return _extract_lv_effects_ci(fit, eff_type, method, conf_level, Y, X_lv, ci_kwargs)
    end
    isempty(ci_kwargs) || throw(ArgumentError(
        "extract_lv_effects: unknown keyword(s) " * join(string.(keys(ci_kwargs)), ", ") *
        " (pass method = :wald | :bootstrap with Y and X_lv for CI tables)"))
    eff_type === :axis_effect && return copy(fit.alpha_lv)
    return fit.Λ * fit.alpha_lv'
end

lv_effects(fit::GammaFit; kwargs...) = extract_lv_effects(fit; kwargs...)

function extract_lv_effects(fit::BetaFit;
                            type::Union{Nothing, Symbol, AbstractString} = nothing,
                            level::Union{Symbol, AbstractString} = :unit,
                            r_defaults::Bool = false,
                            conf_level::Real = 0.95,
                            method::Union{Nothing, Symbol, AbstractString} = nothing,
                            Y = nothing, X_lv = nothing, ci_kwargs...)
    _has_lv_predictor(fit) || throw(ArgumentError(
        "extract_lv_effects requires a fit from fit_beta_gllvm(...; X_lv=...)"))
    eff_type = _normalise_lv_effects_args(type, level, r_defaults)
    if method !== nothing
        return _extract_lv_effects_ci(fit, eff_type, method, conf_level, Y, X_lv, ci_kwargs)
    end
    isempty(ci_kwargs) || throw(ArgumentError(
        "extract_lv_effects: unknown keyword(s) " * join(string.(keys(ci_kwargs)), ", ") *
        " (pass method = :wald | :bootstrap with Y and X_lv for CI tables)"))
    eff_type === :axis_effect && return copy(fit.alpha_lv)
    return fit.Λ * fit.alpha_lv'
end

lv_effects(fit::BetaFit; kwargs...) = extract_lv_effects(fit; kwargs...)

function extract_lv_effects(fit::OrdinalFit;
                            type::Union{Nothing, Symbol, AbstractString} = nothing,
                            level::Union{Symbol, AbstractString} = :unit,
                            r_defaults::Bool = false,
                            conf_level::Real = 0.95,
                            method::Union{Nothing, Symbol, AbstractString} = nothing,
                            Y = nothing, X_lv = nothing, ci_kwargs...)
    _has_lv_predictor(fit) || throw(ArgumentError(
        "extract_lv_effects requires a fit from fit_ordinal_gllvm(...; X_lv=...)"))
    eff_type = _normalise_lv_effects_args(type, level, r_defaults)
    if method !== nothing
        return _extract_lv_effects_ci(fit, eff_type, method, conf_level, Y, X_lv, ci_kwargs)
    end
    isempty(ci_kwargs) || throw(ArgumentError(
        "extract_lv_effects: unknown keyword(s) " * join(string.(keys(ci_kwargs)), ", ") *
        " (pass method = :wald | :bootstrap with Y and X_lv for CI tables)"))
    eff_type === :axis_effect && return copy(fit.alpha_lv)
    return fit.Λ * fit.alpha_lv'
end

lv_effects(fit::OrdinalFit; kwargs...) = extract_lv_effects(fit; kwargs...)

# An unobserved cell is not data, so it has no residual: `mask` false, a `missing` cell of `Y`
# (turned into a mask by the caller) or, on a weighted Poisson fit, a zero-weight cell. Those
# cells get `NaN` for every residual type, as R returns `NA` and as the AGHQ path does.
# Dunn-Smyth draws one uniform per cell before this is applied, so observed cells keep the
# values they had before.
_unobserved_cell(mask, weights, t::Integer, s::Integer) =
    (mask !== nothing && !mask[t, s]) || (weights !== nothing && weights[t, s] == 0)

function _nan_unobserved!(R::AbstractMatrix, mask, weights = nothing)
    for s in axes(R, 2), t in axes(R, 1)
        _unobserved_cell(mask, weights, t, s) && (R[t, s] = NaN)
    end
    return R
end

"""
    residuals(fit::BinomialFit, Y; type=:dunnsmyth, N=nothing, X_lv=nothing,
              rng=Random.default_rng(), mask=nothing, offset=nothing) -> p×n matrix

Conditional residuals at the predicted latent mode. `:dunnsmyth` returns Dunn–
Smyth randomized quantile residuals — `Φ⁻¹(u)`, `u` uniform on `[F(y−1), F(y)]`
under `Binomial(N, μ)` — ≈ N(0,1) under a correct model (pass a fixed `rng` for
reproducibility). `:pearson` returns `(Y − Nμ) / √(Nμ(1−μ))`.

`mask` and `offset` are passed to [`predict`](@ref) and follow the rules in
[`getLV`](@ref): new units from an offset fit without an `offset` throw an
`ArgumentError`. Unobserved cells (`mask` false or `missing` in `Y`) come back as `NaN` for
every `type`, as R returns `NA`; the value stored in `Y` there does not enter any residual.
"""
function residuals(fit::BinomialFit, Y::AbstractMatrix;
                   type::Symbol = :dunnsmyth,
                   N::Union{Nothing, AbstractMatrix} = nothing,
                   X_lv::Union{Nothing, AbstractMatrix} = nothing,
                   rng::AbstractRNG = Random.default_rng(),mask=nothing,offset=nothing)
    type in (:dunnsmyth, :pearson) ||
        throw(ArgumentError("type must be :dunnsmyth or :pearson; got :$type"))
    N = _whole_trials(N, Y, mask; caller = "residuals")
    if _is_binomial_aghq(fit)
        q,_=_binomial_aghq_problem(fit,Y;N=N,mask=mask,offset=offset)
        mu=predict(fit,Y;N=N,X_lv=X_lv,mask=mask,offset=offset)
        result=fill(NaN,size(Y))
        for j in eachindex(result)
            q.data.mask[j] || continue
            nt=q.data.trials[j];y=q.data.responses[j];prob=mu[j]
            if type===:pearson
                variance=nt*prob*(1-prob)
                result[j]=variance>0 ? (y-nt*prob)/sqrt(variance) : NaN
            else
                d=Binomial(Int(nt),prob)
                result[j]=_ds_z_discrete(d,y,rand(rng))
            end
        end
        return result
    end
    Y, mask = _laplace_count_postfit(Y; mask = mask)
    p, n = size(Y)
    Nm = _binomial_trials(fit, n, N, "residuals")
    μ = predict(fit, Y; type = :response, N = N, X_lv = X_lv,mask=mask,offset=offset)
    if type === :pearson
        return _nan_unobserved!(Matrix{Float64}((Y .- Nm .* μ) ./ sqrt.(Nm .* μ .* (1 .- μ))), mask)
    end
    R = Matrix{Float64}(undef, p, n)
    @inbounds for s in 1:n, t in 1:p
        u = rand(rng)
        _unobserved_cell(mask, nothing, t, s) && continue   # NaN is set below
        d = Binomial(Int(Nm[t, s]), μ[t, s])
        R[t, s] = _ds_z_discrete(d, Y[t, s], u)
    end
    return _nan_unobserved!(R, mask)
end

# ---------------------------------------------------------------------------
# Model-selection criteria + display + StatsAPI extractors.
# ---------------------------------------------------------------------------

function _warn_ic_not_converged!(fit)
    hasfield(typeof(fit), :converged) || return
    fit.converged && return
    @warn "loglikelihood, aic, and bic are computed from a fit with converged == false; " *
        "the returned information criteria may not be at a reliable optimum." maxlog = 1 _id =
        Symbol("ic_not_converged:", objectid(fit))
    return
end

# Fits made by a variational fitter (`fit_*_gllvm_va`): `loglik` holds the maximised ELBO, a
# lower bound on the marginal log-likelihood (refs #1193). The display labels it, and the
# public `aic` / `bic` warn once per fit; internal callers use `_aic_value`, which does not.
_is_variational(fit) = hasfield(typeof(fit), :variational) && fit.variational
_ll_label(fit) = _is_variational(fit) ? "ELBO (lower bound on logLik)" : "logLik"
_aic_label(fit) = _is_variational(fit) ? "AIC from the ELBO" : "AIC"
function _warn_ic_variational!(fit)
    _is_variational(fit) || return
    @warn "aic and bic of a variational fit are computed from its maximised lower bound (ELBO), " *
        "not from the log-likelihood. The distance between the two differs between models and " *
        "data sets, so these values are not a safe basis for choosing between models. Refit with " *
        "the Laplace fitter (the same name without `_va`) to compare models." maxlog = 1 _id =
        Symbol("ic_variational:", objectid(fit))
    return
end
_aic_value(fit) = 2 * StatsAPI.dof(fit) - 2 * StatsAPI.loglikelihood(fit)

_loglik(fit::GllvmFit)         = fit.logLik
_loglik(fit::GaussianREMLFit)  = fit.reml_loglik
_loglik(fit::PhyloGaussianFit) = -fit.negll
_loglik(fit::BinomialFit)      = fit.loglik

function _loglik(fit)
    if hasfield(typeof(fit), :loglik)
        return fit.loglik
    elseif hasfield(typeof(fit), :logLik)
        return fit.logLik
    elseif hasfield(typeof(fit), :reml_loglik)
        return fit.reml_loglik
    elseif hasfield(typeof(fit), :negll)
        return -fit.negll
    else
        throw(ArgumentError("_loglik not defined for $(typeof(fit))"))
    end
end

# Free-parameter count k (loadings counted modulo the K(K−1)/2 rotational df).
function _nparams(fit::GllvmFit)
    m = fit.model
    p = m.p
    q = if fit.pars.β === nothing
        0
    elseif haskey(fit.pars, :β_fixed)
        count(!, fit.pars.β_fixed)
    else
        length(fit.pars.β)
    end
    k = q + 1                                          # fixed effects + σ_eps
    _has_lv_predictor(fit) && (k += length(fit.pars.alpha_lv))
    k += p * m.K - div(m.K * (m.K - 1), 2)            # Λ_B
    # Loadings pinned by `lambda_constraint` are fixed constants, not parameters (#794): the
    # Wald routes already drop them (SE 0), and gllvmTMB's df is the free-parameter count.
    k -= length(_lambda_constraint_pinned_theta_indices(fit))
    m.K_W > 0        && (k += p * m.K_W - div(m.K_W * (m.K_W - 1), 2))
    m.has_diag       && (k += 2p)                      # σ²_B, σ²_W
    m.K_phy > 0      && (k += p * m.K_phy - div(m.K_phy * (m.K_phy - 1), 2))
    m.has_phy_unique && (k += p)                       # σ_phy
    return k
end

function _nparams(fit::BinomialFit)
    p, K = size(fit.Λ)
    k = p + (p * K - div(K * (K - 1), 2))              # β intercepts + Λ
    _has_lv_predictor(fit) && (k += length(fit.alpha_lv))
    return k
end

_nparams(f::CensoredPoissonFit) = (p = size(f.Λ, 1); K = size(f.Λ, 2); p + (p * K - div(K * (K - 1), 2)))
# The stored dispersion is NaN on a family without one (Poisson, binomial): not a parameter then. The
# coevolution fitter holds σ²_phy at 1 (folded into Λ), so it is not counted either.
_nparams(f::CoevolutionGLMFit) = (p = size(f.Λ, 1); K = size(f.Λ, 2); length(f.β) + (p * K - div(K * (K - 1), 2)) + (isnan(f.dispersion) ? 0 : 1))
_nparams(f::GaussianREMLFit) = (p = size(f.Λ, 1); K = size(f.Λ, 2); (f.β === nothing ? 0 : length(f.β)) + 1 + (p * K - div(K * (K - 1), 2)))
_nparams(f::GaussianRandomSlopeFit) = (p = size(f.Λ, 1); K = size(f.Λ, 2); (p * K - div(K * (K - 1), 2)) + 1 + div(f.q * (f.q + 1), 2))
_nparams(f::LognormalFit) = (p = size(f.Λ, 1); K = size(f.Λ, 2); (p * K - div(K * (K - 1), 2)) + length(f.β) + length(f.σ))
_nparams(f::MultinomialFit) = length(f.β) + (f.γ === nothing ? 0 : length(f.γ))
_nparams(f::PhyloGLMFit) = length(f.β) + 1 + (isnan(f.dispersion) ? 0 : 1)   # β + σ²_phy + dispersion, when the family has one
_nparams(f::PhyloGaussianFit) = 3
_nparams(f::PoissonRandomSlopeFit) = (p = size(f.Λ, 1); K = size(f.Λ, 2); length(f.β) + (p * K - div(K * (K - 1), 2)) + div(f.q * (f.q + 1), 2))
_nparams(f::SPDEGaussianFit) = 4
_nparams(f::StudentTFit) = (p = size(f.Λ, 1); K = size(f.Λ, 2); length(f.β) + (p * K - div(K * (K - 1), 2)) + length(f.σ) + (f.estimated_nu ? length(f.ν) : 0))
_nparams(f::TruncatedNegBin1Fit) = (p = size(f.Λ, 1); K = size(f.Λ, 2); length(f.β) + (p * K - div(K * (K - 1), 2)) + 1)
_nparams(f::TruncatedNegBin2Fit) = (p = size(f.Λ, 1); K = size(f.Λ, 2); length(f.β) + (p * K - div(K * (K - 1), 2)) + length(f.r))
_nparams(f::TruncatedNegBin2PerTraitFit) = (p = size(f.Λ, 1); K = size(f.Λ, 2); length(f.β) + (p * K - div(K * (K - 1), 2)) + length(f.r))
_nparams(f::TruncatedPoissonFit) = (p = size(f.Λ, 1); K = size(f.Λ, 2); length(f.β) + (p * K - div(K * (K - 1), 2)))
_nparams(f::TwoLevelFit) = (p = size(f.Λ_B, 1); K_B = size(f.Λ_B, 2); K_W = size(f.Λ_W, 2); p * K_B - div(K_B * (K_B - 1), 2) + p * K_W - div(K_W * (K_W - 1), 2) + length(f.σ²_B) + length(f.σ²_W) - length(_twolevel_pinned_indices(f)))   # pinned loadings are not free

function _nparams(fit)
    k = 0
    if hasfield(typeof(fit), :β) && fit.β !== nothing
        k += length(fit.β)
    elseif hasfield(typeof(fit), :βc) && hasfield(typeof(fit), :βz)
        k += length(fit.βc) + length(fit.βz)
    end
    if hasfield(typeof(fit), :γ) && fit.γ !== nothing
        k += length(fit.γ)
    end
    if hasfield(typeof(fit), :Λ) && fit.Λ !== nothing
        p, K = size(fit.Λ)
        k += p * K - div(K * (K - 1), 2)
    elseif hasfield(typeof(fit), :Λc) && fit.Λc !== nothing
        p, K = size(fit.Λc)
        k += p * K - div(K * (K - 1), 2)
    end
    return max(k, 1)
end

"""
    dof(fit) -> Integer

Return the degrees of freedom (number of free estimated parameters) of `fit`.
"""
StatsAPI.dof(fit::AnyGllvmFit) = _nparams(fit)

"""
    loglikelihood(fit) -> Float64

Return the maximized marginal log-likelihood of `fit`.

For a variational fit (`fit_poisson_gllvm_va` and the other `fit_*_gllvm_va`) the value is
the maximised ELBO: a lower bound on the marginal log-likelihood, not the log-likelihood.
Differences between two such values are not likelihood-ratio statistics. gllvmTMB stops with
an error instead for its variational fits.
"""
function StatsAPI.loglikelihood(fit::AnyGllvmFit)
    ll = _loglik(fit)
    _warn_ic_not_converged!(fit)
    return ll
end

"""
    loglikelihood(fit, Y) — not supported

Use [`loglikelihood`](@ref)(`fit`) for the stored maximised marginal log-likelihood
(`fit.loglik` on Laplace families, `fit.logLik` on Gaussian). Unlike
[`bic`](@ref)(`fit`, `Y`), the response matrix is not accepted.
"""
function StatsAPI.loglikelihood(fit::AnyGllvmFit, Y::AbstractMatrix; mask = nothing)
    throw(ArgumentError(
        "loglikelihood returns the maximised marginal log-likelihood stored on the fit " *
        "(use loglikelihood(fit)); loglikelihood(fit, Y) is not supported — " *
        "unlike bic(fit, Y), Y is not used here."))
end

"""
    aic(fit) -> Float64

Akaike information criterion `2k − 2ℓ`: `k` the free-parameter count (`dof(fit)`),
`ℓ` the maximised marginal log-likelihood (`loglikelihood(fit)`).

For a variational fit (`fit_*_gllvm_va`) `ℓ` is the maximised ELBO, a lower bound on the
log-likelihood. How far below it lies differs between models and data sets, so `aic` and
[`bic`](@ref) then warn (once per fit) that the value is not a safe basis for choosing
between models. Compare Laplace fits instead.
"""
function StatsAPI.aic(fit::AnyGllvmFit)
    _warn_ic_variational!(fit)
    return _aic_value(fit)
end

"""
    bic(fit) -> Float64
    bic(fit, n) -> Float64
    bic(fit, Y; mask = nothing) -> Float64

Bayesian information criterion `k·log(n) − 2ℓ`. `n` is a directly supplied
observation count (pass [`nobs`](@ref) explicitly if a non-default count is
wanted); the `bic(fit, Y)` form infers it as `nobs(fit, Y; mask)` — R's p·n
cell-count convention, not the number of sites. The exception is a `PoissonFit` whose
observation `weights` are all 0 or 1: there `bic(fit, Y)` counts the weight-1 cells only.

For a variational fit `ℓ` is a lower bound on the log-likelihood and `bic` warns, as
[`aic`](@ref) does.

`bic(fit)` uses `nobs(fit)` when the fit records its training observation
count (Gaussian `GllvmFit`, and complete-data Laplace scalar-μ fits that store
`n_sites`). Masked, `missing`, or non-finite Laplace fits leave `n_sites` unset,
so `bic(fit)` asks for `Y` or `n` rather than counting unobserved cells.
A `GllvmCovFit` does not store its observation count, so `bic(fit)` on one is an
`ArgumentError` that asks for `Y` or `n`. Weighted Poisson fits refuse `bic(fit)`
with the same `ArgumentError` as [`aic`](@ref).
"""
function StatsAPI.bic(fit::AnyGllvmFit, n::Integer)
    _warn_ic_variational!(fit)
    return StatsAPI.dof(fit) * log(n) - 2 * StatsAPI.loglikelihood(fit)
end
StatsAPI.bic(fit::AnyGllvmFit, Y::AbstractMatrix; mask = nothing) =
    StatsAPI.bic(fit, StatsAPI.nobs(fit, Y; mask = mask))

function _fit_stored_obs_mask(fit)
    hasproperty(fit, :obs_mask) && fit.obs_mask !== nothing && return fit.obs_mask
    if hasproperty(fit, :integration) && fit.integration !== nothing &&
       hasproperty(fit.integration, :data)
        d = fit.integration.data
        if hasproperty(d, :mask)
            m = d.mask
            m !== nothing && !all(m) && return m
        end
    end
    return nothing
end

function StatsAPI.bic(fit::AnyGllvmFit)
    n = try
        StatsAPI.nobs(fit)
    catch err
        err isa ArgumentError || rethrow()
        throw(ArgumentError("bic for $(nameof(typeof(fit))) needs the number of observations: supply n or Y, " *
            "as bic(fit, n) or bic(fit, Y)."))
    end
    return StatsAPI.bic(fit, n)
end

# `bic(fit)` of a fit with 0/1 weights counts the weight-1 cells, as `bic(fit, Y)` does.
function StatsAPI.bic(fit::PoissonFit)
    fit.weights === nothing && return invoke(StatsAPI.bic, Tuple{AnyGllvmFit}, fit)
    _loglik(fit)                       # weights other than 0 and 1: same refusal as aic(fit)
    fit.n_sites === nothing && return invoke(StatsAPI.bic, Tuple{AnyGllvmFit}, fit)
    return StatsAPI.bic(fit, count(==(1), fit.weights))
end

StatsAPI.bic(fit::GllvmCovFit) = throw(ArgumentError(
    "bic for GllvmCovFit needs the number of observations: use bic(fit, Y), or bic(fit, n) " *
    "for another observation count."))

# True when every cell of `Y` is observed and finite, and no mask was supplied.
# Masked, `missing`, or non-finite responses must not record `n_sites = size(Y, 2)`,
# because `nobs(fit)` / `bic(fit)` would then count unobserved cells. Those fits
# leave `n_sites === nothing` so fit-only `nobs`/`bic` ask for `Y` (or `n`).
# Poisson training-mask retention for `nobs(fit, Y)` stays with #1488.
function _complete_for_n_sites(Y::AbstractMatrix; mask = nothing)
    mask === nothing || return false
    @inbounds for y in Y
        y === missing && return false
        y isa Number || return false
        isfinite(y) || return false
    end
    return true
end

# Record the training site count on a Laplace fit so `nobs(fit)` / `bic(fit)` work
# without the response matrix. Types that do not carry `n_sites` are returned unchanged.
function _with_n_sites(fit, n::Integer)
    T = typeof(fit)
    hasfield(T, :n_sites) || return fit
    ns = Int(n)
    getfield(fit, :n_sites) === ns && return fit
    idx = Base.fieldindex(T, :n_sites)
    vals = ntuple(i -> i == idx ? ns : getfield(fit, i), Base.fieldcount(T))
    return T(vals...)
end
function _with_n_sites(fit, Y::AbstractMatrix; mask = nothing)
    _complete_for_n_sites(Y; mask) || return fit
    return _with_n_sites(fit, size(Y, 2))
end

# Retained training mask for `GllvmFit` when `Y` has the size of the stored responses (else
# `nothing`). Only the size is compared, as for the stored offset in `predict`.
function _training_gaussian_mask(fit::GllvmFit, Y::AbstractMatrix)
    _has_gaussian_record(fit) || return nothing
    d = fit.integration.data
    size(Y) == size(d.responses) || return nothing
    return d.mask
end

"""
    nobs(fit, [Y]; mask = nothing) -> Integer

Number of observed response cells: R's `p·n` cell-count convention, i.e.
`length(Y)` minus any missing/masked cells — matching `nobs.gllvmTMB_multi`,
which counts `is_y_observed == 1` cells rather than the number of sites.

If `Y` is provided, returns `count(mask)` when `mask` is given, otherwise
`count(!ismissing, Y)` when `Y`'s eltype allows `missing`, otherwise
`length(Y)` (== `p * n`, complete data). `mask` is `p×n` with `true` meaning
*observed* (the same convention as `fit_*_gllvm(...; mask)`). When `mask` is
omitted, masked Poisson fits use the training mask retained on the fit. A Gaussian
`GllvmFit` that keeps its training data uses its training mask for a `Y` of the
training size whose eltype does not allow `missing` (for example with imputed
values in the unobserved cells). Other masked routes may still require an explicit
`mask`.
A vector mask with one entry per cell, such as `vec(mask)`, gives the same count. A `mask`
of any other size throws a `DimensionMismatch` (so does `bic(fit, Y; mask)`).

Binomial trial numbers do not change the count: a cell with `N = 10` trials is one
observation, as in gllvmTMB. `nobs` therefore has no `N` keyword. Observation weights do not
change it either: a cell with weight 0 is still counted.

For a fit made from a response vector (`PhyloGaussianFit`, `BranchREFit`, `MultinomialFit`),
`y` may be that vector: it is counted as one column, by the same rule. There is no
`bic(fit, y)` vector form; use `bic(fit, nobs(fit, y))`.

For fit structs that store observation/level counts instead of a response
matrix (e.g. two-level, random-slope, SPDE), `nobs(fit)` returns the
cell-count analogue (`p` times the stored unit count) so the convention holds
without requiring `Y`. A [`GllvmFit`](@ref) from [`fit_gaussian_gllvm`](@ref)
stores the training site count on `pars.n_sites` (masked/offset fits use the
stored training mask when present). Laplace scalar-μ fits store the training
site count on `n_sites` only for a complete response (no `mask`, no `missing`,
and every cell finite), so `nobs(fit)` is `p * n_sites` for that complete-data
fit. A masked, `missing`, or non-finite Laplace fit leaves `n_sites === nothing`,
so `nobs(fit)` and `bic(fit)` ask for `Y` (or `n`) rather than counting
unobserved cells as observed. Use `nobs(fit, Y; mask)` (or a `missing`-carrying
`Y`) to drop those cells.
"""
function StatsAPI.nobs(fit::AnyGllvmFit, Y::AbstractMatrix; mask = nothing)
    mask !== nothing && return _count_mask(mask, Y)
    stored = _fit_stored_obs_mask(fit)
    stored !== nothing && return count(stored)
    Missing <: eltype(Y) && return count(!ismissing, Y)
    fit isa GllvmFit && begin
        m = _training_gaussian_mask(fit, Y)
        m !== nothing && return count(m)
    end
    return length(Y)
end
# observed cells of a mask for the matrix `Y`: the mask has the size of `Y`, or is a vector with
# one entry per cell (`vec(mask)`), whose count is the same. Any other shape is refused.
function _count_mask(mask, Y)
    size(mask) == size(Y) || (ndims(mask) == 1 && length(mask) == length(Y)) ||
        throw(DimensionMismatch("mask must have the same size as Y, $(size(Y)), or be a vector " *
                                "of length $(length(Y)); got size $(size(mask)) (#1629)"))
    return count(mask)
end

# Number of traits (rows of the training `Y`) a fit was made with, or `nothing` when the fit does
# not record it: a fit to a response vector, a categorical response, or an edge-rate vector only.
_training_p(fit::AnyGllvmFit) = size(_loadings(fit), 1)
_training_p(fit::PhyloGLMFit) = length(fit.β)
_training_p(fit::Union{TwoLevelFit, EMPhyloFit}) = size(fit.Λ_B, 1)
_training_p(::Union{PhyloGaussianFit, BranchREFit, RelaxedClockFit, SPDEGaussianFit, MultinomialFit}) = nothing

# Number of sites (columns of the training `Y`), or `nothing` when the fit does not record it.
_training_n(fit::RowEffectFit) = length(fit.ρ)
_training_n(fit::SPDELatentFit) = size(fit.N, 2) > 0 ? size(fit.N, 2) : nothing
function _training_n(fit::AnyGllvmFit)
    T = typeof(fit)
    if fit isa GllvmFit && hasproperty(fit.pars, :n_sites)
        return fit.pars.n_sites
    elseif hasfield(T, :offset) && fit.offset !== nothing && ndims(fit.offset) == 2
        return size(fit.offset, 2)
    elseif hasfield(T, :weights) && fit.weights !== nothing
        return size(fit.weights, 2)
    elseif hasfield(T, :integration) && fit.integration !== nothing
        data = getfield(fit.integration, :data)
        hasfield(typeof(data), :responses) && return size(data.responses, 2)
    end
    return nothing
end

# Training response shape check for post-fit routes that accept `Y` (e.g. `deviance(fit, Y)`).
# A dimension the fit does not record cannot be checked, and the caller is told so.
function _check_training_response(fit::AnyGllvmFit, Y::AbstractMatrix, caller::AbstractString)
    p, n = _training_p(fit), _training_n(fit)
    py, ny = size(Y)
    p === nothing || py == p || throw(ArgumentError(
        "$caller: response `Y` has $py species (rows), but this fit was made with $p."))
    n === nothing || ny == n || throw(ArgumentError(
        "$caller: response `Y` has $ny sites (columns), but this fit's training data had $n."))
    if p === nothing || n === nothing
        what = p === nothing && n === nothing ? "size" :
               n === nothing ? "number of sites (columns)" : "number of species (rows)"
        @warn "$caller: $(nameof(typeof(fit))) does not record the $what of its training data, " *
              "so that part of the shape of `Y` was not checked. The result is for the training data."
    end
    return nothing
end
# Fits made from a response VECTOR (`fit_phylo_gaussian`, `fit_branch_re`, `fit_branch_re_dense`,
# a length-n `fit_multinomial_gllvm`): the fallback error below tells the user to call
# `nobs(fit, Y)`, and a vector `y` has no such method (#1164). Count it as the single column
# it is; same rule as the matrix method (mask, then `missing`, then `length`).
StatsAPI.nobs(fit::Union{PhyloGaussianFit, BranchREFit, MultinomialFit}, y::AbstractVector;
              mask = nothing) = StatsAPI.nobs(fit, reshape(y, :, 1); mask = _vector_y_mask(mask, y))
# a mask for a response vector is a vector or an n-by-1 matrix; same length but another shape is refused
_vector_y_mask(::Nothing, y) = nothing
function _vector_y_mask(mask, y)
    (ndims(mask) == 1 || size(mask) == (length(y), 1)) ||
        throw(DimensionMismatch("mask for a response vector must be a vector or $(length(y))x1; got size $(size(mask)) (#1629)"))
    return reshape(mask, :, 1)
end
StatsAPI.nobs(fit::TwoLevelFit) = size(fit.Λ_B, 1) * fit.nindiv
StatsAPI.nobs(fit::GaussianRandomSlopeFit) = size(fit.Λ, 1) * fit.nlevels
StatsAPI.nobs(fit::PoissonRandomSlopeFit) = size(fit.Λ, 1) * fit.nlevels
StatsAPI.nobs(fit::RowEffectFit) = size(fit.Λ, 1) * length(fit.ρ)
StatsAPI.nobs(fit::SPDEGaussianFit) = size(fit.nodes, 1)   # univariate spatial GP (p = 1); unchanged
# p·M observed cells: the fitter stores the p×M trial matrix `N`, so M is its column count.
# A fit built without `N` (the hand-built dummy constructor) falls back to the mesh-node count.
StatsAPI.nobs(fit::SPDELatentFit) =
    size(fit.N, 2) > 0 ? size(fit.N, 1) * size(fit.N, 2) : size(fit.Λ, 1) * size(fit.nodes, 1)
function StatsAPI.nobs(fit::GllvmFit)
    p = fit.model.p
    if fit.integration !== nothing && fit.integration.data isa AGHQGaussianData
        return count(fit.integration.data.mask)
    end
    if hasproperty(fit.pars, :n_sites) && fit.pars.n_sites isa Integer
        return p * fit.pars.n_sites
    end
    throw(ArgumentError("nobs for GllvmFit requires the response: nobs(fit, Y), " *
                        "or nobs(fit, y) when the fit was made from a vector y"))
end
# Trait count for fit-only `nobs`, read from stored fields. No `try`/`catch`:
# a missing loadings field is `nothing`, and fatal errors such as
# `InterruptException` are never swallowed.
function _nobs_training_p(fit::AnyGllvmFit)
    T = typeof(fit)
    if hasfield(T, :Λ)
        Λ = getfield(fit, :Λ)
        Λ isa AbstractMatrix && return size(Λ, 1)
    end
    if hasfield(T, :Λc)
        Λc = getfield(fit, :Λc)
        Λc isa AbstractMatrix && return size(Λc, 1)
    end
    if hasfield(T, :Λ_B)
        ΛB = getfield(fit, :Λ_B)
        ΛB isa AbstractMatrix && return size(ΛB, 1)
    end
    fit isa GllvmFit && return fit.model.p
    fit isa PhyloGLMFit && return length(fit.β)
    return nothing
end

# Site count recorded for a complete-data Laplace/`GllvmFit` fit. Offset, weights,
# and stored responses are full-matrix dimensions, so they are not used here:
# a masked fit would otherwise report `p * n` as if every cell were observed.
function _nobs_training_n_sites(fit::AnyGllvmFit)
    if fit isa GllvmFit && hasproperty(fit.pars, :n_sites)
        ns = fit.pars.n_sites
        return ns isa Integer ? Int(ns) : nothing
    end
    T = typeof(fit)
    hasfield(T, :n_sites) || return nothing
    ns = getfield(fit, :n_sites)
    return ns isa Integer ? Int(ns) : nothing
end

function StatsAPI.nobs(fit::AnyGllvmFit)
    p = _nobs_training_p(fit)
    n = _nobs_training_n_sites(fit)
    if p isa Integer && n isa Integer
        return Int(p) * Int(n)
    elseif hasfield(typeof(fit), :nindiv)
        return fit.nindiv
    elseif hasfield(typeof(fit), :nlevels)
        return fit.nlevels
    elseif hasfield(typeof(fit), :nodes)
        return size(fit.nodes, 1)
    elseif hasfield(typeof(fit), :ρ)
        return length(fit.ρ)
    else
        throw(ArgumentError("nobs for $(typeof(fit)) requires the response: nobs(fit, Y), " *
                                "or nobs(fit, y) when the fit was made from a vector y"))
    end
end

# Information criteria for the four AGHQ-only fit types (the fit type a request returns
# whenever `aghq` is requested, including `aghq = 1`, which holds the Laplace estimate).
# Same conventions as `AnyGllvmFit` above: aic = 2k - 2ll, nobs = p*n observed cells, and
# the bic(fit, Y) form uses it. `_loglik` and `_nparams` are defined next to each fit struct.
const _IcAghqFit = Union{NBGroupedAGHQFit, TweedieGroupedAGHQFit, DeltaGammaAGHQFit,
                         OrdinalPerTraitAGHQFit}

StatsAPI.dof(fit::_IcAghqFit) = _nparams(fit)
function StatsAPI.loglikelihood(fit::_IcAghqFit)
    ll = _loglik(fit)
    _warn_ic_not_converged!(fit)
    return ll
end
StatsAPI.aic(fit::_IcAghqFit) = 2 * StatsAPI.dof(fit) - 2 * StatsAPI.loglikelihood(fit)
StatsAPI.bic(fit::_IcAghqFit, n::Integer) =
    StatsAPI.dof(fit) * log(n) - 2 * StatsAPI.loglikelihood(fit)
StatsAPI.bic(fit::_IcAghqFit, Y::AbstractMatrix; mask = nothing) =
    StatsAPI.bic(fit, StatsAPI.nobs(fit, Y; mask = mask))
function StatsAPI.nobs(fit::_IcAghqFit, Y::AbstractMatrix; mask = nothing)
    mask !== nothing && return _count_mask(mask, Y)
    Missing <: eltype(Y) && return count(!ismissing, Y)
    return length(Y)
end

"""
    coef(fit) -> Vector{Float64}

Return the estimated regression coefficients (fixed effects or primary parameter vector) of `fit`.
"""
StatsAPI.coef(fit::GllvmFit) = fit.pars.β === nothing ? Float64[] : copy(fit.pars.β)
StatsAPI.coef(fit::GllvmCovFit) = copy(fit.γ)
StatsAPI.coef(fit::GllvmSpeciesCovFit) = copy(fit.B)
StatsAPI.coef(fit::FourthCornerFit) = copy(fit.C)
StatsAPI.coef(fit::RRRFit) = copy(fit.B)
StatsAPI.coef(fit::ConstrainedOrdinationFit) = copy(fit.B)
StatsAPI.coef(fit::GammaGroupedCovFit) = copy(fit.γ)
StatsAPI.coef(fit::NBGroupedCovFit) = copy(fit.γ)
StatsAPI.coef(fit::BetaGroupedCovFit) = copy(fit.γ)
StatsAPI.coef(fit::NB1GroupedCovFit) = copy(fit.γ)
StatsAPI.coef(fit::BetaBinomialGroupedCovFit) = copy(fit.γ)
StatsAPI.coef(fit::OrdinalPerTraitCovFit) = copy(fit.γ)
StatsAPI.coef(fit::ZIPCovFit) = vcat(fit.γz, fit.γc)
StatsAPI.coef(fit::ZINBCovFit) = vcat(fit.γz, fit.γc)
StatsAPI.coef(fit::ZIBCovFit) = vcat(fit.γz, fit.γc)
StatsAPI.coef(fit::DeltaLogNormalFit) = vcat(fit.βz, fit.βc)
StatsAPI.coef(fit::DeltaGammaFit) = vcat(fit.βz, fit.βc)
StatsAPI.coef(fit::HurdlePoissonFit) = vcat(fit.βz, fit.βc)
StatsAPI.coef(fit::HurdleNBFit) = vcat(fit.βz, fit.βc)
StatsAPI.coef(fit::BetaHurdleFit) = vcat(fit.βz, fit.βc)
StatsAPI.coef(fit::ZIPFit) = vcat(fit.βz, fit.βc)
StatsAPI.coef(fit::ZINBFit) = vcat(fit.βz, fit.βc)
StatsAPI.coef(fit::ZIBFit) = vcat(fit.βz, fit.βc)
StatsAPI.coef(fit::OrdinalFit) = copy(fit.τ)
StatsAPI.coef(fit::PhyloGaussianFit) = [fit.μ]
StatsAPI.coef(fit::SPDEGaussianFit) = [fit.μ]
StatsAPI.coef(fit::TwoLevelFit) = Float64[]
StatsAPI.coef(fit::GaussianRandomSlopeFit) = Float64[]
function StatsAPI.coef(fit::AnyGllvmFit)
    if hasfield(typeof(fit), :γ) && fit.γ !== nothing
        return copy(fit.γ)
    elseif hasfield(typeof(fit), :β) && fit.β !== nothing
        return copy(fit.β)
    elseif hasfield(typeof(fit), :μ)
        return [fit.μ]
    else
        return Float64[]
    end
end

"""
    vcov(fit, [Y]; kwargs...) -> Matrix{Float64}

Return the asymptotic variance-covariance matrix of the estimated parameters of
`fit`: the full inverse observed information on the working scale that
`confint(fit, Y; method = :wald)` uses (log scale for SD/dispersion terms), in
the same term order as `confint(...).term`. `parm` selects a sub-block. The
diagonal equals the squared Wald standard errors. When the Hessian is not
positive definite (Cholesky fails, including an indefinite Hessian whose
inverse still has a positive diagonal), `vcov` is all NaN. A positive
definite Hessian with a non-finite or non-positive variance has NaN rows
and columns for those entries. Nothing is regularised. A fit with
`fit.converged = false` is refused with an `ArgumentError`.

On a Gaussian fit made with `fit_gaussian_gllvm(y; K, lambda_constraint = M)`,
the pinned loadings are not parameters: the matrix is the inverse of the free
parameters' information (R's `sd_report\$cov.fixed`), with zero rows and columns
for the pinned loadings, and the positive-definiteness test is that of the free
block. When that block is not positive definite, `vcov` is all NaN, the pinned
rows and columns included.
"""
function StatsAPI.vcov(fit::GllvmFit; y = nothing, kwargs...)
    y_mat = y !== nothing ? y : (hasproperty(fit, :y) ? fit.y : nothing)
    y_mat === nothing && throw(ArgumentError("`y` matrix must be supplied to compute vcov for GllvmFit: vcov(fit, y)"))
    _has_gaussian_record(fit) && return _gaussian_record_vcov(fit,y_mat;kwargs...)
    return _gaussian_legacy_vcov(fit, y_mat; kwargs...)
end

function StatsAPI.vcov(fit::GllvmFit, Y::AbstractMatrix; kwargs...)
    _has_gaussian_record(fit) && return _gaussian_record_vcov(fit,Y;kwargs...)
    return _gaussian_legacy_vcov(fit, Y; kwargs...)
end

# Same keyword surface and validation as `confint(fit::GllvmFit; ...)`.
function _gaussian_legacy_vcov(fit::GllvmFit, y::AbstractMatrix;
                               level::Real = 0.95,
                               parm::Union{Nothing, AbstractString, Symbol, AbstractVector} = nothing,
                               X::Union{Nothing, AbstractArray{<:Real, 3}} = nothing,
                               Σ_phy::Union{Nothing, AbstractMatrix} = nothing, kwargs...)
    _require_converged_for_wald!(fit, "vcov")
    isempty(kwargs) || throw(ArgumentError("extra inference controls require retained Gaussian integration data"))
    0 < level < 1 || throw(ArgumentError("level must be in (0, 1); got $level"))
    _, terms, _, V, _, _ = _confint_gaussian_wald_covariance(fit, y, X, Σ_phy, "vcov")
    sel = _confint_select_indices(parm, terms)
    isempty(sel) && throw(ArgumentError("parm selector matched no parameters"))
    return V[sel, sel]
end

# `confint` takes `method` for a Gaussian fit, but only the Wald route has standard errors.
function _stderror_wald_only(kwargs)
    get(kwargs, :method, :wald) === :wald || throw(ArgumentError(
        "stderror is the Wald standard error; method must be :wald, got $(repr(kwargs[:method]))"))
    return nothing
end

"""
    stderror(fit, [Y]; kwargs...) -> Vector{Float64}

Return the standard errors of estimated parameters for `fit`.
"""
function StatsAPI.stderror(fit::GllvmFit; y = nothing, kwargs...)
    _stderror_wald_only(kwargs)
    y_mat = y !== nothing ? y : (hasproperty(fit, :y) ? fit.y : nothing)
    y_mat === nothing && throw(ArgumentError("`y` matrix must be supplied to compute stderror for GllvmFit: stderror(fit, y)"))
    ci = confint(fit; y = y_mat, kwargs...)
    return copy(ci.se)
end

function StatsAPI.stderror(fit::GllvmFit, Y::AbstractMatrix; kwargs...)
    _stderror_wald_only(kwargs)
    ci = confint(fit; y = Y, kwargs...)
    return copy(ci.se)
end

# `coef(::GllvmCovFit)` returns covariate effects `γ` only; match that slice, entry by entry.
# `confint` names the free coefficients only, so one held at 0 by `γ_fixed` gets a
# standard error of 0 here (`vcov` does the same for pinned loadings).
function StatsAPI.stderror(fit::GllvmCovFit, Y::AbstractMatrix; kwargs...)
    _stderror_wald_only(kwargs)
    haskey(kwargs, :parm) && return copy(confint(fit, Y; kwargs..., method = :wald).se)
    se = zeros(Float64, length(fit.γ))
    free = findall(!, fit.γ_fixed)
    isempty(free) || (se[free] = confint(fit, Y; kwargs..., method = :wald, parm = "gamma").se)
    return se
end

function StatsAPI.stderror(fit::AnyGllvmFit, Y::AbstractMatrix; kwargs...)
    ci = confint(fit, Y; method = :wald, kwargs...)
    return copy(ci.se)
end

"""
    coeftable(fit, [Y]; kwargs...) -> GllvmCoefTable

Return a tidy coefficient table for `fit` at response matrix `Y`. For
`GllvmFit`, `Y` is required unless the fit retained its training matrix.
"""
function StatsAPI.coeftable(fit::GllvmFit; y = nothing, kwargs...)
    y_mat = y !== nothing ? y : (hasproperty(fit, :y) ? fit.y : nothing)
    y_mat === nothing && throw(ArgumentError(
        "response matrix `Y` must be supplied to compute coeftable for GllvmFit: coeftable(fit, Y)"))
    return StatsAPI.coeftable(fit, y_mat; kwargs...)
end

"""
    coeftable(fit, Y; kwargs...) -> GllvmCoefTable

Return a tidy coefficient table for `fit` at response matrix `Y`.
"""
StatsAPI.coeftable(fit::AnyGllvmFit, Y::AbstractMatrix; kwargs...) = coef_table(fit, Y; kwargs...)

_summary_not_converged_suffix(fit) =
    hasproperty(fit, :converged) && !fit.converged ? ", NOT CONVERGED" : ""

"""
    summary(fit) -> String

Return a concise string summary of a fitted GLLVM model.
"""
Base.summary(fit::GllvmFit) = (fit.integration===nothing ? "" : fit.integration.actual===:aghq ? "AGHQ(k=$(fit.integration.k)) " : "exact Gaussian/Laplace ($(fit.integration.reason)) ") * "Gaussian GLLVM fit (p=$(fit.model.p), K=$(fit.model.K), logLik=$(round(fit.logLik; sigdigits=5)), AIC=$(round(aic(fit); sigdigits=5)))" * _summary_not_converged_suffix(fit)
Base.summary(fit::BinomialFit) = (fit.integration===nothing ? "" : fit.integration.actual===:aghq ? "AGHQ(k=$(fit.integration.k)) " : "Laplace ($(fit.integration.reason)) ") * "Binomial GLLVM fit (p=$(size(fit.Λ, 1)), K=$(size(fit.Λ, 2)), $(_ll_label(fit))=$(round(fit.loglik; sigdigits=5)), $(_aic_label(fit))=$(round(_aic_value(fit); sigdigits=5)))" * _summary_not_converged_suffix(fit)
Base.summary(fit::PoissonFit) = (fit.integration===nothing ? "" : fit.integration.actual===:aghq ? "AGHQ(k=$(fit.integration.k)) " : "Laplace ($(fit.integration.reason)) ") * "Poisson GLLVM fit (p=$(size(fit.Λ, 1)), K=$(size(fit.Λ, 2)), " * (fit.weights === nothing || _zero_one_weights(fit.weights) ? "$(_ll_label(fit))=$(round(fit.loglik; sigdigits=5)), $(_aic_label(fit))=$(round(_aic_value(fit); sigdigits=5)))" : "weighted objective=$(round(fit.loglik; sigdigits=5)); logLik and AIC undefined with observation weights)") * _summary_not_converged_suffix(fit)
Base.summary(fit::NBFit) = "NegativeBinomial GLLVM fit (p=$(size(fit.Λ, 1)), K=$(size(fit.Λ, 2)), $(_ll_label(fit))=$(round(fit.loglik; sigdigits=5)), $(_aic_label(fit))=$(round(_aic_value(fit); sigdigits=5)))" * _summary_not_converged_suffix(fit)
Base.summary(fit::NB1Fit) = "NB1 GLLVM fit (p=$(size(fit.Λ, 1)), K=$(size(fit.Λ, 2)), logLik=$(round(fit.loglik; sigdigits=5)), AIC=$(round(aic(fit); sigdigits=5)))" * _summary_not_converged_suffix(fit)
Base.summary(fit::GP1Fit) = "GP1 GLLVM fit (p=$(size(fit.Λ, 1)), K=$(size(fit.Λ, 2)), logLik=$(round(fit.loglik; sigdigits=5)), AIC=$(round(aic(fit); sigdigits=5)))" * _summary_not_converged_suffix(fit)
Base.summary(fit::BetaFit) = "Beta GLLVM fit (p=$(size(fit.Λ, 1)), K=$(size(fit.Λ, 2)), $(_ll_label(fit))=$(round(fit.loglik; sigdigits=5)), $(_aic_label(fit))=$(round(_aic_value(fit); sigdigits=5)))" * _summary_not_converged_suffix(fit)
Base.summary(fit::GammaFit) = "Gamma GLLVM fit (p=$(size(fit.Λ, 1)), K=$(size(fit.Λ, 2)), $(_ll_label(fit))=$(round(fit.loglik; sigdigits=5)), $(_aic_label(fit))=$(round(_aic_value(fit); sigdigits=5)))" * _summary_not_converged_suffix(fit)
Base.summary(fit::OrdinalFit) = "Ordinal GLLVM fit (p=$(size(fit.Λ, 1)), K=$(size(fit.Λ, 2)), logLik=$(round(fit.loglik; sigdigits=5)), AIC=$(round(aic(fit); sigdigits=5)))" * _summary_not_converged_suffix(fit)
Base.summary(fit::TweedieFit) = "Tweedie GLLVM fit (p=$(size(fit.Λ, 1)), K=$(size(fit.Λ, 2)), logLik=$(round(fit.loglik; sigdigits=5)), AIC=$(round(aic(fit); sigdigits=5)))" * _summary_not_converged_suffix(fit)
Base.summary(fit::GaussianREMLFit) = "Gaussian REML fit (p=$(size(fit.Λ, 1)), K=$(size(fit.Λ, 2)), reml_loglik=$(round(fit.reml_loglik; sigdigits=5)), AIC=$(round(aic(fit); sigdigits=5)))" * _summary_not_converged_suffix(fit)
Base.summary(fit::PhyloGaussianFit) = "PhyloGaussian fit (logLik=$(round(-fit.negll; sigdigits=5)), AIC=$(round(aic(fit); sigdigits=5)))" * _summary_not_converged_suffix(fit)
Base.summary(fit::GllvmCovFit) = "GLLVM Covariates fit (logLik=$(round(fit.loglik; sigdigits=5)), dof=$(_nparams(fit)), AIC=$(round(aic(fit); sigdigits=5)))" * _summary_not_converged_suffix(fit)
Base.summary(fit::TwoLevelFit) = "TwoLevel GLLVM fit (p=$(size(fit.Λ_B, 1)), K_B=$(size(fit.Λ_B, 2)), K_W=$(size(fit.Λ_W, 2)), logLik=$(round(fit.loglik; sigdigits=5)), AIC=$(round(aic(fit); sigdigits=5)))" * _summary_not_converged_suffix(fit)


# Gaussian fits only carry a known intercept when the mean design says so.
function _display_lv_intercept(fit::GllvmFit)
    design = get(fit.pars, :mean_design, nothing)
    design === :trait_intercepts && return fit.pars.β
    design === :common_intercept && return fill(only(fit.pars.β), fit.model.p)
    return nothing
end
_display_lv_intercept(fit::OrdinalFit) = nothing
_display_lv_intercept(fit) = fit.β

function _show_lv_trait_effects(io::IO, fit)
    _has_lv_predictor(fit) || return
    effects = extract_lv_effects(fit)
    baseline = _display_lv_intercept(fit)
    labels = ["X_lv[$j]" for j in axes(effects, 2)]
    table = effects
    if baseline !== nothing
        labels = vcat("trait_intercept", labels)
        table = hcat(baseline, effects)
    end
    println(io, "\n  Induced trait effects (response link scale, one row per trait):")
    println(io, "  ", join(labels, "  "))
    show(io, MIME"text/plain"(), table)
end

# Rich REPL display (the idiomatic "summary").
function Base.show(io::IO, ::MIME"text/plain", fit::GllvmFit)
    println(io, "Gaussian GLLVM fit")
    if fit.integration!==nothing
        i=fit.integration
        println(io,"  integration = ",i.actual===:aghq ? "AGHQ(k=$(i.k), observed, unpenalized)" : "exact Gaussian/Laplace ($(i.reason))")
    end
    println(io, "  responses p = ", fit.model.p, ", latent factors K = ", fit.model.K)
    println(io, "  logLik = ", round(fit.logLik; sigdigits = 7),
            ", AIC = ", round(aic(fit); sigdigits = 7))
    print(io,   "  converged = ", fit.converged, " (", fit.n_iter, " iterations)")
    _show_lv_trait_effects(io, fit)
end

function Base.show(io::IO, ::MIME"text/plain", fit::BinomialFit)
    p, K = size(fit.Λ)
    println(io, summary(fit))
    println(io, "  responses p = ", p, ", latent factors K = ", K,
            ", link = ", nameof(typeof(fit.link)))
    println(io, "  ", _ll_label(fit), " = ", round(fit.loglik; sigdigits = 7),
            ", ", _aic_label(fit), " = ", round(_aic_value(fit); sigdigits = 7))
    print(io,   "  converged = ", fit.converged, " (", fit.iterations, " iterations)")
    _show_lv_trait_effects(io, fit)
end

Base.show(io::IO, fit::GllvmFit) =
    print(io, "GllvmFit(p=", fit.model.p, ", K=", fit.model.K,
          ", logLik=", round(fit.logLik; sigdigits = 6),
          fit.converged ? "" : ", NOT CONVERGED", ")")

# ---------------------------------------------------------------------------
# Poisson post-fit methods (parallel to Binomial; counts via the log link).
# ---------------------------------------------------------------------------

_loadings(fit::PoissonFit) = fit.Λ
# A weighted fit maximises a weighted objective, not a likelihood: as gllvmTMB's logLik()
# (which aborts for non-unit weights), loglikelihood / aic / bic refuse it. The objective
# itself stays in `fit.loglik`. Weights that are all exactly 0 or 1 only choose which cells
# enter, so the objective is then the ordinary log-likelihood of the weight-1 cells (the same
# fit as with the weight-0 cells masked), and it is returned (refs #1598; gllvmTMB issue 1905).
_zero_one_weights(W::AbstractMatrix) = all(w -> w == 0 || w == 1, W)
function _loglik(fit::PoissonFit)
    fit.weights === nothing || _zero_one_weights(fit.weights) || throw(ArgumentError(
        "the log-likelihood is undefined for a fit with observation weights other than 0 and 1: " *
        "it maximised a weighted objective, not an ordinary likelihood (fit.loglik holds that " *
        "objective). Refit without weights, or with weights that are all 0 or 1, for " *
        "likelihood-based comparison (loglikelihood, aic, bic)."))
    return fit.loglik
end

# BIC's n for a fit with 0/1 weights: only the weight-1 cells entered the likelihood. `nobs`
# keeps its own rule (every observed cell, whatever its weight), as in gllvmTMB. The stored
# weights are 0 at unobserved cells too.
function StatsAPI.bic(fit::PoissonFit, Y::AbstractMatrix; mask = nothing)
    fit.weights === nothing && return StatsAPI.bic(fit, StatsAPI.nobs(fit, Y; mask = mask))
    _loglik(fit)                       # weights other than 0 and 1: same refusal as aic(fit)
    for (what, A) in (("Y", Y), ("mask", mask))
        A === nothing || size(A) == size(fit.weights) || throw(DimensionMismatch(
            "bic: $what is $(size(A)); this weighted fit was made with a $(size(fit.weights)) " *
            "response. Pass the training $what, or bic(fit, n) with your own count."))
    end
    n = count(i -> fit.weights[i] == 1 && !ismissing(Y[i]) && (mask === nothing || mask[i]),
              CartesianIndices(fit.weights))
    return StatsAPI.bic(fit, n)
end

function _nparams(fit::PoissonFit)
    p, K = size(fit.Λ)
    k = p + (p * K - div(K * (K - 1), 2))              # β intercepts + Λ
    _has_lv_predictor(fit) && (k += length(fit.alpha_lv))
    return k
end

"""
    getLV(fit::PoissonFit, Y; N=nothing, X_lv=nothing,
          component=:total, rotate=true, mask=nothing, offset=nothing) -> n×K matrix

Conditional latent-variable scores for a Poisson fit: the per-site Laplace mode
`ẑₛ`. `Y` is the p×n integer count matrix; `rotate=true` applies the canonical
[`rotation`](@ref). (`N` is accepted for signature symmetry and ignored.)

For fits with `X_lv`, `component` chooses which latent-score layer to return:
`:mean` is `X_lv * alpha_lv`, `:innovation` is the zero-mean Laplace mode, and
`:total` is their sum.

On a fit made with an `offset` the mode search uses it (η = β + offset + Λz): the
stored training offset (`fit.offset`) when `Y` has the training size, otherwise the
`offset` you pass (as at fit time: a p×n matrix, a scalar or a length-p vector).
New units from an offset fit without an `offset` are refused, as gllvmTMB refuses
`newdata` that lacks the offset variable (`ArgumentError`).

`mask` is the p×n Bool matrix of observed cells (`true` = observed); unobserved
cells are left out of the mode search. A supplied `offset` must be finite at every
observed cell (`ArgumentError` otherwise).
"""
function getLV(fit::PoissonFit, Y::AbstractMatrix;
               N::Union{Nothing, AbstractMatrix} = nothing,
               X_lv::Union{Nothing, AbstractMatrix} = nothing,
               component::Symbol = :total,
               rotate::Bool = true, mask = nothing, offset=nothing)
    component in (:total, :innovation, :mean) ||
        throw(ArgumentError("component must be :total, :innovation, or :mean; got :$component"))
    if _is_poisson_aghq(fit)
        X_lv===nothing || throw(ArgumentError("AGHQ loadings-only prediction does not use X_lv"))
        if component===:mean
            _poisson_aghq_problem(fit,Y;mask=mask,offset=offset)
            return zeros(size(Y,2),size(fit.Λ,2))
        end
        return _poisson_aghq_scores(fit,Y;rotate=rotate,mask=mask,offset=offset)
    end
    Y, mask = _laplace_count_postfit(Y; mask = mask)
    _require_integer_responses(Y, "Laplace Poisson getLV")
    p, n = size(Y)
    # A weighted fit's modes are those of the weighted joint (as gllvmTMB's), which are
    # defined for the training cells only.
    Wt = fit.weights
    Wt === nothing || size(Y) == size(Wt) || throw(ArgumentError(
        "getLV: this Poisson fit was weighted; its latent modes are defined on the training " *
        "data ($(size(Wt, 1))×$(size(Wt, 2))) only, got Y of size $(size(Y, 1))×$(size(Y, 2))"))
    O = _laplace_prediction_offset(fit.offset, Y, offset, mask, "getLV")
    Nm = fill(1, p, n)                  # Poisson has no trial counts: `N` is ignored
    K = size(fit.Λ, 2)
    Zmean = _lv_score_mean_for_fit(fit, Y, X_lv)
    if component === :mean
        return rotate ? Zmean * _svd_rotation(fit.Λ) : Zmean
    end
    lv_offset = _has_lv_predictor(fit) ? fit.Λ * Zmean' : nothing
    Z = Matrix{Float64}(undef, K, n)
    @inbounds for s in 1:n
        mi = mask === nothing ? nothing : view(mask, :, s)
        oi = _site_offset(O, lv_offset, s)
        Z[:, s] = Wt === nothing ?
            _laplace_mode(Poisson(), view(Y, :, s), view(Nm, :, s), fit.Λ,
                          fit.β, fit.link; mask = mi, offset = oi) :
            _laplace_mode(Poisson(), view(Y, :, s), view(Nm, :, s), fit.Λ,
                          fit.β, fit.link; mask = mi, offset = oi, weights = view(Wt, :, s))
    end
    Zt = permutedims(Z)
    Zout = component === :innovation ? Zt : Zmean .+ Zt
    return rotate ? Zout * _svd_rotation(fit.Λ) : Zout
end

"""
    predict(fit::PoissonFit, Y; type=:response, N=nothing, X_lv=nothing,
            mask=nothing, offset=nothing, modes=:refit) -> p×n matrix

In-sample fitted values at the Laplace mode: `type=:link` returns `η = β + Λ ẑ`;
`type=:response` the inverse-link fitted rates `linkinv(link, η) = exp(η)`. For
fits that used `X_lv`, pass the same predictor matrix.

On a fit made with an `offset`, `η` includes it: the stored training offset
(`fit.offset`) when `Y` has the training size, otherwise the `offset` you pass.
New units from an offset fit without an `offset` are refused (see [`getLV`](@ref)).
`modes = :training` keeps the training units' latent modes and swaps in a new offset:
`η = β + O_new + Λ ẑ_train`, where `ẑ_train` is the mode at the stored training offset and
`O_new` the `offset` you pass. This is gllvmTMB's `predict(fit, newdata)` on the training
units, which re-evaluates the stored offset expression on `newdata` and keeps the fitted modes.
`Y` must be the training response. The default `modes = :refit` re-solves the modes at the
prediction offset (unchanged behaviour); without a new `offset` the two agree.

`mask` and `offset` follow the rules in [`getLV`](@ref): `mask` marks the observed
cells, and an `offset` is required for new units from an offset fit (`ArgumentError`
otherwise). `modes` other than `:refit` or `:training` throws an `ArgumentError`, and
`modes = :training` is refused on AGHQ fits.
"""
function predict(fit::PoissonFit, Y::AbstractMatrix;
                 type::Symbol = :response,
                 N::Union{Nothing, AbstractMatrix} = nothing,
                 X_lv::Union{Nothing, AbstractMatrix} = nothing, mask=nothing,offset=nothing,
                 modes::Symbol = :refit)
    type in (:link, :response) ||
        throw(ArgumentError("type must be :link or :response; got :$type"))
    if _is_poisson_aghq(fit)
        X_lv===nothing || throw(ArgumentError("AGHQ loadings-only prediction does not use X_lv"))
        _check_prediction_modes(modes)
        modes === :refit || throw(ArgumentError("predict: modes = :training is available on the Laplace path only, not for AGHQ fits"))
        q,_=_poisson_aghq_problem(fit,Y;mask=mask,offset=offset)
        z=_poisson_aghq_scores(fit,Y;rotate=false,mask=mask,offset=offset)
        eta=fit.β .+ fit.Λ*z' .+ _aghq_prediction_offset(fit,Y,offset)
        return type===:link ? eta : exp.(eta)
    end
    _check_predict_response_support(fit, Y, mask)
    O = _laplace_prediction_offset(fit.offset, Y, offset, mask, "predict")
    Omode = _prediction_mode_offset(fit, Y, O, modes)
    Z = getLV(fit, Y; N = N, X_lv = X_lv, component = :total, rotate = false,mask=mask,offset=Omode)
    η = fit.β .+ fit.Λ * Z'
    O === nothing || (η .+= O)
    type === :link && return η
    return linkinv.(Ref(fit.link), η)
end

"""
    residuals(fit::PoissonFit, Y; type=:dunnsmyth, X_lv=nothing,
              rng=Random.default_rng(), mask=nothing, offset=nothing) -> p×n matrix

Conditional residuals for a Poisson fit. `:dunnsmyth` returns Dunn–Smyth
randomized quantile residuals — `Φ⁻¹(u)`, `u` uniform on `[F(y−1), F(y)]` under
`Poisson(μ)` — ≈ N(0,1) under a correct model (pass a fixed `rng` to reproduce).
`:pearson` returns `(Y − μ) / √μ`.

`mask` and `offset` are passed to [`predict`](@ref) and follow the rules in
[`getLV`](@ref): new units from an offset fit without an `offset` throw an
`ArgumentError`. Unobserved cells (`mask` false, `missing` in `Y`, or zero weight on a
weighted fit) come back as `NaN` for every `type`, as R returns `NA`; the value stored in `Y`
there does not enter any residual.
"""
function residuals(fit::PoissonFit, Y::AbstractMatrix;
                   type::Symbol = :dunnsmyth,
                   X_lv::Union{Nothing, AbstractMatrix} = nothing,
                   rng::AbstractRNG = Random.default_rng(),mask=nothing,offset=nothing)
    type in (:dunnsmyth, :pearson) ||
        throw(ArgumentError("type must be :dunnsmyth or :pearson; got :$type"))
    Y, mask = _laplace_count_postfit(Y; mask = mask)
    p, n = size(Y)
    μ = predict(fit,Y;type=:response,X_lv=X_lv,mask=mask,offset=offset)
    if _is_poisson_aghq(fit)
        q,_=_poisson_aghq_problem(fit,Y;mask=mask,offset=offset)
        result=fill(NaN,size(Y))
        for s in 1:n,t in 1:p
            q.data.mask[t,s] || continue
            y=q.data.responses[t,s];mu=μ[t,s]
            if type===:pearson
                result[t,s]=(y-mu)/sqrt(mu)
            else
                d=Poisson(mu)
                result[t,s]=_ds_z_discrete(d,y,rand(rng))
            end
        end
        return result
    end
    if type === :pearson
        return _nan_unobserved!(Matrix{Float64}((Y .- μ) ./ sqrt.(μ)), mask, fit.weights)
    end
    R = Matrix{Float64}(undef, p, n)
    @inbounds for s in 1:n, t in 1:p
        u = rand(rng)
        _unobserved_cell(mask, fit.weights, t, s) && continue   # NaN is set below
        d = Poisson(μ[t, s])
        R[t, s] = _ds_z_discrete(d, Y[t, s], u)
    end
    return _nan_unobserved!(R, mask, fit.weights)
end

function Base.show(io::IO, ::MIME"text/plain", fit::PoissonFit)
    p, K = size(fit.Λ)
    println(io, "Poisson GLLVM fit")
    if fit.integration!==nothing
        i=fit.integration
        println(io,"  integration = ",i.actual===:aghq ? "AGHQ(k=$(i.k), observed, unpenalized)" : "Laplace ($(i.reason))")
    end
    println(io, "  responses p = ", p, ", latent factors K = ", K,
            ", link = ", nameof(typeof(fit.link)))
    if fit.weights === nothing
        println(io, "  ", _ll_label(fit), " = ", round(fit.loglik; sigdigits = 7),
                ", ", _aic_label(fit), " = ", round(_aic_value(fit); sigdigits = 7))
    else
        # A weighted fit has no log-likelihood (`aic(fit)` throws, see `_loglik`): print the
        # weighted objective it maximised instead of failing to display the fit.
        println(io, "  weighted objective = ", round(fit.loglik; sigdigits = 7),
                " (observation weights: logLik and AIC are undefined)")
    end
    print(io,   "  converged = ", fit.converged, " (", fit.iterations, " iterations)")
    _show_lv_trait_effects(io, fit)
end

# ---------------------------------------------------------------------------
# Negative-binomial post-fit methods (parallel to Poisson; counts with
# dispersion r — Var = μ + μ²/r — via the log link).
# ---------------------------------------------------------------------------

_loadings(fit::NBFit) = fit.Λ
_loglik(fit::NBFit)   = fit.loglik

function _nparams(fit::NBFit)
    p, K = size(fit.Λ)
    k = p + (p * K - div(K * (K - 1), 2)) + 1          # β + Λ + dispersion r
    _has_lv_predictor(fit) && (k += length(fit.alpha_lv))
    return k
end

"""
    getLV(fit::NBFit, Y; N=nothing, X_lv=nothing,
          component=:total, rotate=true, mask=nothing, offset=nothing) -> n×K matrix

Conditional latent-variable scores for a negative-binomial fit: the per-site
Laplace mode `ẑₛ` (computed at the fitted dispersion `r`). `rotate=true` applies
the canonical [`rotation`](@ref). For fits with `X_lv`, `component` chooses the
layer: `:mean` is `X_lv * alpha_lv`, `:innovation` the zero-mean Laplace mode,
`:total` their sum.

On a fit made with an `offset` the mode search uses it (η = β + offset + Λz): the
stored training offset (`fit.offset`) when `Y` has the training size, otherwise the
`offset` you pass (as at fit time: a p×n matrix, a scalar or a length-p vector).
New units from an offset fit without an `offset` are refused, as gllvmTMB refuses
`newdata` that lacks the offset variable.

`Y` may be any real matrix (an `Int`, `Float64` or `Float32` matrix of whole numbers gives the
same scores). A value at an observed cell that is not a finite whole number >= 0 is refused
with an `ArgumentError` naming the cell. [`predict`](@ref) and [`residuals`](@ref) take the
same `Y`.
"""
function getLV(fit::NBFit, Y::AbstractMatrix;
               N::Union{Nothing, AbstractMatrix} = nothing,
               X_lv::Union{Nothing, AbstractMatrix} = nothing,
               component::Symbol = :total,
               rotate::Bool = true, mask = nothing, offset = nothing)
    component in (:total, :innovation, :mean) ||
        throw(ArgumentError("component must be :total, :innovation, or :mean; got :$component"))
    Y, mask = _postfit_Y_mask(Y, mask, 0)
    _check_response_support(:count, Y, mask; caller = "getLV")
    _require_integer_responses(Y, "Laplace NB getLV")
    _require_int_range(Y, "Laplace NB getLV"; mask = mask)
    p, n = size(Y)
    O = _laplace_prediction_offset(fit.offset, Y, offset, mask, "getLV")
    Nm = N === nothing ? fill(1, p, n) : N
    K = size(fit.Λ, 2)
    fam = NegativeBinomial(fit.r, 0.5)
    Zmean = _lv_score_mean_for_fit(fit, Y, X_lv)
    if component === :mean
        return rotate ? Zmean * _svd_rotation(fit.Λ) : Zmean
    end
    lv_offset = _has_lv_predictor(fit) ? fit.Λ * Zmean' : nothing
    Z = Matrix{Float64}(undef, K, n)
    @inbounds for s in 1:n
        mi = mask === nothing ? nothing : view(mask, :, s)
        oi = _site_offset(O, lv_offset, s)
        Z[:, s] = _laplace_mode(fam, view(Y, :, s), view(Nm, :, s), fit.Λ,
                                fit.β, fit.link; mask = mi, offset = oi)
    end
    Zt = permutedims(Z)
    Zout = component === :innovation ? Zt : Zmean .+ Zt
    return rotate ? Zout * _svd_rotation(fit.Λ) : Zout
end

"""
    predict(fit::NBFit, Y; type=:response, N=nothing, X_lv=nothing,
            offset=nothing, modes=:refit, mask=nothing) -> p×n matrix

In-sample fitted values at the Laplace mode: `type=:link` returns `η = β + Λ ẑ`;
`type=:response` the inverse-link fitted means `linkinv(link, η) = exp(η)`.

On a fit made with an `offset`, `η` includes it: the stored training offset
(`fit.offset`) when `Y` has the training size, otherwise the `offset` you pass.
New units from an offset fit without an `offset` are refused (see [`getLV`](@ref)).
`modes = :training` keeps the training units' latent modes and swaps in the new `offset`
(`η = β + O_new + Λ ẑ_train`, gllvmTMB's `predict(newdata)` on the training units); `Y` must
be the training response. The default `modes = :refit` re-solves the modes (see the
`PoissonFit` method).

`mask` (a p×n Bool matrix, `true` = observed; default derived from `missing` cells of `Y`)
keeps unobserved cells out of the latent-mode search, as in [`getLV`](@ref). `Y` may hold
`missing`; those cells are read as unobserved. Fitted values are still returned at every cell.
"""
function predict(fit::NBFit, Y::AbstractMatrix;
                 type::Symbol = :response,
                 N::Union{Nothing, AbstractMatrix} = nothing,
                 X_lv::Union{Nothing, AbstractMatrix} = nothing, offset = nothing,
                 modes::Symbol = :refit, mask = nothing)
    type in (:link, :response) ||
        throw(ArgumentError("type must be :link or :response; got :$type"))
    Y, mask = _postfit_Y_mask(Y, mask, 0)
    O = _laplace_prediction_offset(fit.offset, Y, offset, mask, "predict")
    Omode = _prediction_mode_offset(fit, Y, O, modes)
    Z = getLV(fit, Y; N = N, X_lv = X_lv, component = :total, rotate = false, mask = mask, offset = Omode)
    η = fit.β .+ fit.Λ * Z'
    O === nothing || (η .+= O)
    type === :link && return η
    return linkinv.(Ref(fit.link), η)
end

"""
    residuals(fit::NBFit, Y; type=:dunnsmyth, X_lv=nothing,
              rng=Random.default_rng(), offset=nothing, mask=nothing) -> p×n matrix

Conditional residuals for a negative-binomial fit. `:dunnsmyth` returns Dunn–Smyth
randomized quantile residuals — `Φ⁻¹(u)`, `u` uniform on `[F(y−1), F(y)]` under
`NegativeBinomial(r, r/(r+μ))` — ≈ N(0,1) under a correct model (pass a fixed
`rng` to reproduce). `:pearson` returns `(Y − μ) / √(μ + μ²/r)`.

`mask` and `missing` cells of `Y` follow [`predict`](@ref); residuals at unobserved cells are `NaN`.
"""
function residuals(fit::NBFit, Y::AbstractMatrix;
                   type::Symbol = :dunnsmyth,
                   X_lv::Union{Nothing, AbstractMatrix} = nothing,
                   rng::AbstractRNG = Random.default_rng(), offset = nothing, mask = nothing)
    type in (:dunnsmyth, :pearson) ||
        throw(ArgumentError("type must be :dunnsmyth or :pearson; got :$type"))
    Y, mask = _postfit_Y_mask(Y, mask, 0)
    p, n = size(Y)
    r = fit.r
    μ = predict(fit, Y; type = :response, X_lv = X_lv, offset = offset, mask = mask)
    if type === :pearson
        return _nan_unobserved!((Y .- μ) ./ sqrt.(μ .+ μ .^ 2 ./ r), mask)
    end
    R = Matrix{Float64}(undef, p, n)
    @inbounds for s in 1:n, t in 1:p
        if mask !== nothing && !mask[t, s]
            R[t, s] = NaN
            continue
        end
        d = _NB2Mean(μ[t, s], r)
        R[t, s] = _ds_z_discrete(d, Y[t, s], rand(rng))
    end
    return R
end

function Base.show(io::IO, ::MIME"text/plain", fit::NBFit)
    p, K = size(fit.Λ)
    println(io, "Negative-binomial GLLVM fit")
    println(io, "  responses p = ", p, ", latent factors K = ", K,
            ", link = ", nameof(typeof(fit.link)), ", dispersion r = ", round(fit.r; sigdigits = 4))
    println(io, "  ", _ll_label(fit), " = ", round(fit.loglik; sigdigits = 7),
            ", ", _aic_label(fit), " = ", round(_aic_value(fit); sigdigits = 7))
    print(io,   "  converged = ", fit.converged, " (", fit.iterations, " iterations)")
    _show_lv_trait_effects(io, fit)
end

# ---------------------------------------------------------------------------
# NB1 (negative binomial type-1, linear variance Var = μ(1+φ)) post-fit methods —
# a mirror of NBFit with the mean-dependent size r = μ/φ, constant prob 1/(1+φ).
# ---------------------------------------------------------------------------

_loadings(fit::NB1Fit) = fit.Λ
_loglik(fit::NB1Fit)   = fit.loglik

function _nparams(fit::NB1Fit)
    p, K = size(fit.Λ)
    return p + (p * K - div(K * (K - 1), 2)) + 1       # β + Λ + dispersion φ
end

"""
    getLV(fit::NB1Fit, Y; N=nothing, rotate=true, mask=nothing, offset=nothing) -> n×K matrix

Conditional latent-variable scores for an NB1 fit: the per-site Laplace mode `ẑₛ`
(computed at the fitted dispersion `φ`). `rotate=true` applies the canonical
[`rotation`](@ref).

On a fit made with an `offset` the mode search uses it (η = β + offset + Λz): the
stored training offset (`fit.offset`) when `Y` has the training size, otherwise the
`offset` you pass (as at fit time: a p×n matrix, a scalar or a length-p vector).
New units from an offset fit without an `offset` are refused, as gllvmTMB refuses
`newdata` that lacks the offset variable.

`Y` may be any real matrix (an `Int`, `Float64` or `Float32` matrix of whole numbers gives the
same scores). A value at an observed cell that is not a finite whole number >= 0 is refused
with an `ArgumentError` naming the cell. [`predict`](@ref) and [`residuals`](@ref) take the
same `Y`.
"""
function getLV(fit::NB1Fit, Y::AbstractMatrix{<:Union{Missing, Real}};
               N::Union{Nothing, AbstractMatrix} = nothing,
               rotate::Bool = true, mask = nothing, offset = nothing)
    Y, mask = _postfit_Y_mask(Y, mask, 0)
    _check_response_support(:count, Y, mask; caller = "getLV")
    _require_int_range(Y, "Laplace NB1 getLV"; mask = mask)
    # The mode search converts every cell to Int before masking; unobserved cells must not be read.
    Y = _sanitize_unobserved(Y, mask, 0)
    p, n = size(Y)
    O = _laplace_prediction_offset(fit.offset, Y, offset, mask, "getLV")
    Nm = N === nothing ? fill(1, p, n) : N
    K = size(fit.Λ, 2)
    fam = NB1(fit.φ)
    Z = Matrix{Float64}(undef, K, n)
    @inbounds for s in 1:n
        mi = mask === nothing ? nothing : view(mask, :, s)
        oi = O === nothing ? nothing : view(O, :, s)
        Z[:, s] = _laplace_mode(fam, view(Y, :, s), view(Nm, :, s), fit.Λ,
                                fit.β, fit.link; mask = mi, offset = oi)
    end
    Zt = permutedims(Z)
    return rotate ? Zt * _svd_rotation(fit.Λ) : Zt
end

"""
    predict(fit::NB1Fit, Y; type=:response, N=nothing, offset=nothing, mask=nothing) -> p×n matrix

In-sample fitted values at the Laplace mode: `type=:link` returns `η = β + Λ ẑ`;
`type=:response` the inverse-link fitted means `linkinv(link, η)`.

On a fit made with an `offset`, `η` includes it: the stored training offset
(`fit.offset`) when `Y` has the training size, otherwise the `offset` you pass.
New units from an offset fit without an `offset` are refused (see [`getLV`](@ref)).
`modes = :training` keeps the training units' latent modes and swaps in the new `offset`
(`η = β + O_new + Λ ẑ_train`, gllvmTMB's `predict(newdata)` on the training units); `Y` must
be the training response. The default `modes = :refit` re-solves the modes (see the
`PoissonFit` method).

`mask` (a p×n Bool matrix, `true` = observed; default derived from `missing` cells of `Y`)
keeps unobserved cells out of the latent-mode search, as in [`getLV`](@ref). `Y` may hold
`missing`; those cells are read as unobserved. Fitted values are still returned at every cell.
"""
function predict(fit::NB1Fit, Y::AbstractMatrix{<:Union{Missing, Real}};
                 type::Symbol = :response,
                 N::Union{Nothing, AbstractMatrix} = nothing, offset = nothing,
                 modes::Symbol = :refit, mask = nothing)
    type in (:link, :response) ||
        throw(ArgumentError("type must be :link or :response; got :$type"))
    Y, mask = _postfit_Y_mask(Y, mask, 0)
    O = _laplace_prediction_offset(fit.offset, Y, offset, mask, "predict")
    Omode = _prediction_mode_offset(fit, Y, O, modes)
    Z = getLV(fit, Y; N = N, rotate = false, mask = mask, offset = Omode)
    η = fit.β .+ fit.Λ * Z'
    O === nothing || (η .+= O)
    type === :link && return η
    return linkinv.(Ref(fit.link), η)
end

"""
    residuals(fit::NB1Fit, Y; type=:dunnsmyth, rng=Random.default_rng(), mask=nothing) -> p×n matrix

Conditional residuals for an NB1 fit. `:dunnsmyth` returns Dunn–Smyth randomized
quantile residuals under `NegativeBinomial(μ/φ, 1/(1+φ))`; `:pearson` returns
`(Y − μ) / √(μ(1+φ))`. On a fit made with an `offset` the fitted mean includes it, by the same rule as
[`predict`](@ref).

`mask` and `missing` cells of `Y` follow [`predict`](@ref); residuals at unobserved cells are `NaN`.
"""
function residuals(fit::NB1Fit, Y::AbstractMatrix{<:Union{Missing, Real}};
                   type::Symbol = :dunnsmyth,
                   rng::AbstractRNG = Random.default_rng(), offset = nothing, mask = nothing)
    type in (:dunnsmyth, :pearson) ||
        throw(ArgumentError("type must be :dunnsmyth or :pearson; got :$type"))
    Y, mask = _postfit_Y_mask(Y, mask, 0)
    p, n = size(Y)
    φ = fit.φ
    μ = predict(fit, Y; type = :response, offset = offset, mask = mask)
    if type === :pearson
        return _nan_unobserved!((Y .- μ) ./ sqrt.(μ .* (1 + φ)), mask)
    end
    R = Matrix{Float64}(undef, p, n)
    @inbounds for s in 1:n, t in 1:p
        if mask !== nothing && !mask[t, s]
            R[t, s] = NaN
            continue
        end
        d = _NB2Mean(μ[t, s], μ[t, s] / φ)          # NB1 = NB2 of size μ/φ; φ = 0 is Poisson
        R[t, s] = _ds_z_discrete(d, Y[t, s], rand(rng))
    end
    return R
end

function Base.show(io::IO, ::MIME"text/plain", fit::NB1Fit)
    p, K = size(fit.Λ)
    println(io, "Negative-binomial type-1 (NB1) GLLVM fit")
    println(io, "  responses p = ", p, ", latent factors K = ", K,
            ", link = ", nameof(typeof(fit.link)), ", dispersion φ = ", round(fit.φ; sigdigits = 4))
    println(io, "  logLik = ", round(fit.loglik; sigdigits = 7),
            ", AIC = ", round(aic(fit); sigdigits = 7))
    print(io,   "  converged = ", fit.converged, " (", fit.iterations, " iterations)")
end

# ---------------------------------------------------------------------------
# GP-1 (generalized Poisson type-1, Var = μ(1+α μ)², signed dispersion α) post-fit
# methods — mirror the NB1 block; Dunn–Smyth uses the summed GP-1 CDF (_gp1_cdf).
# ---------------------------------------------------------------------------

_loadings(fit::GP1Fit) = fit.Λ
_loglik(fit::GP1Fit)   = fit.loglik

function _nparams(fit::GP1Fit)
    p, K = size(fit.Λ)
    return p + (p * K - div(K * (K - 1), 2)) + 1       # β + Λ + dispersion α
end

"""
    getLV(fit::GP1Fit, Y; N=nothing, rotate=true, mask=nothing, offset=nothing) -> n×K matrix

Conditional latent-variable scores for a GP-1 fit: the per-site Laplace mode `ẑₛ`
(computed at the fitted dispersion `α`). `rotate=true` applies the canonical
[`rotation`](@ref).

On a fit made with an `offset` the mode search uses it (η = β + offset + Λz): the
stored training offset (`fit.offset`) when `Y` has the training size, otherwise the
`offset` you pass (as at fit time: a p×n matrix, a scalar or a length-p vector).
New units from an offset fit without an `offset` are refused, as gllvmTMB refuses
`newdata` that lacks the offset variable.
"""
function getLV(fit::GP1Fit, Y::AbstractMatrix{<:Integer};
               N::Union{Nothing, AbstractMatrix} = nothing,
               rotate::Bool = true, mask = nothing, offset = nothing)
    p, n = size(Y)
    O = _laplace_prediction_offset(fit.offset, Y, offset, mask, "getLV")
    Nm = N === nothing ? fill(1, p, n) : N
    K = size(fit.Λ, 2)
    fam = GeneralizedPoisson1(fit.α)
    Z = Matrix{Float64}(undef, K, n)
    @inbounds for s in 1:n
        mi = mask === nothing ? nothing : view(mask, :, s)
        oi = O === nothing ? nothing : view(O, :, s)
        Z[:, s] = _laplace_mode(fam, view(Y, :, s), view(Nm, :, s), fit.Λ,
                                fit.β, fit.link; mask = mi, offset = oi)
    end
    Zt = permutedims(Z)
    return rotate ? Zt * _svd_rotation(fit.Λ) : Zt
end

"""
    predict(fit::GP1Fit, Y; type=:response, N=nothing, offset=nothing, mask=nothing) -> p×n matrix

In-sample fitted values at the Laplace mode: `type=:link` returns `η = β + Λ ẑ`;
`type=:response` the inverse-link fitted means `linkinv(link, η)`.

On a fit made with an `offset`, `η` includes it: the stored training offset
(`fit.offset`) when `Y` has the training size, otherwise the `offset` you pass.
New units from an offset fit without an `offset` are refused (see [`getLV`](@ref)).
`modes = :training` keeps the training units' latent modes and swaps in the new `offset`
(`η = β + O_new + Λ ẑ_train`, gllvmTMB's `predict(newdata)` on the training units); `Y` must
be the training response. The default `modes = :refit` re-solves the modes (see the
`PoissonFit` method).

`mask` (a p×n Bool matrix, `true` = observed; default derived from `missing` cells of `Y`)
keeps unobserved cells out of the latent-mode search, as in [`getLV`](@ref). `Y` may hold
`missing`; those cells are read as unobserved. Fitted values are still returned at every cell.
"""
function predict(fit::GP1Fit, Y::AbstractMatrix{<:Union{Missing, Integer}};
                 type::Symbol = :response,
                 N::Union{Nothing, AbstractMatrix} = nothing, offset = nothing,
                 modes::Symbol = :refit, mask = nothing)
    type in (:link, :response) ||
        throw(ArgumentError("type must be :link or :response; got :$type"))
    Y, mask = _postfit_Y_mask(Y, mask, 0)
    O = _laplace_prediction_offset(fit.offset, Y, offset, mask, "predict")
    Omode = _prediction_mode_offset(fit, Y, O, modes)
    Z = getLV(fit, Y; N = N, rotate = false, mask = mask, offset = Omode)
    η = fit.β .+ fit.Λ * Z'
    O === nothing || (η .+= O)
    type === :link && return η
    return linkinv.(Ref(fit.link), η)
end

"""
    residuals(fit::GP1Fit, Y; type=:dunnsmyth, rng=Random.default_rng(), mask=nothing) -> p×n matrix

Conditional residuals for a GP-1 fit. `:dunnsmyth` returns Dunn–Smyth randomized
quantile residuals under the fitted GP-1 pmf (CDF summed from the family log-pmf);
`:pearson` returns `(Y − μ) / √(μ(1+α μ)²)`. On a fit made with an `offset` the fitted mean includes it, by the same rule as
[`predict`](@ref).

`mask` and `missing` cells of `Y` follow [`predict`](@ref); residuals at unobserved cells are `NaN`.
"""
function residuals(fit::GP1Fit, Y::AbstractMatrix{<:Union{Missing, Integer}};
                   type::Symbol = :dunnsmyth,
                   rng::AbstractRNG = Random.default_rng(), offset = nothing, mask = nothing)
    type in (:dunnsmyth, :pearson) ||
        throw(ArgumentError("type must be :dunnsmyth or :pearson; got :$type"))
    Y, mask = _postfit_Y_mask(Y, mask, 0)
    p, n = size(Y)
    fam = GeneralizedPoisson1(fit.α)
    μ = predict(fit, Y; type = :response, offset = offset, mask = mask)
    if type === :pearson
        return _nan_unobserved!((Y .- μ) ./ sqrt.(μ .* (1 .+ fit.α .* μ) .^ 2), mask)
    end
    R = Matrix{Float64}(undef, p, n)
    @inbounds for s in 1:n, t in 1:p
        if mask !== nothing && !mask[t, s]
            R[t, s] = NaN
            continue
        end
        Flo = _gp1_cdf(fam, μ[t, s], Y[t, s] - 1)
        Fhi = _gp1_cdf(fam, μ[t, s], Y[t, s])
        # GP-1 has no upper-tail CDF: 1 - F cannot resolve a tail below about 1e-12, where
        # the log-pmf stands in for the log tail (see `_ds_z`).
        clo = 1 - Flo; chi = 1 - Fhi
        clo < 1e-12 && (clo = 0.0)
        chi < 1e-12 && (chi = 0.0)
        R[t, s] = _ds_z(Flo, Fhi, clo, chi, rand(rng);
                        lmass = _glm_logpdf(fam, μ[t, s], 1, Y[t, s]))
    end
    return R
end

function Base.show(io::IO, ::MIME"text/plain", fit::GP1Fit)
    p, K = size(fit.Λ)
    println(io, "Generalized-Poisson type-1 (GP-1) GLLVM fit")
    println(io, "  responses p = ", p, ", latent factors K = ", K,
            ", link = ", nameof(typeof(fit.link)), ", dispersion α = ", round(fit.α; sigdigits = 4))
    println(io, "  logLik = ", round(fit.loglik; sigdigits = 7),
            ", AIC = ", round(aic(fit); sigdigits = 7))
    print(io,   "  converged = ", fit.converged, " (", fit.iterations, " iterations)")
end

# ---------------------------------------------------------------------------
# Beta post-fit methods (proportions in (0,1); mean μ = logistic(η), precision
# φ — Var = μ(1−μ)/(1+φ) — via the logit link). Responses are continuous, so the
# Dunn–Smyth residual reduces to the (deterministic) PIT, as in the Gaussian case.
# ---------------------------------------------------------------------------

_loadings(fit::BetaFit) = fit.Λ
_loglik(fit::BetaFit)   = fit.loglik

function _nparams(fit::BetaFit)
    p, K = size(fit.Λ)
    k = p + (p * K - div(K * (K - 1), 2)) + 1          # β + Λ + precision φ
    _has_lv_predictor(fit) && (k += length(fit.alpha_lv))
    return k
end

"""
    getLV(fit::BetaFit, Y; rotate=true) -> n×K matrix

Conditional latent-variable scores for a Beta fit: the per-site Laplace mode `ẑₛ`
(computed at the fitted precision `φ`). `Y` is the p×n matrix of proportions in
(0,1); `rotate=true` applies the canonical [`rotation`](@ref).

On a fit made with an `offset` the mode search uses it (η = β + offset + Λz): the
stored training offset (`fit.offset`) when `Y` has the training size, otherwise the
`offset` you pass (as at fit time: a p×n matrix, a scalar or a length-p vector).
New units from an offset fit without an `offset` are refused, as gllvmTMB refuses
`newdata` that lacks the offset variable.
"""
function getLV(fit::BetaFit, Y::AbstractMatrix{<:Real};
               X_lv::Union{Nothing, AbstractMatrix} = nothing,
               component::Symbol = :total,
               rotate::Bool = true, mask = nothing, offset = nothing)
    component in (:total, :innovation, :mean) ||
        throw(ArgumentError("component must be :total, :innovation, or :mean; got :$component"))
    p, n = size(Y)
    O = _laplace_prediction_offset(fit.offset, Y, offset, mask, "getLV")
    K = size(fit.Λ, 2)
    fam = Beta(fit.φ, 1.0)
    ones_p = ones(Int, p)
    Zmean = _lv_score_mean_for_fit(fit, Y, X_lv)
    if component === :mean
        return rotate ? Zmean * _svd_rotation(fit.Λ) : Zmean
    end
    lv_offset = _has_lv_predictor(fit) ? fit.Λ * Zmean' : nothing
    Z = Matrix{Float64}(undef, K, n)
    @inbounds for s in 1:n
        mi = mask === nothing ? nothing : view(mask, :, s)
        oi = _site_offset(O, lv_offset, s)
        Z[:, s] = _laplace_mode(fam, view(Y, :, s), ones_p, fit.Λ, fit.β, fit.link;
                                mask = mi, offset = oi)
    end
    Zt = permutedims(Z)
    Zout = component === :innovation ? Zt : Zmean .+ Zt
    return rotate ? Zout * _svd_rotation(fit.Λ) : Zout
end

"""
    predict(fit::BetaFit, Y; type=:response, mask=nothing) -> p×n matrix

In-sample fitted values at the Laplace mode: `type=:link` returns `η = β + Λ ẑ`;
`type=:response` the inverse-link fitted means `linkinv(link, η) = logistic(η)`
(proportions in (0,1)).

On a fit made with an `offset`, `η` includes it: the stored training offset
(`fit.offset`) when `Y` has the training size, otherwise the `offset` you pass.
New units from an offset fit without an `offset` are refused (see [`getLV`](@ref)).
`modes = :training` keeps the training units' latent modes and swaps in the new `offset`
(`η = β + O_new + Λ ẑ_train`, gllvmTMB's `predict(newdata)` on the training units); `Y` must
be the training response. The default `modes = :refit` re-solves the modes (see the
`PoissonFit` method).

`mask` (a p×n Bool matrix, `true` = observed; default derived from `missing` cells of `Y`)
keeps unobserved cells out of the latent-mode search, as in [`getLV`](@ref). `Y` may hold
`missing`; those cells are read as unobserved. Fitted values are still returned at every cell.
"""
function predict(fit::BetaFit, Y::AbstractMatrix{<:Union{Missing, Real}}; type::Symbol = :response,
                 X_lv::Union{Nothing, AbstractMatrix} = nothing, offset = nothing,
                 modes::Symbol = :refit, mask = nothing)
    type in (:link, :response) ||
        throw(ArgumentError("type must be :link or :response; got :$type"))
    Y, mask = _postfit_Y_mask(Y, mask, 0.5)
    O = _laplace_prediction_offset(fit.offset, Y, offset, mask, "predict")
    Omode = _prediction_mode_offset(fit, Y, O, modes)
    Z = getLV(fit, Y; X_lv = X_lv, component = :total, rotate = false, mask = mask, offset = Omode)
    η = fit.β .+ fit.Λ * Z'
    O === nothing || (η .+= O)
    type === :link && return η
    return linkinv.(Ref(fit.link), η)
end

"""
    residuals(fit::BetaFit, Y; type=:dunnsmyth, mask=nothing) -> p×n matrix

Conditional residuals for a Beta fit. The Beta CDF is continuous, so the
`:dunnsmyth` randomized quantile residual reduces to the deterministic PIT
`Φ⁻¹(F(y))` under `Beta(μφ, (1−μ)φ)` — ≈ N(0,1) under a correct model — exactly as
in the Gaussian case. `:pearson` returns `(Y − μ) / √(μ(1−μ)/(1+φ))`.
On a fit made with an `offset` the fitted mean includes it, by the same rule as
[`predict`](@ref).

`mask` and `missing` cells of `Y` follow [`predict`](@ref); residuals at unobserved cells are `NaN`.
"""
function residuals(fit::BetaFit, Y::AbstractMatrix{<:Union{Missing, Real}}; type::Symbol = :dunnsmyth,
                   X_lv::Union{Nothing, AbstractMatrix} = nothing, offset = nothing, mask = nothing)
    type in (:dunnsmyth, :pearson) ||
        throw(ArgumentError("type must be :dunnsmyth or :pearson; got :$type"))
    Y, mask = _postfit_Y_mask(Y, mask, 0.5)
    p, n = size(Y)
    φ = fit.φ
    μ = predict(fit, Y; type = :response, X_lv = X_lv, offset = offset, mask = mask)
    if type === :pearson
        return _nan_unobserved!((Y .- μ) ./ sqrt.(μ .* (1 .- μ) ./ (1 + φ)), mask)
    end
    R = Matrix{Float64}(undef, p, n)
    @inbounds for s in 1:n, t in 1:p
        if mask !== nothing && !mask[t, s]
            R[t, s] = NaN
            continue
        end
        d = Beta(μ[t, s] * φ, (1 - μ[t, s]) * φ)
        R[t, s] = _ds_z_continuous(d, clamp(float(Y[t, s]), 1e-12, 1 - 1e-12))
    end
    return R
end

function Base.show(io::IO, ::MIME"text/plain", fit::BetaFit)
    p, K = size(fit.Λ)
    println(io, "Beta GLLVM fit")
    println(io, "  responses p = ", p, ", latent factors K = ", K,
            ", link = ", nameof(typeof(fit.link)), ", precision φ = ", round(fit.φ; sigdigits = 4))
    println(io, "  ", _ll_label(fit), " = ", round(fit.loglik; sigdigits = 7),
            ", ", _aic_label(fit), " = ", round(_aic_value(fit); sigdigits = 7))
    print(io,   "  converged = ", fit.converged, " (", fit.iterations, " iterations)")
    _show_lv_trait_effects(io, fit)
end

# ---------------------------------------------------------------------------
# Multinomial post-fit methods (unordered categorical; FE softmax, η₁≡0, no LV).
# ---------------------------------------------------------------------------

_loglik(fit::MultinomialFit) = fit.loglik

function _multinomial_category_probs(β::AbstractVector, γ::AbstractMatrix, x::AbstractVector)
    η = multinomial_eta(β, γ, x)
    # Subtract the maximum, then divide by the sum. `exp(η - logsumexp(η))`
    # drops the log-sum once it is smaller than eps(max(η)), so tied logits
    # such as `[0, 1e16, 1e16]` each come back as 1.
    m = η[1]
    @inbounds for k in 2:length(η)
        η[k] > m && (m = η[k])
    end
    probs = Vector{Float64}(undef, length(η))
    s = 0.0
    @inbounds for k in eachindex(η)
        wk = exp(Float64(η[k] - m))
        probs[k] = wk
        s += wk
    end
    @inbounds for k in eachindex(probs)
        probs[k] /= s
    end
    return probs
end

function _multinomial_postfit_X(fit::MultinomialFit, n::Integer,
        X::Union{Nothing, AbstractMatrix{<:Real}}, who::AbstractString)
    p = size(fit.γ, 2)
    if p == 0
        X !== nothing && throw(ArgumentError(
            "$who: MultinomialFit was fit without covariates; omit X"))
        return nothing
    end
    X === nothing && throw(ArgumentError(
        "$who on a covariate MultinomialFit needs the design `X` " *
        "(the same n×p matrix passed to fit_multinomial_gllvm): $who(fit, Y; X=X)"))
    size(X) == (n, p) || throw(DimensionMismatch(
        "$who: multinomial X must be n×p = ($n, $p); got $(size(X))"))
    # `predict` / `residuals` index `X[i, j]` on `1:n`. `size` also matches an
    # axis `0:n-1`, and `@inbounds` then skips the first row and reads past the last.
    Base.require_one_based_indexing(X)
    return X
end

"""
    predict(fit::MultinomialFit, Y; type=:class, X=nothing) -> 1×n, K×n, or 1×n×K

In-sample predictions from the fitted FE softmax. `Y` is a `1×n` integer row,
length-`n` vector, or `K×n` one-hot matrix (v1, one trait). `type=:link` returns
the linear predictors `η` (`K×n`, with `η₁≡0` in each column); `type=:prob`
category probabilities (`1×n×K`); `type=:class` / `:response` the modal category
(`1×n` integers). Covariate fits need the training `X` (`n×p`, no intercept column).
"""
function predict(fit::MultinomialFit, Y::AbstractVecOrMat;
                 type::Symbol = :class,
                 X::Union{Nothing, AbstractMatrix{<:Real}} = nothing)
    type in (:link, :prob, :class, :response) ||
        throw(ArgumentError("type must be :link, :prob, :class, or :response; got :$type"))
    y, K = _multinomial_response(Y; n_categories = fit.n_categories)
    K == fit.n_categories || throw(DimensionMismatch(
        "predict: Y implies K=$K but fit has n_categories=$(fit.n_categories)"))
    n = length(y)
    Xmat = _multinomial_postfit_X(fit, n, X, "predict")
    p_cov = size(fit.γ, 2)
    xbuf = p_cov == 0 ? Float64[] : Vector{Float64}(undef, p_cov)
    if type === :link
        ηmat = Matrix{Float64}(undef, K, n)
        @inbounds for i in 1:n
            if p_cov == 0
                η = multinomial_eta(fit.β, fit.γ, xbuf)
            else
                for j in 1:p_cov
                    xbuf[j] = Xmat[i, j]
                end
                η = multinomial_eta(fit.β, fit.γ, xbuf)
            end
            ηmat[:, i] .= η
        end
        return ηmat
    end
    if type === :prob
        P = Array{Float64, 3}(undef, 1, n, K)
        @inbounds for i in 1:n
            if p_cov == 0
                probs = _multinomial_category_probs(fit.β, fit.γ, xbuf)
            else
                for j in 1:p_cov
                    xbuf[j] = Xmat[i, j]
                end
                probs = _multinomial_category_probs(fit.β, fit.γ, xbuf)
            end
            for k in 1:K
                P[1, i, k] = probs[k]
            end
        end
        return P
    end
    M = Matrix{Int}(undef, 1, n)
    @inbounds for i in 1:n
        if p_cov == 0
            probs = _multinomial_category_probs(fit.β, fit.γ, xbuf)
        else
            for j in 1:p_cov
                xbuf[j] = Xmat[i, j]
            end
            probs = _multinomial_category_probs(fit.β, fit.γ, xbuf)
        end
        M[1, i] = argmax(probs)
    end
    return M
end

"""
    residuals(fit::MultinomialFit, Y; type=:dunnsmyth, X=nothing, rng=...) -> 1×n matrix

Dunn–Smyth randomized quantile residuals under the fitted FE softmax: `u` uniform
on `[P(Y < y), P(Y ≤ y)]` for the observed category `y`. Only `:dunnsmyth` is
supported. Covariate fits need the training `X`.
"""
function residuals(fit::MultinomialFit, Y::AbstractVecOrMat;
                   type::Symbol = :dunnsmyth,
                   X::Union{Nothing, AbstractMatrix{<:Real}} = nothing,
                   rng::AbstractRNG = Random.default_rng())
    type === :dunnsmyth ||
        throw(ArgumentError("multinomial residuals support type=:dunnsmyth only; got :$type"))
    y, K = _multinomial_response(Y; n_categories = fit.n_categories)
    K == fit.n_categories || throw(DimensionMismatch(
        "residuals: Y implies K=$K but fit has n_categories=$(fit.n_categories)"))
    n = length(y)
    Xmat = _multinomial_postfit_X(fit, n, X, "residuals")
    p_cov = size(fit.γ, 2)
    xbuf = p_cov == 0 ? Float64[] : Vector{Float64}(undef, p_cov)
    R = Matrix{Float64}(undef, 1, n)
    @inbounds for i in 1:n
        if p_cov == 0
            probs = _multinomial_category_probs(fit.β, fit.γ, xbuf)
        else
            for j in 1:p_cov
                xbuf[j] = Xmat[i, j]
            end
            probs = _multinomial_category_probs(fit.β, fit.γ, xbuf)
        end
        c = y[i]
        Flo = c <= 1 ? 0.0 : sum(probs[1:(c - 1)])
        Fhi = sum(probs[1:c])
        # Sum the upper tail. `1 - CDF` erases a category mass below eps(1)
        # (for example `exp(-40)` beside a probability of 1), so both survival
        # bounds become 0 and the randomization interval collapses.
        clo = sum(probs[c:end])
        chi = sum(probs[(c + 1):end])
        R[1, i] = _ds_z(Flo, Fhi, clo, chi, rand(rng))
    end
    return R
end

"""
    getLV(fit::MultinomialFit, Y; rotate=true) -> n×0 matrix

Site latent scores for a multinomial fit. v1 is fixed-effects softmax with no
latent variables (`K = 0`), so this returns an `n×0` `Matrix{Float64}`: one row
per site and no score columns. `Y` uses the same encoding as [`predict`](@ref)
(`1×n` integer categories, length-`n` vector, or `K×n` one-hot). `rotate` is
accepted for signature symmetry with the Laplace families and is ignored,
because there are no loadings to rotate. Covariate fits do not need `X`: the
empty score matrix does not depend on the linear predictor.
"""
function getLV(fit::MultinomialFit, Y::AbstractVecOrMat; rotate::Bool = true)
    y, K = _multinomial_response(Y; n_categories = fit.n_categories)
    K == fit.n_categories || throw(DimensionMismatch(
        "getLV: Y implies K=$K but fit has n_categories=$(fit.n_categories)"))
    return zeros(Float64, length(y), 0)
end

# ---------------------------------------------------------------------------
# Ordinal post-fit methods (ordered categories 1:C; cumulative logit, common
# ordered cutpoints τ; latent η = (Λz)_t, no intercept). The "fitted value" is
# the modal category; residuals are Dunn–Smyth randomized quantile (discrete CDF).
# ---------------------------------------------------------------------------

_loadings(fit::OrdinalFit) = fit.Λ
_loglik(fit::OrdinalFit)   = fit.loglik
_loadings(fit::OrdinalPerTraitFit) = fit.Λ
_loglik(fit::OrdinalPerTraitFit)   = fit.loglik
_loadings(fit::OrdinalPerTraitCovFit) = fit.Λ
_loglik(fit::OrdinalPerTraitCovFit)   = fit.loglik

function _nparams(fit::OrdinalFit)
    p, K = size(fit.Λ)
    k = (p * K - div(K * (K - 1), 2)) + (fit.C - 1)   # Λ + cutpoints, no β
    _has_lv_predictor(fit) && (k += length(fit.alpha_lv))
    return k
end
function _nparams(fit::OrdinalPerTraitFit)
    p, K = size(fit.Λ)
    return p + (p * K - div(K * (K - 1), 2)) + sum(fit.C .- 2)
end
function _nparams(fit::OrdinalPerTraitCovFit)
    p, K = size(fit.Λ)
    return p + count(!, fit.γ_fixed) + (p * K - div(K * (K - 1), 2)) + sum(fit.C .- 2)
end

# A Y whose row count differs from the fit's trait count used to reach an `@inbounds`
# per-site mode search and read past the end of the column (garbage indices, then a
# BoundsError with a meaningless index). Refuse it up front, as a DimensionMismatch.
function _check_trait_rows(fit, Y::AbstractMatrix, who::AbstractString)
    size(Y, 1) == size(fit.Λ, 1) || throw(DimensionMismatch(
        "$who: Y has $(size(Y, 1)) rows but the fit has $(size(fit.Λ, 1)) traits"))
    return nothing
end

# The post-fit loops below read `mask`, `N` and `X` under `@inbounds`: a small array was read
# past its end and a large one was used in part, so check the shapes first (#1219).
function _check_postfit_yn(p::Int, n::Int; mask = nothing, N = nothing,
                           X = nothing, caller::AbstractString)
    mask !== nothing && size(mask) != (p, n) && throw(DimensionMismatch(
        "$caller: mask is $(size(mask)); Y is $(p)×$n"))
    N !== nothing && size(N) != (p, n) && throw(DimensionMismatch(
        "$caller: N is $(size(N)); Y is $(p)×$n"))
    if X !== nothing
        (size(X, 1) == p && size(X, 2) == n) || throw(DimensionMismatch(
            "$caller: X is $(size(X)); Y is $(p)×$n"))
    end
    return nothing
end

"""
    getLV(fit::OrdinalFit, Y; X_lv=nothing, component=:total, rotate=true, mask=nothing) -> n×K matrix

Conditional latent-variable scores for an ordinal fit: the per-site Laplace mode
`ẑₛ` (at the fitted cutpoints). `Y` is the p×n matrix of ordinal responses (`1:C`);
`rotate=true` applies the canonical [`rotation`](@ref).
"""
function getLV(fit::OrdinalFit, Y::AbstractMatrix;
               X_lv::Union{Nothing, AbstractMatrix} = nothing,
               component::Symbol = :total,
               rotate::Bool = true, mask = nothing)
    Y, mask = _ordinal_prepare_postfit_y(Y, mask, "getLV")
    component in (:total, :innovation, :mean) ||
        throw(ArgumentError("component must be :total, :innovation, or :mean; got :$component"))
    _check_trait_rows(fit, Y, "getLV")
    p, n = size(Y)
    K = size(fit.Λ, 2)
    Zmean = _lv_score_mean_for_fit(fit, Y, X_lv)
    if component === :mean
        return rotate ? Zmean * _svd_rotation(fit.Λ) : Zmean
    end
    lv_offset = _has_lv_predictor(fit) ? fit.Λ * Zmean' : nothing
    Z = Matrix{Float64}(undef, K, n)
    @inbounds for s in 1:n
        mi = mask === nothing ? nothing : view(mask, :, s)
        oi = lv_offset === nothing ? nothing : view(lv_offset, :, s)
        Z[:, s] = _ordinal_laplace_mode(view(Y, :, s), fit.Λ, fit.τ, fit.link;
                                        mask = mi, offset = oi)
    end
    Zt = permutedims(Z)
    Zout = component === :innovation ? Zt : Zmean .+ Zt
    return rotate ? Zout * _svd_rotation(fit.Λ) : Zout
end
function getLV(fit::OrdinalPerTraitFit, Y::AbstractMatrix;
               rotate::Bool = true, mask = nothing)
    Y, mask = _ordinal_prepare_postfit_y(Y, mask, "getLV")
    _check_trait_rows(fit, Y, "getLV")
    p, n = size(Y)
    K = size(fit.Λ, 2)
    Z = Matrix{Float64}(undef, K, n)
    @inbounds for s in 1:n
        mi = mask === nothing ? nothing : view(mask, :, s)
        Z[:, s] = _ordinal_laplace_mode_pertrait(view(Y, :, s), fit.Λ, fit.β,
                                                 fit.τ, fit.C, fit.link; mask = mi)
    end
    Zt = permutedims(Z)
    return rotate ? Zt * _svd_rotation(fit.Λ) : Zt
end

"""
    getLV(fit::OrdinalPerTraitCovFit, Y, X; rotate=true, mask=nothing) -> n×K matrix

Conditional latent scores at `η = β + Xγ + Λz` with per-trait ordinal cutpoints.
"""
function getLV(fit::OrdinalPerTraitCovFit, Y::AbstractMatrix,
               X::AbstractArray{<:Real, 3};
               rotate::Bool = true, mask = nothing)
    Y, mask = _ordinal_prepare_postfit_y(Y, mask, "getLV")
    _check_trait_rows(fit, Y, "getLV")
    p, n = size(Y)
    _check_postfit_yn(p, n; X = X, caller = "getLV")
    K = size(fit.Λ, 2)
    O = _build_offset(X, fit.γ)
    Z = Matrix{Float64}(undef, K, n)
    @inbounds for s in 1:n
        mi = mask === nothing ? nothing : view(mask, :, s)
        oi = view(O, :, s)
        Z[:, s] = _ordinal_laplace_mode_pertrait(view(Y, :, s), fit.Λ, fit.β,
                                                 fit.τ, fit.C, fit.link;
                                                 mask = mi, offset = oi)
    end
    Zt = permutedims(Z)
    return rotate ? Zt * _svd_rotation(fit.Λ) : Zt
end

"""
    predict(fit::OrdinalFit, Y; X_lv=nothing, type=:class, mask=nothing) -> matrix or p×n×C array

In-sample predictions at the Laplace mode `ẑ` (η = Λẑ). `type=:link` returns the
linear predictor `η` (p×n); `type=:prob` the category probabilities (p×n×C array,
summing to 1 over the last axis); `type=:class` / `:response` the modal category
(p×n integer matrix).
"""
function predict(fit::OrdinalFit, Y::AbstractMatrix;
                 X_lv::Union{Nothing, AbstractMatrix} = nothing,
                 type::Symbol = :class, mask = nothing)
    Y, mask = _ordinal_prepare_postfit_y(Y, mask, "predict")
    type in (:link, :prob, :class, :response) ||
        throw(ArgumentError("type must be :link, :prob, :class, or :response; got :$type"))
    p, n = size(Y); C = fit.C
    Z = getLV(fit, Y; X_lv = X_lv, rotate = false, mask = mask)
    η = fit.Λ * Z'                                   # p×n
    type === :link && return η
    if type === :prob
        P = Array{Float64, 3}(undef, p, n, C)
        @inbounds for s in 1:n, t in 1:p, c in 1:C
            P[t, s, c] = _ord_prob(c, η[t, s], fit.τ, fit.link)
        end
        return P
    end
    M = Matrix{Int}(undef, p, n)                     # modal category
    @inbounds for s in 1:n, t in 1:p
        best = 1; bestp = -1.0
        for c in 1:C
            pc = _ord_prob(c, η[t, s], fit.τ, fit.link)
            pc > bestp && (bestp = pc; best = c)
        end
        M[t, s] = best
    end
    return M
end
function predict(fit::OrdinalPerTraitFit, Y::AbstractMatrix;
                 type::Symbol = :class, mask = nothing)
    Y, mask = _ordinal_prepare_postfit_y(Y, mask, "predict")
    type in (:link, :prob, :class, :response) ||
        throw(ArgumentError("type must be :link, :prob, :class, or :response; got :$type"))
    p, n = size(Y)
    Cmax = maximum(fit.C)
    Z = getLV(fit, Y; rotate = false, mask = mask)
    η = fit.β .+ fit.Λ * Z'
    type === :link && return η
    if type === :prob
        P = zeros(Float64, p, n, Cmax)
        @inbounds for s in 1:n, t in 1:p
            τt = _trait_cutpoints(fit.τ, fit.C, t)
            for c in 1:fit.C[t]
                P[t, s, c] = _ord_prob(c, η[t, s], τt, fit.link)
            end
        end
        return P
    end
    M = Matrix{Int}(undef, p, n)
    @inbounds for s in 1:n, t in 1:p
        τt = _trait_cutpoints(fit.τ, fit.C, t)
        best = 1
        bestp = -1.0
        for c in 1:fit.C[t]
            pc = _ord_prob(c, η[t, s], τt, fit.link)
            pc > bestp && (bestp = pc; best = c)
        end
        M[t, s] = best
    end
    return M
end

"""
    residuals(fit::OrdinalFit, Y; X_lv=nothing, type=:dunnsmyth, rng=Random.default_rng(),
              mask=nothing) -> p×n matrix

Dunn–Smyth randomized quantile residuals for an ordinal fit — `Φ⁻¹(u)`, `u` uniform
on `[P(Y≤c−1), P(Y≤c)]` under the fitted cumulative-logit model at the Laplace mode
— ≈ N(0,1) under a correct model (pass a fixed `rng` to reproduce). Only
`:dunnsmyth` is defined for ordered categories. For a fit made with `X_lv`, pass
the same `X_lv` (n×q); it is forwarded to [`getLV`](@ref), so the linear predictor
includes the latent-mean term exactly as `predict(fit, Y; X_lv)` does. Without it
such a fit throws an `ArgumentError`. A `missing` or masked-out cell (`mask` false)
is `NaN` and consumes no random draw.
"""
function residuals(fit::OrdinalFit, Y::AbstractMatrix;
                   X_lv::Union{Nothing, AbstractMatrix} = nothing,
                   type::Symbol = :dunnsmyth, rng::AbstractRNG = Random.default_rng(),
                   mask = nothing)
    Y, mask = _ordinal_prepare_postfit_y(Y, mask, "residuals")
    type === :dunnsmyth ||
        throw(ArgumentError("ordinal residuals support type=:dunnsmyth only; got :$type"))
    p, n = size(Y); C = fit.C
    Z = getLV(fit, Y; X_lv = X_lv, rotate = false, mask = mask)
    η = fit.Λ * Z'
    R = Matrix{Float64}(undef, p, n)
    @inbounds for s in 1:n, t in 1:p
        if !(mask === nothing || mask[t, s])     # unobserved: NaN, no draw
            R[t, s] = NaN
            continue
        end
        c = Int(Y[t, s])
        Fhi = c >= C ? 1.0 : _ord_F(fit.τ[c] - η[t, s], fit.link)
        Flo = c <= 1 ? 0.0 : _ord_F(fit.τ[c - 1] - η[t, s], fit.link)
        # 1 - F(x) = F(-x) for the logit and probit links, so the upper tail is exact.
        chi = c >= C ? 0.0 : _ord_F(η[t, s] - fit.τ[c], fit.link)
        clo = c <= 1 ? 1.0 : _ord_F(η[t, s] - fit.τ[c - 1], fit.link)
        R[t, s] = _ds_z(Flo, Fhi, clo, chi, rand(rng))
    end
    return R
end
function residuals(fit::OrdinalPerTraitFit, Y::AbstractMatrix;
                   type::Symbol = :dunnsmyth, rng::AbstractRNG = Random.default_rng(),
                   mask = nothing)
    Y, mask = _ordinal_prepare_postfit_y(Y, mask, "residuals")
    type === :dunnsmyth ||
        throw(ArgumentError("ordinal residuals support type=:dunnsmyth only; got :$type"))
    p, n = size(Y)
    Z = getLV(fit, Y; rotate = false, mask = mask)
    η = fit.β .+ fit.Λ * Z'
    R = Matrix{Float64}(undef, p, n)
    @inbounds for s in 1:n, t in 1:p
        if !(mask === nothing || mask[t, s])     # unobserved: NaN, no draw
            R[t, s] = NaN
            continue
        end
        τt = _trait_cutpoints(fit.τ, fit.C, t)
        c = Int(Y[t, s])
        Fhi = c >= fit.C[t] ? 1.0 : _ord_F(τt[c] - η[t, s], fit.link)
        Flo = c <= 1 ? 0.0 : _ord_F(τt[c - 1] - η[t, s], fit.link)
        chi = c >= fit.C[t] ? 0.0 : _ord_F(η[t, s] - τt[c], fit.link)
        clo = c <= 1 ? 1.0 : _ord_F(η[t, s] - τt[c - 1], fit.link)
        R[t, s] = _ds_z(Flo, Fhi, clo, chi, rand(rng))
    end
    return R
end

function Base.show(io::IO, ::MIME"text/plain", fit::OrdinalFit)
    p, K = size(fit.Λ)
    println(io, "Ordinal GLLVM fit (cumulative logit)")
    println(io, "  responses p = ", p, ", latent factors K = ", K, ", categories C = ", fit.C)
    println(io, "  logLik = ", round(fit.loglik; sigdigits = 7),
            ", AIC = ", round(aic(fit); sigdigits = 7))
    print(io,   "  converged = ", fit.converged, " (", fit.iterations, " iterations)")
    _show_lv_trait_effects(io, fit)
end
function Base.show(io::IO, ::MIME"text/plain", fit::OrdinalPerTraitFit)
    p, K = size(fit.Λ)
    println(io, "Ordinal GLLVM fit (per-trait cutpoints)")
    println(io, "  responses p = ", p, ", latent factors K = ", K,
            ", categories C = ", fit.C)
    println(io, "  logLik = ", round(fit.loglik; sigdigits = 7),
            ", AIC = ", round(aic(fit); sigdigits = 7))
    print(io,   "  converged = ", fit.converged, " (", fit.iterations, " iterations)")
end

# ---------------------------------------------------------------------------
# Gamma post-fit methods (positive continuous; mean μ = exp(η), shape α —
# Var = μ²/α — via the log link). Responses are continuous, so the Dunn–Smyth
# residual reduces to the deterministic PIT, as in the Gaussian and Beta cases.
# ---------------------------------------------------------------------------

_loadings(fit::GammaFit) = fit.Λ
_loglik(fit::GammaFit)   = fit.loglik

function _nparams(fit::GammaFit)
    p, K = size(fit.Λ)
    k = p + (p * K - div(K * (K - 1), 2)) + 1          # β + Λ + shape α
    _has_lv_predictor(fit) && (k += length(fit.alpha_lv))
    return k
end

"""
    getLV(fit::GammaFit, Y; X_lv=nothing, component=:total, rotate=true, mask=nothing, offset=nothing) -> n×K matrix

Conditional latent-variable scores for a Gamma fit: the per-site Laplace mode `ẑₛ`
(computed at the fitted shape `α`). `Y` is the p×n matrix of positive reals;
`rotate=true` applies the canonical [`rotation`](@ref).
`mask` marks the observed cells; a `missing` cell of `Y` is left out of the mode
search whether or not `mask` is given. `offset` is the same as in [`predict`](@ref).

On a fit made with an `offset` the mode search uses it (η = β + offset + Λz): the
stored training offset (`fit.offset`) when `Y` has the training size, otherwise the
`offset` you pass (as at fit time: a p×n matrix, a scalar or a length-p vector).
New units from an offset fit without an `offset` are refused, as gllvmTMB refuses
`newdata` that lacks the offset variable.
"""
function getLV(fit::GammaFit, Y::AbstractMatrix{<:Union{Missing, Real}};
               X_lv::Union{Nothing, AbstractMatrix} = nothing,
               component::Symbol = :total,
               rotate::Bool = true, mask = nothing, offset = nothing)
    component in (:total, :innovation, :mean) ||
        throw(ArgumentError("component must be :total, :innovation, or :mean; got :$component"))
    Y, mask = _gamma_missing_postfit(Y, mask)
    p, n = size(Y)
    O = _laplace_prediction_offset(fit.offset, Y, offset, mask, "getLV")
    K = size(fit.Λ, 2)
    fam = Gamma(fit.α, 1.0)
    ones_p = ones(Int, p)
    Zmean = _lv_score_mean_for_fit(fit, Y, X_lv)
    if component === :mean
        return rotate ? Zmean * _svd_rotation(fit.Λ) : Zmean
    end
    lv_offset = _has_lv_predictor(fit) ? fit.Λ * Zmean' : nothing
    Z = Matrix{Float64}(undef, K, n)
    @inbounds for s in 1:n
        mi = mask === nothing ? nothing : view(mask, :, s)
        oi = _site_offset(O, lv_offset, s)
        Z[:, s] = _laplace_mode(fam, view(Y, :, s), ones_p, fit.Λ, fit.β, fit.link;
                                mask = mi, offset = oi)
    end
    Zt = permutedims(Z)
    Zout = component === :innovation ? Zt : Zmean .+ Zt
    return rotate ? Zout * _svd_rotation(fit.Λ) : Zout
end

"""
    predict(fit::GammaFit, Y; type=:response, X_lv=nothing, mask=nothing, offset=nothing, modes=:refit) -> p×n matrix

In-sample fitted values at the Laplace mode: `type=:link` returns `η = β + Λ ẑ`;
`type=:response` the inverse-link fitted means `linkinv(link, η) = exp(η)` (positive reals).

On a fit made with an `offset`, `η` includes it: the stored training offset
(`fit.offset`) when `Y` has the training size, otherwise the `offset` you pass.
New units from an offset fit without an `offset` are refused (see [`getLV`](@ref)).
`modes = :training` keeps the training units' latent modes and swaps in the new `offset`
(`η = β + O_new + Λ ẑ_train`, gllvmTMB's `predict(newdata)` on the training units); `Y` must
be the training response. The default `modes = :refit` re-solves the modes (see the
`PoissonFit` method).

`mask` (a p×n Bool matrix, `true` = observed; default derived from `missing` cells of `Y`)
keeps unobserved cells out of the latent-mode search, as in [`getLV`](@ref). `Y` may hold
`missing`; those cells are read as unobserved. Fitted values are still returned at every cell.
"""
function predict(fit::GammaFit, Y::AbstractMatrix{<:Union{Missing, Real}};
                 type::Symbol = :response,
                 X_lv::Union{Nothing, AbstractMatrix} = nothing, mask = nothing,
                 offset = nothing, modes::Symbol = :refit)
    type in (:link, :response) ||
        throw(ArgumentError("type must be :link or :response; got :$type"))
    Y, mask = _postfit_Y_mask(Y, mask, 1.0)
    O = _laplace_prediction_offset(fit.offset, Y, offset, mask, "predict")
    Omode = _prediction_mode_offset(fit, Y, O, modes)
    Z = getLV(fit, Y; X_lv = X_lv, component = :total, rotate = false, mask = mask, offset = Omode)
    η = fit.β .+ fit.Λ * Z'
    O === nothing || (η .+= O)
    type === :link && return η
    return linkinv.(Ref(fit.link), η)
end

"""
    residuals(fit::GammaFit, Y; type=:dunnsmyth, mask=nothing) -> p×n matrix

Conditional residuals for a Gamma fit. The Gamma CDF is continuous, so the
`:dunnsmyth` randomized quantile residual reduces to the deterministic PIT
`Φ⁻¹(F(y))` under `Gamma(α, μ/α)` — ≈ N(0,1) under a correct model — exactly as
in the Gaussian and Beta cases. `:pearson` returns `(Y − μ) / √(μ²/α)`.
On a fit made with an `offset` the fitted mean includes it, by the same rule as
[`predict`](@ref).

`mask` and `missing` cells of `Y` follow [`predict`](@ref); residuals at unobserved cells are `NaN`.
"""
function residuals(fit::GammaFit, Y::AbstractMatrix{<:Union{Missing, Real}}; type::Symbol = :dunnsmyth,
                   X_lv::Union{Nothing, AbstractMatrix} = nothing, offset = nothing, mask = nothing)
    type in (:dunnsmyth, :pearson) ||
        throw(ArgumentError("type must be :dunnsmyth or :pearson; got :$type"))
    Y, mask = _postfit_Y_mask(Y, mask, 1.0)
    p, n = size(Y)
    α = fit.α
    μ = predict(fit, Y; type = :response, X_lv = X_lv, offset = offset, mask = mask)
    if type === :pearson
        return _nan_unobserved!((Y .- μ) ./ sqrt.(μ .^ 2 ./ α), mask)
    end
    R = Matrix{Float64}(undef, p, n)
    @inbounds for s in 1:n, t in 1:p
        if mask !== nothing && !mask[t, s]
            R[t, s] = NaN
            continue
        end
        d = Gamma(α, μ[t, s] / α)
        R[t, s] = _ds_z_continuous(d, max(float(Y[t, s]), 1e-300))
    end
    return R
end

# --- Lognormal post-fit (one-part, log link on E[log y]) --------------------
_loadings(fit::LognormalFit) = fit.Λ
_loglik(fit::LognormalFit)   = fit.loglik

"""
    getLV(fit::LognormalFit, Y; rotate=true, offset=nothing) -> n×K matrix

Conditional latent-variable scores for a one-part Lognormal fit: the per-site
Laplace mode `ẑₛ` on the log scale at residual SD `σ`.

On a fit made with an `offset` the scores are taken at `η = β + offset + Λz`: the stored
training offset (`fit.offset`) when `Y` has the training size, otherwise the `offset` you
pass. New units from an offset fit without an `offset` are refused.
"""
function getLV(fit::LognormalFit, Y::AbstractMatrix{<:Real}; rotate::Bool = true,
               offset = nothing)
    p, n = size(Y)
    O = _laplace_prediction_offset(fit.offset, Y, offset, nothing, "getLV"; maskable = false)
    all(>(0), Y) || throw(ArgumentError("Lognormal post-fit requires strictly positive Y"))
    Λ = fit.Λ
    Ψ = fit.σ^2 * I(p)
    Zlog = log.(Y)
    R = Zlog .- fit.β
    O === nothing || (R .-= O)
    ΨiΛ = Ψ \ Λ
    M = Symmetric(I + Λ' * ΨiΛ)
    Z = M \ (ΨiΛ' * R)                  # K×n
    Zt = permutedims(Z)
    return rotate ? Zt * _svd_rotation(Λ) : Zt
end

"""
    predict(fit::LognormalFit, Y; type=:response, offset=nothing, modes=:refit) -> p×n matrix

`:link` returns the log-mean predictor `η = β + Λ ẑ`; `:response` the fitted
conditional mean `E[y | η] = exp(η + σ²/2)`. On a fit made with an `offset`, `η` includes
it, by the same rule as [`getLV`](@ref). `modes = :training` keeps the training units'
scores and swaps in the new `offset` (see the `PoissonFit` method).
"""
function predict(fit::LognormalFit, Y::AbstractMatrix{<:Real}; type::Symbol = :response,
                 offset = nothing, modes::Symbol = :refit)
    type in (:link, :response) ||
        throw(ArgumentError("type must be :link or :response; got :$type"))
    all(>(0), Y) || throw(ArgumentError("Lognormal post-fit requires strictly positive Y"))
    O = _laplace_prediction_offset(fit.offset, Y, offset, nothing, "predict"; maskable = false)
    Z = getLV(fit, Y; rotate = false, offset = _prediction_mode_offset(fit, Y, O, modes))
    η = fit.β .+ fit.Λ * Z'
    O === nothing || (η .+= O)
    type === :link && return η
    return exp.(η .+ fit.σ^2 / 2)
end

"""
    residuals(fit::LognormalFit, Y; type=:dunnsmyth, offset=nothing) -> p×n matrix

`:dunnsmyth` randomized quantile residuals on the log scale (deterministic PIT,
Lognormal CDF continuous); `:pearson` returns `(log Y − η) / σ`. `η` includes the offset,
by the same rule as [`predict`](@ref).
"""
function residuals(fit::LognormalFit, Y::AbstractMatrix{<:Real}; type::Symbol = :dunnsmyth,
                   offset = nothing)
    type in (:dunnsmyth, :pearson) ||
        throw(ArgumentError("type must be :dunnsmyth or :pearson; got :$type"))
    all(>(0), Y) || throw(ArgumentError("Lognormal post-fit requires strictly positive Y"))
    p, n = size(Y)
    η = predict(fit, Y; type = :link, offset = offset)
    if type === :pearson
        return (log.(Y) .- η) ./ fit.σ
    end
    R = Matrix{Float64}(undef, p, n)
    σ = fit.σ
    @inbounds for s in 1:n, t in 1:p
        d = LogNormal(η[t, s], σ)
        R[t, s] = _ds_z_continuous(d, Y[t, s])
    end
    return R
end

# --- Exponential post-fit (positive continuous, Var = μ², no dispersion) ---
_loadings(fit::ExponentialFit) = fit.Λ
_loglik(fit::ExponentialFit)   = fit.loglik
_nparams(fit::ExponentialFit)  = (p = size(fit.Λ, 1); K = size(fit.Λ, 2); p + (p * K - div(K * (K - 1), 2)))

"""
    getLV(fit::ExponentialFit, Y; rotate=true, offset=nothing) -> n×K matrix

Conditional latent-variable scores for an Exponential fit: the per-site Laplace mode
`ẑₛ`. `rotate=true` applies the canonical [`rotation`](@ref).

On a fit made with an `offset` the mode search uses it (η = β + offset + Λz): the
stored training offset (`fit.offset`) when `Y` has the training size, otherwise the
`offset` you pass (as at fit time: a p×n matrix, a scalar or a length-p vector).
New units from an offset fit without an `offset` are refused, as gllvmTMB refuses
`newdata` that lacks the offset variable.
"""
function getLV(fit::ExponentialFit, Y::AbstractMatrix{<:Real}; rotate::Bool = true,
               offset = nothing)
    p, n = size(Y); K = size(fit.Λ, 2)
    O = _laplace_prediction_offset(fit.offset, Y, offset, nothing, "getLV")
    fam = Exponential(1.0); ones_p = ones(Int, p)
    Z = Matrix{Float64}(undef, K, n)
    @inbounds for s in 1:n
        oi = O === nothing ? nothing : view(O, :, s)
        Z[:, s] = _laplace_mode(fam, view(Y, :, s), ones_p, fit.Λ, fit.β, fit.link; offset = oi)
    end
    Zt = permutedims(Z)
    return rotate ? Zt * _svd_rotation(fit.Λ) : Zt
end

"""
    predict(fit::ExponentialFit, Y; type=:response, offset=nothing) -> p×n matrix

In-sample fitted values at the Laplace mode: `type=:link` returns `η = β + Λ ẑ`;
`type=:response` the inverse-link fitted means `linkinv(link, η)`.

On a fit made with an `offset`, `η` includes it: the stored training offset
(`fit.offset`) when `Y` has the training size, otherwise the `offset` you pass.
New units from an offset fit without an `offset` are refused (see [`getLV`](@ref)).
`modes = :training` keeps the training units' latent modes and swaps in the new `offset`
(`η = β + O_new + Λ ẑ_train`, gllvmTMB's `predict(newdata)` on the training units); `Y` must
be the training response. The default `modes = :refit` re-solves the modes (see the
`PoissonFit` method).

For links other than the identity link, the response-scale value is computed from `η` clamped to [-30, 30]; gllvmTMB returns the unclamped inverse link, so the two differ only when |η| > 30.
"""
function predict(fit::ExponentialFit, Y::AbstractMatrix{<:Real}; type::Symbol = :response,
                 offset = nothing, modes::Symbol = :refit)
    type in (:link, :response) ||
        throw(ArgumentError("type must be :link or :response; got :$type"))
    O = _laplace_prediction_offset(fit.offset, Y, offset, nothing, "predict")
    Omode = _prediction_mode_offset(fit, Y, O, modes)
    Z = getLV(fit, Y; rotate = false, offset = Omode)
    η = fit.β .+ fit.Λ * Z'
    O === nothing || (η .+= O)
    type === :link && return η
    # clamp η before the (exp) inverse link, matching the inner mode solver
    # (_clamp_eta) and the other predict methods: an extreme conditional mode
    # must not over/underflow μ (Exponential(0) is invalid; Inf corrupts residuals).
    return linkinv.(Ref(fit.link), _clamp_eta.(Ref(fit.link), η))
end

"""
    residuals(fit::ExponentialFit, Y; type=:dunnsmyth) -> p×n matrix

`:dunnsmyth` randomized-quantile (here deterministic PIT, the Exponential CDF being
continuous) `Φ⁻¹(F(y))` under `Exponential(μ)`; `:pearson` returns `(Y − μ)/μ`.
On a fit made with an `offset` the fitted mean includes it, by the same rule as
[`predict`](@ref).
"""
function residuals(fit::ExponentialFit, Y::AbstractMatrix{<:Real}; type::Symbol = :dunnsmyth,
                   offset = nothing)
    type in (:dunnsmyth, :pearson) ||
        throw(ArgumentError("type must be :dunnsmyth or :pearson; got :$type"))
    p, n = size(Y)
    μ = predict(fit, Y; type = :response, offset = offset)
    type === :pearson && return (Y .- μ) ./ μ
    R = Matrix{Float64}(undef, p, n)
    @inbounds for s in 1:n, t in 1:p
        R[t, s] = _ds_z_continuous(Exponential(μ[t, s]), max(float(Y[t, s]), 1e-300))
    end
    return R
end

# --- Zero-truncated count post-fit (TruncatedPoissonFit, TruncatedNegBin2Fit,
#     TruncatedNegBin2PerTraitFit; #788) ---
# These fits had no getLV / predict / residuals and dropped the training offset. They now keep it
# (`fit.offset`) and follow the PoissonFit / NBFit offset rules. The latent mode is found under the
# zero-truncated likelihood the fit was made with (Fisher-scoring mode search, as in the objective).

const _ZTCountFit = Union{TruncatedPoissonFit, TruncatedNegBin2Fit, TruncatedNegBin2PerTraitFit}

# Per-trait NB2 dispersions (length p); the shared-r fit repeats its scalar.
_zt_rvec(fit::TruncatedNegBin2Fit, p::Integer) = fill(fit.r, p)
_zt_rvec(fit::TruncatedNegBin2PerTraitFit, p::Integer) = fit.r

# Observed cells must be integer counts >= 1: the zero-truncated support (y = 0 has probability 0).
# The parameters are already fitted, so a trait with no observed cell in `Y` (new units) is fine:
# `_resolve_obs_mask_cells`, not the fitters' `_resolve_obs_mask`.
function _check_zerotrunc_Y(Y::AbstractMatrix, mask, caller::AbstractString)
    msk = mask === nothing ? nothing : _resolve_obs_mask_cells(mask, Y)
    _check_response_support(:count, Y, msk; caller = caller)
    @inbounds for s in axes(Y, 2), t in axes(Y, 1)
        (msk !== nothing && !msk[t, s]) && continue
        Y[t, s] < 1 && throw(ArgumentError(
            "$caller: a zero-truncated count fit needs y >= 1 at every observed cell; " *
            "found y = $(Y[t, s]) at ($t, $s)"))
    end
    return nothing
end

# Zero-truncated Poisson mean and variance at the untruncated mean μ, safe for tiny μ.
# Forming 1 - exp(-μ) and 1 + μ - μ_tr by subtraction gives, at μ = exp(-30), a mean below 1 and
# a variance 1e9 times too large. Here 1 - P(0) uses `expm1` and the
# variance factor 1 - P(0) - μ P(0) uses its series below μ = 0.01 (truncation error < 1e-13 relative).
function _zt_pois_meanvar(μ)
    s0 = -expm1(-μ)                                   # 1 - P(0)
    m = μ / s0
    num = μ < 1e-2 ? μ^2 * (1/2 - μ * (1/3 - μ * (1/8 - μ * (1/30 - μ / 144)))) :
                     s0 - μ * exp(-μ)                 # 1 - P(0) - μ P(0)
    return m, m * num / s0
end

# Zero-truncated mean E[y | y >= 1] for the untruncated mean μ (log-link μ = exp(η)).
_zt_mean(fit::_ZTCountFit, μ, t) = first(_zt_meanvar(fit, μ, t))
_zt_meanvar(::TruncatedPoissonFit, μ, t) = _zt_pois_meanvar(μ)
_zt_meanvar(fit::TruncatedNegBin2Fit, μ, t) = _truncnb2_mean_var(μ, fit.r)
_zt_meanvar(fit::TruncatedNegBin2PerTraitFit, μ, t) = _truncnb2_mean_var(μ, fit.r[t])

# Dunn-Smyth z for y >= 1 under the zero-truncated version of a count law:
# F(k) = (P(Y <= k) - P(0)) / (1 - P(0)). `cdfs(k)` returns (P(Y <= k), P(Y > k)) of the
# untruncated law, `p0` and `s0` are P(0) and 1 - P(0), and `lmass` is the log of the truncated
# mass at y. Each end is formed from the smaller tail to avoid cancellation, then handed to the
# shared tail-safe `_ds_z`.
function _ds_z_zerotrunc(cdfs, p0, s0, lmass, y, v)
    function ends(k)                                  # (F(k), 1 - F(k)) of the truncated law
        k < 1 && return 0.0, 1.0
        c, cc = cdfs(k)
        if c <= 0.5
            F = (c - p0) / s0
            return F, 1 - F
        end
        C = cc / s0
        return 1 - C, C
    end
    Fy, Cy = ends(y)
    Fm, Cm = ends(y - 1)
    return _ds_z(Fm, Fy, Cm, Cy, v; lmass = lmass)
end

# The same from a Distributions.jl count law `d` whose `cdf` / `ccdf` are accurate (Poisson).
function _ds_z_zerotrunc(d, y, v)
    s0 = ccdf(d, 0)                                   # P(Y >= 1)
    return _ds_z_zerotrunc(k -> (cdf(d, k), ccdf(d, k)), cdf(d, 0), s0,
                           logpdf(d, y) - log(s0), y, v)
end
_ds_z_zt(::TruncatedPoissonFit, μ, t, y, v) = _ds_z_zerotrunc(Poisson(μ), y, v)

# Zero-truncated NB2(μ, r). `NegativeBinomial(r, r/(r+μ))` cannot be used: its success
# probability rounds to 1 once μ/r < 1e-16 (a large fitted r, or η at the lower clamp), which
# made 1 - P(0) zero and every residual NaN, and it is already inaccurate well before that
# (relative CDF error 1e-6 at r = 1e10). The regularized incomplete beta is given both
# p = r/(r+μ) and q = μ/(r+μ), each computed from μ/r, so neither is formed by subtraction.
function _ds_z_zt_nb2(μ, r, y, v)
    a = μ / r
    p = inv(1 + a); q = a / (1 + a)
    logp0 = -r * log1p(a)
    cdfs(k) = (bi = beta_inc(r, k + 1.0, p, q); (bi[1], bi[2]))
    return _ds_z_zerotrunc(cdfs, exp(logp0), -expm1(logp0),
                           _glm_logpdf(TruncatedNegBin2(float(r)), μ, 1, y), y, v)
end
_ds_z_zt(fit::TruncatedNegBin2Fit, μ, t, y, v) = _ds_z_zt_nb2(μ, fit.r, y, v)
_ds_z_zt(fit::TruncatedNegBin2PerTraitFit, μ, t, y, v) = _ds_z_zt_nb2(μ, fit.r[t], y, v)

"""
    getLV(fit::TruncatedPoissonFit, Y; rotate=true, mask=nothing, offset=nothing) -> n×K matrix
    getLV(fit::TruncatedNegBin2Fit, Y; rotate=true, mask=nothing, offset=nothing) -> n×K matrix
    getLV(fit::TruncatedNegBin2PerTraitFit, Y; rotate=true, mask=nothing, offset=nothing) -> n×K matrix

Conditional latent-variable scores for a zero-truncated count fit: the per-site Laplace mode `ẑₛ`
under the zero-truncated likelihood, at the fitted dispersion(s). `Y` is the p×n matrix of counts
with every observed cell `≥ 1`; `rotate=true` applies the canonical [`rotation`](@ref).

On a fit made with an `offset` the mode search uses it (η = β + offset + Λz): the stored training
offset (`fit.offset`) when `Y` has the training size, otherwise the `offset` you pass (a p×n matrix,
a scalar or a length-p vector). New units from an offset fit without an `offset` are refused
(`ArgumentError`), as gllvmTMB refuses `newdata` that lacks the offset variable. An explicit
`offset` overrides the stored one. `mask` is the p×n Bool matrix of observed cells.
"""
function getLV(fit::_ZTCountFit, Y::AbstractMatrix{<:Real}; rotate::Bool = true,
               mask = nothing, offset = nothing)
    _check_zerotrunc_Y(Y, mask, "getLV")
    p, n = size(Y); K = size(fit.Λ, 2)
    size(fit.Λ, 1) == p || throw(ArgumentError(
        "getLV: Y has $p rows but the fit has $(size(fit.Λ, 1)) traits"))
    O = _laplace_prediction_offset(fit.offset, Y, offset, mask, "getLV")
    n1 = ones(Int, p)
    fams = fit isa TruncatedPoissonFit ? nothing : TruncatedNegBin2.(float.(_zt_rvec(fit, p)))
    Z = Matrix{Float64}(undef, K, n)
    @inbounds for s in 1:n
        mi = mask === nothing ? nothing : view(mask, :, s)
        oi = O === nothing ? nothing : view(O, :, s)
        Z[:, s] = fams === nothing ?
            _laplace_mode(TruncatedPoisson(), view(Y, :, s), n1, fit.Λ, fit.β, fit.link;
                          mask = mi, offset = oi) :
            _truncnb2_site_mode(fams, view(Y, :, s), n1, fit.Λ, fit.β, fit.link;
                                mask = mi, offset = oi)
    end
    Zt = permutedims(Z)
    return rotate ? Zt * _svd_rotation(fit.Λ) : Zt
end

"""
    predict(fit::TruncatedPoissonFit, Y; type=:response, mask=nothing, offset=nothing, modes=:refit) -> p×n matrix
    predict(fit::TruncatedNegBin2Fit, Y; ...) -> p×n matrix
    predict(fit::TruncatedNegBin2PerTraitFit, Y; ...) -> p×n matrix

In-sample fitted values at the Laplace mode, for a zero-truncated count fit. With `η = β + offset + Λ ẑ`:

- `type = :link` returns `η`, the linear predictor of the **untruncated** count law.
- `type = :response` (default) returns `exp(η)`, the **untruncated** mean `μ`, with `η` first
  clamped to `[-30, 30]` as in every other `predict` method here. gllvmTMB's
  `predict(type = "response")` returns the unclamped `exp(η)` for `truncated_poisson()` and
  `truncated_nbinom2()` (its inverse-link rule is `exp(η)` for every log-link family), so the two
  agree whenever `|η| ≤ 30` and differ beyond it (`type = :link` is never clamped). It is not the
  mean of the observed (zero-truncated) counts.
- `type = :mean` returns the **zero-truncated mean** `E[y | y ≥ 1] = μ / (1 − P(0))`, with
  `P(0) = exp(−μ)` for Poisson and `(r / (r + μ))^r` for NB2 (trait-specific `r` for the per-trait
  fit). This is the mean of the data the fit models, and always exceeds both `μ` and 1.

The offset rules are those of the other Laplace fits: the stored training offset (`fit.offset`) is
used when `Y` has the training size, otherwise the `offset` you pass; an explicit `offset`
overrides it; new units from an offset fit without an `offset` are refused. `modes = :training`
keeps the training units' latent modes and swaps in the new `offset` (see the `PoissonFit` method);
the default `modes = :refit` re-solves the modes.
"""
function predict(fit::_ZTCountFit, Y::AbstractMatrix{<:Real}; type::Symbol = :response,
                 mask = nothing, offset = nothing, modes::Symbol = :refit)
    type in (:link, :response, :mean) ||
        throw(ArgumentError("type must be :link, :response or :mean; got :$type"))
    O = _laplace_prediction_offset(fit.offset, Y, offset, mask, "predict")
    Omode = _prediction_mode_offset(fit, Y, O, modes)
    Z = getLV(fit, Y; rotate = false, mask = mask, offset = Omode)
    η = fit.β .+ fit.Λ * Z'
    O === nothing || (η .+= O)
    type === :link && return η
    μ = linkinv.(Ref(fit.link), _clamp_eta.(Ref(fit.link), η))
    type === :response && return μ
    return [_zt_mean(fit, μ[t, s], t) for t in axes(μ, 1), s in axes(μ, 2)]
end

"""
    residuals(fit::TruncatedPoissonFit, Y; type=:dunnsmyth, rng=Random.default_rng(), mask=nothing, offset=nothing) -> p×n matrix
    residuals(fit::TruncatedNegBin2Fit, Y; ...) -> p×n matrix
    residuals(fit::TruncatedNegBin2PerTraitFit, Y; ...) -> p×n matrix

Conditional residuals for a zero-truncated count fit, at the fitted mode. `:dunnsmyth` returns
Dunn-Smyth randomized quantile residuals `Φ⁻¹(u)`, `u` uniform on `[F(y−1), F(y)]` under the
**zero-truncated** law, `F(k) = (P(Y ≤ k) − P(0)) / (1 − P(0))` with `Y` Poisson(`μ`) or
NB2(`μ`, `r`); they are approximately N(0, 1) under a correct model (pass a fixed `rng` to
reproduce). `:pearson` returns `(y − m) / √v` with `m` and `v` the zero-truncated mean and variance.
`mask` and `offset` follow the rules in [`predict`](@ref); unobserved cells come back as `NaN`.
"""
function residuals(fit::_ZTCountFit, Y::AbstractMatrix{<:Real}; type::Symbol = :dunnsmyth,
                   rng::AbstractRNG = Random.default_rng(), mask = nothing, offset = nothing)
    type in (:dunnsmyth, :pearson) ||
        throw(ArgumentError("type must be :dunnsmyth or :pearson; got :$type"))
    p, n = size(Y)
    μ = predict(fit, Y; type = :response, mask = mask, offset = offset)
    R = fill(NaN, p, n)
    @inbounds for s in 1:n, t in 1:p
        (mask === nothing || mask[t, s]) || continue
        if type === :pearson
            m, v = _zt_meanvar(fit, μ[t, s], t)
            R[t, s] = (Y[t, s] - m) / sqrt(v)
        else
            R[t, s] = _ds_z_zt(fit, μ[t, s], t, Int(Y[t, s]), rand(rng))
        end
    end
    return R
end

function Base.show(io::IO, ::MIME"text/plain", fit::ExponentialFit)
    p, K = size(fit.Λ)
    println(io, "Exponential GLLVM fit")
    println(io, "  responses p = ", p, ", latent factors K = ", K,
            ", link = ", nameof(typeof(fit.link)))
    println(io, "  ", _ll_label(fit), " = ", round(fit.loglik; sigdigits = 7),
            ", ", _aic_label(fit), " = ", round(_aic_value(fit); sigdigits = 7))
    print(io,   "  converged = ", fit.converged, " (", fit.iterations, " iterations)")
end

function Base.show(io::IO, ::MIME"text/plain", fit::GammaFit)
    p, K = size(fit.Λ)
    println(io, "Gamma GLLVM fit")
    println(io, "  responses p = ", p, ", latent factors K = ", K,
            ", link = ", nameof(typeof(fit.link)), ", shape α = ", round(fit.α; sigdigits = 4))
    println(io, "  ", _ll_label(fit), " = ", round(fit.loglik; sigdigits = 7),
            ", ", _aic_label(fit), " = ", round(_aic_value(fit); sigdigits = 7))
    print(io,   "  converged = ", fit.converged, " (", fit.iterations, " iterations)")
    _show_lv_trait_effects(io, fit)
end

# ---------------------------------------------------------------------------
# Gaussian per-species variance post-fit (heteroscedastic Gaussian; identity link).
# ---------------------------------------------------------------------------

function _gaussian_pervar_resolve_X(fit::GaussianPerVarFit, y::AbstractMatrix,
        X::Union{Nothing, AbstractArray{<:Real, 3}})
    p, n = size(y)
    size(fit.Λ, 1) == p || throw(DimensionMismatch(
        "y has $p rows but the fit has $(size(fit.Λ, 1)) species"))
    if X !== nothing
        size(X, 1) == p && size(X, 2) == n || throw(DimensionMismatch(
            "X must have shape (p=$p, n=$n, q); got $(size(X))"))
        return X
    end
    fit.has_X || return nothing
    stored_n = fit.n > 0 ? fit.n : (fit.X === nothing ? 0 : size(fit.X, 2))
    if fit.X !== nothing && n == stored_n
        return fit.X
    end
    throw(ArgumentError(
        "this GaussianPerVarFit used a design X; pass the same X used at fit time" *
        (stored_n > 0 && n != stored_n ?
            " (Y has $n sites; the training design has $stored_n)" : "")))
end

function _gaussian_pervar_fitted_mean(fit::GaussianPerVarFit, y::AbstractMatrix,
        X::Union{Nothing, AbstractArray{<:Real, 3}} = nothing)
    p, n = size(y)
    β = fit.β
    X = _gaussian_pervar_resolve_X(fit, y, X)
    if X === nothing
        length(β) == p || throw(DimensionMismatch(
            "y has $p rows but the fit has $(length(β)) species"))
        return repeat(reshape(β, p, 1), 1, n)
    end
    q = size(X, 3)
    length(β) == q || throw(DimensionMismatch(
        "β length ($(length(β))) must equal q=$q (the third dimension of X)"))
    μ = zeros(Float64, p, n)
    @inbounds for s in 1:n, t in 1:p, k in 1:q
        μ[t, s] += X[t, s, k] * β[k]
    end
    return μ
end

"""
    getLV(fit::GaussianPerVarFit, Y; X=nothing, rotate=true, mask=nothing) -> n×K matrix

Conditional latent-variable scores for a per-species-variance Gaussian fit: the
posterior mean `mₛ = (I + Λᵀ Ψ⁻¹ Λ)⁻¹ Λᵀ Ψ⁻¹ (yₛ − μₛ)` with `Ψ = diag(φ²)`.
When the fit used a design `X`, training-size `Y` reuses the stored design if
`X` is omitted; new sites need an explicit `(p, n, q)` array.

Cells that are `missing` in `Y`, or `false` in `mask` (p×n, `true` = observed), are
left out: the score of a site then uses its observed species only. Pass the `mask`
the fit was made with; the fit does not keep it.

For a fit with observation weights `w`, `Y` must be the training matrix, and each cell uses
`ψ² + fixed_residual_sd² / w` in place of `φ²`; a cell with weight zero is left out.
"""
function getLV(fit::GaussianPerVarFit, y::AbstractMatrix{<:Union{Missing, Real}};
               X::Union{Nothing, AbstractArray{<:Real, 3}} = nothing,
               rotate::Bool = true, mask = nothing)
    Λ = fit.Λ
    K = size(Λ, 2)
    Ψ = Diagonal(fit.φ²)
    μ = _gaussian_pervar_fitted_mean(fit, y, X)
    msk = _resolve_obs_mask_cells(mask, y)
    ΨiΛ = Ψ \ Λ
    if fit.weights !== nothing
        W = fit.weights
        size(y) == size(W) || throw(DimensionMismatch(
            "getLV: this fit has observation weights, so Y must be the training matrix " *
            "(size $(size(W))); got size $(size(y))"))
        Z = zeros(Float64, K, size(y, 2))
        for s in axes(y, 2)
            o = findall(t -> W[t, s] > 0 && (msk === nothing || msk[t, s]), axes(y, 1))
            PΛ = Λ[o, :] ./ (fit.ψ²[o] .+ fit.fixed_residual_sd^2 ./ W[o, s])
            Z[:, s] = Symmetric(I + Λ[o, :]' * PΛ) \ (PΛ' * Float64.(y[o, s] .- μ[o, s]))
        end
    elseif msk === nothing
        R = y .- μ
        M = Symmetric(I + Λ' * ΨiΛ)
        Z = M \ (ΨiΛ' * R)              # K×n
    else
        Z = zeros(Float64, K, size(y, 2))
        for s in axes(y, 2)
            o = findall(view(msk, :, s))
            M = Symmetric(I + Λ[o, :]' * ΨiΛ[o, :])
            Z[:, s] = M \ (ΨiΛ[o, :]' * Float64.(y[o, s] .- μ[o, s]))
        end
    end
    Zt = permutedims(Z)                 # n×K
    return rotate ? Zt * _svd_rotation(Λ) : Zt
end

"""
    predict(fit::GaussianPerVarFit, Y; type=:response, X=nothing, mask=nothing,
            modes=:refit) -> p×n matrix

Fitted values at the conditional latent scores. For the identity-link Gaussian
family, `:link` and `:response` both return `η = μ + Λ ẑ` (the conditional mean).
Training-size `Y` may omit `X`: the fit reuses the stored training design. New
sites need `X` when the fit used a design. `mask` and `missing` cells follow
[`getLV`](@ref); an unobserved cell still gets its predicted value.

`modes = :refit` (default) recomputes the scores from `Y`. `modes = :training`
keeps the same Gaussian scores on training-size `Y` (this family stores no
offset). Other `modes` values throw an `ArgumentError`.
"""
function predict(fit::GaussianPerVarFit, y::AbstractMatrix{<:Union{Missing, Real}};
                 type::Symbol = :response,
                 X::Union{Nothing, AbstractArray{<:Real, 3}} = nothing, mask = nothing,
                 modes::Symbol = :refit,
                 X_lv = nothing, offset = nothing)
    type in (:link, :response) ||
        throw(ArgumentError("type must be :link or :response; got :$type"))
    X_lv === nothing || throw(ArgumentError(
        "predict: GaussianPerVarFit does not use X_lv"))
    offset === nothing || throw(ArgumentError(
        "predict: GaussianPerVarFit does not use offset"))
    _check_prediction_modes(modes)
    if modes === :training
        train_n = fit.n > 0 ? fit.n : (fit.X === nothing ? 0 : size(fit.X, 2))
        train_n > 0 && size(y, 2) != train_n && throw(ArgumentError(
            "predict: modes = :training keeps the training units' latent modes, so Y must be the " *
            "training data ($(size(fit.Λ, 1))×$train_n); got $(size(y, 1))×$(size(y, 2))."))
    end
    Z = getLV(fit, y; X = X, rotate = false, mask = mask)
    return _gaussian_pervar_fitted_mean(fit, y, X) .+ fit.Λ * Z'
end

# ---------------------------------------------------------------------------
# Right-censored Poisson post-fit. The fit keeps its (Y, N) slots, so the censoring limits
# (`fit.Nc`, 0 = exact count) are known for the training data.
# ---------------------------------------------------------------------------

# The (Y, N) slots and the observation mask for a post-fit call. `censored`, or `lower` and
# `upper`, given by the caller win. Otherwise a Y of the training size takes the fit's own
# limits, and a Y of another size is read as exact counts.
function _censored_postfit_slots(fit::CensoredPoissonFit, Y::AbstractMatrix, mask, censored,
                                 lower, upper, caller::AbstractString)
    p, n = size(Y)
    size(fit.Λ, 1) == p || throw(ArgumentError(
        "$caller: Y has $p rows but the fit has $(size(fit.Λ, 1)) traits"))
    msk = _resolve_obs_mask_cells(mask, Y)
    seen(t, s) = msk === nothing || msk[t, s]
    if lower !== nothing || upper !== nothing
        (lower === nothing || upper === nothing) && throw(ArgumentError(
            "$caller: pass both lower and upper, or neither"))
        censored === nothing || throw(ArgumentError(
            "$caller: pass either (lower, upper) or censored, not both"))
        size(lower) == (p, n) && size(upper) == (p, n) || throw(ArgumentError(
            "$caller: lower and upper must be $(p)×$(n), the size of Y"))
        L = [seen(t, s) ? Int(lower[t, s]) : 0 for t in 1:p, s in 1:n]
        U = [seen(t, s) ? Int(upper[t, s]) : 0 for t in 1:p, s in 1:n]
        return (censored_bounds_to_YN(L, U)..., msk)
    end
    Yraw = _sanitize_unobserved(Y, msk, 0)
    if censored === nothing && size(fit.Nc) == (p, n)
        N = [seen(t, s) ? fit.Nc[t, s] : 0 for t in 1:p, s in 1:n]
        Yraw = ifelse.(N .> 0, N, Yraw)            # a censored cell is its limit; Y is not read
        _check_response_support(:count, Yraw, msk; caller = caller)
        return Int.(Yraw), N, msk
    end
    _check_response_support(:count, Yraw, msk; caller = caller)
    L = Int.(Yraw)
    censored === nothing && return L, zeros(Int, p, n), msk
    size(censored) == (p, n) || throw(ArgumentError(
        "$caller: censored must be $(p)×$(n), the size of Y"))
    U = [seen(t, s) && censored[t, s] ? typemax(Int) : L[t, s] for t in 1:p, s in 1:n]
    return (censored_bounds_to_YN(L, U)..., msk)
end

"""
    getLV(fit::CensoredPoissonFit, Y; censored=nothing, lower=nothing, upper=nothing,
          rotate=true, mask=nothing, offset=nothing) -> n×K matrix

Conditional latent-variable scores for a right-censored Poisson fit: the per-site Laplace
mode under the censored likelihood.

For the training data, pass the same `Y`: a `Y` of the training size takes the censoring
limits the fit was made with, and its values in the censored cells are not read. For other
data give the limits as in [`fit_censored_poisson_gllvm`](@ref), with `censored` (then `Y`
holds the limit where `true`) or with `lower` and `upper`. Without them, a `Y` of another
size is read as exact counts.

On a fit made with an `offset`, the stored one is used when `Y` has the training size, or
the `offset` you pass (a p×n matrix, a scalar or a length-p vector); other data from such a
fit need an `offset`. Cells that are `missing` in `Y`, or `false` in `mask`, are left out.
"""
function getLV(fit::CensoredPoissonFit, Y::AbstractMatrix{<:Union{Missing, Real}};
               censored = nothing, lower = nothing, upper = nothing,
               rotate::Bool = true, mask = nothing, offset = nothing)
    Yc, Nc, msk = _censored_postfit_slots(fit, Y, mask, censored, lower, upper, "getLV")
    O = _laplace_prediction_offset(fit.offset, Y, offset, msk, "getLV")
    n = size(Y, 2); K = size(fit.Λ, 2)
    Z = Matrix{Float64}(undef, K, n)
    @inbounds for s in 1:n
        mi = msk === nothing ? nothing : view(msk, :, s)
        oi = O === nothing ? nothing : view(O, :, s)
        Z[:, s] = _laplace_mode(CensoredPoisson(), view(Yc, :, s), view(Nc, :, s), fit.Λ,
                                fit.β, fit.link; mask = mi, offset = oi)
    end
    Zt = permutedims(Z)
    return rotate ? Zt * _svd_rotation(fit.Λ) : Zt
end

"""
    predict(fit::CensoredPoissonFit, Y; type=:response, censored=nothing, lower=nothing,
            upper=nothing, mask=nothing, offset=nothing, modes=:refit) -> p×n matrix

In-sample fitted values of a right-censored Poisson fit at the Laplace mode. `type=:link`
returns `η = β + offset + Λẑ`. `type=:response` returns `exp(η)`, the mean count before
censoring, also in a censored cell. The censoring limits and the offset are found as in
`getLV(::CensoredPoissonFit, Y)`; `modes = :training` keeps the training units' modes and
swaps in the new `offset`.
"""
function predict(fit::CensoredPoissonFit, Y::AbstractMatrix{<:Union{Missing, Real}};
                 type::Symbol = :response, censored = nothing, lower = nothing, upper = nothing,
                 mask = nothing, offset = nothing, modes::Symbol = :refit)
    type in (:link, :response) ||
        throw(ArgumentError("type must be :link or :response; got :$type"))
    msk = _resolve_obs_mask_cells(mask, Y)
    O = _laplace_prediction_offset(fit.offset, Y, offset, msk, "predict")
    Omode = _prediction_mode_offset(fit, Y, O, modes)
    Z = getLV(fit, Y; censored = censored, lower = lower, upper = upper, rotate = false,
              mask = msk, offset = Omode)
    η = fit.β .+ fit.Λ * Z'
    O === nothing || (η = η .+ O)
    type === :link && return η
    return linkinv.(Ref(fit.link), η)
end

"""
    residuals(fit::CensoredPoissonFit, Y; type=:dunnsmyth, rng=Random.default_rng(),
              censored=nothing, lower=nothing, upper=nothing, mask=nothing,
              offset=nothing) -> p×n matrix

Dunn-Smyth randomized quantile residuals `Φ⁻¹(u)` of a right-censored Poisson fit, with `F`
the Poisson CDF at the fitted mean. A count `y` has `u` uniform on `[F(y−1), F(y)]`; a cell
censored at `C` has `u` uniform on `[F(C−1), 1]`. They are approximately N(0, 1) under a
correct model (pass a fixed `rng` to reproduce). The censoring limits and the offset are
found as in `getLV(::CensoredPoissonFit, Y)`; unobserved cells are `NaN`. There is no
Pearson residual, because the count in a censored cell is not known.
"""
function residuals(fit::CensoredPoissonFit, Y::AbstractMatrix{<:Union{Missing, Real}};
                   type::Symbol = :dunnsmyth, rng::AbstractRNG = Random.default_rng(),
                   censored = nothing, lower = nothing, upper = nothing,
                   mask = nothing, offset = nothing)
    type === :dunnsmyth || throw(ArgumentError(
        "type must be :dunnsmyth for a censored Poisson fit; got :$type (a Pearson residual " *
        "needs the count, which is not known in a censored cell)"))
    Yc, Nc, msk = _censored_postfit_slots(fit, Y, mask, censored, lower, upper, "residuals")
    μ = predict(fit, Y; censored = censored, lower = lower, upper = upper, mask = msk,
                offset = offset)
    R = fill(NaN, size(Y))
    @inbounds for s in axes(Y, 2), t in axes(Y, 1)
        (msk === nothing || msk[t, s]) || continue
        d = Poisson(μ[t, s])
        C = Nc[t, s]
        R[t, s] = C == 0 ? _ds_z_discrete(d, Yc[t, s], rand(rng)) :
                  _ds_z(cdf(d, C - 1), 1.0, ccdf(d, C - 1), 0.0, rand(rng);
                        lmass = Distributions.logccdf(d, C - 1))
    end
    return R
end

# ---------------------------------------------------------------------------
# Delta-lognormal post-fit methods (two-part: occurrence Bernoulli × positive
# lognormal; shared latent z drives the positive part, Λ_z = 0).
# ---------------------------------------------------------------------------

@inline _delta_lognormal_twopart_fam(σ::Union{Float64, Vector{Float64}}) =
    σ isa Real ? DeltaLogNormal(float(σ)) : DeltaLogNormal.(float.(σ))
@inline _delta_gamma_twopart_fam(α::Union{Float64, Vector{Float64}}) =
    α isa Real ? DeltaGamma(float(α)) : DeltaGamma.(float.(α))
@inline _delta_disp_sq(d::Union{Float64, Vector{Float64}}) =
    d isa Real ? d^2 : (d .^ 2)

# Delta fits made with `predictor = :shared` drive both parts from one linear predictor
# η = β + Λ z (+ offset): the occurrence part loads on the latent scores (Λz ≡ Λc, βz ≡ βc)
# and carries the offset (#820; see the `DeltaLogNormalFit` docstring). A `:separate` fit has an
# intercept-only occurrence part (Λz = 0, no offset on it).
_delta_is_shared(fit) = fit.predictor === :shared
_delta_Λz(fit, p::Integer, K::Integer) = _delta_is_shared(fit) ? fit.Λc : zeros(p, K)
_delta_offsetz(fit, O, s::Integer) =
    (_delta_is_shared(fit) && O !== nothing) ? view(O, :, s) : nothing
# Occurrence probability, p×n, given the positive-part linear predictor `ηc` (which already
# holds β + Λ ẑ + offset). Shared: logistic(ηz) with ηz ≡ ηc. Separate: logistic(βz), per unit.
function _delta_occurrence(fit, ηc::AbstractMatrix)
    _delta_is_shared(fit) && return inv.(1 .+ exp.(-ηc))
    return repeat(inv.(1 .+ exp.(-fit.βz)), 1, size(ηc, 2))
end

_loadings(fit::DeltaLogNormalFit) = fit.Λc
_loglik(fit::DeltaLogNormalFit)   = fit.loglik

function _nparams(fit::DeltaLogNormalFit)
    p, K = size(fit.Λc)
    ndisp = fit.disp_group === :shared ? 1 : p
    # `predictor = :shared` ties βz to βc (one η drives both parts, as in gllvmTMB), so the
    # intercepts are p free parameters there, not 2p.
    nint = _delta_is_shared(fit) ? p : 2p
    return nint + (p * K - div(K * (K - 1), 2)) + ndisp   # β (βz + βc when :separate) + Λc + σ
end

"""
    getLV(fit::DeltaLogNormalFit, Y; rotate=true) -> n×K matrix

Conditional latent scores for a Delta-lognormal fit: the per-site two-part Laplace
mode `ẑₛ` (occurrence intercept-only, so only the positive part loads on `z`).

On a fit made with an `offset` the mode search adds it to the count / positive-part
predictor `η^c`, as a `predictor = :separate` fit did at fit time. A `predictor = :shared` fit
puts the offset, and the latent loadings, on the occurrence part too (one `η = β + Λz + offset`
drives both parts), and the mode search does the same (#820). The stored training offset
(`fit.offset`) is used when `Y` has the training size, otherwise the `offset` you pass (a p×n matrix, a scalar or a length-p
vector). New units from an offset fit without an `offset` are refused.
"""
function getLV(fit::DeltaLogNormalFit, Y::AbstractMatrix{<:Real}; rotate::Bool = true,
               offset = nothing)
    p, n = size(Y)
    O = _laplace_prediction_offset(fit.offset, Y, offset, nothing, "getLV"; maskable = false)
    K = size(fit.Λc, 2)
    fam = _delta_lognormal_twopart_fam(fit.σ)
    Λz = _delta_Λz(fit, p, K)
    Z = Matrix{Float64}(undef, K, n)
    @inbounds for s in 1:n
        Z[:, s] = _twopart_mode(fam, view(Y, :, s), Λz, fit.Λc, fit.βz, fit.βc;
                                offsetz = _delta_offsetz(fit, O, s),
                                offsetc = O === nothing ? nothing : view(O, :, s))
    end
    Zt = permutedims(Z)
    return rotate ? Zt * _svd_rotation(fit.Λc) : Zt
end

"""
    predict(fit::DeltaLogNormalFit, Y; type=:response) -> p×n matrix

In-sample predictions at the Laplace mode. `type=:link` is the positive-part linear
predictor `η^c = β^c + Λ_c ẑ`; `:occurrence` the presence probability `π = logistic(β^z)` (`predictor = :shared`: `logistic(η^c)`, which varies by unit);
`:positive` the conditional positive mean `exp(η^c + σ²/2)`; `:response` the
unconditional mean `π · exp(η^c + σ²/2)`.

On a fit made with an `offset`, `η^c` includes it: the stored training offset
(`fit.offset`) when `Y` has the training size, otherwise the `offset` you pass.
New units from an offset fit without an `offset` are refused (see [`getLV`](@ref)).
"""
function predict(fit::DeltaLogNormalFit, Y::AbstractMatrix{<:Real}; type::Symbol = :response,
                 offset = nothing)
    _check_twopart_support("predict", Y, _tp_positive_ok, "0 or a finite positive real")
    type in (:response, :occurrence, :positive, :link) ||
        throw(ArgumentError("type must be :response, :occurrence, :positive, or :link; got :$type"))
    p, n = size(Y)
    O = _laplace_prediction_offset(fit.offset, Y, offset, nothing, "predict"; maskable = false)
    Z = getLV(fit, Y; rotate = false, offset = O)
    ηc = fit.βc .+ fit.Λc * Z'                       # p×n
    O === nothing || (ηc .+= O)
    type === :link && return ηc
    π = _delta_occurrence(fit, ηc)                   # p×n
    type === :occurrence && return π
    posmean = exp.(ηc .+ _delta_disp_sq(fit.σ) ./ 2)
    type === :positive && return posmean
    return π .* posmean
end

"""
    residuals(fit::DeltaLogNormalFit, Y; rng=Random.default_rng()) -> p×n matrix

Dunn–Smyth randomized quantile residuals for the two-part fit: `Φ⁻¹(u)` with
`u = (1−π) + π·G(y)` for `y>0` (`G` the lognormal CDF) and `u` uniform on `[0, 1−π]`
for `y=0` — ≈ N(0,1) under a correct model (pass a fixed `rng` to reproduce).

On a fit made with an `offset` the count / positive-part mean includes it, by the same
rule as [`predict`](@ref).
"""
function residuals(fit::DeltaLogNormalFit, Y::AbstractMatrix{<:Real};
                   rng::AbstractRNG = Random.default_rng(), offset = nothing)
    _check_twopart_support("residuals", Y, _tp_positive_ok, "0 or a finite positive real")
    p, n = size(Y)
    O = _laplace_prediction_offset(fit.offset, Y, offset, nothing, "residuals"; maskable = false)
    Z = getLV(fit, Y; rotate = false, offset = O)
    ηc = fit.βc .+ fit.Λc * Z'
    O === nothing || (ηc .+= O)
    π = _delta_occurrence(fit, ηc)
    R = Matrix{Float64}(undef, p, n)
    σ = fit.σ
    @inbounds for s in 1:n, t in 1:p
        πt = π[t, s]
        σt = σ isa Real ? σ : σ[t]
        if Y[t, s] > 0
            dl = LogNormal(ηc[t, s], σt)
            u = (1 - πt) + πt * cdf(dl, Y[t, s])
            cu = πt * ccdf(dl, Y[t, s])
            R[t, s] = _ds_z(u, u, cu, cu, 1.0)
        else
            R[t, s] = _ds_z(0.0, 1 - πt, 1.0, πt, rand(rng); lmass = log1p(-πt))
        end
    end
    return R
end

function Base.show(io::IO, ::MIME"text/plain", fit::DeltaLogNormalFit)
    p, K = size(fit.Λc)
    σstr = fit.σ isa Real ? string(round(fit.σ; sigdigits = 4)) :
        "per-trait (p=$(p), disp_group=:species)"
    println(io, "Delta-lognormal GLLVM fit (two-part)")
    println(io, "  responses p = ", p, ", latent factors K = ", K,
            ", log-SD σ = ", σstr)
    println(io, "  logLik = ", round(fit.loglik; sigdigits = 7),
            ", AIC = ", round(aic(fit); sigdigits = 7))
    print(io,   "  converged = ", fit.converged, " (", fit.iterations, " iterations)")
end

# ---------------------------------------------------------------------------
# Hurdle-Poisson post-fit (occurrence Bernoulli × zero-truncated Poisson count).
# ---------------------------------------------------------------------------

# q = P(count ≥ 1) = 1 − p₀ of the untruncated count part, formed without the subtraction.
# `1 - exp(-μ)` (and `1 - (r/(r+μ))^r`) loses every digit once μ is small: at μ = 2e-16 the
# zero-truncated mean μ/(1 − p₀) came out as 1.04 (Poisson) or 0.52 (NB2) instead of 1, and below
# μ ≈ 1e-16 as Inf, with NaN residuals. A trait whose positive counts are all 1 drives μ there.
_hurdle_q_poisson(μ) = -expm1(-μ)
_hurdle_q_nb(μ, r) = -expm1(-r * log1p(μ / r))
# Zero-truncated mean μ/q; its μ → 0 limit is 1 (the truncated count is then always 1).
_hurdle_trunc_mean(μ, q) = q > 0 ? μ / q : one(μ)

# Dunn–Smyth residual for a positive count y ≥ 1 under the hurdle CDF
# F(k) = (1 − π) + π·P(1 ≤ Y ≤ k)/q, with `d` the untruncated count distribution, `p0` its
# mass at zero and `q = 1 − p0`. P(1 ≤ Y ≤ k) is taken from whichever of `cdf(k) − p0` and
# `q − ccdf(k)` does not cancel (the first when p0 is small, the second when p0 is near 1).
function _hurdle_ds_z(πt::Real, d, p0::Real, q::Real, y::Integer, v::Real)
    mass(k) = (q < 0.5 ? q - ccdf(d, k) : cdf(d, k) - p0) / q
    Flo = y == 1 ? 0.0 : clamp(mass(y - 1), 0.0, 1.0)
    Fhi = clamp(mass(y), 0.0, 1.0)
    clo = y == 1 ? πt : πt * min(ccdf(d, y - 1) / q, 1.0)
    chi = πt * min(ccdf(d, y) / q, 1.0)
    lm = log(πt) + logpdf(d, y) - log(q)
    return _ds_z((1 - πt) + πt * Flo, (1 - πt) + πt * Fhi, clo, chi, v; lmass = lm)
end

_loadings(fit::HurdlePoissonFit) = fit.Λc
_loglik(fit::HurdlePoissonFit)   = fit.loglik

function _nparams(fit::HurdlePoissonFit)
    p, K = size(fit.Λc)
    return 2p + (p * K - div(K * (K - 1), 2))   # βz + βc + Λc (no dispersion)
end

function getLV(fit::HurdlePoissonFit, Y::AbstractMatrix{<:Real}; rotate::Bool = true,
               offset = nothing)
    p, n = size(Y)
    O = _laplace_prediction_offset(fit.offset, Y, offset, nothing, "getLV"; maskable = false)
    K = size(fit.Λc, 2)
    Λz = zeros(p, K)
    Z = Matrix{Float64}(undef, K, n)
    @inbounds for s in 1:n
        Z[:, s] = _twopart_mode(HurdlePoisson(), view(Y, :, s), Λz, fit.Λc, fit.βz, fit.βc;
                                offsetc = O === nothing ? nothing : view(O, :, s))
    end
    Zt = permutedims(Z)
    return rotate ? Zt * _svd_rotation(fit.Λc) : Zt
end

"""
    predict(fit::HurdlePoissonFit, Y; type=:response, offset=nothing) -> p×n matrix

`:link` = count log-mean predictor `η^c`; `:occurrence` = `π = logistic(β^z)`;
`:positive` = the zero-truncated count mean `μ/(1−e^{−μ})`; `:response` =
unconditional mean `π · μ/(1−e^{−μ})`.

On a fit made with an `offset`, the count predictor `η^c` includes it: the stored training offset
(`fit.offset`) when `Y` has the training size, otherwise the `offset` you pass.
New units from an offset fit without an `offset` are refused (see [`getLV`](@ref)).
"""
function predict(fit::HurdlePoissonFit, Y::AbstractMatrix{<:Real}; type::Symbol = :response,
                 offset = nothing)
    _check_twopart_support("predict", Y, _tp_count_ok, "non-negative integer counts")
    type in (:response, :occurrence, :positive, :link) ||
        throw(ArgumentError("type must be :response, :occurrence, :positive, or :link; got :$type"))
    p, n = size(Y)
    O = _laplace_prediction_offset(fit.offset, Y, offset, nothing, "predict"; maskable = false)
    Z = getLV(fit, Y; rotate = false, offset = O)
    ηc = fit.βc .+ fit.Λc * Z'
    O === nothing || (ηc .+= O)
    type === :link && return ηc
    π = inv.(1 .+ exp.(-fit.βz))
    type === :occurrence && return repeat(π, 1, n)
    μ = exp.(ηc)
    μtr = _hurdle_trunc_mean.(μ, _hurdle_q_poisson.(μ))
    type === :positive && return μtr
    return π .* μtr
end

"""
    residuals(fit::HurdlePoissonFit, Y; rng=Random.default_rng(), offset=nothing) -> p×n matrix

Dunn–Smyth randomized quantile residuals for the discrete two-part fit: `Φ⁻¹(u)`
with `u` uniform on `[F(y−1), F(y)]` under the hurdle CDF
`F(k) = (1−π) + π·F_trunc(k)` (`F_trunc` the zero-truncated Poisson CDF).
On a fit made with an `offset` the count mean includes it, by the same rule as
[`predict`](@ref): the stored training offset for a `Y` of the training size,
otherwise the `offset` you pass.
"""
function residuals(fit::HurdlePoissonFit, Y::AbstractMatrix{<:Real};
                   rng::AbstractRNG = Random.default_rng(), offset = nothing)
    _check_twopart_support("residuals", Y, _tp_count_ok, "non-negative integer counts")
    p, n = size(Y)
    O = _laplace_prediction_offset(fit.offset, Y, offset, nothing, "residuals"; maskable = false)
    Z = getLV(fit, Y; rotate = false, offset = O)
    ηc = fit.βc .+ fit.Λc * Z'
    O === nothing || (ηc .+= O)
    π = inv.(1 .+ exp.(-fit.βz))
    R = Matrix{Float64}(undef, p, n)
    @inbounds for s in 1:n, t in 1:p
        πt = π[t]; y = Int(Y[t, s])
        if y == 0
            R[t, s] = _ds_z(0.0, 1 - πt, 1.0, πt, rand(rng); lmass = log1p(-πt))
        else
            # floor: exp underflows to 0 below η ≈ −745, and q = 0 would divide by zero
            μ = max(exp(ηc[t, s]), floatmin(Float64))
            R[t, s] = _hurdle_ds_z(πt, Poisson(μ), exp(-μ), _hurdle_q_poisson(μ), y, rand(rng))
        end
    end
    return R
end

function Base.show(io::IO, ::MIME"text/plain", fit::HurdlePoissonFit)
    p, K = size(fit.Λc)
    println(io, "Hurdle-Poisson GLLVM fit (two-part)")
    println(io, "  responses p = ", p, ", latent factors K = ", K)
    println(io, "  logLik = ", round(fit.loglik; sigdigits = 7),
            ", AIC = ", round(aic(fit); sigdigits = 7))
    print(io,   "  converged = ", fit.converged, " (", fit.iterations, " iterations)")
end

# ---------------------------------------------------------------------------
# Hurdle-NB post-fit (occurrence Bernoulli × zero-truncated NB2 count).
# ---------------------------------------------------------------------------

_loadings(fit::HurdleNBFit) = fit.Λc
_loglik(fit::HurdleNBFit)   = fit.loglik

function _nparams(fit::HurdleNBFit)
    p, K = size(fit.Λc)
    return 2p + (p * K - div(K * (K - 1), 2)) + 1   # βz + βc + Λc + r
end

"""
    getLV(fit::HurdleNBFit, Y; rotate=true, offset=nothing) -> n×K matrix

Conditional latent scores for a hurdle-NB fit: the per-site two-part Laplace mode `ẑₛ`
(structural-zero / occurrence part intercept-only, so only the count part loads on `z`).

On a fit made with an `offset` the mode search adds it to the count / positive-part
predictor `η^c`, as at fit time: the stored training offset (`fit.offset`) when `Y` has
the training size, otherwise the `offset` you pass (a p×n matrix, a scalar or a length-p
vector). New units from an offset fit without an `offset` are refused.
"""
function getLV(fit::HurdleNBFit, Y::AbstractMatrix{<:Real}; rotate::Bool = true,
               offset = nothing)
    p, n = size(Y); K = size(fit.Λc, 2)
    O = _laplace_prediction_offset(fit.offset, Y, offset, nothing, "getLV"; maskable = false)
    Λz = zeros(p, K)
    Z = Matrix{Float64}(undef, K, n)
    @inbounds for s in 1:n
        Z[:, s] = _twopart_mode(HurdleNB(fit.r), view(Y, :, s), Λz, fit.Λc, fit.βz, fit.βc;
                                offsetc = O === nothing ? nothing : view(O, :, s))
    end
    Zt = permutedims(Z)
    return rotate ? Zt * _svd_rotation(fit.Λc) : Zt
end

"""
    predict(fit::HurdleNBFit, Y; type=:response) -> p×n matrix

`:link` = `η^c`; `:occurrence` = `π`; `:positive` = zero-truncated NB mean
`μ/(1−p₀)` (`p₀=(r/(r+μ))^r`); `:response` = `π · μ/(1−p₀)`.

On a fit made with an `offset`, `η^c` includes it: the stored training offset
(`fit.offset`) when `Y` has the training size, otherwise the `offset` you pass.
New units from an offset fit without an `offset` are refused (see [`getLV`](@ref)).
"""
function predict(fit::HurdleNBFit, Y::AbstractMatrix{<:Real}; type::Symbol = :response,
                 offset = nothing)
    _check_twopart_support("predict", Y, _tp_count_ok, "non-negative integer counts")
    type in (:response, :occurrence, :positive, :link) ||
        throw(ArgumentError("type must be :response, :occurrence, :positive, or :link; got :$type"))
    p, n = size(Y)
    O = _laplace_prediction_offset(fit.offset, Y, offset, nothing, "predict"; maskable = false)
    Z = getLV(fit, Y; rotate = false, offset = O)
    ηc = fit.βc .+ fit.Λc * Z'
    O === nothing || (ηc .+= O)
    type === :link && return ηc
    π = inv.(1 .+ exp.(-fit.βz))
    type === :occurrence && return repeat(π, 1, n)
    μ = exp.(ηc); r = fit.r
    μtr = _hurdle_trunc_mean.(μ, _hurdle_q_nb.(μ, r))
    type === :positive && return μtr
    return π .* μtr
end

"""
    residuals(fit::HurdleNBFit, Y; rng=Random.default_rng()) -> p×n matrix

Dunn–Smyth randomized quantile residuals for the discrete two-part fit, using the
hurdle CDF `F(k) = (1−π) + π·F_trunc(k)` (`F_trunc` the zero-truncated NB2 CDF).

On a fit made with an `offset` the count / positive-part mean includes it, by the same
rule as [`predict`](@ref).
"""
function residuals(fit::HurdleNBFit, Y::AbstractMatrix{<:Real};
                   rng::AbstractRNG = Random.default_rng(), offset = nothing)
    _check_twopart_support("residuals", Y, _tp_count_ok, "non-negative integer counts")
    p, n = size(Y); r = fit.r
    O = _laplace_prediction_offset(fit.offset, Y, offset, nothing, "residuals"; maskable = false)
    Z = getLV(fit, Y; rotate = false, offset = O)
    ηc = fit.βc .+ fit.Λc * Z'
    O === nothing || (ηc .+= O)
    π = inv.(1 .+ exp.(-fit.βz))
    R = Matrix{Float64}(undef, p, n)
    @inbounds for s in 1:n, t in 1:p
        πt = π[t]; y = Int(Y[t, s])
        if y == 0
            R[t, s] = _ds_z(0.0, 1 - πt, 1.0, πt, rand(rng); lmass = log1p(-πt))
        else
            μ = max(exp(ηc[t, s]), floatmin(Float64))   # as in the hurdle-Poisson method
            nb = _NB2Mean(μ, r)                          # as `residuals(::NBFit)`
            R[t, s] = _hurdle_ds_z(πt, nb, exp(-r * log1p(μ / r)), _hurdle_q_nb(μ, r), y, rand(rng))
        end
    end
    return R
end

function Base.show(io::IO, ::MIME"text/plain", fit::HurdleNBFit)
    p, K = size(fit.Λc)
    println(io, "Hurdle-NB GLLVM fit (two-part)")
    println(io, "  responses p = ", p, ", latent factors K = ", K,
            ", dispersion r = ", round(fit.r; sigdigits = 4))
    println(io, "  logLik = ", round(fit.loglik; sigdigits = 7),
            ", AIC = ", round(aic(fit); sigdigits = 7))
    print(io,   "  converged = ", fit.converged, " (", fit.iterations, " iterations)")
end

# ---------------------------------------------------------------------------
# Delta-Gamma post-fit (occurrence Bernoulli × positive Gamma, log-link mean).
# ---------------------------------------------------------------------------

_loadings(fit::DeltaGammaFit) = fit.Λc
_loglik(fit::DeltaGammaFit)   = fit.loglik

function _nparams(fit::DeltaGammaFit)
    p, K = size(fit.Λc)
    ndisp = fit.disp_group === :shared ? 1 : p
    # See DeltaLogNormalFit: `:shared` ties βz to βc, so p intercepts, not 2p.
    nint = _delta_is_shared(fit) ? p : 2p
    return nint + (p * K - div(K * (K - 1), 2)) + ndisp   # β (βz + βc when :separate) + Λc + α
end

"""
    getLV(fit::DeltaGammaFit, Y; rotate=true) -> n×K matrix

Conditional latent scores for a Delta-Gamma fit: the per-site two-part Laplace mode
`ẑₛ` (occurrence intercept-only, so only the positive part loads on `z`).

On a fit made with an `offset` the mode search adds it to the count / positive-part
predictor `η^c`, as a `predictor = :separate` fit did at fit time. A `predictor = :shared` fit
puts the offset, and the latent loadings, on the occurrence part too (one `η = β + Λz + offset`
drives both parts), and the mode search does the same (#820). The stored training offset
(`fit.offset`) is used when `Y` has the training size, otherwise the `offset` you pass (a p×n matrix, a scalar or a length-p
vector). New units from an offset fit without an `offset` are refused.
"""
function getLV(fit::DeltaGammaFit, Y::AbstractMatrix{<:Real}; rotate::Bool = true,
               offset = nothing)
    p, n = size(Y); K = size(fit.Λc, 2)
    O = _laplace_prediction_offset(fit.offset, Y, offset, nothing, "getLV"; maskable = false)
    fam = _delta_gamma_twopart_fam(fit.α)
    Λz = _delta_Λz(fit, p, K)
    Z = Matrix{Float64}(undef, K, n)
    @inbounds for s in 1:n
        Z[:, s] = _twopart_mode(fam, view(Y, :, s), Λz, fit.Λc, fit.βz, fit.βc;
                                offsetz = _delta_offsetz(fit, O, s),
                                offsetc = O === nothing ? nothing : view(O, :, s))
    end
    Zt = permutedims(Z)
    return rotate ? Zt * _svd_rotation(fit.Λc) : Zt
end

"""
    predict(fit::DeltaGammaFit, Y; type=:response) -> p×n matrix

`:link` = positive-part log-mean predictor `η^c`; `:occurrence` = presence
probability `π = logistic(β^z)` (`predictor = :shared`: `logistic(η^c)`, which varies by unit); `:positive` = conditional positive mean `μ = exp(η^c)`
(the Gamma mean); `:response` = unconditional mean `π · μ`.

On a fit made with an `offset`, `η^c` includes it: the stored training offset
(`fit.offset`) when `Y` has the training size, otherwise the `offset` you pass.
New units from an offset fit without an `offset` are refused (see [`getLV`](@ref)).
"""
function predict(fit::DeltaGammaFit, Y::AbstractMatrix{<:Real}; type::Symbol = :response,
                 offset = nothing)
    _check_twopart_support("predict", Y, _tp_positive_ok, "0 or a finite positive real")
    type in (:response, :occurrence, :positive, :link) ||
        throw(ArgumentError("type must be :response, :occurrence, :positive, or :link; got :$type"))
    p, n = size(Y)
    O = _laplace_prediction_offset(fit.offset, Y, offset, nothing, "predict"; maskable = false)
    Z = getLV(fit, Y; rotate = false, offset = O)
    ηc = fit.βc .+ fit.Λc * Z'                       # p×n
    O === nothing || (ηc .+= O)
    type === :link && return ηc
    π = _delta_occurrence(fit, ηc)                   # p×n
    type === :occurrence && return π
    μ = exp.(ηc)
    type === :positive && return μ
    return π .* μ
end

"""
    residuals(fit::DeltaGammaFit, Y; rng=Random.default_rng()) -> p×n matrix

Dunn–Smyth randomized quantile residuals for the two-part fit: `Φ⁻¹(u)` with
`u = (1−π) + π·G(y)` for `y>0` (`G` the Gamma CDF) and `u` uniform on `[0, 1−π]`
for `y=0` — ≈ N(0,1) under a correct model (pass a fixed `rng` to reproduce).

On a fit made with an `offset` the count / positive-part mean includes it, by the same
rule as [`predict`](@ref).
"""
function residuals(fit::DeltaGammaFit, Y::AbstractMatrix{<:Real};
                   rng::AbstractRNG = Random.default_rng(), offset = nothing)
    _check_twopart_support("residuals", Y, _tp_positive_ok, "0 or a finite positive real")
    p, n = size(Y); α = fit.α
    O = _laplace_prediction_offset(fit.offset, Y, offset, nothing, "residuals"; maskable = false)
    Z = getLV(fit, Y; rotate = false, offset = O)
    ηc = fit.βc .+ fit.Λc * Z'
    O === nothing || (ηc .+= O)
    π = _delta_occurrence(fit, ηc)
    R = Matrix{Float64}(undef, p, n)
    @inbounds for s in 1:n, t in 1:p
        πt = π[t, s]
        αt = α isa Real ? α : α[t]
        if Y[t, s] > 0
            μ = exp(ηc[t, s])
            dg = Gamma(αt, μ / αt)
            u = (1 - πt) + πt * cdf(dg, Y[t, s])
            cu = πt * ccdf(dg, Y[t, s])
            R[t, s] = _ds_z(u, u, cu, cu, 1.0)
        else
            R[t, s] = _ds_z(0.0, 1 - πt, 1.0, πt, rand(rng); lmass = log1p(-πt))
        end
    end
    return R
end

function Base.show(io::IO, ::MIME"text/plain", fit::DeltaGammaFit)
    p, K = size(fit.Λc)
    αstr = fit.α isa Real ? string(round(fit.α; sigdigits = 4)) :
        "per-trait (p=$(p), disp_group=:species)"
    println(io, "Delta-Gamma GLLVM fit (two-part)")
    println(io, "  responses p = ", p, ", latent factors K = ", K,
            ", shape α = ", αstr)
    println(io, "  ", _ll_label(fit), " = ", round(fit.loglik; sigdigits = 7),
            ", ", _aic_label(fit), " = ", round(_aic_value(fit); sigdigits = 7))
    print(io,   "  converged = ", fit.converged, " (", fit.iterations, " iterations)")
end

# ---------------------------------------------------------------------------
# Zero-inflated post-fit (ZIP / ZINB: structural zero × Poisson / NB2 count).
# Unconditional mean is (1−π)·μ (structural zeros contribute 0).
# ---------------------------------------------------------------------------

_loadings(fit::ZIPFit) = fit.Λc
_loglik(fit::ZIPFit)   = fit.loglik
_loadings(fit::ZINBFit) = fit.Λc
_loglik(fit::ZINBFit)   = fit.loglik
_loadings(fit::ZIPCovFit) = fit.Λc
_loglik(fit::ZIPCovFit)   = fit.loglik
_loadings(fit::ZINBCovFit) = fit.Λc
_loglik(fit::ZINBCovFit)   = fit.loglik

function _nparams(fit::ZIPFit)
    p, K = size(fit.Λc)
    return 2p + (p * K - div(K * (K - 1), 2))        # βz + βc + Λc
end
function _nparams(fit::ZINBFit)
    p, K = size(fit.Λc)
    return 2p + (p * K - div(K * (K - 1), 2)) + 1     # βz + βc + Λc + r
end
function _nparams(fit::ZIPCovFit)
    p, K = size(fit.Λc)
    q_free = count(!, fit.γ_fixed)
    return 2p + 2q_free + (p * K - div(K * (K - 1), 2))  # βz + γz + βc + γc + Λc
end
function _nparams(fit::ZINBCovFit)
    p, K = size(fit.Λc)
    q_free = count(!, fit.γ_fixed)
    return 2p + 2q_free + (p * K - div(K * (K - 1), 2)) + 1  # + shared log r
end

"""
    getLV(fit::ZIPFit, Y; rotate=true, offset=nothing) -> n×K matrix

Conditional latent scores for a ZIP fit: the per-site two-part Laplace mode `ẑₛ`
(structural-zero / occurrence part intercept-only, so only the count part loads on `z`).

On a fit made with an `offset` the mode search adds it to the count / positive-part
predictor `η^c`, as at fit time: the stored training offset (`fit.offset`) when `Y` has
the training size, otherwise the `offset` you pass (a p×n matrix, a scalar or a length-p
vector). New units from an offset fit without an `offset` are refused.
"""
function getLV(fit::ZIPFit, Y::AbstractMatrix{<:Real}; rotate::Bool = true,
               offset = nothing)
    p, n = size(Y); K = size(fit.Λc, 2)
    O = _laplace_prediction_offset(fit.offset, Y, offset, nothing, "getLV"; maskable = false)
    Λz = zeros(p, K)
    Z = Matrix{Float64}(undef, K, n)
    @inbounds for s in 1:n
        Z[:, s] = _twopart_mode(ZIPoisson(), view(Y, :, s), Λz, fit.Λc, fit.βz, fit.βc;
                                offsetc = O === nothing ? nothing : view(O, :, s))
    end
    Zt = permutedims(Z)
    return rotate ? Zt * _svd_rotation(fit.Λc) : Zt
end

"""
    getLV(fit::ZIPCovFit, Y, X; rotate=true) -> n×K matrix

Conditional latent modes under dual offsets `Oz = Xγz`, `Oc = Xγc` (`Λ_z = 0`).
"""
function getLV(fit::ZIPCovFit, Y::AbstractMatrix{<:Real}, X::AbstractArray{<:Real, 3};
               rotate::Bool = true)
    p, n = size(Y); K = size(fit.Λc, 2)
    size(X, 1) == p && size(X, 2) == n ||
        throw(DimensionMismatch("X must be (p, n, q); got $(size(X))"))
    Oz = _build_offset(X, fit.γz)
    Oc = _build_offset(X, fit.γc)
    Λz = zeros(p, K)
    Z = Matrix{Float64}(undef, K, n)
    @inbounds for s in 1:n
        Z[:, s] = _twopart_mode(ZIPoisson(), view(Y, :, s), Λz, fit.Λc, fit.βz, fit.βc;
                                offsetz = view(Oz, :, s), offsetc = view(Oc, :, s))
    end
    Zt = permutedims(Z)
    return rotate ? Zt * _svd_rotation(fit.Λc) : Zt
end

"""
    getLV(fit::ZINBFit, Y; rotate=true, offset=nothing) -> n×K matrix

Conditional latent scores for a ZINB fit: the per-site two-part Laplace mode `ẑₛ`
(structural-zero / occurrence part intercept-only, so only the count part loads on `z`).

On a fit made with an `offset` the mode search adds it to the count / positive-part
predictor `η^c`, as at fit time: the stored training offset (`fit.offset`) when `Y` has
the training size, otherwise the `offset` you pass (a p×n matrix, a scalar or a length-p
vector). New units from an offset fit without an `offset` are refused.
"""
function getLV(fit::ZINBFit, Y::AbstractMatrix{<:Real}; rotate::Bool = true,
               offset = nothing)
    p, n = size(Y); K = size(fit.Λc, 2)
    O = _laplace_prediction_offset(fit.offset, Y, offset, nothing, "getLV"; maskable = false)
    Λz = zeros(p, K)
    Z = Matrix{Float64}(undef, K, n)
    @inbounds for s in 1:n
        Z[:, s] = _twopart_mode(ZINB(fit.r), view(Y, :, s), Λz, fit.Λc, fit.βz, fit.βc;
                                offsetc = O === nothing ? nothing : view(O, :, s))
    end
    Zt = permutedims(Z)
    return rotate ? Zt * _svd_rotation(fit.Λc) : Zt
end

"""
    getLV(fit::ZINBCovFit, Y, X; rotate=true) -> n×K matrix

Conditional latent modes under dual offsets `Oz = Xγz`, `Oc = Xγc` (`Λ_z = 0`)
and the shared scalar `r`.
"""
function getLV(fit::ZINBCovFit, Y::AbstractMatrix{<:Real}, X::AbstractArray{<:Real, 3};
               rotate::Bool = true)
    p, n = size(Y); K = size(fit.Λc, 2)
    size(X, 1) == p && size(X, 2) == n ||
        throw(DimensionMismatch("X must be (p, n, q); got $(size(X))"))
    Oz = _build_offset(X, fit.γz)
    Oc = _build_offset(X, fit.γc)
    Λz = zeros(p, K)
    Z = Matrix{Float64}(undef, K, n)
    @inbounds for s in 1:n
        Z[:, s] = _twopart_mode(ZINB(fit.r), view(Y, :, s), Λz, fit.Λc, fit.βz, fit.βc;
                                offsetz = view(Oz, :, s), offsetc = view(Oc, :, s))
    end
    Zt = permutedims(Z)
    return rotate ? Zt * _svd_rotation(fit.Λc) : Zt
end

"""
    predict(fit::ZIPFit, Y; type=:response) -> p×n matrix

`:link` = count log-mean predictor `η^c`; `:zeroinfl` = structural-zero
probability `π = logistic(β^z)`; `:mean` = the count mean `μ = exp(η^c)`;
`:response` = unconditional mean `(1−π)·μ`.

On a fit made with an `offset`, `η^c` includes it: the stored training offset
(`fit.offset`) when `Y` has the training size, otherwise the `offset` you pass.
New units from an offset fit without an `offset` are refused (see [`getLV`](@ref)).
"""
function predict(fit::ZIPFit, Y::AbstractMatrix{<:Real}; type::Symbol = :response,
                 offset = nothing)
    _check_twopart_support("predict", Y, _tp_count_ok, "non-negative integer counts")
    type in (:response, :zeroinfl, :mean, :link) ||
        throw(ArgumentError("type must be :response, :zeroinfl, :mean, or :link; got :$type"))
    p, n = size(Y)
    O = _laplace_prediction_offset(fit.offset, Y, offset, nothing, "predict"; maskable = false)
    Z = getLV(fit, Y; rotate = false, offset = O)
    ηc = fit.βc .+ fit.Λc * Z'
    O === nothing || (ηc .+= O)
    type === :link && return ηc
    π = inv.(1 .+ exp.(-fit.βz))
    type === :zeroinfl && return repeat(π, 1, n)
    μ = exp.(ηc)
    type === :mean && return μ
    return (1 .- π) .* μ
end

"""
    predict(fit::ZINBFit, Y; type=:response) -> p×n matrix

As [`predict(::ZIPFit, …)`](@ref); `:mean` is the NB2 count mean `μ`, `:response`
the unconditional mean `(1−π)·μ`.

On a fit made with an `offset`, `η^c` includes it: the stored training offset
(`fit.offset`) when `Y` has the training size, otherwise the `offset` you pass.
New units from an offset fit without an `offset` are refused (see [`getLV`](@ref)).
"""
function predict(fit::ZINBFit, Y::AbstractMatrix{<:Real}; type::Symbol = :response,
                 offset = nothing)
    _check_twopart_support("predict", Y, _tp_count_ok, "non-negative integer counts")
    type in (:response, :zeroinfl, :mean, :link) ||
        throw(ArgumentError("type must be :response, :zeroinfl, :mean, or :link; got :$type"))
    p, n = size(Y)
    O = _laplace_prediction_offset(fit.offset, Y, offset, nothing, "predict"; maskable = false)
    Z = getLV(fit, Y; rotate = false, offset = O)
    ηc = fit.βc .+ fit.Λc * Z'
    O === nothing || (ηc .+= O)
    type === :link && return ηc
    π = inv.(1 .+ exp.(-fit.βz))
    type === :zeroinfl && return repeat(π, 1, n)
    μ = exp.(ηc)
    type === :mean && return μ
    return (1 .- π) .* μ
end

# Dunn–Smyth residuals for the zero-inflated CDF F(k) = π + (1−π)·F_count(k).
function _zi_residuals(π::AbstractVector, ηc::AbstractMatrix, Y::AbstractMatrix,
                       countdist, rng::AbstractRNG)
    p, n = size(Y)
    R = Matrix{Float64}(undef, p, n)
    @inbounds for s in 1:n, t in 1:p
        πt = π[t]; y = Int(Y[t, s])
        d = countdist(exp(ηc[t, s]))
        if y == 0
            lo = 0.0
            hi = πt + (1 - πt) * cdf(d, 0)
            clo = 1.0
            chi = (1 - πt) * ccdf(d, 0)
            lm = log(hi)
        else
            lo = πt + (1 - πt) * cdf(d, y - 1)
            hi = πt + (1 - πt) * cdf(d, y)
            clo = (1 - πt) * ccdf(d, y - 1)
            chi = (1 - πt) * ccdf(d, y)
            lm = log1p(-πt) + logpdf(d, y)
        end
        R[t, s] = _ds_z(lo, hi, clo, chi, rand(rng); lmass = lm)
    end
    return R
end

"""
    residuals(fit::ZIPFit, Y; rng=Random.default_rng()) -> p×n matrix

Dunn–Smyth randomized quantile residuals under the zero-inflated CDF
`F(k) = π + (1−π)·F_Poisson(k)`.

On a fit made with an `offset` the count / positive-part mean includes it, by the same
rule as [`predict`](@ref).
"""
function residuals(fit::ZIPFit, Y::AbstractMatrix{<:Real};
                   rng::AbstractRNG = Random.default_rng(), offset = nothing)
    _check_twopart_support("residuals", Y, _tp_count_ok, "non-negative integer counts")
    O = _laplace_prediction_offset(fit.offset, Y, offset, nothing, "residuals"; maskable = false)
    Z = getLV(fit, Y; rotate = false, offset = O)
    ηc = fit.βc .+ fit.Λc * Z'
    O === nothing || (ηc .+= O)
    π = inv.(1 .+ exp.(-fit.βz))
    return _zi_residuals(π, ηc, Y, μ -> Poisson(μ), rng)
end

"""
    residuals(fit::ZINBFit, Y; rng=Random.default_rng()) -> p×n matrix

Dunn–Smyth randomized quantile residuals under `F(k) = π + (1−π)·F_NB2(k)`.

On a fit made with an `offset` the count / positive-part mean includes it, by the same
rule as [`predict`](@ref).
"""
function residuals(fit::ZINBFit, Y::AbstractMatrix{<:Real};
                   rng::AbstractRNG = Random.default_rng(), offset = nothing)
    _check_twopart_support("residuals", Y, _tp_count_ok, "non-negative integer counts")
    O = _laplace_prediction_offset(fit.offset, Y, offset, nothing, "residuals"; maskable = false)
    Z = getLV(fit, Y; rotate = false, offset = O)
    ηc = fit.βc .+ fit.Λc * Z'
    O === nothing || (ηc .+= O)
    π = inv.(1 .+ exp.(-fit.βz)); r = fit.r
    return _zi_residuals(π, ηc, Y, μ -> _NB2Mean(μ, r), rng)
end

function Base.show(io::IO, ::MIME"text/plain", fit::ZIPFit)
    p, K = size(fit.Λc)
    println(io, "Zero-inflated Poisson GLLVM fit (two-part)")
    println(io, "  responses p = ", p, ", latent factors K = ", K)
    println(io, "  logLik = ", round(fit.loglik; sigdigits = 7),
            ", AIC = ", round(aic(fit); sigdigits = 7))
    print(io,   "  converged = ", fit.converged, " (", fit.iterations, " iterations)")
end

function Base.show(io::IO, ::MIME"text/plain", fit::ZINBFit)
    p, K = size(fit.Λc)
    println(io, "Zero-inflated NB GLLVM fit (two-part)")
    println(io, "  responses p = ", p, ", latent factors K = ", K,
            ", dispersion r = ", round(fit.r; sigdigits = 4))
    println(io, "  logLik = ", round(fit.loglik; sigdigits = 7),
            ", AIC = ", round(aic(fit); sigdigits = 7))
    print(io,   "  converged = ", fit.converged, " (", fit.iterations, " iterations)")
end

# ---------------------------------------------------------------------------
# Zero-inflated binomial post-fit (ZIB: structural zero × Binomial(N, μ) count,
# μ = logistic(η^c), N trials fixed — no dispersion). Mirrors ZINB, swapping the
# NB2 count for Binomial(N, μ). Unconditional mean is (1−π)·N·μ.
# ---------------------------------------------------------------------------

_loadings(fit::ZIBFit) = fit.Λc
_loglik(fit::ZIBFit)   = fit.loglik
_loadings(fit::ZIBCovFit) = fit.Λc
_loglik(fit::ZIBCovFit)   = fit.loglik

function _nparams(fit::ZIBFit)
    p, K = size(fit.Λc)
    return 2p + (p * K - div(K * (K - 1), 2))        # βz + βc + Λc (N fixed, no dispersion)
end
function _nparams(fit::ZIBCovFit)
    p, K = size(fit.Λc)
    q_free = count(!, fit.γ_fixed)
    return 2p + 2q_free + (p * K - div(K * (K - 1), 2))  # βz + γz + βc + γc + Λc (N fixed)
end

"""
    getLV(fit::ZIBFit, Y; rotate=true, offset=nothing) -> n×K matrix

Conditional latent scores for a ZIB fit: the per-site two-part Laplace mode `ẑₛ`
(structural-zero / occurrence part intercept-only, so only the count part loads on `z`).

On a fit made with an `offset` the mode search adds it to the count / positive-part
predictor `η^c`, as at fit time: the stored training offset (`fit.offset`) when `Y` has
the training size, otherwise the `offset` you pass (a p×n matrix, a scalar or a length-p
vector). New units from an offset fit without an `offset` are refused.
"""
function getLV(fit::ZIBFit, Y::AbstractMatrix{<:Real}; rotate::Bool = true,
               offset = nothing)
    p, n = size(Y); K = size(fit.Λc, 2)
    O = _laplace_prediction_offset(fit.offset, Y, offset, nothing, "getLV"; maskable = false)
    Λz = zeros(p, K)
    Z = Matrix{Float64}(undef, K, n)
    @inbounds for s in 1:n
        Z[:, s] = _twopart_mode(ZIB(fit.N), view(Y, :, s), Λz, fit.Λc, fit.βz, fit.βc;
                                offsetc = O === nothing ? nothing : view(O, :, s))
    end
    Zt = permutedims(Z)
    return rotate ? Zt * _svd_rotation(fit.Λc) : Zt
end

"""
    getLV(fit::ZIBCovFit, Y, X; rotate=true) -> n×K matrix

Conditional latent modes under dual offsets `Oz = Xγz`, `Oc = Xγc` (`Λ_z = 0`)
with shared scalar trials `N`.
"""
function getLV(fit::ZIBCovFit, Y::AbstractMatrix{<:Real}, X::AbstractArray{<:Real, 3};
               rotate::Bool = true)
    p, n = size(Y); K = size(fit.Λc, 2)
    size(X, 1) == p && size(X, 2) == n ||
        throw(DimensionMismatch("X must be (p, n, q); got $(size(X))"))
    Oz = _build_offset(X, fit.γz)
    Oc = _build_offset(X, fit.γc)
    Λz = zeros(p, K)
    Z = Matrix{Float64}(undef, K, n)
    @inbounds for s in 1:n
        Z[:, s] = _twopart_mode(ZIB(fit.N), view(Y, :, s), Λz, fit.Λc, fit.βz, fit.βc;
                                offsetz = view(Oz, :, s), offsetc = view(Oc, :, s))
    end
    Zt = permutedims(Z)
    return rotate ? Zt * _svd_rotation(fit.Λc) : Zt
end

"""
    predict(fit::ZIBFit, Y; type=:response) -> p×n matrix

`:link` = count success-logit predictor `η^c`; `:zeroinfl` = structural-zero
probability `π = logistic(β^z)`; `:mean` = the binomial mean `N·μ`
(`μ = logistic(η^c)`); `:response` = unconditional mean `(1−π)·N·μ`.

On a fit made with an `offset`, `η^c` includes it: the stored training offset
(`fit.offset`) when `Y` has the training size, otherwise the `offset` you pass.
New units from an offset fit without an `offset` are refused (see [`getLV`](@ref)).
"""
function predict(fit::ZIBFit, Y::AbstractMatrix{<:Real}; type::Symbol = :response,
                 offset = nothing)
    type in (:response, :zeroinfl, :mean, :link) ||
        throw(ArgumentError("type must be :response, :zeroinfl, :mean, or :link; got :$type"))
    p, n = size(Y)
    O = _laplace_prediction_offset(fit.offset, Y, offset, nothing, "predict"; maskable = false)
    Z = getLV(fit, Y; rotate = false, offset = O)
    ηc = fit.βc .+ fit.Λc * Z'
    O === nothing || (ηc .+= O)
    type === :link && return ηc
    π = inv.(1 .+ exp.(-fit.βz))
    type === :zeroinfl && return repeat(π, 1, n)
    μ = inv.(1 .+ exp.(-ηc))                          # logit link for the count part
    type === :mean && return fit.N .* μ
    return (1 .- π) .* (fit.N .* μ)
end

"""
    residuals(fit::ZIBFit, Y; rng=Random.default_rng()) -> p×n matrix

Dunn–Smyth randomized quantile residuals under the zero-inflated CDF
`F(k) = π + (1−π)·F_Binomial(N,μ)(k)`.

On a fit made with an `offset` the count / positive-part mean includes it, by the same
rule as [`predict`](@ref).
"""
function residuals(fit::ZIBFit, Y::AbstractMatrix{<:Real};
                   rng::AbstractRNG = Random.default_rng(), offset = nothing)
    p, n = size(Y)
    O = _laplace_prediction_offset(fit.offset, Y, offset, nothing, "residuals"; maskable = false)
    Z = getLV(fit, Y; rotate = false, offset = O)
    ηc = fit.βc .+ fit.Λc * Z'
    O === nothing || (ηc .+= O)
    π = inv.(1 .+ exp.(-fit.βz))
    R = Matrix{Float64}(undef, p, n)
    @inbounds for s in 1:n, t in 1:p
        πt = π[t]; y = Int(Y[t, s])
        μ = inv(1 + exp(-ηc[t, s]))
        d = Binomial(fit.N, μ)
        if y == 0
            lo = 0.0
            hi = πt + (1 - πt) * cdf(d, 0)
            clo = 1.0
            chi = (1 - πt) * ccdf(d, 0)
            lm = log(hi)
        else
            lo = πt + (1 - πt) * cdf(d, y - 1)
            hi = πt + (1 - πt) * cdf(d, y)
            clo = (1 - πt) * ccdf(d, y - 1)
            chi = (1 - πt) * ccdf(d, y)
            lm = log1p(-πt) + logpdf(d, y)
        end
        R[t, s] = _ds_z(lo, hi, clo, chi, rand(rng); lmass = lm)
    end
    return R
end

function Base.show(io::IO, ::MIME"text/plain", fit::ZIBFit)
    p, K = size(fit.Λc)
    println(io, "Zero-inflated binomial GLLVM fit (two-part)")
    println(io, "  responses p = ", p, ", latent factors K = ", K, ", trials N = ", fit.N)
    println(io, "  logLik = ", round(fit.loglik; sigdigits = 7),
            ", AIC = ", round(aic(fit); sigdigits = 7))
    print(io,   "  converged = ", fit.converged, " (", fit.iterations, " iterations)")
end

# ---------------------------------------------------------------------------
# gllvmTMB zi_* twin post-fit (ZiFit: observed-curvature Laplace, per-trait φ/N).
# Mirrors ZIP / ZINB / ZIB predict types; loadings and count intercepts match R names.
# ---------------------------------------------------------------------------

_loadings(fit::ZiFit) = fit.Λ
_loglik(fit::ZiFit)   = fit.loglik

function _nparams(fit::ZiFit)
    p, K = size(fit.Λ)
    rr = p * K - div(K * (K - 1), 2)
    base = 2p + rr
    return fit.family === :zi_nbinom2 ? base + p : base
end

StatsAPI.coef(fit::ZiFit) = vcat(fit.logit_zi, fit.β)

"""
    getLV(fit::ZiFit, Y; rotate=true) -> n×K matrix

Conditional latent scores for a gllvmTMB-style `zi_*` fit: per-site Laplace mode
with intercept-only structural zeros (`Λ_z = 0`).

For `zi_binomial` the mode uses the trials matrix stored on the fit, so `Y` must have
that same size; a different size raises `DimensionMismatch`.
"""
function getLV(fit::ZiFit, Y::AbstractMatrix{<:Real}; rotate::Bool = true)
    _zi_check_trials(fit, Y)
    p, n = size(Y)
    K = size(fit.Λ, 2)
    Λz = zeros(p, K)
    Z = Matrix{Float64}(undef, K, n)
    @inbounds for s in 1:n
        fam = _zi_site_family(fit, s)
        Z[:, s] = _twopart_mode(fam, view(Y, :, s), Λz, fit.Λ, fit.logit_zi, fit.β)
    end
    Zt = permutedims(Z)
    return rotate ? Zt * _svd_rotation(fit.Λ) : Zt
end

"""
    predict(fit::ZiFit, Y; type=:response) -> p×n matrix

`:link` = count linear predictor `η^c`; `:zeroinfl` = structural-zero probability
`π`; `:mean` = the count mean (`exp(η^c)` for Poisson/NB2, `N·μ` for binomial);
`:response` = unconditional mean `(1−π)·μ_count`.

For `zi_binomial`, `:link`, `:mean` and `:response` use the trials matrix stored
on the fit (the latent mode depends on it), so `Y` must have that same size; a
different size raises `DimensionMismatch`. `:zeroinfl` does not depend on the
trials and follows `size(Y)`.
"""
function predict(fit::ZiFit, Y::AbstractMatrix{<:Real}; type::Symbol = :response)
    type in (:response, :zeroinfl, :mean, :link) ||
        throw(ArgumentError("type must be :response, :zeroinfl, :mean, or :link; got :$type"))
    π = fit.zi
    type === :zeroinfl && return repeat(π, 1, size(Y, 2))
    Z = getLV(fit, Y; rotate = false)
    ηc = fit.β .+ fit.Λ * Z'
    type === :link && return ηc
    μ = if fit.family === :zi_binomial
        inv.(1 .+ exp.(-ηc))
    else
        exp.(ηc)
    end
    if fit.family === :zi_binomial
        μ = fit.trials .* μ
    end
    type === :mean && return μ
    return (1 .- π) .* μ
end

"""
    residuals(fit::ZiFit, Y; rng=Random.default_rng()) -> p×n matrix

Dunn–Smyth randomized quantile residuals under the zero-inflated count CDF.
For `zi_binomial`, `Y` must have the size of the fitted trials matrix, as in
[`getLV`](@ref).
"""
function residuals(fit::ZiFit, Y::AbstractMatrix{<:Real};
                   rng::AbstractRNG = Random.default_rng())
    p, n = size(Y)
    Z = getLV(fit, Y; rotate = false)
    ηc = fit.β .+ fit.Λ * Z'
    R = Matrix{Float64}(undef, p, n)
    @inbounds for s in 1:n, t in 1:p
        πt = fit.zi[t]
        y = Int(round(Y[t, s]))
        μ = if fit.family === :zi_binomial
            inv(1 + exp(-ηc[t, s]))
        else
            exp(ηc[t, s])
        end
        d = if fit.family === :zi_poisson
            Poisson(μ)
        elseif fit.family === :zi_nbinom2
            _NB2Mean(μ, fit.phi[t])          # exact at a large size, as for ZINBFit
        else
            Nt = fit.trials[t, s]
            Binomial(Nt, μ)
        end
        if y == 0
            lo = 0.0
            hi = πt + (1 - πt) * cdf(d, 0)
            clo = 1.0
            chi = (1 - πt) * ccdf(d, 0)
            lm = log(hi)
        else
            lo = πt + (1 - πt) * cdf(d, y - 1)
            hi = πt + (1 - πt) * cdf(d, y)
            clo = (1 - πt) * ccdf(d, y - 1)
            chi = (1 - πt) * ccdf(d, y)
            lm = log1p(-πt) + logpdf(d, y)
        end
        R[t, s] = _ds_z(lo, hi, clo, chi, rand(rng); lmass = lm)
    end
    return R
end

function Base.show(io::IO, ::MIME"text/plain", fit::ZiFit)
    p, K = size(fit.Λ)
    println(io, "gllvmTMB zi_* GLLVM fit (", fit.family, ")")
    println(io, "  responses p = ", p, ", latent factors K = ", K)
    println(io, "  logLik = ", round(fit.loglik; sigdigits = 7),
            ", AIC = ", round(aic(fit); sigdigits = 7))
    print(io,   "  converged = ", fit.converged, " (", fit.iterations, " iterations)")
end

# ---------------------------------------------------------------------------
# Student-t post-fit (identity link, fixed or per-trait ν and σ).
# ---------------------------------------------------------------------------

_loadings(fit::StudentTFit) = fit.Λ
_loglik(fit::StudentTFit)   = fit.loglik

function _studentt_site_fams(fit::StudentTFit)
    p = size(fit.Λ, 1)
    σ, ν = fit.σ, fit.ν
    if σ isa AbstractVector && ν isa AbstractVector
        return [StudentTFamily(ν[t], σ[t]) for t in 1:p]
    elseif σ isa AbstractVector
        return [StudentTFamily(ν, σ[t]) for t in 1:p]
    elseif ν isa AbstractVector
        return [StudentTFamily(ν[t], σ) for t in 1:p]
    else
        return [StudentTFamily(ν, σ) for t in 1:p]
    end
end

"""
    getLV(fit::StudentTFit, Y; rotate=true) -> n×K matrix

Conditional latent-variable scores: the per-site Laplace mode `ẑₛ` at the fitted
`ν` and `σ`. With per-trait `ν` or `σ` the search repeats with 20 times the iterations
where the first pass did not converge, as the fitted likelihood does; if a site still has
no converged mode a warning gives the number of such sites.
"""
function getLV(fit::StudentTFit, Y::AbstractMatrix{<:Real}; rotate::Bool = true)
    p, n = size(Y)
    K = size(fit.Λ, 2)
    ones_p = ones(Int, p)
    Z = Matrix{Float64}(undef, K, n)
    fams = _studentt_site_fams(fit)
    shared = fit.σ isa Real && fit.ν isa Real
    nfail = 0
    @inbounds for s in 1:n
        if shared
            Z[:, s] = _laplace_mode(fams[1], view(Y, :, s), ones_p, fit.Λ, fit.β, fit.link)
        else
            y = view(Y, :, s)
            z, ok = _studentt_grouped_mode(fams, y, ones_p, fit.Λ, fit.β, fit.link)
            # The same retry as `_studentt_grouped_loglik_site`, so the score is the fit's mode.
            ok || ((z, ok) = _studentt_grouped_mode(fams, y, ones_p, fit.Λ, fit.β, fit.link;
                                                    maxiter = 2000))
            ok || (nfail += 1)
            Z[:, s] = z
        end
    end
    nfail > 0 && @warn "getLV(::StudentTFit): the latent mode did not converge at $nfail of $n " *
                       "sites; the scores there are not reliable"
    Zt = permutedims(Z)
    return rotate ? Zt * _svd_rotation(fit.Λ) : Zt
end

"""
    predict(fit::StudentTFit, Y; type=:response) -> p×n matrix

`:link` and `:response` both return the location `η = β + Λ ẑ` (identity link).
"""
function predict(fit::StudentTFit, Y::AbstractMatrix{<:Real}; type::Symbol = :response)
    type in (:link, :response) ||
        throw(ArgumentError("type must be :link or :response; got :$type"))
    Z = getLV(fit, Y; rotate = false)
    return fit.β .+ fit.Λ * Z'
end

"""
    residuals(fit::StudentTFit, Y; type=:dunnsmyth, rng=Random.default_rng()) -> p×n matrix

`:dunnsmyth` randomized quantile residuals under the fitted location–scale t;
`:pearson` returns `(Y − μ) / σ`.
"""
function residuals(fit::StudentTFit, Y::AbstractMatrix{<:Real};
                   type::Symbol = :dunnsmyth, rng::AbstractRNG = Random.default_rng())
    type in (:dunnsmyth, :pearson) ||
        throw(ArgumentError("type must be :dunnsmyth or :pearson; got :$type"))
    p, n = size(Y)
    μ = predict(fit, Y; type = :response)
    σ_vec = fit.σ isa Real ? fill(fit.σ, p) : fit.σ
    ν_vec = fit.ν isa Real ? fill(fit.ν, p) : fit.ν
    if type === :pearson
        return (Y .- μ) ./ σ_vec
    end
    R = Matrix{Float64}(undef, p, n)
    @inbounds for s in 1:n, t in 1:p
        u = cdf(TDist(ν_vec[t]), (Y[t, s] - μ[t, s]) / σ_vec[t])
        R[t, s] = quantile(Normal(), clamp(u, 1e-12, 1 - 1e-12))
    end
    return R
end

# ---------------------------------------------------------------------------
# Tweedie post-fit (compound Poisson–Gamma, power 1 < p < 2; mean μ = exp(η),
# dispersion φ, Var = φ μ^p; point mass at 0 plus a positive continuous part).
# Scalar-μ family, mirroring Gamma; the Tweedie CDF is mixed (atom at 0 + density
# for y>0), so the Dunn–Smyth residual randomises the jump at 0 and is the
# deterministic PIT on the positive part.
# ---------------------------------------------------------------------------

_loadings(fit::TweedieFit) = fit.Λ
_loglik(fit::TweedieFit)   = fit.loglik

function _nparams(fit::TweedieFit)
    p, K = size(fit.Λ)
    return p + (p * K - div(K * (K - 1), 2)) + 2       # β + Λ + dispersion φ + power p
end

"""
    getLV(fit::TweedieFit, Y; rotate=true, mask=nothing, offset=nothing) -> n×K matrix

Conditional latent-variable scores for a Tweedie fit: the per-site Laplace mode
`ẑₛ` (computed at the fitted dispersion `φ` and power `p`). `Y` is the p×n matrix
of non-negative reals; `rotate=true` applies the canonical [`rotation`](@ref).

On a fit made with an `offset`, the mode search includes it: the stored training offset
(`fit.offset`) when `Y` has the training size, otherwise the `offset` you pass. New units
from an offset fit without an `offset` are refused, as for the other Laplace fits.
"""
function getLV(fit::TweedieFit, Y::AbstractMatrix{<:Real}; rotate::Bool = true,
               mask = nothing, offset = nothing)
    p, n = size(Y)
    O = _laplace_prediction_offset(fit.offset, Y, offset, mask, "getLV")
    K = size(fit.Λ, 2)
    fam = TweedieED(fit.φ, fit.p)
    ones_p = ones(Int, p)
    Z = Matrix{Float64}(undef, K, n)
    @inbounds for s in 1:n
        mi = mask === nothing ? nothing : view(mask, :, s)
        oi = O === nothing ? nothing : view(O, :, s)
        Z[:, s] = _laplace_mode(fam, view(Y, :, s), ones_p, fit.Λ, fit.β, fit.link;
                                mask = mi, offset = oi)
    end
    Zt = permutedims(Z)
    return rotate ? Zt * _svd_rotation(fit.Λ) : Zt
end

"""
    predict(fit::TweedieFit, Y; type=:response, offset=nothing) -> p×n matrix

In-sample fitted values at the Laplace mode: `type=:link` returns `η = β + offset + Λ ẑ`;
`type=:response` the inverse-link fitted means `linkinv(link, η) = exp(η)`
(non-negative reals). On a fit made with an `offset`, `η` includes it: the stored training
offset when `Y` has the training size, otherwise the `offset` you pass (see [`getLV`](@ref)).

For links other than the identity link, the response-scale value is computed from `η` clamped to [-30, 30]; gllvmTMB returns the unclamped inverse link, so the two differ only when |η| > 30.
"""
function predict(fit::TweedieFit, Y::AbstractMatrix{<:Real}; type::Symbol = :response,
                 offset = nothing)
    type in (:link, :response) ||
        throw(ArgumentError("type must be :link or :response; got :$type"))
    O = _laplace_prediction_offset(fit.offset, Y, offset, nothing, "predict")
    Z = getLV(fit, Y; rotate = false, offset = O)
    η = fit.β .+ fit.Λ * Z'
    O === nothing || (η .+= O)
    type === :link && return η
    return linkinv.(Ref(fit.link), _clamp_eta.(Ref(fit.link), η))
end

"""
    residuals(fit::TweedieFit, Y; type=:dunnsmyth, rng=Random.default_rng(), offset=nothing) -> p×n matrix

Conditional residuals for a Tweedie fit. The Tweedie CDF has an atom at `0` plus a
continuous positive part, so the `:dunnsmyth` randomized quantile residual draws
`u` uniform on `[0, F(0)]` at `y=0` and is the deterministic PIT `Φ⁻¹(F(y))` for
`y>0` — ≈ N(0,1) under a correct model (pass a fixed `rng` to reproduce). `:pearson`
returns `(Y − μ) / √(φ μ^p)`.

!!! note "Dunn–Smyth values are capped at ±7.034"
    Unlike the other families (#767), the Tweedie `:dunnsmyth` residual is clamped:
    `u` is limited to `[1e-12, 1 − 1e-12]` before `Φ⁻¹`, so `|z| ≤ Φ⁻¹(1 − 1e-12) ≈ 7.034`.
    The Tweedie CDF is a 200-point Simpson quadrature with no upper-tail CDF, so a tail
    probability below about `1e-12` is under its resolution; two gross outliers can
    therefore both show exactly `±7.034`. Use `|z| ≳ 7` as an outlier flag, not as a measure
    of how extreme the observation is.
"""
function residuals(fit::TweedieFit, Y::AbstractMatrix{<:Real};
                   type::Symbol = :dunnsmyth, rng::AbstractRNG = Random.default_rng(),
                   offset = nothing)
    type in (:dunnsmyth, :pearson) ||
        throw(ArgumentError("type must be :dunnsmyth or :pearson; got :$type"))
    p, n = size(Y)
    φ = fit.φ; pw = fit.p
    μ = predict(fit, Y; type = :response, offset = offset)
    if type === :pearson
        return (Y .- μ) ./ sqrt.(φ .* μ .^ pw)
    end
    R = Matrix{Float64}(undef, p, n)
    @inbounds for s in 1:n, t in 1:p
        if Y[t, s] <= 0
            F0 = exp(tweedie_logpdf(0.0, μ[t, s], φ, pw))   # P(Y = 0) (the atom)
            u = F0 * rand(rng)
        else
            u = tweedie_cdf(float(Y[t, s]), μ[t, s], φ, pw) # atom + positive-part CDF
        end
        # Deliberately still capped at +-7.034 (#767): `tweedie_cdf` is a 200-point Simpson
        # quadrature with no upper-tail CDF, so a tail below about 1e-12 is under its
        # resolution and a larger |z| would be noise, not a more extreme residual.
        R[t, s] = quantile(Normal(), clamp(u, 1e-12, 1 - 1e-12))
    end
    return R
end

function _tweedie_grouped_phivec(fit::Union{TweedieGroupedFit, TweediePerTraitPowerFit}, p::Integer)
    return [fit.φ[fit.group[t]] for t in 1:p]
end
_tweedie_grouped_powervec(fit::TweedieGroupedFit, p::Integer) = fill(fit.power, p)
_tweedie_grouped_powervec(fit::TweediePerTraitPowerFit, ::Integer) = fit.power

"""
    residuals(fit::TweedieGroupedFit, Y; type=:dunnsmyth, rng=Random.default_rng(),
              mask=nothing, offset=nothing) -> p×n matrix
    residuals(fit::TweediePerTraitPowerFit, Y; type=:dunnsmyth, rng=Random.default_rng(),
              mask=nothing, offset=nothing) -> p×n matrix

Conditional residuals for a grouped-dispersion Tweedie fit. Species `t` uses dispersion
`φ[group[t]]` at the shared `power`, or at its own `power[t]` for a
[`TweediePerTraitPowerFit`](@ref). The `:dunnsmyth` and `:pearson` definitions match
[`residuals(::TweedieFit, Y)`](@ref); cells with `mask[t, s] == false` are `NaN`.

`Y` may hold `missing`, as given to the fitter: those cells are unobserved, so the
residual there is `NaN` (as R returns `NA`).
"""
function residuals(fit::Union{TweedieGroupedFit, TweediePerTraitPowerFit},
                   Y::AbstractMatrix{<:Union{Missing, Real}};
                   type::Symbol = :dunnsmyth, rng::AbstractRNG = Random.default_rng(),
                   mask = nothing, offset = nothing)
    type in (:dunnsmyth, :pearson) ||
        throw(ArgumentError("type must be :dunnsmyth or :pearson; got :$type"))
    Y, mask = _postfit_observed(Y, mask, 1e-6)
    p, n = size(Y)
    pw = _tweedie_grouped_powervec(fit, p)
    φvec = _tweedie_grouped_phivec(fit, p)
    μ = predict(fit, Y; type = :response, mask = mask, offset = offset)
    if type === :pearson
        R = (Y .- μ) ./ [sqrt(φvec[t] * μ[t, s]^pw[t]) for t in 1:p, s in 1:n]
        if mask !== nothing
            @inbounds for s in 1:n, t in 1:p
                mask[t, s] || (R[t, s] = NaN)
            end
        end
        return R
    end
    R = Matrix{Float64}(undef, p, n)
    @inbounds for s in 1:n, t in 1:p
        if mask !== nothing && !mask[t, s]
            R[t, s] = NaN
        elseif Y[t, s] <= 0
            φ = φvec[t]
            F0 = exp(tweedie_logpdf(0.0, μ[t, s], φ, pw[t]))
            u = F0 * rand(rng)
            R[t, s] = quantile(Normal(), clamp(u, 1e-12, 1 - 1e-12))
        else
            φ = φvec[t]
            u = tweedie_cdf(float(Y[t, s]), μ[t, s], φ, pw[t])
            R[t, s] = quantile(Normal(), clamp(u, 1e-12, 1 - 1e-12))
        end
    end
    return R
end

function Base.show(io::IO, ::MIME"text/plain", fit::TweedieFit)
    p, K = size(fit.Λ)
    println(io, "Tweedie GLLVM fit")
    println(io, "  responses p = ", p, ", latent factors K = ", K,
            ", link = ", nameof(typeof(fit.link)),
            ", φ = ", round(fit.φ; sigdigits = 4), ", power = ", round(fit.p; sigdigits = 4))
    println(io, "  logLik = ", round(fit.loglik; sigdigits = 7),
            ", AIC = ", round(aic(fit); sigdigits = 7))
    print(io,   "  converged = ", fit.converged, " (", fit.iterations, " iterations)")
end

# ---------------------------------------------------------------------------
# Covariate-fit post-fit (GllvmCovFit: η = β + Xγ + Λẑ). Needs the (p,n,q) design
# `X` (and Binomial trial counts `N`) to rebuild the linear predictor.
# ---------------------------------------------------------------------------

_loadings(fit::GllvmCovFit) = fit.Λ
_loglik(fit::GllvmCovFit)   = fit.loglik

function _nparams(fit::GllvmCovFit)
    p, K = size(fit.Λ); q = count(!, fit.γ_fixed)
    return p + q + (p * K - div(K * (K - 1), 2)) + (isnan(fit.dispersion) ? 0 : 1)
end

"""
    getLV(fit::GllvmCovFit, Y, X; rotate=true, N=nothing, mask=nothing) -> n×K matrix

Conditional latent scores for a covariate fit: the per-site offset-aware Laplace
mode `ẑₛ` at `η = β + Xγ + Λz`. For a Binomial fit, `N` defaults to the trial
counts stored on the fit (all ones when none were stored); an `N` is required
when stored multi-trial counts do not match the number of sites. An explicit `N`
wins. The same rule applies to `predict(fit, Y, X)` and `fitted`.
`mask` (a p×n Bool matrix, `true` = observed; default derived from `missing` cells of `Y`)
keeps unobserved cells out of the per-site mode search, as the fitter does; `Y` may hold
`missing` (read as unobserved). With a complete `Y` and no `mask` nothing changes.
"""
function getLV(fit::GllvmCovFit, Y::AbstractMatrix{<:Union{Missing, Real}}, X::AbstractArray{<:Real, 3};
               rotate::Bool = true, N::Union{Nothing, AbstractMatrix} = nothing, mask = nothing)
    p, n = size(Y); K = size(fit.Λ, 2)
    _check_postfit_yn(p, n; N = N, X = X, caller = "getLV")
    Nm = N === nothing ? _cov_default_trials(fit, p, n) : N
    fam = _cov_family(fit.family, fit.dispersion)
    Y, msk = _cov_postfit_Y_mask(fam, Y, mask)
    O = _build_offset(X, fit.γ)
    Z = Matrix{Float64}(undef, K, n)
    @inbounds for s in 1:n
        η0 = fit.β .+ view(O, :, s)
        Z[:, s] = _laplace_mode_off(fam, view(Y, :, s), view(Nm, :, s), fit.Λ, η0, fit.link;
                                    mask = msk === nothing ? nothing : view(msk, :, s))
    end
    Zt = permutedims(Z)
    return rotate ? Zt * _svd_rotation(fit.Λ) : Zt
end

"""
    predict(fit::GllvmCovFit, Y; ...) -> p×n matrix

Refused when the fit estimated covariates: pass the same `(p, n, q)` design `X`
as in the three-argument [`predict(fit, Y, X)`](@ref).
"""
function predict(fit::GllvmCovFit, Y::AbstractMatrix{<:Union{Missing, Real}}; kwargs...)
    throw(ArgumentError(
        "this fit estimated fixed effects β; provide the same X to getLV, predict, fitted, or residuals"))
end

"""
    predict(fit::GllvmCovFit, Y, X; type=:response, N=nothing, mask=nothing) -> p×n matrix

`:link` = the linear predictor `η = β + Xγ + Λẑ`; `:response` (= `:mean`) = the
mean `μ = linkinv(link, η)` (a probability for Binomial, a positive mean for the
count/positive families).
`mask` (a p×n Bool matrix, `true` = observed; default derived from `missing` cells of `Y`)
keeps unobserved cells out of the per-site mode search, as the fitter does; `Y` may hold
`missing` (read as unobserved). With a complete `Y` and no `mask` nothing changes. A value is returned at every cell.

For links other than the identity link, the response-scale value is computed from `η` clamped to [-30, 30]; gllvmTMB returns the unclamped inverse link, so the two differ only when |η| > 30.
"""
function predict(fit::GllvmCovFit, Y::AbstractMatrix{<:Union{Missing, Real}}, X::AbstractArray{<:Real, 3};
                 type::Symbol = :response, N::Union{Nothing, AbstractMatrix} = nothing, mask = nothing)
    type in (:response, :mean, :link) ||
        throw(ArgumentError("type must be :response, :mean, or :link; got :$type"))
    Z = getLV(fit, Y, X; rotate = false, N = N, mask = mask)
    O = _build_offset(X, fit.γ)
    η = fit.β .+ O .+ fit.Λ * Z'
    type === :link && return η
    return linkinv.(Ref(fit.link), _clamp_eta.(Ref(fit.link), η))
end

"""
    fitted(fit::GllvmCovFit, Y, X; N=nothing, mask=nothing) -> p×n matrix of fitted means.

`mask` and `missing` cells of `Y` follow [`predict`](@ref).
"""
fitted(fit::GllvmCovFit, Y::AbstractMatrix{<:Union{Missing, Real}}, X::AbstractArray{<:Real, 3};
       N::Union{Nothing, AbstractMatrix} = nothing, mask = nothing) =
    predict(fit, Y, X; type = :response, N = N, mask = mask)

"""
    predict(fit::GllvmCovFit, X; type=:response) -> p×n matrix

Population-level (new-site) prediction at a covariate design `X` (`(p, n, q)`) with
the latent at its prior mean `z = 0` — the latent is not estimable at unseen sites.
`:link` returns the fixed-effect linear predictor `η = β + Xγ`; `:response`
(= `:mean`) the mean `μ = linkinv(link, η)`.

This two-argument `predict(fit, design)` route is distinct from
[`predict(fit, Y, X)`](@ref) above, which conditions on the response matrix and
returns in-sample predictions at the Laplace latent mode.

**New-site `predict(fit, design)` without `Y`** is implemented only for a small
set of fit types. Besides `GllvmCovFit`, see [`predict(::RRRFit, ::AbstractMatrix)`](@ref)
(`n×q` site matrix; latent axes deterministic in `X`), Destination-B grouped
records (`GroupedGaussianFit`, `PrecisionMultivariateFit`, `GroupedNonGaussianFit`,
`JointPhyloGroupedGaussianFit`; design-only population mean with random effects at
zero), and [`predict_spatial`](@ref) for spatial latent fits.

These types refuse the call with an `ArgumentError` that names the call to use for
conditional predictions, where one exists:

- `NBGroupedCovFit`, `BetaGroupedCovFit`, `GammaGroupedCovFit`,
  `BetaBinomialGroupedCovFit`, `OrdinalPerTraitCovFit`, `GllvmSpeciesCovFit` and
  `ConstrainedOrdinationFit`: `predict(fit, Y, design)`;
- `GllvmFit` and `GaussianPerVarFit`: `predict(fit, Y; X = design)`;
- `FourthCornerFit`: `predict(fit, Y, Xenv, TR)`;
- `ZIPCovFit`, `ZINBCovFit`, `ZIBCovFit` and `NB1GroupedCovFit`: no `predict` method
  for conditional predictions either.

For links other than the identity link, the response-scale value is computed from `η` clamped to [-30, 30]; gllvmTMB returns the unclamped inverse link, so the two differ only when |η| > 30.
"""
function predict(fit::GllvmCovFit, X::AbstractArray{<:Real, 3}; type::Symbol = :response)
    type in (:response, :mean, :link) ||
        throw(ArgumentError("type must be :response, :mean, or :link; got :$type"))
    O = _build_offset(X, fit.γ)
    η = fit.β .+ O
    type === :link && return η
    return linkinv.(Ref(fit.link), _clamp_eta.(Ref(fit.link), η))
end

function getLV(fit::GllvmCovFit, Y::AbstractMatrix{<:Real}; X = nothing,
               kwargs...)
    X === nothing && throw(ArgumentError(
        "this fit estimated fixed effects β; provide the same X to getLV, predict, fitted, or residuals"))
    getLV(fit, Y, X; kwargs...)
end

"""
    predict(fit::GllvmCovFit, Y; X = nothing, kwargs...) -> p×n matrix

Keyword form of [`predict(fit, Y, X)`](@ref). Omitting `X` (or passing
`X = nothing`) throws the same `ArgumentError` as the two-argument method:
this fit estimated fixed effects β; provide the same `X` to `getLV`,
`predict`, `fitted`, or `residuals`. When `X` is supplied, delegates to
`predict(fit, Y, X; kwargs...)`.
"""
function predict(fit::GllvmCovFit, Y::AbstractMatrix{<:Real}; X = nothing, kwargs...)
    X === nothing && throw(ArgumentError(
        "this fit estimated fixed effects β; provide the same X to getLV, predict, fitted, or residuals"))
    return predict(fit, Y, X; kwargs...)
end

"""
    fitted(fit::GllvmCovFit, Y; X = nothing, kwargs...) -> p×n matrix

Keyword form of [`fitted(fit, Y, X)`](@ref). Omitting `X` (or passing
`X = nothing`) throws the same `ArgumentError` as [`fitted(fit, Y)`](@ref) on
a covariate fit: this fit estimated fixed effects β; provide the same `X` to
`getLV`, `predict`, `fitted`, or `residuals`.
"""
function fitted(fit::GllvmCovFit, Y::AbstractMatrix{<:Real}; X = nothing, kwargs...)
    X === nothing && throw(ArgumentError(
        "this fit estimated fixed effects β; provide the same X to getLV, predict, fitted, or residuals"))
    return predict(fit, Y; X = X, type = :response, kwargs...)
end

"""
    residuals(fit::GllvmCovFit, Y; X = nothing, type=:dunnsmyth, rng=..., N=nothing) -> p×n matrix

Conditional residuals for a covariate fit at `η = β + Xγ + Λẑ`. Pass the same
`(p, n, q)` design `X` as at fit time (positional `residuals(fit, Y, X; …)` or
keyword `X = X`). Omitting `X` throws `ArgumentError`. For a Binomial fit, `N`
defaults to the trial counts stored on the fit, matching [`fitted`](@ref).
"""
function residuals(fit::GllvmCovFit, Y::AbstractMatrix{<:Real}, X::AbstractArray{<:Real, 3};
                   type::Symbol = :dunnsmyth,
                   rng::AbstractRNG = Random.default_rng(),
                   N::Union{Nothing, AbstractMatrix} = nothing)
    residuals(fit, Y; X = X, type = type, rng = rng, N = N)
end

function residuals(fit::GllvmCovFit, Y::AbstractMatrix{<:Real};
                   X = nothing,
                   type::Symbol = :dunnsmyth,
                   rng::AbstractRNG = Random.default_rng(),
                   N::Union{Nothing, AbstractMatrix} = nothing)
    X === nothing && throw(ArgumentError(
        "this fit estimated fixed effects β; provide the same X to getLV, predict, fitted, or residuals"))
    type in (:dunnsmyth, :pearson) ||
        throw(ArgumentError("type must be :dunnsmyth or :pearson; got :$type"))
    p, n = size(Y)
    Nm = N === nothing ? _cov_default_trials(fit, p, n) : N
    μ = predict(fit, Y; X = X, type = :response, N = Nm)
    if type === :pearson
        if fit.family isa Poisson
            return (Y .- μ) ./ sqrt.(μ)
        elseif fit.family isa NegativeBinomial
            r = fit.dispersion
            return (Y .- μ) ./ sqrt.(μ .+ μ .^ 2 ./ r)
        elseif fit.family isa NB1
            φ = fit.dispersion
            return (Y .- μ) ./ sqrt.(μ .* (1 .+ φ))
        elseif fit.family isa Binomial
            return (Y .- Nm .* μ) ./ sqrt.(Nm .* μ .* (1 .- μ))
        elseif fit.family isa Beta
            φ = fit.dispersion
            return (Y .- μ) ./ sqrt.(μ .* (1 .- μ) ./ (1 .+ φ))
        elseif fit.family isa Gamma
            α = fit.dispersion
            return (Y .- μ) ./ sqrt.(μ .^ 2 ./ α)
        else
            return (Y .- μ) ./ μ
        end
    end
    R = Matrix{Float64}(undef, p, n)
    @inbounds for s in 1:n, t in 1:p
        y, mu = Y[t, s], μ[t, s]
        if fit.family isa Poisson
            R[t, s] = _ds_z_discrete(Poisson(mu), y, rand(rng))
        elseif fit.family isa NegativeBinomial
            r = fit.dispersion
            R[t, s] = _ds_z_discrete(NegativeBinomial(r, r / (r + mu)), y, rand(rng))
        elseif fit.family isa NB1
            R[t, s] = _ds_z_discrete(NegativeBinomial(mu / fit.dispersion, 1 / (1 + fit.dispersion)), y, rand(rng))
        elseif fit.family isa Binomial
            d = Binomial(Nm[t, s], clamp(mu, 1e-12, 1 - 1e-12))
            R[t, s] = _ds_z_discrete(d, y, rand(rng))
        elseif fit.family isa Beta
            φ = fit.dispersion
            mc = clamp(mu, 1e-6, 1 - 1e-6)
            R[t, s] = _ds_z_continuous(Beta(mc * φ, (1 - mc) * φ), clamp(y, 1e-6, 1 - 1e-6))
        elseif fit.family isa Gamma
            R[t, s] = _ds_z_continuous(Gamma(fit.dispersion, mu / fit.dispersion), max(float(y), 1e-300))
        else
            R[t, s] = _ds_z_continuous(Exponential(mu), max(float(y), 1e-300))
        end
    end
    return R
end

function Base.show(io::IO, ::MIME"text/plain", fit::GllvmCovFit)
    p, K = size(fit.Λ); q = length(fit.γ)
    println(io, "GLLVM fit with covariates (", nameof(typeof(fit.family)), ", Laplace)")
    println(io, "  responses p = ", p, ", covariates q = ", q, ", latent factors K = ", K,
            isnan(fit.dispersion) ? "" : ", dispersion = $(round(fit.dispersion; sigdigits = 4))")
    println(io, "  logLik = ", round(fit.loglik; sigdigits = 7),
            ", AIC = ", round(aic(fit); sigdigits = 7))
    print(io,   "  converged = ", fit.converged, " (", fit.iterations, " iterations)")
end
