# Wide unit × trait entry, the Gaussian default of R's gllvmTMB_wide().
#
# R stores one row per unit and one column per trait, then pivots to long
# format and fits
#
#     value ~ 0 + trait + latent(0 + trait | site, d = d)
#
# `latent()` keeps `unique = TRUE` unless the caller says otherwise, and
# gllvmTMB_wide does not override it. With one observation per cell that
# diagonal is not separable from the Gaussian residual, so gllvmTMB's Q7
# rule (R/fit-multi.R) fixes
#
#     sigma_eps = max(1e-3 * min over traits of sd(y within the trait), 1e-6)
#
# and estimates ΛΛᵀ + diag(sd_B²). `fit_gaussian_pervar_gllvm` is that
# covariance, with the same fixed residual. This file is that slice only.

"""
    gllvm_tmb_wide(Y::AbstractMatrix; d = 2, family = Normal(), weights = nothing)

!!! warning "Internal"
    `gllvm_tmb_wide` is not exported. It is kept for the checks against R's
    `gllvmTMB_wide`, which gllvmTMB has soft-deprecated since version 0.2.0.
    Call [`fit_gaussian_pervar_gllvm`](@ref) on the transposed matrix instead.
    The arguments and the return value of this function can change.

!!! warning "Layout follows gllvmTMB"
    The layout follows gllvmTMB. `Y` has units in rows and traits in columns.
    GLLVModels' usual matrices are trait × unit: traits in rows, units in
    columns ([`fit_gllvm`](@ref), [`fit_gaussian_pervar_gllvm`](@ref), and
    the other fitters). Those two layouts differ. A trait × unit matrix
    passed here is read backwards. Column order is trait order.

Fit the Gaussian default of R's `gllvmTMB_wide` from a wide response matrix.

The wrapper transposes `Y` and fits the formula `gllvmTMB_wide` builds,

```
value ~ 0 + trait + latent(0 + trait | site, d = d)
```

`latent()`'s default `unique = TRUE` is kept. For `family = Normal()` the
residual SD is not estimated: it is fixed by gllvmTMB's Q7 rule,
`max(1e-3 * s, 1e-6)`, with `s` the smallest within-trait (column) SD (`sd`
divides by `n - 1`), and
the fit is [`fit_gaussian_pervar_gllvm`](@ref) with that
`fixed_residual_sd`. The return value is a [`GaussianPerVarFit`](@ref):

- `fit.β` — trait intercepts, in column order of `Y`
- `fit.Λ` — loadings (`n_traits × d`); the sign and rotation are not
  identified, so compare `fit.Λ * fit.Λ'`
- `fit.ψ²` — unique variances (R's `sd_B .^ 2`)
- `fit.fixed_residual_sd` — the Q7 residual
- `fit.loglik` — marginal log-likelihood

`d` must be a single positive integer (R's check). A whole-number real such
as `2.0` is accepted. The default is `2`.

```julia
# Y has one row per unit and one column per trait.
fit = GLLVModels.gllvm_tmb_wide(Y; d = 1)
fit.β            # trait intercepts, in column order
fit.Λ * fit.Λ'   # loadings, up to rotation
fit.ψ²           # unique variances (R's sd_B.^2)
fit.loglik
```

`weights` is gllvmTMB's likelihood multiplier, in the same layout as `Y`
(units × traits). `nothing` is unit weight. A scalar is broadcast. A vector of
length `nrow(Y)` is one weight per unit, copied across traits. A matrix must
have `size(Y)`. Each cell's Gaussian log-density, at the Q7 residual SD, is
multiplied by its weight; the latent-factor and unique-effect priors are not.
Weights are not rescaled. The Q7 residual still uses the unweighted SDs.
`nothing` and weights that are all exactly 1 return the unweighted fit.
`fit.loglik` is the weighted marginal. R reports the same number as the negative
of the optimised objective (`logLik()` is undefined for non-unit weights). A zero
weight drops that cell.

This slice is the complete-data Gaussian call. `X`, `phylo_vcv`,
`formula_extra`, `REML`, missing cells, other families, and the `traits()`
formula left-hand side are not accepted: an extra keyword or a non-`Normal`
family throws `ArgumentError` rather than being ignored. [`gllvm`](@ref)
with `@formula` is a different front end.
"""
function gllvm_tmb_wide(Y::AbstractMatrix; d = 2, family = Normal(),
        weights = nothing, kwargs...)
    isempty(kwargs) || throw(ArgumentError(
        "gllvm_tmb_wide: this slice accepts Y, d, family = Normal() and weights only. " *
        "Unsupported keyword(s): $(join(sort!(collect(string.(keys(kwargs)))), ", ")). " *
        "X, phylo_vcv, formula_extra, REML, missing cells and traits() " *
        "are not implemented here."))
    family isa Normal || throw(ArgumentError(
        "gllvm_tmb_wide: this slice fits family = Normal() only " *
        "(R's gaussian() default); got $(typeof(family))."))
    K = _gllvm_tmb_wide_rank(d)
    Yf = _gllvm_tmb_wide_responses(Y)
    n, p = size(Yf)
    n >= 2 || throw(ArgumentError(
        "gllvm_tmb_wide: need at least 2 units (rows); got $n."))
    p >= 1 || throw(ArgumentError(
        "gllvm_tmb_wide: need at least 1 trait (column); got $p."))
    # Q7, R/fit-multi.R. Unweighted, including when weights are supplied.
    c = _sigma_eps_pin(vec(Yf), repeat(1:p; inner = n))
    return fit_gaussian_pervar_gllvm(permutedims(Yf); K = K, fixed_residual_sd = c,
        weights = _gllvm_tmb_wide_weights(weights, n, p))
end

# gllvmTMB's Q7 fixed residual SD (R/fit-multi.R, `.sigma_eps_within_trait_sd`):
# 1/1000 of the smallest within-trait SD, so that differences between trait means
# and units do not enter it (refs gllvmTMB #2323, #2324). Traits that are constant
# (up to rounding) or have a single value carry no scale and are skipped. The
# lower limit 1e-6 is this package's and is also the value when no trait is usable.
function _sigma_eps_pin(y::AbstractVector{<:Real}, trait::AbstractVector)
    smallest = Inf
    for t in Base.unique(trait)
        v = y[trait .== t]
        length(v) > 1 || continue
        s = std(v)
        isfinite(s) && s > sqrt(eps()) * maximum(abs, v) && (smallest = min(smallest, s))
    end
    return isfinite(smallest) ? max(1e-3 * smallest, 1e-6) : 1e-6
end

# Wide layout (units × traits) to the fitter's traits × units layout.
function _gllvm_tmb_wide_weights(weights, n, p)
    weights === nothing && return nothing
    if weights isa Bool
        throw(ArgumentError(
            "gllvm_tmb_wide: weights must be numeric; got Bool."))
    elseif weights isa Real
        return weights
    elseif weights isa AbstractVector
        length(weights) == n || throw(ArgumentError(
            "gllvm_tmb_wide: a weights vector has one value per unit (row of Y); " *
            "length must be $n, got $(length(weights)). A per-cell matrix has size(Y)."))
        return weights
    elseif weights isa AbstractMatrix
        size(weights) == (n, p) || throw(ArgumentError(
            "gllvm_tmb_wide: a weights matrix must have size(Y) = ($n, $p); " *
            "got $(size(weights))."))
        return permutedims(Matrix{Float64}(weights))
    else
        throw(ArgumentError(
            "gllvm_tmb_wide: weights must be nothing, a non-negative scalar, a " *
            "length-$n vector, or an $n×$p matrix; got $(typeof(weights))."))
    end
end

function _gllvm_tmb_wide_rank(d)
    ok = d isa Real && !(d isa Bool) && isfinite(d) && d >= 1 &&
         d <= typemax(Int) && d == trunc(d)
    ok || throw(ArgumentError(
        "gllvm_tmb_wide: d (latent rank) must be a single positive integer; got $(repr(d))."))
    return Int(d)
end

function _gllvm_tmb_wide_responses(Y::AbstractMatrix)
    if any(ismissing, Y)
        throw(ArgumentError(
            "gllvm_tmb_wide: this slice requires a complete response matrix. " *
            "Missing cells are not dropped or masked here."))
    end
    Yf = try
        Matrix{Float64}(Y)
    catch e
        e isa Union{MethodError, ArgumentError, InexactError} || rethrow()
        throw(ArgumentError(
            "gllvm_tmb_wide: Y must be a numeric matrix of responses; got $(typeof(Y))."))
    end
    all(isfinite, Yf) || throw(ArgumentError(
        "gllvm_tmb_wide: Y must contain only finite responses."))
    return Yf
end
