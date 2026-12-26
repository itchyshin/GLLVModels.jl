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
#     sigma_eps = max(1e-3 * sd(y), 1e-6)
#
# and estimates ΛΛᵀ + diag(sd_B²). `fit_gaussian_pervar_gllvm` is that
# covariance, with the same fixed residual. This file is that slice only.

"""
    gllvm_tmb_wide(Y::AbstractMatrix; d = 2, family = Normal())

!!! warning "Experimental"
    EXPERIMENTAL: `gllvm_tmb_wide` is an experimental export. The repository
    has no `API_STABLE` / `API_EXPERIMENTAL` list. The arguments and the
    return value of this function can change.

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
`max(1e-3 * sd(Y), 1e-6)` over every cell (`sd` divides by `n - 1`), and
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
fit = gllvm_tmb_wide(Y; d = 1)
fit.β            # trait intercepts, in column order
fit.Λ * fit.Λ'   # loadings, up to rotation
fit.ψ²           # unique variances (R's sd_B.^2)
fit.loglik
```

This slice is the complete-data Gaussian call. `X`, weights, `phylo_vcv`,
`formula_extra`, `REML`, missing cells, other families, and the `traits()`
formula left-hand side are not accepted: an extra keyword or a non-`Normal`
family throws `ArgumentError` rather than being ignored. [`gllvm`](@ref)
with `@formula` is a different front end.
"""
function gllvm_tmb_wide(Y::AbstractMatrix; d = 2, family = Normal(), kwargs...)
    isempty(kwargs) || throw(ArgumentError(
        "gllvm_tmb_wide: this slice accepts Y, d and family = Normal() only. " *
        "Unsupported keyword(s): $(join(sort!(collect(string.(keys(kwargs)))), ", ")). " *
        "X, weights, phylo_vcv, formula_extra, REML, missing cells and traits() " *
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
    # Q7, R/fit-multi.R: stats::sd over the stacked responses, divisor n_obs - 1.
    c = max(1e-3 * std(vec(Yf)), 1e-6)
    return fit_gaussian_pervar_gllvm(permutedims(Yf); K = K, fixed_residual_sd = c)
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

"""
    gllvmTMB_wide

R-spelling alias of [`gllvm_tmb_wide`](@ref). The two names are the same
function: `gllvmTMB_wide === gllvm_tmb_wide`.
"""
const gllvmTMB_wide = gllvm_tmb_wide
