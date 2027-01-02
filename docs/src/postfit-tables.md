# Post-fit tables and prediction

Start here when you want to summarise a fitted model, predict missing responses,
or examine how a result changes with the assumed cross-trait correlation.
Check the accepted fit type in each function's reference entry below: several
helpers accept only `GllvmFit`, the Gaussian model with a shared residual
variance, even when the corresponding R function accepts other families.

## Tidy tables

`tidy(fit, Y)` returns a parameter table for a Gaussian `GllvmFit`.
Its `effects` keyword selects `:fixed` (fixed effects, the default),
`:ran_pars` (random-effect standard deviations), or `:cutpoint` (ordinal
thresholds, empty for this Gaussian model).
`summary(fit, Y)` returns a [`GllvmSummary`](@ref) with fit information,
fixed-effect estimates, and covariance summaries.
Supply the same response matrix `Y` used for fitting. If you fitted covariate
effects, also supply the original design array as `X = X`; omitting it can
produce `NaN` standard errors without an error message.
On a fit that did not converge (`fit.converged` is `false`), both show the
estimates with `NaN` standard errors.

`deviance(fit)` is `-2 * loglikelihood(fit)`, the standard model-comparison
statistic, defined across the full family surface.

## Loadings rotation

`rotate_loadings(fit, Y; X = nothing)` (varimax/promax) and its tidy wrapper
`extract_rotated_loadings_table(fit, Y; X = nothing, loading_scale = :raw | :standardized)`
accept `GllvmFit` and the one-part non-Gaussian fits (`PoissonFit`, `NBFit`,
`BinomialFit`, `GammaFit`, `GammaGroupedFit`, `BetaFit`, `OrdinalFit`) at `level = :unit`. They do not
accept `TwoLevelFit`. For a `GllvmFit` made with fixed effects, pass the same `X` you
gave `fit_gaussian_gllvm`; the non-Gaussian fits take no `X`. Pass `X_lv`, `mask` and a
binomial fit's trial counts `N` in the same way. For the non-Gaussian fits
`loading_scale = :standardized` divides by `sqrt.(diag(sigma_y_site(fit, Y)))`.

## Prediction and imputation

Use `predict_missing(fit, Y; mask = mask, type = :response)` to predict the
cells marked `false` in a Boolean mask with the same shape as `Y`.
Rows are traits and columns are sites; the returned `row`, `col`, and `est`
vectors identify those cells and their predictions. The default `type = :link`
returns predictions on the link scale. With the default `mask = nothing` the
cells are the `missing` entries of `Y`, so a complete `Y` selects none. A mask is
not recovered from the fit: if you fitted with `mask = mask` on a complete `Y`,
pass the same `mask` again.

The fitted model's `predict` method must accept `mask`. Not every family's does,
and for those the call stops with an error. Gaussian, Poisson and Binomial fits
are supported. Expected-category predictions for ordinal
responses and prediction standard errors are not available through this helper.

For a Gaussian full-information fit of a missing site-level predictor
(`fit_gaussian_mi_fiml`), call `predict_missing(fit, x; y = Y)`. That returns
one row per site. Observed predictor values are left as recorded, with a
standard error of zero. Missing sites get the plug-in conditional mean,
standard error, and normal interval of `x` given the observed responses.
That standard error treats the fitted parameters as known.

`predict_cross_covariance(fit, K)` returns the pair-level cross-covariance
`kernel_value * gamma_shape` implied by a supplied kernel matrix `K`. On a
`GllvmFit` the shape block is the phylo-loading cross block. On a
`GaussianSourcesFit`, pass `level` and the shape block is that source's shared
trait covariance `Λ_row Λ_colᵀ`. The table keeps `gamma_shape` on the shape
scale. A kernel built by `make_cross_kernel` already carries its fixed `rho`
inside `K`; retain that multiplier with your analysis.

`imputed(fitmi, x)` returns point estimates for supported Gaussian models fitted
with full-information maximum likelihood. Without `y`, it does not compute
conditional standard errors; every row reports `status = :se_not_computed`.
Pass the response matrix as `y` to fill missing predictor entries with the same
conditional means as `predict_missing(fitmi, x; y)`. The standard error is then
the one gllvmTMB's `imputed()` reports: it adds the uncertainty in the fitted
parameters, so it is larger than the plug-in value. Both calls need the `x`, `y`
and `Z` the fit was run on, at the sites it retained (`fit.kept_sites`), and
raise an `ArgumentError` when these do not give back the fitted conditional
means. `imputed` also requires the fitted log-likelihood back, so it detects a
changed response at a site where `x` is observed. `predict_missing` does not
detect that change, because none of its values depend on it.

## Sensitivity: cross-trait correlation profiling

Use `profile_cross_rho(A_H, A_P, W, refit)` to refit a model at a grid of
candidate cross-trait correlations `rho`. You supply a function `refit(K, rho)`
that fits your model at each candidate. `profile_cross_rho_ci` then interpolates
a confidence interval from the resulting `rho` and `delta_deviance` vectors.

For example, this small hypothetical profile illustrates the interval calculation
without fitting a model:

```@example postfit_profile
using GLLVModels

rho = [-0.8, -0.4, 0.0, 0.4, 0.8]
delta_deviance = [6.0, 2.0, 0.0, 2.0, 6.0]
ci = profile_cross_rho_ci(rho, delta_deviance)
(ci.lower, ci.upper, ci.lower_bounded, ci.upper_bounded)
```

If either `*_bounded` flag is `false`, that end of the interval is the edge of
the supplied grid. Extend the grid if you need to locate the threshold crossing.

## Coevolution modules

`extract_coevolution_modules(Sigma_shared)` runs an SVD-based module
decomposition (`Σ_row^(-1/2) Γ Σ_col^(-1/2)`) on any shared covariance matrix
supplied positionally with `row_traits`/`col_traits` — `scale = :shape` only;
there is no stored ρ for a `scale = :effect` variant.

## Balanced-design simulation

`simulate_unit_trait` draws from a balanced two-level Gaussian
data-generating process (units × traits, within/between variance
components). Use it to make example data or to check whether fitting recovers
known parameter values. With `r_compat = true` it follows the argument and
output rules of gllvmTMB's `simulate_unit_trait`: terms you leave out are not in
the model, and the result is a long table.

```@docs
tidy
Base.summary(::GllvmFit, ::AbstractMatrix)
GllvmSummary
deviance
rotate_loadings
extract_rotated_loadings_table
plot_rotated_loadings
predict_missing
predict_cross_covariance
imputed
profile_cross_rho
profile_cross_rho_ci
extract_coevolution_modules
simulate_unit_trait
simulate_site_trait
```

See also: [Working with a fit](working-with-a-fit.md) ·
[Post-fit extractors](postfit-extractors.md) ·
[Confidence intervals](confidence-intervals.md).
