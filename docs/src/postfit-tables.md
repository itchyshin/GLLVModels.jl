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

`deviance(fit)` is `-2 * loglikelihood(fit)`, the standard model-comparison
statistic, defined across the full family surface.

Use `extract_Sigma_table(fit; format = :report)` to print the reader-facing
covariance columns on a checked Gaussian fit. The original named rows
still expose their metadata through indexing. The
[paired table example](gllvmtmb-parity.md#paired-reportable-covariance)
shows covariance and correlation reports in both layouts.

## Loadings rotation

`rotate_loadings(fit, Y; X = nothing)` (varimax/promax) and its tidy wrapper
`extract_rotated_loadings_table(fit, Y; X = nothing, loading_scale = :raw | :standardized)`
accept `GllvmFit` and the one-part non-Gaussian fits (`PoissonFit`, `NBFit`,
`BinomialFit`, `GammaFit`, `BetaFit`, `OrdinalFit`) at `level = :unit`. They do not
accept `TwoLevelFit`. For a `GllvmFit` made with fixed effects, pass the same `X` you
gave `fit_gaussian_gllvm`; the non-Gaussian fits take no `X`. Pass `X_lv`, `mask` and a
binomial fit's trial counts `N` in the same way. For the non-Gaussian fits
`loading_scale = :standardized` divides by `sqrt.(diag(sigma_y_site(fit, Y)))`.

Use `plot_rotated_loadings(fit)` for an SVG heatmap from an ordinary wide
Gaussian formula fit with a unit latent tier. The plot defaults to
standardized loadings. You can also pass the loading table directly,
including a table computed from a fit with explicitly supplied response
data and design. The [paired heatmap example](gllvmtmb-parity.md#paired-rotated-loading-plot)
shows the matching R and Julia calls.

## Loading confidence eyes

`plot_loadings_confidence_eye(fit)` draws the intervals of a confirmatory
Gaussian formula fit. It also accepts a table from `loading_ci`. When
`null_region` is supplied, the band shows the chosen region and the lens
colors show whether the intervals overlap it. The [paired confidence-eye
example](gllvmtmb-parity.md#paired-loading-confidence-eyes) shows both input
layouts.

## Prediction and imputation

For a retained Gaussian formula fit, use `predict_missing(fit)` to
report missing response cells with their original row, fitted row, unit
and response labels. The [paired Gaussian example](gllvmtmb-parity.md#predict-missing-gaussian-response-cells)
shows both input layouts and the mean and prediction standard errors.
For Gaussian latent-factor ML fits, use `se_route = :quad`, `:joint` or
`:joint_load` to choose how the fitted uncertainty is propagated.
Use `se_route = :sim` for empirical standard errors and 90% and 95%
quantiles. Each draw varies the fixed effects, scores and loadings together.
`n_sim = 2000` is the default. An omitted `sim_seed` repeats the same fit's
draws. Supply a seed to compare independently fitted engines.

Use `se_route = :boot` for parametric bootstrap intervals. The default
`n_boot = 200` is the number of samples. Set `boot_dgp = :reml`
to generate data from an auxiliary REML fit and refit each sample by
ML. If a refit fails, Julia retries once from the original fitted
estimates. An explicit `boot_seed` selects the draw stream. The returned
`n_boot_ok` records how many samples yielded a successful refit.

Use `predict_missing(fit, Y; mask = mask, type = :response)` to predict the
cells marked `false` in a Boolean mask with the same shape as `Y`.
Rows are traits and columns are sites; the returned `row`, `col`, and `est`
vectors identify those cells and their predictions. The default `type = :link`
returns predictions on the link scale. The default `mask = nothing` treats all
cells as observed, so it selects no missing-cell predictions. Supply the mask
explicitly; it is not recovered from the fit or inferred from `Y`.

The fitted model's `predict` method must accept `mask`. This is supported for
Gaussian models fitted with adaptive Gaussian quadrature and dense-Laplace
non-Gaussian models such as Binomial. Expected-category predictions for ordinal
responses and prediction standard errors are not available through this helper.

For a Gaussian full-information fit of a missing site-level predictor
(`fit_gaussian_mi_fiml`), call `predict_missing(fit, x; y = Y)`. That returns
one row per site. Observed predictor values are left as recorded, with a
standard error of zero. Missing sites get the plug-in conditional mean,
standard error, and normal interval of `x` given the observed responses.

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
conditional means and standard errors as `predict_missing(fitmi, x; y)`.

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

## Labeled covariance from a retained kernel

On a fit with structured sources, use
`predict_cross_covariance(fit; level = :cross, ...)` to read the retained
kernel. Use `level_names` and `trait_names` in fitted order with named
selectors. The output includes the named source and follows the column
and row order of the [paired R example](gllvmtmb-parity.md#fitted-cross-covariance).
Pass `rho` to record a bridge strength already present in the kernel.
The positional `predict_cross_covariance(fit, K; ...)` call continues to
return its native fields and order.

## Coevolution modules

`extract_coevolution_modules(Sigma_shared)` runs an SVD-based module
decomposition (`Σ_row^(-1/2) Γ Σ_col^(-1/2)`) on any shared covariance matrix
supplied positionally with `row_traits`/`col_traits` — `scale = :shape` only;
there is no stored ρ for a `scale = :effect` variant.

## Balanced-design simulation

`simulate_unit_trait` generates balanced two-level Gaussian data with
repeated observations per unit. The Julia default returns the response
matrix and unit indices. Use `r_compat = true` for gllvmTMB's long data
and separate between-unit, within-unit and observation variances.

Set `seed` with `r_compat = true` to reproduce the same response draws
as R under its default RNG. The observation variance `sigma2_eps` can
be shared or supplied for each response on this route. The
[paired simulation example](gllvmtmb-parity.md#simulate-balanced-gaussian)
shows the same design in both packages.

```@docs
tidy
Base.summary(::GllvmFit, ::AbstractMatrix)
GllvmSummary
deviance
rotate_loadings
extract_rotated_loadings_table
plot_rotated_loadings
plot_loadings_confidence_eye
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
