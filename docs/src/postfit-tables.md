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

## Poisson quadrature model comparison

An ordinary Poisson fit that used adaptive Gaussian quadrature (AGHQ) keeps
the fitted response mask. The observation count is the number of measured
response cells. Missing counts do not enter BIC or the residual degrees of
freedom, even when the original unit is retained.

```julia
nobs(fit), dof_residual(fit), aic(fit), bic(fit)
```

```r
nobs(fit)
df.residual(fit)
AIC(fit)
BIC(fit)
```

## Poisson quadrature training predictions

Use a wide or long [Poisson quadrature fit](postfit-extractors.md#poisson-quadrature-unit-scores).
Both calls return conditional training values for every fitted position,
including unmeasured responses. The default for `fitted(fit)` is the
response mean. Request the link explicitly with `predict` in either
language.

```julia
means = fitted(fit)
eta = predict(fit; type = :link)
labelled = fitted(fit; format = :r_matrix, response_names = responses_in_order,
                  unit_names = units)
```

```r
means <- fitted(fit)
eta <- predict(fit, type = "link")
```

Julia returns a response-by-unit matrix. R returns the fitted values in
the model's row order, and its `predict` report supplies the unit and
response labels.

## Poisson quadrature training simulation

For the same wide or long Poisson quadrature fit, the default draws new
unit scores. Set `condition_on_RE` to use the fitted scores. Each replicate
draws a count for every fitted position before masking unmeasured responses.

```julia
marginal = simulate(fit; nsim = 3, seed = 384)
conditional = simulate(fit; nsim = 3, seed = 384, condition_on_RE = true)
grid = simulate(fit; nsim = 3, seed = 384, format = :array)
```

```r
marginal <- simulate(fit, nsim = 3, seed = 384)
conditional <- simulate(fit, nsim = 3, seed = 384, condition_on_RE = TRUE)
```

The Julia array is indexed by response, unit and draw. For exact seeded
replay of a reordered R fit, use `row_order` for R's row order expressed
as linear indices into that grid. Marginal replay also needs matching
unit-level order and loading orientation. Supply `level_order` and
`loading_signs` when these differ between fits.

## Poisson Laplace summary

Keep the training counts to request the native R-style Poisson report.
Both formulas below fit separate response intercepts with the same
loadings-only unit covariance. Use either with the corresponding data layout.

```julia
wide_fit = gllvm(
    :(responses(a, b, c, d) ~ 1 + latent(1 | unit, d = 1, unique = false)),
    wide; family = Poisson(), unit = :unit, keep_data = true,
)
long_fit = gllvm(
    @formula(value ~ 1), long;
    family = Poisson(), K = 1, response = :response, unit = :unit, keep_data = true,
)
wide_report = summary(wide_fit; rule = :gllvmtmb)
long_report = summary(long_fit; rule = :gllvmtmb)
```

`report.fixef` reports the log-scale coefficients and Wald standard errors.
`report.Sigma_B` gives the labelled latent covariance and correlation.
`report.communality_B` adds the Poisson link residual to the denominator,
using the mean conditional count for each response. Use `se = false`
on `summary` when you only need point estimates.

The Julia report counts the original grid in both layouts. On the checked
R wide `response = "drop"` route, the data are filtered before the report
counts total cells and units. The measured counts and likelihood agree.

## Grouped-binomial Laplace summary

Pass successes and failures in the formula and keep the training data.
The binomial report uses the original trial counts to calculate Wald
standard errors. Measured cells count once in the report, even when
their trial totals differ.

```julia
wide_fit = gllvm(
    :(responses(c = cbind(c, cf), b = cbind(b, bf), a = cbind(a, af)) ~
      1 + latent(1 | unit, d = 1, unique = false)),
    wide; family = Binomial(), unit = :unit, keep_data = true,
)
long_fit = gllvm(
    :(cbind(value, failure) ~ 1), long;
    family = Binomial(), K = 1, response = :response, unit = :unit, keep_data = true,
)
wide_report = summary(wide_fit; rule = :gllvmtmb)
long_report = summary(long_fit; rule = :gllvmtmb)
```

`report.fixef` contains the logit intercepts and their standard errors.
`report.Sigma_B` gives the latent unit covariance. `report.communality_B`
adds the logistic residual variance `π² / 3` to its denominator.
For a rank-zero fit, the covariance and communality are `nothing`.

## NB2 Laplace summary

Fit each response with its own NB2 size using the default dispersion setting.
Keep the training data to ask for the fixed-effect table and Wald standard
errors using the joint information for intercepts, loadings and sizes.

```julia
wide_fit = gllvm(
    :(responses(a, b, c, d, e) ~ 1 + latent(1 | unit, d = 2, unique = false)),
    wide; family = nbinom2(), unit = :unit, keep_data = true,
)
long_fit = gllvm(
    @formula(value ~ 1), long;
    family = nbinom2(), K = 2, response = :response, unit = :unit, keep_data = true,
)
wide_report = summary(wide_fit; rule = :gllvmtmb)
long_report = summary(long_fit; rule = :gllvmtmb)
```

`report.Sigma_B` contains the covariance of the fitted latent effects.
Communality adds the trigamma of the fitted size to its denominator.
This is the size used in `Var(Y) = μ + μ² / size`. An explicit shared
dispersion group uses its common fitted size for each response in the group.

## Beta and Gamma Laplace summaries

Fit Beta proportions with the default logit link. The wide table `beta_wide`
has one column per response. Its long companion `beta_long` has one
row per unit and response, with the proportion in `value`.

```julia
beta_wide_fit = gllvm(
    :(responses(a, b, c, d, e) ~ 1 + latent(1 | unit, d = 1, unique = false)),
    beta_wide; family = Beta(), unit = :unit, keep_data = true,
)
beta_long_fit = gllvm(
    @formula(value ~ 1), beta_long;
    family = Beta(), K = 1, response = :response, unit = :unit, keep_data = true,
)
beta_wide_report = summary(beta_wide_fit; rule = :gllvmtmb)
beta_long_report = summary(beta_long_fit; rule = :gllvmtmb)
```

For Gamma amounts, set `disp_group = :response` to fit the separate
shapes used by native R. The long table has the same `unit`, `response`
and `value` columns as in the Beta example.

```julia
gamma_wide_fit = gllvm(
    :(responses(r1, r2, r3, r4) ~ 1 + latent(1 | unit, d = 1, unique = false)),
    gamma_wide; family = Gamma(), disp_group = :response, unit = :unit, keep_data = true,
)
gamma_long_fit = gllvm(
    @formula(value ~ 1), gamma_long;
    family = Gamma(), K = 1, disp_group = :response, response = :response,
    unit = :unit, keep_data = true,
)
gamma_wide_report = summary(gamma_wide_fit; rule = :gllvmtmb)
gamma_long_report = summary(gamma_long_fit; rule = :gllvmtmb)
```

Both reports use the latent unit covariance in `report.Sigma_B`.
Gamma communality adds the trigamma of the fitted shape to its
denominator. Beta uses the two shape parameters formed from each
response's fitted precision and mean conditional probability.

## NB1 Laplace summary

Use `nbinom1()` for NB1 counts and keep the training data for the
summary. This example retains the wide or stacked input with a
loadings-only unit covariance and a separate intercept per response.

```julia
wide_fit = gllvm(
    :(responses(c, b, a) ~ 1 + latent(1 | unit, d = 1, unique = false)),
    wide; family = nbinom1(), unit = :unit, keep_data = true,
)
long_fit = gllvm(
    @formula(value ~ 1), long;
    family = nbinom1(), K = 1, response = :response, unit = :unit, keep_data = true,
)
wide_report = summary(wide_fit; rule = :gllvmtmb)
long_report = summary(long_fit; rule = :gllvmtmb)
```

For NB1, `φ` is the dispersion in `Var(Y) = μ(1 + φ)`.
Communality adds `log1p((1 + φ) / μ)` to the latent variance in its
denominator. The mean `μ` averages conditional fitted counts over
the corresponding response's rows under the fitted missing-data policy.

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

### Predict Gaussian responses at new rows

A complete Gaussian model with one unit latent tier can predict in long
format regardless of the training layout. Here `wide` has columns
`id`, `a`, `b`, and `c`. The equivalent `long` table has one row per
unit and response, with columns `id`, `response`, and `value`.
Use the existing unit `4` and a new unit `997` to see the difference
between conditional and population predictions.

```julia
using GLLVModels, StatsModels

wide_fit = gllvm(:(responses(a, b, c) ~ 1 + latent(1 | id, d = 1, unique = false)),
                 wide; unit = :id)
long_fit = gllvm(@formula(value ~ 1), long; K = 1, keep_data = true,
                 response = :response, unit = :id)

grid = (id = [4, 997], response = ["b", "a"])
predict(wide_fit; newdata = grid)
predict(long_fit; newdata = grid)
predict(long_fit; newdata = grid, re_form = :zero)
```

```r
library(gllvmTMB)

wide_fit <- gllvmTMB(
  responses(a, b, c) ~ 1 + latent(1 | id, d = 1, unique = FALSE),
  data = wide, unit = "id"
)
long_fit <- gllvmTMB(
  value ~ 0 + response + latent(0 + response | id, d = 1, unique = FALSE),
  data = long, response = "response", unit = "id"
)

wide_grid <- data.frame(id = c(4, 997), trait = c("b", "a"))
long_grid <- data.frame(id = c(4, 997), response = c("b", "a"))
predict(wide_fit, newdata = wide_grid)
predict(long_fit, newdata = long_grid)
predict(long_fit, newdata = long_grid, re_form = ~0)
```

For a long formula with covariates, add those columns to the fresh table.
The model uses its fitted factor contrasts even if the new data contains
just one level. A new unit gets the population mean. Request population
predictions for every unit with Julia's `re_form = :zero` or R's
`re_form = ~0`. The input order and repeated rows are preserved.

### Read Gaussian fitted values on the training rows

Use the `long_fit` from the preceding example. With no new data supplied,
`predict` returns the unit and response labels with their estimates.
`fitted` returns those means as a vector in the same order. Request
population means by setting `re_form = :zero` in Julia or
`re_form = ~0` in R.

```julia
training = predict(long_fit)
population = predict(long_fit; re_form = :zero)
means = fitted(long_fit)
```

```r
training <- predict(long_fit)
population <- predict(long_fit, re_form = ~0)
means <- fitted(long_fit)
```

For a fit made with `miss_control(response = "include")`, the returned
predictions include rows with missing responses. Choose `"drop"` before
fitting to return only measured response rows. In either case, `nobs`
counts measured responses.

### Report standard errors on Gaussian training rows

On the retained long fit, use Julia's `se_fit = true` or R's
`se.fit = TRUE` to report standard errors for the training predictions.
Both use the fixed-effect covariance while holding fitted unit effects
fixed. The training-row standard errors are the same for conditional
and population means.

```julia
training_se = predict(long_fit; se_fit = true)
means_se = fitted(long_fit; se_fit = true)
means_se.se_fit
```

```r
training_se <- predict(long_fit, se.fit = TRUE)
means_se <- fitted(long_fit, se.fit = TRUE)
attr(means_se, "se.fit")
```

Julia computes the fixed-effect covariance on request and returns the
fitted means and standard errors as two vectors. R uses the fit's stored
TMB covariance and attaches the errors to the fitted means vector.
These standard errors are available on training rows.

The wide fit also supports training standard errors. Use
`format = :r_table` in Julia to get the same columns as the native R
report. Responses vary fastest within each unit. For data with missing
responses, set the same `miss_control(response = "include")` or
`miss_control(response = "drop")` when fitting in each language so the
reports contain the same rows.

```julia
wide_se = predict(wide_fit; se_fit = true, format = :r_table)
```

```r
wide_se <- predict(wide_fit, se.fit = TRUE)
```

### Report standard errors for grouped Binomial training predictions

Here `wide` has a unit column and paired success and failure columns
(`a`, `af`, and the corresponding pairs for `b` and `c`). The same
trial counts in `long` use columns `unit`, `response`, `value` and
`failure`.

```julia
using GLLVModels, Distributions

policy = miss_control(response = "drop")
wide_fit = gllvm(
    :(responses(c = cbind(c, cf), b = cbind(b, bf), a = cbind(a, af)) ~
      1 + latent(1 | unit, d = 1, unique = false)),
    wide; unit = :unit, family = Binomial(), keep_data = true, missing = policy,
)
long_fit = gllvm(:(cbind(value, failure) ~ 1), long; unit = :unit,
                 response = :response, family = Binomial(), K = 1,
                 keep_data = true, missing = policy)
wide_se = predict(wide_fit; type = :response, se_fit = true, format = :r_table)
long_se = predict(long_fit; type = :response, se_fit = true, format = :r_table)
```

```r
library(gllvmTMB)

policy <- miss_control(response = "drop")
wide_fit <- gllvmTMB(
  responses(c = cbind(c, cf), b = cbind(b, bf), a = cbind(a, af)) ~
    1 + latent(1 | unit, d = 1, unique = FALSE),
  data = wide, unit = "unit", family = binomial(), missing = policy
)
long_fit <- gllvmTMB(
  cbind(value, failure) ~ 0 + response + latent(0 + response | unit, d = 1, unique = FALSE),
  data = long, unit = "unit", response = "response", family = binomial(),
  missing = policy
)
wide_se <- predict(wide_fit, type = "response", se.fit = TRUE)
long_se <- predict(long_fit, type = "response", se.fit = TRUE)
```

The response-scale standard errors are for probabilities. The trial
totals enter the fitted intercept covariance. Both languages hold the
fitted unit effects fixed when propagating that covariance. Request
`type = :link` in Julia or `type = "link"` in R for link-scale
standard errors.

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
