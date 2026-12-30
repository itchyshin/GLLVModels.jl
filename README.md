# GLLVModels.jl

[![Build Status](https://github.com/itchyshin/GLLVModels.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/itchyshin/GLLVModels.jl/actions/workflows/CI.yml)
[![Coverage](https://codecov.io/gh/itchyshin/GLLVModels.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/itchyshin/GLLVModels.jl)

Fast Generalised Linear Latent Variable Models (GLLVMs) in Julia, with a broad,
status-tracked GLM response-family surface.

A GLLVM asks which responses vary together. You measure several responses on the
same sites, individuals or species (for example, many species counted at many
sites, or several traits measured on many animals). The model finds a few hidden
shared patterns that explain how the responses move together, and keeps the
variation that is unique to each response separate. Optional parts add fixed
effects, phylogenetic structure and spatial structure.

It is written for ecologists, evolutionary biologists and statisticians who use
R packages such as `gllvm` and `gllvmTMB` and want a fast Julia engine. It is
an experimental, partial R-to-Julia bridge, not a drop-in copy of those
packages. Read the [development status](#development-status) before you rely on
a result, and the [docs](https://itchyshin.github.io/GLLVModels.jl/dev/) for
guides and a list of what can be fitted today.

Fit a model with `gllvm`. For a wide Gaussian table with one row per unit,
use a quoted formula with `responses(...)` and `latent(...)`. Then call
`confint` for intervals, `GLLVModels.VP` for named variance shares, or
`extract_Sigma` for unit-level covariance. With `unique = true`,
[`getREsd(fit; block = "diag_unit")`](docs/src/gllvmtmb-parity.md#unit-effect-sd)
reports the standard deviations of the independent unit-by-response effects.
The same guide shows the corresponding retained long-format fit.
See the [independent Gaussian example](docs/src/gllvmtmb-parity.md#independent-gaussian)
for a unit diagonal with zero latent axes.
For full unit covariance with a fixed observation scale, see the
[known-SD Gaussian example](docs/src/gllvmtmb-parity.md#known-scale-gaussian-dep).
See the [R and Julia workflow guide](docs/src/gllvmtmb-parity.md#fit-the-same-wide-gaussian-model-in-r-and-julia).
To compare fitted response loadings by axis, see the [paired heatmap example](docs/src/gllvmtmb-parity.md#paired-rotated-loading-plot).
For a model with pinned loadings, see the [paired loading interval
example](docs/src/gllvmtmb-parity.md#paired-confirmatory-loading-intervals). The
[confidence-eye example](docs/src/gllvmtmb-parity.md#paired-loading-confidence-eyes)
plots those intervals for wide and long Gaussian fits.
For measurements with known sampling covariance, see the
[paired Gaussian example](docs/src/gllvmtmb-parity.md#paired-known-sampling-gaussian).

The [family constructor guide](docs/src/gllvmtmb-parity.md#paired-constructor-only-families)
shows how to inspect a descriptor and check whether the multivariate fitter accepts it.
The [recorded cover example](docs/src/gllvmtmb-parity.md#paired-tab-cover)
fits `tab` and `zi_tab` with fixed effects in R and Julia, using wide and long data.
The [unit covariance bootstrap](docs/src/gllvmtmb-parity.md#paired-bootstrap-sigma)
shows the Gaussian covariance, correlation and communality report.
The [covariance figure guide](docs/src/covariance-correlation.md#draw-the-fitted-covariance)
shows how to inspect both layouts with interval, heatmap, and ellipse views.
The [phylogenetic profile example](docs/src/gllvmtmb-parity.md#paired-phylo-diagonal-profile)
fits both layouts and draws the likelihood-ratio curve and interval for the
diagonal phylogenetic share.
The [diagonal random-slope guide](docs/src/derived-confidence-intervals.md#diagonal-slopes-by-response)
shows the paired wide and long formulas and the slope SD and variance reports.
The [formula ridge path](docs/src/gllvmtmb-parity.md#paired-formula-ridge-path)
compares Gaussian loadings across penalty scales.

For binary data, use [`screen_gllvmTMB`](docs/src/gllvmtmb-parity.md#formula-screen)
to check the response patterns and fixed design before fitting.

> API may change before v1.0.

## Install

```julia
using Pkg
Pkg.add(url = "https://github.com/itchyshin/GLLVModels.jl")
```

Families such as `Poisson()` and `Normal()` come from Distributions.jl. If you
use them, also run `Pkg.add("Distributions")`.

## Quick start

Fit a Gaussian model with one measurement per response and unit, three
response-specific intercepts, one latent axis and a shared residual SD.
The example fits the same model from wide and long data. In long data,
`response` names the response, `unit` identifies the unit and `value` stores
the measurement.

```julia
using GLLVModels, Random

rng = MersenneTwister(1226)
n = 60
Y = [1.0, 2.0, -1.0] .+ [0.9, 0.7, -0.65] * randn(rng, n)' .+
    0.55 * randn(rng, 3, n)
data = (unit = 1:n, a = Y[1, :], b = Y[2, :], c = Y[3, :])

fit = gllvm(
    :(responses(a, b, c) ~ 1 + latent(1 | unit, d = 1, unique = false)),
    data; unit = :unit,
)

loglikelihood(fit)
GLLVModels.VP(fit)
extract_Sigma(fit).Sigma
modelmatrix(fit)
dof_residual(fit)
tidy(fit)
summary(fit)

# Fit the same model from long data.
long_data = (
    unit = repeat(data.unit; inner = 3),
    response = repeat(["a", "b", "c"], n),
    value = vec(Y),
)
fit_long = gllvm(@formula(value ~ 1), long_data;
    K = 1, response = :response, unit = :unit)
loglikelihood(fit_long)
```

Use `responses(a, b, c) ~ 1` for an intercept-only Gaussian model.
For the corresponding long formula, pass `K = 0`.

For a complete Gaussian model with the fixed means set to zero,
see the [wide and long zero-mean formulas](docs/src/working-with-a-fit.md#fit-a-zero-mean-model-from-tables).

If a continuous predictor has missing values, the [paired imputation
example](docs/src/gllvmtmb-parity.md#impute-a-missing-gaussian-predictor)
fits the same shared slope from wide and long data and reports the fitted
predictor values with `imputed(fit)`.
The [categorical predictor example](docs/src/gllvmtmb-parity.md#impute-a-missing-categorical-predictor)
shows the long and wide formula workflow for ordered and unordered
levels, including shared and response-specific slopes.

For missing Gaussian responses, the [paired prediction example](docs/src/gllvmtmb-parity.md#predict-missing-gaussian-response-cells)
uses `predict_missing(fit)` to return keyed predictions and standard
errors from wide or long data. For latent-factor Gaussian ML fits,
`se_route` selects how the score and loading uncertainty is propagated.
Choose `:sim` with `sim_seed` for a seeded empirical interval.
Choose `:boot` with `boot_seed` for a seeded parametric bootstrap.

For a single unordered categorical response, the [paired multinomial
example](docs/src/gllvmtmb-parity.md#fit-one-unordered-categorical-response)
shows how to choose the baseline, report category probabilities and
coefficient covariances, weight observations, and draw predictive checks
with simulation-rank residuals.

The [unit and cluster example](docs/src/grouped-models.md#grouped-gaussian-layouts)
fits a latent unit effect and two crossed clusters from both layouts.

Use [the paired model comparison example](docs/src/gllvmtmb-parity.md#summarize-and-compare-fitted-gaussian-models)
to compare two fits to the same observations with `anova`.

Use `unique = true` with this design to estimate separate diagonal variances
per response under gllvmTMB's fixed observation-residual convention. The
[paired Gaussian guide](docs/src/gllvmtmb-parity.md#fit-the-same-wide-gaussian-model-in-r-and-julia)
shows both models and explains which variance each method reports.
If you used R's deprecated `gllvmTMB_wide()`, follow the
[wide matrix replacement example](docs/src/gllvmtmb-parity.md#replace-r-wide-helper).
Existing formulas with `traits(...)` and calls with `species` and `site`
still work.

Use the [Gaussian prediction example](docs/src/postfit-tables.md#predict-gaussian-responses-at-new-rows)
to predict fresh rows from either training layout.

For wide Poisson counts, use `family = Poisson()` and `unique = false`.
Supply `weights` as a vector with one value per row of the wide table.
See the [paired Poisson diagnostics](docs/src/gllvmtmb-parity.md#check-poisson-diagnostics)
for conditional residual rows and count rootograms.
Use the [Poisson Laplace summary](docs/src/postfit-tables.md#poisson-laplace-summary)
for fixed effects and unit covariance on a retained fit.
For grouped binomial counts, use `responses(a = cbind(a_success, a_failure), ...)`.
The [grouped-binomial Laplace summary](docs/src/postfit-tables.md#grouped-binomial-laplace-summary)
uses the fitted trial counts for Wald standard errors.
The [NB2 Laplace summary](docs/src/postfit-tables.md#nb2-laplace-summary)
uses the fitted dispersion for communality.
The [NB1 Laplace summary](docs/src/postfit-tables.md#nb1-laplace-summary)
uses fitted dispersion and conditional means.
For proportions and positive amounts, see the
[Beta and Gamma Laplace summaries](docs/src/postfit-tables.md#beta-and-gamma-laplace-summaries).

The [paired score consistency example](docs/src/gllvmtmb-parity.md#paired-gaussian-consistency)
shows the native Gaussian diagnostic and pinned R's template behavior.
For likelihood intervals, the [paired Gaussian profile example](docs/src/gllvmtmb-parity.md#profile-a-gaussian-coefficient-by-name-or-contrast)
shows how to select a coefficient, transform a residual scale, or profile a contrast.

For count and detection data on the same responses, use
`gllvm(formula, data; family = isdm_sources(...), response = :response, unit = :unit)`.
See the [paired integrated-source example](docs/src/gllvmtmb-parity.md#fit-integrated-sources)
for the source formulas, offsets and prediction options.

To read the generating scores from a simulation, use
`extract_latent_scores(sim; level = :unit_obs, format = :matrix)`.
See the [paired simulator example](docs/src/gllvmtmb-parity.md#read-simulated-scores).

For Gaussian and Poisson unit scores with predictors, use `latent(..., lv = ~x)`.
Both examples show wide and long layouts and the fitted effect reports.
[Gaussian latent predictors](docs/src/gllvmtmb-parity.md#gaussian-latent-predictor) ·
[Poisson latent predictors](docs/src/gllvmtmb-parity.md#poisson-latent-predictor) ·
[NB2 latent predictors](docs/src/gllvmtmb-parity.md#nb2-latent-predictor)

For a known phylogenetic covariance or precision, see
[the wide and long `phylo_indep` example](docs/src/gllvmtmb-parity.md#phylo-indep-matrix)
for separate variances or
[the `phylo_dep` example](docs/src/gllvmtmb-parity.md#phylo-dep-matrix)
for a full response covariance.
The [tree example](docs/src/gllvmtmb-parity.md#phylo-intercept-tree)
shows the same workflow with an ultrametric tree.
The [animal example](docs/src/gllvmtmb-parity.md#animal-intercept-matrix)
shows the same response-covariance choices for relationship matrices and pedigrees.
The [reduced-rank example](docs/src/gllvmtmb-parity.md#relationship-latent-rank)
shows fixed ranks and optional response-specific variances in both layouts.

The [Poisson quadrature score guide](docs/src/postfit-extractors.md#poisson-quadrature-unit-scores)
shows both fitting layouts and how to label saved unit modes.
For fitted latent scores and loadings with separate unit and observation-record
effects, see the [replicated Gaussian ordination example](docs/src/gllvmtmb-parity.md#replicated-gaussian-ordination)
and the [variance and score covariance example](docs/src/gllvmtmb-parity.md#replicated-gaussian-variance).

For a single Gaussian kernel in wide or long data, use the
[paired kernel formula](docs/src/gllvmtmb-parity.md#fit-single-kernel).
The measurement unit and kernel grouping column can differ.
The [named kernel SD prior](docs/src/gllvmtmb-parity.md#named-kernel-sd-prior)
shows the same penalized Gaussian model in wide and long data.
For dense phylogenetic or animal covariance across response coefficients, see
the [paired related-response examples](docs/src/gllvmtmb-parity.md#fit-related-response-coefficients).
The [tree and pedigree examples](docs/src/gllvmtmb-parity.md#fit-response-coefficients-from-precision)
cover labelled inverse relationship inputs in the same workflow. They also show
how to report fixed-coefficient covariance with `vcov`.
For coefficients over response locations, see the
[spatial coefficient example](docs/src/gllvmtmb-parity.md#fit-spatial-response-coefficients).
The [paired slope-only examples](docs/src/gllvmtmb-parity.md#fit-response-column-slopes)
show response-specific slopes with fixed intercepts.
The [paired coefficient prediction example](docs/src/gllvmtmb-parity.md#predict-response-coefficients)
shows training standard errors and fresh point predictions. Fit with `se = true`
for [fixed-effect Wald intervals](docs/src/gllvmtmb-parity.md#wald-response-coefficients). See the
[model criteria example](docs/src/gllvmtmb-parity.md#model-criteria-response-coefficients)
for the observed-cell convention.
The [fit display example](docs/src/gllvmtmb-parity.md#display-fits-and-variational-objectives)
shows how Julia reports ordinary likelihood and an explicitly selected variational objective.
The [Julia-engine coefficient and likelihood example](docs/src/gllvmtmb-parity.md#bridge-coefficients-and-likelihood)
shows the explicit report formats for the checked Gaussian and Poisson fits.
The [paired covariance comparison](docs/src/gllvmtmb-parity.md#bridge-covariance-table)
shows how to compare wide and long fitted covariance to a named reference matrix.
The [zero-inflated design example](docs/src/gllvmtmb-parity.md#zi-training-design)
shows training counts, count-intercept terms and residual degrees of freedom in both layouts.
Use `extract_cutpoints(fit; format = :r)` for an empty ordinal-report table on those fits.
The [paired Wald interval example](docs/src/gllvmtmb-parity.md#bridge-wald-intervals)
shows the labeled report from ordinary Julia `confint` on both layouts.
The [paired fit summary example](docs/src/gllvmtmb-parity.md#bridge-summary)
shows the Julia-engine summary and point-estimate tables.
The [paired training prediction example](docs/src/gllvmtmb-parity.md#bridge-training-prediction)
shows the R-style prediction table, labeled fitted means, and response residuals.
The [training-design example](docs/src/gllvmtmb-parity.md#bridge-training-design)
shows how to read the fitted design and when the R Julia engine cannot supply it.
The [fitted correlation example](docs/src/gllvmtmb-parity.md#fitted-response-correlation-plot)
draws between-unit and within-unit correlations from wide and long Gaussian fits.
The [ordination uncertainty example](docs/src/gllvmtmb-parity.md#ordination-uncertainty-display)
shows both fitted score covariance modes.
The [loadings and ordination example](docs/src/gllvmtmb-parity.md#fit-loadings-ordination)
uses the same models to draw their fitted loadings and latent scores.
The [variational summary example](docs/src/gllvmtmb-parity.md#variational-summary-display)
shows the ELBO and fitted model coefficients.
The [paired Gaussian rank report](docs/src/gllvmtmb-parity.md#diagnostic-rank-display)
shows the selected rank and compares cell and unit BIC.
The [Gaussian score-consistency example](docs/src/gllvmtmb-parity.md#paired-gaussian-consistency)
shows the native Julia report and the pinned R refusal for both layouts.
The [fitted covariance table example](docs/src/gllvmtmb-parity.md#paired-reportable-covariance)
shows the reader-facing reports in both layouts.
The [confirmatory loading builder](docs/src/gllvmtmb-parity.md#paired-confirmatory-loading-builder)
shows the group restrictions and automatic anchors.
The [spatial range example](docs/src/structured-dependence.md#draw-the-fitted-spatial-range)
draws the fitted isotropic range on equal coordinate scales.
The [spatial mesh example](docs/src/structured-dependence.md#paired-spatial-mesh-plot)
draws the shared triangulation and observed locations.
The [fitted variance views](docs/src/gllvmtmb-parity.md#fit-variance-views)
show repeatability, communality and the fitted variance components.
The [Gaussian variance reports](docs/src/gllvmtmb-parity.md#paired-residual-split)
show residual split and communality from wide and retained long fits.
The [paired phylogenetic covariance comparison](docs/src/gllvmtmb-parity.md#paired-two-psi-comparisons)
refits diagonal and full response covariances from a Gaussian fit.
The [paired Gaussian simulation example](docs/src/gllvmtmb-parity.md#bridge-gaussian-simulation)
shows conditional seeded draws and simulation-rank residuals.
The [paired Poisson simulation example](docs/src/gllvmtmb-parity.md#bridge-poisson-simulation)
uses the same workflow for seeded count draws, with measured cells identified by an optional mask.
The [paired binomial simulation example](docs/src/gllvmtmb-parity.md#bridge-binomial-simulation)
draws successful counts at the fitted probabilities using the original trial counts.
The masked example shows which cells retain their positions without consuming a draw.
The [paired NB1 and NB2 training example](docs/src/gllvmtmb-parity.md#bridge-negative-binomial-simulation)
shows conditional counts and residuals with response-specific dispersion.
The [paired Gamma training example](docs/src/gllvmtmb-parity.md#bridge-gamma-simulation)
shows conditional draws and residuals with a separate shape for each response.
The [paired Beta training example](docs/src/gllvmtmb-parity.md#bridge-beta-simulation)
uses the fitted precision of each proportion response for conditional draws.
The [paired covariance comparison](docs/src/gllvmtmb-parity.md#bridge-covariance-table)
matches fitted entries to a reference matrix by response name.
The [paired fixed-prior preview](docs/src/gllvmtmb-parity.md#fixed-prior-preview)
shows how to pass calibrated priors into a Binomial fit. The
[paired factor example](docs/src/gllvmtmb-parity.md#fixed-prior-factor-aliases)
reuses an R prior table for a Julia factor and its interactions. The
[paired ridge example](docs/src/gllvmtmb-parity.md#fixed-prior-ridge) fits a
zero-centered coefficient penalty on the same scale in both packages.
The [paired zero-inflated example](docs/src/gllvmtmb-parity.md#fit-wide-zero-inflated)
uses explicit link names and pairs binomial successes and failures in both layouts. The
[paired prediction example](docs/src/gllvmtmb-parity.md#predict-zi-training)
shows how to request grouped-binomial probabilities. The
[new-data example](docs/src/gllvmtmb-parity.md#predict-zi-newdata) shows
how to predict for fitted and unseen units from a wide or long formula. The
[seeded residual example](docs/src/gllvmtmb-parity.md#zi-quantile-residuals)
checks the fit with conditional quantile residuals. The
[paired simulation example](docs/src/gllvmtmb-parity.md#zi-simulate-ranks)
uses seeded count draws to check simulation ranks.
The [paired variance-share example](docs/src/gllvmtmb-parity.md#bridge-derived-variance)
reports point communalities and Gaussian repeatability for repeated measurements.
The [paired total covariance example](docs/src/gllvmtmb-parity.md#paired-omega-report)
uses named response axes in the `extract_Omega` report.
The [paired residual variance example](docs/src/gllvmtmb-parity.md#paired-residual-split) shows the standalone report.
The [paired NB2 variational example](docs/src/gllvmtmb-parity.md#fit-nb2-variational)
fits a separate size for each count response. The
[paired Beta example](docs/src/gllvmtmb-parity.md#fit-beta-variational)
fits proportions with a separate precision for each response.
The same workflow covers [grouped beta-binomial trials](docs/src/gllvmtmb-parity.md#fit-betabinomial-variational)
and [zero-truncated Poisson counts](docs/src/gllvmtmb-parity.md#fit-truncated-poisson-variational).
The [paired zero-truncated NB2 example](docs/src/gllvmtmb-parity.md#fit-truncated-nb2-variational)
fits a separate size for each positive count response.
The [paired Student-t example](docs/src/gllvmtmb-parity.md#fit-student-variational)
shows both estimated and fixed degrees of freedom. The
[paired Tweedie example](docs/src/gllvmtmb-parity.md#fit-tweedie-variational)
uses nonnegative real responses and shows estimated and fixed power.
The [paired NB1 example](docs/src/gllvmtmb-parity.md#fit-nb1-variational)
fits a count variance proportional to the mean, with separate response dispersions.
The [paired Delta example](docs/src/gllvmtmb-parity.md#fit-delta-variational)
fits measured zeros and positive amounts with a shared latent predictor.
The [paired ordinal variational example](docs/src/gllvmtmb-parity.md#fit-ordinal-probit-variational)
uses a separate set of cutpoints for each response.
The [paired binomial links example](docs/src/gllvmtmb-parity.md#fit-binomial-links-variational)
shows probit and complementary log-log fits and the explicit logit JJ option.
The [paired VA-Wald example](docs/src/gllvmtmb-parity.md#fit-va-wald)
shows fixed-effect covariance and confidence intervals in both packages.

For pair-level covariance from a fitted kernel, use
`predict_cross_covariance(fit; level = :cross, ...)`. The
[paired cross-lineage example](docs/src/gllvmtmb-parity.md#fitted-cross-covariance)
shows labeled selectors and the kernel metadata.

The Gaussian speed benchmark compares the shared-residual closed-form special
case with a matched R configuration. Its results apply to that configuration.

For an ordinary Poisson quadrature fit, `nobs(fit)`, `dof_residual(fit)` and
`bic(fit)` use its stored measured cells. See the
[paired model comparison](docs/src/postfit-tables.md#poisson-quadrature-model-comparison). Use
[`fitted(fit)`](docs/src/postfit-tables.md#poisson-quadrature-training-predictions)
to read the retained conditional means. The
[quadrature interval example](docs/src/confidence-intervals.md#wald-intervals-for-poisson-quadrature)
uses the same saved responses for intervals and covariance. The
[paired simulation example](docs/src/postfit-tables.md#poisson-quadrature-training-simulation)
shows marginal and conditional draws on the saved grid.

## Confidence intervals

The fitted table above keeps its responses and mean design. Use
`confint(fit; parm = "b_fix[1]")` for a Wald interval, or add
`method = :profile, format = :matrix` for the profile interval and named
bounds from the paired R example. This separate matrix example shows Wald,
profile and bootstrap calls that take the original matrix `y`.

Retained Poisson and grouped-binomial fits also support ordinary
`vcov(fit)`, `stderror(fit)`, and `confint(fit; method = :wald)`.
The [paired wide and long examples](docs/src/gllvmtmb-parity.md#read-fixed-effect-wald-intervals)
show how to request the same fixed-effect interval in R and Julia.
Use `predict(fit, newdata)` for stacked prediction rows. The
[paired prediction example](docs/src/gllvmtmb-parity.md#predict-poisson-counts-on-new-rows)
shows how to request predictions for known and new units.
For Poisson counts with varying observation effort, the
[paired exposure example](docs/src/gllvmtmb-parity.md#predict-poisson-counts-at-a-new-exposure)
shows how to fit and predict with a known log-exposure offset.
The [paired row-weight example](docs/src/gllvmtmb-parity.md#retained-poisson-row-weights)
shows likelihood weights that vary across responses within a unit.
The [paired Gaussian simulation example](docs/src/gllvmtmb-parity.md#ordinary-gaussian-seeded-simulation)
shows conditional draws and simulation-rank residuals in both layouts.
The [paired simulation example](docs/src/gllvmtmb-parity.md#simulate-responses-on-the-fitted-rows)
shows seeded draws on the retained fitting rows. The
[paired rank check](docs/src/gllvmtmb-parity.md#check-ranks-from-simulated-responses)
compares observed responses with their fitted-model draws. The
[paired grouped binomial residual example](docs/src/gllvmtmb-parity.md#check-grouped-binomial-residuals)
uses each row's trial count for the conditional Q–Q plot.
The [grouped-family example](docs/src/gllvmtmb-parity.md#check-retained-grouped-exact-residuals)
shows the same workflow for NB1, NB2, Gamma and Beta. The
[paired new-row example](docs/src/gllvmtmb-parity.md#simulate-counts-on-new-rows)
shows seeded Poisson draws on a prediction table.
The [grouped-family simulation example](docs/src/gllvmtmb-parity.md#simulate-retained-grouped-fresh-rows)
shows the same workflow with fitted response-specific dispersion.



For a quoted Gaussian mesh fit, `confint(fit; parm = "b_fix[1]")` defaults to
a profile interval. Use `method = :wald` for the fixed-effect Wald interval.
The [paired spatial example](docs/src/structured-dependence.md#spatial-fields-on-a-supplied-mesh)
shows both calls and the unified `spatial(...)` formula for wide and long data.

```julia
using GLLVModels, Random

Random.seed!(0)
p, K, n = 20, 2, 200
Λ_true = randn(p, K); for i in 1:K, k in 1:K; if i < k; Λ_true[i, k] = 0; end; end
for k in 1:K; Λ_true[k, k] = abs(Λ_true[k, k]) + 0.5; end
ψ_true = 0.15 .+ 0.10 .* rand(p)
y = Λ_true * randn(K, n) .+ sqrt.(ψ_true) .* randn(p, n)

fit_shared = gllvm(@formula(y ~ 0), y, NamedTuple(); K)
GLLVModels.confint(fit_shared; y = y)                                 # Wald (default)
GLLVModels.profile_ci(fit_shared, "sigma_eps"; y = y)                 # profile likelihood
GLLVModels.bootstrap_ci(fit_shared; y = y, n_boot = 20, seed = 42)    # parametric bootstrap; use 1000 or more for real work
```

## Prior-table adapter

The Binomial covariate Laplace route accepts named Normal or Student-t priors
on shared covariate coefficients and response-specific intercepts, optionally
together with one blanket loading ridge. Formula fits supply covariate names
from the model matrix; direct `fit_gllvm_cov` calls can supply
`coefficient_names` (otherwise names are `x1`, `x2`, …) and `response_names`
(otherwise names are `trait_1`, …). For wide matrices, response names follow
the rows of `Y`. The coefficient priors use normalized link-scale densities.
`ridge(lambda)` remains the unnormalized penalty
`0.5 * lambda * sum(abs2, Lambda)`. For the separate Gaussian prior-table
routes, including residual SD and named-source unique SD priors, see the
[prior guide](docs/src/priors.md).

```julia
using GLLVModels, Distributions, Random
using StatsModels: @formula
Random.seed!(42)
Y_binomial = Int.(rand(4, 40) .< 0.35)
x = randn(40)
priors = (;
    prior = ["normal(0,2.5)", "normal(0,1.5)", "ridge(4)"],
    class = ["fixef", "fixef", "loading"],
    coef = ["temperature", "species_a", "all"],
    dpar = ["mu", "mu", "mu"],
    scale = ["link", "link", "loading_coef"])
response_names = ["species_a", "species_b", "species_c", "species_d"]
fit = gllvm(@formula(y ~ 1 + temperature), Y_binomial, (temperature = x,);
            family = Binomial(), K = 1, priors = priors,
            response_names = response_names)
fit.loglik                                  # data-only marginal log likelihood
fit.prior_metadata.fixed_effect_penalty     # normalized Normal penalty
fit.prior_metadata.loading_penalty           # blanket loading ridge penalty
fit.prior_metadata.total_objective           # negative log likelihood + penalties
```

The `student_t(location, scale, df)` row uses a normalized Student-t density.
Prior-penalized `GllvmCovFit` objects retain resolved targets and penalty
components, and `confint` refuses to treat their curvature as calibrated
uncertainty. Refit without priors for ordinary likelihood intervals. The older
no-covariate `fit_gllvm(...; priors=loading_table)` adapter still accepts the
single loading-ridge row for compatibility.

## Choosing the outer optimizer

The ordinary Gaussian, Poisson Laplace, and shared-r NB2 fitters accept
`optimizer = :lbfgs` or `:bfgs`; the default `optimizer = nothing` preserves
their existing behavior. The default per-trait NB2 formula route accepts the
same choice without changing its dispersion model. Explicit choices run
directly, without the legacy Poisson/NB2 BFGS continuation. Inspect the actual
stages with `optimizer_info(fit)`. AGHQ, grouped covariance, and other nested
routes reject explicit selection. Profile and bootstrap intervals also reject
fits made with an explicit choice because their internal refits do not yet
forward it.

For a quick Poisson comparison, `Y` is a count matrix with responses in rows
and sites in columns. Omitting `optimizer` keeps the existing default policy;
select either supported solver explicitly and inspect the recorded method:

```julia
using GLLVModels

Y = [1 0 3 2 0 1 4 0 2 1 0 3;
     0 2 1 0 3 1 0 4 1 0 2 1;
     2 1 0 3 1 0 2 1 4 0 1 2]
fit_bfgs = fit_poisson_gllvm(Y; K = 1, optimizer = :bfgs)
fit_lbfgs = fit_poisson_gllvm(Y; K = 1, optimizer = :lbfgs)
optimizer_info(fit_bfgs)
optimizer_info(fit_lbfgs)
```

See the [tutorial](docs/src/tutorial.md) for a matched-start comparison and
convergence and likelihood checks.

```julia
using GLLVModels, Distributions

Y_count = [1 0 3 2 0 1 4 0 2 1 0 3;
           0 2 1 0 3 1 0 4 1 0 2 1;
           2 1 0 3 1 0 2 1 4 0 1 2]
K_count = 1
β_start = [0.1, -0.1, 0.2]
Λ_start = reshape([0.12, -0.06, 0.08], 3, K_count)

fit_lbfgs = fit_gllvm(Y_count; family = Poisson(), K = K_count,
    β_init = β_start, Λ_init = Λ_start, optimizer = :lbfgs)
fit_bfgs = fit_gllvm(Y_count; family = Poisson(), K = K_count,
    β_init = β_start, Λ_init = Λ_start, optimizer = :bfgs)
@show fit_lbfgs.converged fit_bfgs.converged
@show fit_lbfgs.loglik fit_bfgs.loglik
optimizer_info(fit_lbfgs)
optimizer_info(fit_bfgs)
```

Both fits use the same count matrix, family, latent rank, and supplied starting
values, so this compares optimizer paths without changing the model. Compare
their convergence flags and likelihoods; different local optima remain possible.

## Why

GLLVMs decompose a multivariate response into a low-rank latent factor
structure plus optional fixed effects, observation-level random effects, and
phylogenetic / spatial random effects. The Gaussian case has a closed-form
marginal:

```
y[t, s] = X[t, s, :]'β + Λ_B η_B[s][t] + ε[t, s]
```

with η_B i.i.d. standard Gaussian, ε i.i.d. Gaussian with variance σ_eps².

`GLLVModels.jl` exploits the closed-form Gaussian marginal:

```
y_s ~ N(X_s β, Λ_B Λ_B' + diag(d_total))
```

— solving directly via SVD (PPCA closed form) when possible, otherwise
warm-starting LBFGS with the PPCA initialisation. Per-iteration cost is
O(p K² + K³) via the Woodbury identity (instead of O(p³) for generic
Cholesky). On our published Gaussian closed-form profile grid that path runs
**median 265.1× faster (range 161–698×)** than the R `gllvmTMB` engine on the
same problem, with answers agreeing to at
least six significant digits (worst case across our benchmark grid:
`|Δ logLik| = 2.3e-07`, `Σ_y` relative Frobenius `4.4e-05`; see
[Benchmarks](https://itchyshin.github.io/GLLVModels.jl/dev/benchmarks)).

That range describes the **Gaussian closed-form path only**, where GLLVModels.jl
uses a closed-form marginal and R uses a TMB Laplace approximation — an
algorithmic difference, not a language one. Non-Gaussian families use a dense
Laplace on both sides and the measured factors are far smaller (Gamma ≈ 1.6×,
zero-truncated Poisson ≈ 2.2×). Do not read the headline as a general claim
about the package; the Benchmarks page opens with the same warning.

## Comparison to MixedModels.jl

> **Loading both in one session breaks six verbs.** GLLVModels.jl and MixedModels.jl each
> export `confint`, `aic`, `bic`, `predict`, `fitted` and `residuals` as unrelated generics,
> so the bare names become ambiguous. Qualify the call (`GLLVModels.confint(...)`) — see
> [Common pitfalls](https://itchyshin.github.io/GLLVModels.jl/dev/pitfalls).

`MixedModels.jl` is the canonical Julia engine for linear mixed models
with sparse random-effect design matrices. `GLLVModels.jl` solves a
*different* model class — reduced-rank latent factors. Use:

| Model | Engine |
|-------|--------|
| `(1 | site)` random intercept, no latent factors | MixedModels.jl |
| GLLVM with K ≥ 1 latent factors | GLLVModels.jl |

## Features

- Closed-form Gaussian marginal log-likelihood (no Laplace approximation)
- One-part GLM response families via a Laplace marginal: Poisson, negative binomial
  (NB2 and NB1, linear variance), Binomial / Bernoulli, beta-binomial
  (overdispersed binomial), Beta, Gamma, Exponential, Ordinal (logit or probit only),
  Tweedie, Student-t (heavy-tailed continuous, fixed finite positive `ν` or estimated
  degrees of freedom with `StudentTFamily()`; outlier-robust
  alternative to Gaussian, `family = StudentTFamily(ν)`), Conway–Maxwell–Poisson
  (under- or over-dispersed counts, `family = COMPoisson()`; marker `ν` is a
  tag payload, always estimated)
- Grouped Tweedie has explicit fixed-common, shared-estimated and per-species
  estimated power controls; these are distinct models, with separate parameter
  counts. Full R0.7.0 Core + AGHQ parity remains under validation.
- Heteroscedastic Gaussian with per-species variance (`fit_gaussian_pervar_gllvm`),
  including explicit full-rank fixed-effect designs profiled by GLS. The development
  `fixed_residual_sd` option separates a supplied residual scale from estimated
  unique variances. `gllvm(...; family=Normal(), pervar=true)` exposes the complete
  formula mean design. AGHQ requests retain exact Gaussian/Laplace with explicit
  fallback provenance; bridge and interval parity remain unverified.
- Per-species / grouped dispersion (`disp.group`) for NB2, NB1, Beta, beta-binomial,
  Gamma, and Tweedie via the `_grouped` drivers — per-species is the `fit_gllvm`
  default for NB1, Beta, and beta-binomial (`family = NB1()`,
  `family = BetaBinom()`), matching gllvmTMB. For NB2, per-species `r` is the
  default through `gllvm(@formula(...))` and the R bridge, while bare
  `fit_gllvm(Y; family = NegativeBinomial())` fits one shared `r`; pass
  `disp_group = :species` for per-species `r`. Delta-lognormal and Delta-Gamma
  likewise default to per-species dispersion (`disp_group = :species`); shared
  dispersion remains available via `disp_group = :shared`
- Two-part / mixture families: Delta-lognormal, Delta-Gamma, Hurdle-Poisson,
  Hurdle-NB, Beta-hurdle, and ordered-beta via `family = DeltaLogNormal()` /
  `DeltaGamma()` / `HurdlePoisson()` / `HurdleNB()` / `BetaHurdle()` /
  `OrderedBeta()` on `fit_gllvm` (no-X; Delta marker `σ`/`α`, Hurdle-NB `r`,
  Beta-hurdle `φ`, and Ordered-beta `c0`/`c1`/`φ` are tag payloads;
  `HurdlePoisson()` is empty), plus named drivers; ZIP, ZINB, ZIB
  (zero-inflated binomial)
- Variational (VA / ELBO) estimator alongside Laplace, with VA-based SEs
- Ordination trio: unconstrained, concurrent (`num.lv.c`), constrained / RRR (`num.RR`)
- Fixed effects (X β), including fixed-zero coefficient masks for shared
  Gaussian and non-Gaussian covariates; species-specific covariates, fourth-corner
  trait–environment interactions, fixed and random community row effects,
  quadratic response
- A Tables.jl prior-table adapter for named Normal/Student-t response
  coefficients plus an optional blanket Binomial loading ridge on the
  covariate Laplace route; legacy no-covariate loading-ridge tables remain
  supported.
- Phylogenetic random effects (with user-supplied Σ_phy) — and a phylogenetic
  GLM fit (`fit_phylo_glm`) for non-Gaussian families via an augmented-state
  joint Laplace
- SPDE / Matérn spatial latent field, with kriging prediction
- Offsets, response-missing masks for GLM Laplace rows and for the ordinary
  and per-species Gaussian fitters (a `missing` entry in `Y` derives the mask),
  Dunn–Smyth residuals, AIC / BIC,
  `predict` / `getLV` / `ordination`, and an `@formula` front-end
  (wide formula tables require one row per site, including intercept-only fits;
  an empty table is allowed when there are no covariates)
- Automatic latent-dimension selection: omitting `K` from `fit_gllvm(Y;
  family)` sweeps `K` (guarded against non-converged, non-improving, and
  runaway fits) and returns the chosen fit with a one-line message; call
  `select_lv` directly for the full per-`K` comparison table
  (`Kmax`, `criterion = :bic_sites` default). See the tutorial's
  "Choosing the number of latent dimensions" section — the chosen `K` is
  an estimate, not ground truth, and downstream intervals are conditional
  on it.
- Ordinary Gaussian rank selection also accepts
  `select_lv(@formula(value ~ 1), long; response = :response, unit = :unit, d_max = 2)`.
  The [paired example](docs/src/gllvmtmb-parity.md#diagnostic-rank-display)
  uses the same data in both layouts.
- Structured latent-rank selection: use `select_lv(Y, sources; ranks, criterion)`
  to compare named covariance-source ranks and inspect candidate fits and scores.
  For replicated hurdle counts, the [paired formula example](docs/src/gllvmtmb-parity.md#compare-hurdle-ranks)
  uses ordinary `gllvm` with named rank candidates and `hurdle_poisson()`.
  Use `family(fit)` for the component links and `print(fit)` for the measured and positive counts.
  The [rank selection tutorial](docs/src/rank-selection.md) walks through Gaussian
  and grouped binomial examples, response masks, and blocked selection
  for Poisson, right-censored Poisson, zero-inflated Poisson, hurdle Poisson,
  hurdle Beta, grouped binomial counts, and replicated Lognormal,
  Exponential, and Student-t responses with missing measurements.
  It also describes blocked selection for complete NB2 counts and rank
  selection for mixtures of Gaussian, Poisson, Exponential, and
  Bernoulli logit traits. Further examples cover mixtures of Gaussian
  measurements, Poisson counts and Gamma amounts, and Gaussian or Poisson
  paired with NB2 count traits.
- Wald / profile / bootstrap CI routes across scalar-dispersion GLM, grouped
  NB2/NB1/Beta/Gamma, and two-part families; grouped Tweedie, per-trait
  ordinal, and bridge-only edge rows remain status-gated before promotion
- Predictor-informed latent-score effect CIs target `B_lv = Lambda * alpha_lv'`
  for admitted ordinary Gaussian, Poisson, NB2, Binomial, Beta, Gamma, and
  shared-cutpoint Ordinal fits; profile-likelihood calls can be limited to
  selected entries of `vec(B_lv)` with `profile_indices`
- PPCA closed-form initialisation
- Structure-aware Cholesky (Woodbury for Λ Λ' + diag)
- EM-FA solver as an alternative to LBFGS

Poisson, NB2, Binomial, Beta, and Gamma use analytic Laplace outer gradients by
default on plain no-mask/no-offset fits, with finite-difference fallback. The
remaining sparse-Cholesky / CHOLMOD paths stay conservative until their analytic
gradients clear the same runtime accuracy gate; the VA estimator adds analytic
inner and envelope-theorem outer gradients.

Truncated NB2 accepts explicit `disp_group=:species` through `fit_gllvm` and
intercept-only wide/long formulas. Its default remains shared dispersion;
partial grouping and site covariates remain unsupported.

The truncated-Poisson R→Julia bridge rejects fractional, non-finite, or
inexactly representable counts before fitting; it never rounds the response.

## Development status

This section keeps the project's internal status notes. They describe what has
and has not been checked against R. They are not needed to run the Quick start.

### Grouping, precision and phylogenetic routes

Development grouping route: `fit_gllvm(Y; grouping=[GroupingTerm(:unit;
mode=:indep)], unit=labels)` jointly fits shared effects for Gaussian and the
four named non-Gaussian families. Formula
routing, interval diagnostics, full fixed-effect `vcov` and structured summaries are described in
[Joint named grouping models](docs/src/grouped-models.md). Full Destination B
qualification remains in progress. The explicit Gaussian `phylo=PrecisionPhy`
route supports precision-only fits and a bounded joint independent-grouping
model; source-specific covariance and full-marginal interval diagnostics remain
separate from frozen-R admission and recovery evidence.
GLLVModels.jl remains an experimental partial R-to-Julia bridge, not 0.7 parity.
Precision-only fitting offers `residual_mode=:shared` alongside the unchanged
trait-specific default; the joint grouping route remains trait-specific.
Eligible independent Gaussian grouping models also have an explicit
`grouped_gaussian_variance_profile(Y, fit; term=:unit, trait=1)` route;
inspect its status and limitations in the grouping guide before using endpoints.
The explicit Julia multivariate precision route is documented in the
[development bridge guide](docs/src/precision-bridge-development.md);
public R `phylo_rr` admission is still closed. The named Julia twin of R's bare
Gaussian `phylo_latent(species, d = K)` is `fit_phylo_latent_gllvm(Y, species;
d, tree)` (species matched by label; paired R and Julia receipts at gllvmTMB
P1; promotion pending).

### Temporal and spatial fields

See the [paired temporal formulas](docs/src/temporal.md#fitting) for standalone
Gaussian AR1 and OU models. For Gaussian fields on a supplied mesh, see
the [paired spatial formulas](docs/src/structured-dependence.md#spatial-fields-on-a-supplied-mesh).
The Gaussian latent example includes `unique = true` for response-specific
spatial fields alongside the shared fields.
The guide also compares named spatial covariance entries and response
correlations through `extract_Sigma_table` and `extract_correlations`.
Both guides show `responses(...)` for wide tables and a `response` label
column for long tables.
See the [temporal bootstrap example](docs/src/temporal.md#bootstrap-with-matched-seeds)
for the explicit R seed rule.

### Fixed-covariance source models

For ordinary structured Gaussian formulas, use `fitted(fit)` for training
predictions and `predict(fit, grid; format = :table)` for fresh long data.
See the [paired wide and long workflow](docs/src/gllvmtmb-parity.md#gaussian-source-prediction).
Use `modelmatrix(fit)`, `modelframe(fit)`, and `dof_residual(fit)` to
[inspect the fitted design](docs/src/gllvmtmb-parity.md#gaussian-source-design).
See the [training-design example](docs/src/gllvmtmb-parity.md#bridge-training-design)
for the R Julia-engine refusal.

Fixed `ordinal_probit()` and `ordinal_logit()` models support both
`responses(...) ~ 1` in wide data and the ordinary long formula.
See the [paired ordinal cutpoint example](docs/src/gllvmtmb-parity.md#fit-ordinal-probit-and-report-cutpoints). The
[paired latent ordinal example](docs/src/gllvmtmb-parity.md#ordinal-laplace-layouts)
shows the loadings-only Laplace fit in both shapes.
For a nonordinal Gaussian or ordinary Poisson
fit, the [explicit R cutpoint format](docs/src/postfit-extractors.md#ordinal-cutpoint-tables)
gives an empty table for the checked unweighted, unpenalized routes.
The same report gives fitted point cutpoints for the checked ordinal
quadrature workflow, with standard errors marked missing. For complete
rank-one Gamma and supported NB2 variational fits, see the [fixed-effect Wald report](docs/src/gllvmtmb-parity.md#fit-va-wald).
For independent relationship effects, use `common = true` to
[share one variance across responses](docs/src/gllvmtmb-parity.md#relationship-intercept-aliases).
The [unified phylogenetic formula](docs/src/gllvmtmb-parity.md#unified-phylogenetic-formula)
also accepts the shared fit and explicit response covariance modes.

`fit_gaussian_sources(...; sigma_eps_fixed=s)` also supports a specified positive
residual SD; omitted means it is estimated. Fixed coordinates are excluded from
`dof`, gradients and Hessians. This does not establish full source-model parity.

Use `gllvm(:(y ~ 1 + phylo_latent(group, vcv=K, d=1) + latent(group, d=0)),
Y, data; kernel_env=(K=K,), kernel_labels=labels, sigma_eps_fixed=known_sd)`
for trait intercepts and two sources on the same grouping column. Here `labels`
follow the matrix row order. With one measurement per group, use a known
positive observation SD for this rank-zero ordinary term. A phylogenetic pair
also accepts `d = "auto"`.
For a supplied animal relationship matrix, use
`animal_latent(group, A=K, d=1)` with numeric ranks, or use `d = "auto"` in
`0 + trait | group` terms for complete Gaussian responses with BIC. Supply a
positive fixed observation SD for one measurement per group, or omit it
to estimate a common observation SD with repeated measurements.
Gaussian–NB2 and Gaussian–Gamma–NB2 mixtures support BIC and
whole-group blocked CV with repeated measured Gaussian responses and an
estimated Gaussian observation SD. Use `missing` for unmeasured cells.
With complete Gaussian responses, quoted `animal_indep`, `animal_dep`,
`phylo_indep`, and `phylo_dep` also accept fixed labelled matrices. Use them
alone or pair them with ordinary `latent` to choose that term's rank.
Quoted Gaussian formulas also accept two named `kernel_latent` terms
on a common grouping with fixed positive `sigma_eps_fixed`. Use numeric
`d` for fixed ranks or `d = "auto"` with named candidates, `criterion`
and `folds`. For supported Gaussian blocked CV, `gaussian_restarts=true`
opts into training-only restarts, including a fixed positive companion rank. In the explicit source API,
`count_restarts=true` enables bounded restarts for the supported NB1 and
zero-inflated NB2 layouts. `nb1_restarts=true` remains available for NB1.
`delta_restarts=true` enables one bounded restart for masked `DeltaGamma` blocked CV
(the `(phy = 1, tip = 0)` candidate only); it cannot be combined with the other restart options.
See the [paired R and Julia examples](docs/src/rank-selection.md).

Local development candidate: `SourceCovariance` and `fit_gaussian_sources`
represent fixed covariance among source nodes with explicit observation-to-node
projections. Targeted numerical checks and six retained comparisons with R
0.7.0 pass. This evidence is limited to those fixed Gaussian source models;
explicit-source Gaussian formulas support fixed predictors with a complete mean
design. R bridge support, calibrated uncertainty and performance improvements
remain unverified. See the structured-dependence guide for covariance axes
and the nearly singular unique-variance case.

### Benchmark wording corrections

Corrected 2026-08-25: this previously read "matched to 1e-7 in log-likelihood
and 1e-5 in Σ_y". Both bounds are exceeded by the package's own published
table — worst case 2.343e-07 and 4.424e-05 respectively. The benchmarks page
was already accurate; the summary here was not.

Corrected 2026-08-26: the speedup claim in the same sentence read "often
10-100× faster". Every cell in the package's own wall-clock table is between
161× and 698×, so no measured cell fell inside the advertised range — it
understated the repo's own data. The 2026-08-25 pass fixed the agreement
bounds and left the neighbouring clause untouched.

### Poisson AGHQ candidate

Use the [nested Poisson variance profile](docs/src/se-profile-machinery.md#profile-a-poisson-unique-variance)
to compare fixed unique variances on a complete rank-one Poisson model fitted
with either a wide or a long formula.

`fit_poisson_gllvm(Y; K=2, aghq=5)` opts into unpenalized adaptive quadrature
for an ordinary log-link Poisson latent block. Default fits remain Laplace.
Inspect `fit.integration` for actual integration, fallback reasons and retained
attempts. Inference uses the fitted frozen-node objective; full Stage 1a parity,
recovery and coverage remain unverified. See the quickstart for controls and limits.

`fit_binomial_gllvm(Y; K=2, N=trials, aghq=5)` also exposes an ordinary
binomial candidate with logit, probit or cloglog link. Trials, masks and offsets
are retained for inference and postfit methods. `predict` returns probabilities;
`simulate` returns counts. The original five-node binomial comparison currently
fails both-engine convergence and the likelihood gate; do not infer full parity.

`fit_gaussian_gllvm(Y; K=2, aghq=3)` adds the shared-residual-SD Gaussian
candidate. Default fitting remains the exact Gaussian marginal with zero mean;
use `X[p,n,q]` for fixed effects. Recorded masks, offsets and fixed-zero
coefficients carry through prediction and inference. Gaussian AGHQ uses a real
outer quadrature fit, even though the exact marginal is available as a check.
Its interval objective is the fitted frozen-node surrogate. See the quickstart
for an executed example; this does not establish the whole parity programme.

## Citation

If you use `GLLVModels.jl` in published work, please cite:

> Nakagawa, S. (2026). GLLVModels.jl: Generalised Linear Latent Variable Models in
> Julia. <https://github.com/itchyshin/GLLVModels.jl>

## License
