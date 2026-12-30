# API Reference

This page documents the public API of `GLLVModels.jl`, categorized by functional domain.

---

## Model Fitting

### Outer optimizer selection

The ordinary Gaussian, Poisson Laplace, shared-dispersion NB2 Laplace, and
per-trait NB2 Laplace fitters accept `optimizer = nothing` (the unchanged
historical default), `optimizer = :lbfgs` / `:bfgs`, or a configured
`Optim.LBFGS()` / `Optim.BFGS()` object. An explicit choice runs that method
directly; it does not invoke the Poisson/NB2 legacy BFGS continuation. For the
default per-trait NB2 formula route, explicit LBFGS also skips the historical
BFGS Poisson-ridge polish, while explicit BFGS uses BFGS for each executed
stage. Use `optimizer_info(fit)` to inspect the immutable per-fit receipt,
including the requested and actual method, derivative path, controls, and each
outer attempt. `select_lv` carries the request to each candidate fit.

This option does not select inner latent-mode or AGHQ solvers. Explicit choices
are refused on AGHQ/adaptive, variational, composite/grouped-covariance,
phylogenetic, row-effect, pervar, and other family routes. Profile and bootstrap
interval refits are also refused for fits made with an explicit optimizer,
because those internal refits do not yet forward the selected method; use the
historical default fit for those interval methods.

### Migrate selected matrix fits to formulas

If a Gaussian matrix design contains one intercept per response followed
by a site-level slope shared by all responses, `y ~ 1 + x` builds that
same design. Supply one `x` per column of `Y`. A fixed-coefficient mask
uses the same intercept-then-slope order. Keep the direct matrix fitter
for a design with response-specific slopes or other columns outside
this formula.

```julia
fit = gllvm(@formula(y ~ 1 + x), Y, (; x);
            K = 1, offset = O, optimizer = :bfgs, iterations = 250)
```

For an intercept-only NB2 model, the matrix fitter defaults to one
shared dispersion. Set `disp_group = nothing` in the formula to select
the shared-dispersion fitter explicitly:

```julia
using Distributions: NegativeBinomial

fit = gllvm(@formula(y ~ 1), Y, (;);
            family = NegativeBinomial(), K = 1, disp_group = nothing,
            mask = measured, offset = O)
```

Omit the `mask` for complete data. Here `measured` is a Boolean matrix
with the shape of `Y`, and `O` is the same known offset used with the
matrix fit. The formula default estimates one dispersion per response.

### Unified & General Fitters

On supported Gaussian wide tables, select the measurement columns with
`responses(...)` in a quoted formula. With long data, pass
`response = :response` and `unit = :unit` to select the label and ID
columns. In `miss_control(...)`, the `response` and `predictor` arguments
choose what to do with missing measurements and missing covariates.
The [paired examples](gllvmtmb-parity.md#Fit-the-same-wide-Gaussian-model-in-R-and-Julia)
show both layouts and list the legacy spellings. For a wide Gaussian fit with
either value of `unique`, `coef(fit)` returns the fixed-effect estimates in response
order. With `unique = false`, use `vcov(fit; parm = :fixed)` for their
covariance, as returned by `vcov(fit)` in R. Julia's default includes
the other fitted parameters on that route. Use `missing` for unmeasured
responses in this shared-residual Gaussian fit. Its training predictions
retain the full response-by-unit grid.
Use `modelmatrix(fit)` to inspect the fitted fixed-effect design. It
returns one row per measured cell, in unit order with responses varying
within unit. A native Gaussian fit can use the same accessor when it
retains its training design. Long-formula designs use the sorted
unit and response labels and keep the contrasts used at fitting.
With `keep_data = true`, an ordinary long Gaussian fit also retains its
measured rows and fitted terms. Use `modelframe(fit)` for those rows and
`terms(fit)` for the fixed-effect formula, including the response
indicators for separate intercepts. A wide Gaussian fit already has
the information for both calls. Retained Poisson, binomial, NB1, NB2,
Beta and Gamma fits return their measured cells through these accessors. Use
`rule = :gllvmtmb_julia` to reproduce the training-data refusal
of the checked R Julia-engine fit.
`dof_residual(fit)` subtracts the fitted parameter count from
the measured-cell count. On a native fit that needs the response
matrix to count observations, use `dof_residual(fit, Y; mask)`.
For Poisson and binomial, this requires a retained likelihood-fitting
record. Some older count fits share their type with variational fits
and carry no such record.

On complete Gaussian data, a quoted `0 + latent(..., unique = false)`
formula fits free loadings and fixes all response means to zero. Use
`latent(1 | unit)` in wide data or `latent(0 + response | unit)` in long
data. See the [paired table example](working-with-a-fit.md#Fit-a-zero-mean-model-from-tables).

A quoted complete Gaussian relationship fit supplies `modelmatrix(fit)`,
`modelframe(fit)`, and `dof_residual(fit)`. For long data, the design and
frame follow the submitted order. See the
[paired structured design example](@ref gaussian-source-design).

Complete zero-inflated formula fits supply `modelframe(fit)`, `terms(fit)`
and `modelmatrix(fit)`. The grouped binomial long formula can pair
successes and failures with `cbind`. See the
[paired count design example](@ref zi-training-design).

For fixed ordinal probit and logit, use `responses(...) ~ 1` in the
wide formula or `@formula(value ~ 1)` with response and unit labels in
long data. The [paired ordinal example](gllvmtmb-parity.md#fit-ordinal-probit-and-report-cutpoints)
uses the same outcomes and reports the free cutpoints. For a shared
latent axis, see the [paired ordinal Laplace formulas](@ref ordinal-laplace-layouts).

A retained Poisson fit supplies randomized-quantile and simulation-rank
Q–Q plots, rootograms, grouped statistics and density overlays through
`predictive_check`. See the [paired examples](gllvmtmb-parity.md#check-retained-poisson-predictions).
A retained grouped binomial fit also supplies exact conditional
randomized-quantile residuals through
`residuals(fit; type = :randomized_quantile)` and Q–Q plots through
`predictive_check`. See the
[paired grouped binomial example](@ref check-grouped-binomial-residuals).
Retained NB1, NB2, Gamma and Beta fits support the same exact
conditional diagnostics. See the
[paired grouped-family example](@ref check-retained-grouped-exact-residuals).
Use `simulate(fit; newdata, seed)` to draw fresh rows from the
selected responses' fitted distributions. See the
[paired fresh grouped simulation example](@ref simulate-retained-grouped-fresh-rows).

Use `simulate(fit; rule = :gllvmtmb, seed = 173)` for seeded ordinary
Gaussian draws in fitted row order. See the
[paired Gaussian simulation example](@ref ordinary-gaussian-seeded-simulation)
for conditional draws and simulation-rank residuals.

On the same wide Gaussian fit, use `extract_latent_scores(fit; format = :matrix)`
for scores with unit and axis labels. Use `select_lv(formula, data; unit = :unit,
d_max = 2, criterion = :bic)` to compare ranks by R's cell-count BIC. Supply
`@formula(value ~ 1)` with `response` and `unit` for the same comparison
from complete long Gaussian data. Julia's formula rank-selection default
counts units. See the [paired rank example](@ref diagnostic-rank-display).

For a result from `simulate_site_trait`, read the generating scores with
`extract_latent_scores(sim; level = :unit_obs, format = :matrix)`. The
[paired simulator example](gllvmtmb-parity.md#read-simulated-scores)
shows the site and observation tiers and their row order.

On retained Poisson wide and long fits, `offset = :log_exposure`
names a column of finite log exposures. Use `keep_data = true` and
supply that column again on stacked prediction tables, or pass
`offset` as a scalar or row-aligned vector. See the
[paired exposure example](gllvmtmb-parity.md#predict-poisson-counts-at-a-new-exposure).
A numeric training offset uses a response-by-unit matrix or another
supported broadcast shape. If you use numeric training offsets, pass
fresh offsets explicitly.

For matrix prediction at fitted units, use `modes = :training` when
changing exposure and holding the fitted scores fixed. Wide Poisson
weights take one value per unit and multiply each response's conditional
log density at that unit. Ordinary likelihood criteria require unit weights.
For retained long Poisson data, use a column such as
`weights = :case_weight` or one weight per submitted row.
See the [paired weighted example](@ref retained-poisson-row-weights).

For wide binomial logit data, select each grouped response with
`cbind(successes, failures)` inside `responses(...)`. A plain column
represents one trial. Pass the observed successes and trial counts as
`Y` and `N` to post-fit functions. Count measured cells with
`nobs(fit, Y; mask = N .> 0)` when the trial matrix uses zeros for
unmeasured cells.

Wide Beta fits use per-response dispersion by default. Wide Gamma fits use
Julia's shared dispersion. Set `disp_group = :response` for the per-response
Gamma fit used by gllvmTMB. In ordinary `gllvm` formula fits,
`disp_group = :species` remains an equivalent spelling on supported routes.

For a grouped Gaussian fit, `predict(fit)` returns the fixed-effect
training mean. Use `predict(fit; re_form = :all)` to include the fitted
group effects, as in R's default prediction on its training data.

The explicit Gaussian `phylo=PrecisionPhy` route supports precision-only
`residual_mode=:trait` (default) or `:shared`. Joint ordinary grouping retains
trait-specific residuals. See the [developer guide](precision-bridge-development.md)
for the Julia-side interface, interval diagnostics, and the fact that this model
is not currently available through the public R bridge.

`fit_phylo_latent_gllvm` is the named twin of gllvmTMB's bare Gaussian
`phylo_latent(species, d = K)`: species matched by label, a `tree` (Newick or
`AugmentedPhy`, polytomies admitted) or a labelled dense `vcv` / `A` with R's
`1e-8` ridge (`Ainv` is inverted first, as R's keyword does), one shared
residual, and R's refusals. `rho != 1` is refused by a labelled Julia scope fence.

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
See the [paired R and Julia examples](rank-selection.md).

`fit_phylo_latent_poisson_gllvm` is the Poisson counterpart (gllvmTMB
`phylo_latent(species, d = K, tree = tree, unique = FALSE)` with `family = poisson()`):
a separate function, so the Gaussian signature is unchanged. Log link only, tree source
only, no covariates, no unique term; the phylogenetic fields are integrated out by a joint
Laplace approximation over the augmented tree nodes. Compare with R on `loglik`, `beta`
and the rotation-free `Sigma_phy = Lambda * Lambda'`.

```@docs
fit_gllvm
gllvm
fit_gllvm_cov
fit_dep_gllvm
fit_phylo_dep_gllvm
fit_phylo_latent_gllvm
fit_phylo_latent_poisson_gllvm
PhyloLatentPoissonFit
phylo_rr
phylo_latent
PhyloLatentKeyword
phylo_indep
fit_phylo_latent_keyword
fit_gr_keyword
GrKeyword
GLLVModels.gr
GLLVModels.spde
GLLVModels.VP
GLLVModels.SpatialIndepKeyword
fit_animal_dep_gllvm
fit_animal_latent_gllvm
fit_spatial_dep_gllvm
fit_kernel_indep_gllvm
fit_kernel_dep_gllvm
fit_kernel_latent_gllvm
fit_mixed_gllvm
fit_gaussian_gllvm
fit_gaussian_pervar_gllvm
fit_gaussian_sources
optimizer_info
OptimizerRecord
OptimizerStage
GroupingTerm
GroupedGaussianFit
grouped_gaussian_intervals
grouped_gaussian_variance_profile
PrecisionMultivariateFit
precision_multivariate_intervals
JointPhyloGroupedGaussianFit
joint_phylo_grouped_intervals
GroupedNonGaussianFit
grouped_nongaussian_intervals
fit_gaussian_reml
fit_twolevel_gaussian
fit_latent_unique_unit_gaussian
fit_gaussian_mi_fiml
miss_control
GLLVModels.MissControl
impute_model
categorical
cumulative_logit
GLLVModels.ImputeModel
fit_gaussian_mi_phylo
phylo_signal_mi
fit_gllvm_mi
fit_gllvm_mi_multi
fit_mi_discrete_gllvm
MiDiscreteFit
```

### Loading ridge path

`ridge_path` cold-refits the closed-form Gaussian model at each positive ridge
scale in `tau`, including `Inf` for unpenalised maximum likelihood, and records
the per-trait maximum absolute loading and unit-tier communality. A finite
`tau` is supported on the intercept-only Gaussian route only.
Supply `ridge_path(formula, data; tau, unit)` for wide or long data
with separate response intercepts. The
[paired formula example](gllvmtmb-parity.md#paired-formula-ridge-path)
shows the two layouts.

```@docs
ridge_path
GllvmRidgePath
GLLVModels.ridge_path_verdict(::GllvmRidgePath)
```

### Discrete & Count Response Fitters

Use `nbinom1()`, `nbinom2()`, or `betabinomial()` as the family in
`gllvm` with a StatsModels formula. The quoted wide formula also accepts
`nbinom2()`. These names reuse the existing Julia family markers.
Julia rejects unsupported links at the constructor.
R's NB1 and NB2 descriptors can carry other links, which its fitter rejects.

```@docs
delta_lognormal
delta_gamma
nbinom1
nbinom2
betabinomial
student
tweedie
fit_poisson_gllvm
fit_nb_gllvm
fit_nb1_gllvm
fit_gp1_gllvm
fit_compoisson_gllvm
fit_binomial_gllvm
fit_beta_binomial_gllvm
fit_truncated_poisson_gllvm
fit_censored_poisson_gllvm
fit_truncated_nbinom2_gllvm
fit_truncated_nbinom2_gllvm_pertrait
```

### Continuous, Proportion & Ordinal Fitters

Ordinal fitters accept only `LogitLink()` and `ProbitLink()`. Unsupported links
raise `ArgumentError` before response access. Use [`ordinal_probit`](@ref)
to select the probit link or [`ordinal_logit`](@ref) to select the logit link.
The generic `Ordinal()` family still defaults to logit.

```@docs
fit_beta_gllvm
fit_gamma_gllvm
fit_gengamma_independent
fit_exponential_gllvm
fit_studentt_gllvm
fit_lognormal_gllvm
fit_tweedie_gllvm
fit_ordinal_gllvm
fit_ordinal_gllvm_pertrait
fit_ordinal_gllvm_pertrait_cov
fit_ordered_beta_gllvm
fit_multinomial_gllvm
```

### Two-Part & Zero-Inflated Fitters

```@docs
fit_delta_lognormal_gllvm
fit_delta_gamma_gllvm
fit_hurdle_poisson_gllvm
fit_hurdle_nb_gllvm
fit_beta_hurdle_gllvm
fit_zip_gllvm
fit_zip_gllvm_cov
fit_zinb_gllvm
fit_zinb_gllvm_cov
fit_zib_gllvm
fit_zib_gllvm_cov
fit_zi_gllvm
```

### Grouped Dispersion & Covariate-Extended Fitters

```@docs
fit_nb_gllvm_grouped
fit_nb_gllvm_grouped_cov
fit_nb1_gllvm_grouped
fit_nb1_gllvm_grouped_cov
fit_beta_gllvm_grouped
fit_beta_gllvm_grouped_cov
fit_gamma_gllvm_grouped
fit_gamma_gllvm_grouped_cov
fit_tweedie_gllvm_grouped
fit_beta_binomial_gllvm_grouped
fit_beta_binomial_gllvm_grouped_cov
fit_gllvm_speciescov
fit_fourthcorner_gllvm
fit_roweffect_gllvm
fit_row_random_gllvm
fit_constrained_gllvm
fit_concurrent_gllvm
fit_rrr_gllvm
fit_quadratic_gllvm
fit_gaussian_random_slope
fit_poisson_random_slope
```

### Variational Approximation (VA) Fitters

```@docs
fit_poisson_gllvm_va
fit_binomial_gllvm_va
fit_nb_gllvm_va
fit_beta_gllvm_va
fit_gamma_gllvm_va
fit_exponential_gllvm_va
fit_delta_gamma_gllvm_va
```

### Initializers & Solvers

```@docs
ppca_init
em_fa
GLLVModels.pack_lambda
GLLVModels.unpack_lambda
GLLVModels.rr_theta_len
GLLVModels.rotate_to_lower_triangular
GLLVModels.low_rank_chol
GLLVModels.LowRankPlusDiagChol
```

---

## Experimental fixed-effect priors

[`fixed_effect_priors`](@ref) builds the same link-aware normal prior table as
R's `fixed_effect_priors()` (logit or probit latent-variance reference SDs).
The [paired prior preview and fit](gllvmtmb-parity.md#fixed-prior-preview)
uses `rule = :gllvmtmb` for pinned R's validation of the preview arguments.
It does not fit a model. [`gllvmTMBcontrol`](@ref) carries that table, or the
existing `priors` table, into [`fit_gllvm`](@ref) and [`gllvm`](@ref). Finite-SD
rows become that prior table. Gaussian fits remain intercept-only
(`family = Normal()`, `K = 0`). Binomial Laplace fits accept the same rows,
including a shared slope on `@formula(y ~ 1 + x)`. `loglik` stays the
unpenalized likelihood at the penalized point. The
[paired coefficient ridge example](gllvmtmb-parity.md#fixed-prior-ridge)
uses the explicit R rule on an intercept-only Gaussian fit. The same rule
supports coefficient ridge rows in ordinary Binomial formula fits. An empty
table or a table of valid infinite-SD rows fits without a penalty. The native
rule refuses coefficient ridge rows. `confint` on a penalized Binomial fit
stays refused.

The [paired factor and interaction example](gllvmtmb-parity.md#fixed-prior-factor-aliases)
uses `gllvmTMBcontrol(fixed_effect_priors = prior, rule = :gllvmtmb)` to
resolve R column names on an ordinary Binomial formula fit with treatment
coding. The rule in the preview validates inputs. The rule in the control
resolves targets. Exact native names take precedence, and ambiguous or
overlapping targets are refused.

On an intercept-only long Gaussian prior-table fit, set
`keep_data = true` to save the data, formula and priors for
`update(fit; data, formula)`. Omitted inputs keep their fitted values.
With `evaluate = false`, `update` returns a Julia call expression.

```@docs
fixed_effect_priors
FixedEffectPriorTable
gllvmTMBcontrol
GllvmTMBControl
```

---

## Post-Fit & Ordination

For named covariance sources, see [Choose latent ranks](rank-selection.md)
for complete candidate grids, failed fits, and selection diagnostics.
For structured right-censored Poisson counts, `N` gives the censoring
limits and `mask` or `missing` in either matrix identifies unmeasured cells.
For a fixed-effect multinomial formula, `simulate(fit; nsim, seed)` returns
a column per replicate in fitted contrast-row order. The [paired categorical
example](gllvmtmb-parity.md#fit-one-unordered-categorical-response) shows
the contrast encoding and the treatment of missing outcomes.
Use `residuals(fit; type = :simulation_rank)` with `diagnostic_table` to
inspect the simulated multinomial contrasts. The default exact report
identifies the unsupported rows and preserves their status.
Use `predictive_check(fit; residual_type = :simulation_rank)` to draw that
Q–Q plot. The grouped-statistic and density displays use simulated
category indicators and omit missing outcomes from observed statistics.

The [ordination uncertainty report](gllvmtmb-parity.md#ordination-uncertainty-display)
describes score covariance with or without fitted-parameter uncertainty.
Use `format = :text` for the tier, mode and array dimensions.

```@docs
getLV
getLoadings
rotation
ordination
ordiplot
plot_Sigma_table
plot_Sigma_heatmap
plot_correlations
ordination_uncertainty
extract_latent_scores
select_lv
auto_rank
cv_gllvm
simulate
predict
residuals
fitted
sigma
coef_table
column_coef
phylo_coef
animal_coef
kernel_coef
spatial_coef
slope
phylo_slope
animal_slope
spatial_slope
ColumnCoefTerm
ColumnCoefTable
GaussianColumnCoefFit
fit_gaussian_column_coef
loglikelihood
aic
bic
anova
gllvm_anova
Base.summary(::GLLVModels.WideGaussianFit{GLLVModels.GllvmFit})
Base.summary(::GLLVModels.PoissonFit, ::AbstractMatrix)
Base.summary(::GLLVModels._RetainedResponseFit{<:GLLVModels._RetainedSummaryFit})
tidy(::GLLVModels.PoissonFit)
dof
dof_residual
nobs
modelmatrix
modelframe
terms
stderror
vcov
coeftable
coef
lognormal_response_mean
observed_mask
```

---

## Inference & Confidence Intervals

See [`standard_errors`](@ref) for standard errors from a retained
Gaussian fit or from explicit fitting data.

```@docs
confint
profile_ci
aghq_psi_profile
GLLVModels.PoissonNestedAGHQFit
GLLVModels.fit_poisson_nested_aghq
loading_profile
confirmatory_lambda
suggest_lambda_constraint
suggest_lambda_constraints
bootstrap_ci
transformed_wald_ci_derived
correlation_wald_ci
communality_wald_ci
icc_wald_ci
phylo_signal_wald_ci
chibar2_pvalue
variance_lrt
profile_ci_variance
confint_spde_latent
confint_speciescov
confint_fourthcorner
confint_rrr
confint_constrained
confint_lv_effects
bridge_fit
bridge_capabilities
```

---

## Covariance & Summary Extractors

The [paired covariance comparison](gllvmtmb-parity.md#bridge-covariance-table)
shows how to select fitted entries and match them to a reference covariance
by response name. The point reports keep each response pair and its original
matrix indices. The [paired variance-share example](gllvmtmb-parity.md#bridge-derived-variance)
covers point communality and grouped Gaussian ICC with Wald repeatability
intervals. The [paired total covariance example](gllvmtmb-parity.md#paired-omega-report)
shows the named `extract_Omega` report and its link-residual option.
The [paired residual variance example](gllvmtmb-parity.md#paired-residual-split) shows the standalone report.

```@docs
extract_Sigma_table(::GLLVModels._SigmaTableFit)
compare_Sigma_table(::GLLVModels._SigmaTableFit, ::AbstractMatrix)
compare_Sigma_table(::GLLVModels._RetainedGaussianPerVarFit, ::AbstractMatrix)
extract_Sigma_table(::GLLVModels._SpatialGaussianFormulaFit)
compare_Sigma_table(::GLLVModels._SpatialGaussianFormulaFit, ::AbstractMatrix)
extract_correlations(::GLLVModels._SpatialGaussianFormulaFit)
```

```@docs
sigma_y_site
communality
correlation
phylo_signal
link_residual
repeatability
communality_B
communality_W
correlation_B
correlation_W
row_effects
extract_lv_effects
lv_effects
extract_Gamma
coevolution_gamma
```

---

## Fit display and residual scales

Use `display(screen)` to read the status counts and actionable
recommendations from the [binary response screen](gllvmtmb-parity.md#formula-screen).
For a checked Gaussian rank sweep, the
[explicit R-style text report](gllvmtmb-parity.md#diagnostic-rank-display)
adds the saturation flag and unit BIC when selected.


Use [`GLLVModels.plot(fit)`](gllvmtmb-parity.md#fitted-response-correlation-plot)
to draw the fitted response correlations for checked Gaussian fits.
The default draws tiles. Set `type = :correlation_ellipse` to draw ellipses.
Use [`type = :loadings` or `type = :ordination`](gllvmtmb-parity.md#fit-loadings-ordination)
to draw raw fitted loadings or latent scores with response loadings.
The [variance views](gllvmtmb-parity.md#fit-variance-views) show repeatability,
communality and the fitted Gaussian variance partition.
Pass a `profile_phylo_signal` result to
[`GLLVModels.plot(curve)`](gllvmtmb-parity.md#paired-phylo-diagonal-profile)
to draw the likelihood-ratio curve and stored refitted bounds. Use
`interval = false` to hide the bounds.

```@docs
GLLVModels.plot
```

Julia uses ordinary `display(fit)` and `print(fit)`. A complete
single-tier Gaussian fit also accepts `print(fit; rule = :gllvmtmb_julia)`
to request the quantities in the pinned R Julia-bridge display.

For the checked wide Gaussian and Poisson fits,
[`coef(fit; format = :r_list)` and `loglikelihood(fit; format = :report)`](gllvmtmb-parity.md#bridge-coefficients-and-likelihood)
give the Julia-engine views used by R. Ordinary calls return a
coefficient vector and a scalar log likelihood.

The [Julia-engine training prediction example](gllvmtmb-parity.md#bridge-training-prediction)
uses `predict(fit; type = :link, format = :r_table)` for the R
table and `fitted(fit; format = :r_matrix)` for labeled means.
Use `residuals(fit; rule = :gllvmtmb_julia)` to request response
residuals on the checked Gaussian fit. The analogous Poisson
calls take `y`, and the residual rule also accepts `type = :pearson`.

The [Gaussian fresh prediction example](postfit-tables.md#predict-gaussian-responses-at-new-rows)
uses `predict(fit; newdata = grid)` for stacked points from a wide
intercept-only fit or a retained long fit with its fitted predictors.
Use `re_form = :zero` to report population predictions for every unit.

The [training-design example](gllvmtmb-parity.md#bridge-training-design)
shows `modelframe`, `modelmatrix`, and `terms` on a native Gaussian fit.
Use `rule = :gllvmtmb_julia` to reproduce the pinned R Julia-engine
training-design refusal on the checked Gaussian, Poisson, binomial, NB1,
NB2, Beta, Gamma, ordinal and complete mixed-family fits. R's bridge
result omits the formula and data those accessors require.

For the checked wide Gaussian fit,
[conditional simulation and rank residuals](gllvmtmb-parity.md#bridge-gaussian-simulation)
use `rule = :gllvmtmb_julia`. An explicit `seed` uses the R draw
stream. `diagnostic_table` reads the resulting rank residual table.

For a checked wide Poisson fit, [conditional count simulation and rank residuals](gllvmtmb-parity.md#bridge-poisson-simulation)
take the observed response matrix as `y`. Supply `mask` for a masked fit and
pass response and unit labels to match the R table. The positional Julia call
`simulate(fit, n)` keeps its native behavior.

For wide Binomial training data, [conditional simulation and rank residuals](gllvmtmb-parity.md#bridge-binomial-simulation)
take the original success matrix as `y` and trial counts as `N`. Use `N = nothing`
for one trial per cell. For a fit with zero placeholders, pass the Boolean
`mask` that marks measured cells. The original positional simulation and
residual calls retain their Julia defaults.

For ordinary wide grouped NB1 and NB2 fits,
[conditional count simulation and residuals](gllvmtmb-parity.md#bridge-negative-binomial-simulation)
take the original count matrix as `y`. Use `rule = :gllvmtmb_julia`
for the R Julia-engine result and pass `mask` if unmeasured cells are
stored as zeros. Use `fitted(fit; y, format = :r_matrix)` for labeled means
and `predict(fit; y, type = :link, format = :r_table)` for the link table.
The explicit rank report uses the same fitted
dispersion and seeded distribution as simulation.

For [Gamma training responses](gllvmtmb-parity.md#bridge-gamma-simulation),
request per-response shapes with `disp_group = :response` on the fit. The same
post-fit calls use those shapes for conditional draws and Pearson residuals.

For [Beta training responses](gllvmtmb-parity.md#bridge-beta-simulation),
the grouped wide fit estimates a separate precision per response. Use the
original proportion matrix for labeled conditional predictions, seeded draws
and simulation-rank residuals. The same matrix supports the unit-level
link-scale covariance and correlation through `extract_residual_cov(fit; y)`
and `extract_residual_cor(fit; y)`.

```@docs
Base.print(::IO, ::GLLVModels._GaussianBridgeDisplayFit)
```

Use [the variational display example](gllvmtmb-parity.md#display-fits-and-variational-objectives)
to fit wide Bernoulli data with `integration = :va`. The result
reports the ELBO separately from likelihood criteria. As in R,
`sigma(fit)` refuses a single residual standard deviation for a
multivariate GLLVM.

For the [variational summary display](gllvmtmb-parity.md#variational-summary-display),
use `summary(va; format = :text, digits = 3)` for the model-point text
report and ELBO. Use `summary(va; format = :table)`
for point estimates and `getLV(va; se = true)` for fitted unit scores
and conditional posterior SD. `extract_loadings(va)` returns the
response loadings. The
[grouped count example](gllvmtmb-parity.md#fit-grouped-binomial-variational)
uses an explicit missing-response policy and checks the measured count
separately from the fitted grid size. The
[two-axis example](gllvmtmb-parity.md#fit-rank-two-binomial-variational)
shows the full posterior covariance fit and conditional score SDs.
The [Poisson variational example](gllvmtmb-parity.md#fit-poisson-variational)
uses the same summary and score workflow for counts, including measured
zeros and an unmeasured unit. The
[Gaussian variational example](gllvmtmb-parity.md#fit-gaussian-variational)
uses response-specific residual variances and shows how missing
responses affect the conditional score SDs.
The [Lognormal variational example](gllvmtmb-parity.md#fit-lognormal-variational)
fits positive responses using the corresponding model on the log scale.
The [Gamma variational example](gllvmtmb-parity.md#fit-gamma-variational)
shows how to read the fitted response-specific shapes and conditional scores.
The [NB2 variational example](gllvmtmb-parity.md#fit-nb2-variational)
reads the fitted size for each count response. The
[Beta variational example](gllvmtmb-parity.md#fit-beta-variational)
uses the default logit mean and reads the precision for each response.
The [beta-binomial variational example](gllvmtmb-parity.md#fit-betabinomial-variational)
keeps the grouped trial counts and the missing-response policy.
The [zero-truncated Poisson example](gllvmtmb-parity.md#fit-truncated-poisson-variational)
fits positive counts and reads the fitted objective and posterior scores.
The [zero-truncated NB2 example](gllvmtmb-parity.md#fit-truncated-nb2-variational)
uses the same positive-count support and estimates a separate size
for each response. In the
[Student-t variational example](gllvmtmb-parity.md#fit-student-variational),
omitting `df` estimates it per response, and supplying `df` fixes it.
The [Tweedie variational example](gllvmtmb-parity.md#fit-tweedie-variational)
fits nonnegative real responses with a separate dispersion for each
response and a fixed or estimated power. The
[NB1 variational example](gllvmtmb-parity.md#fit-nb1-variational)
fits counts with variance `μ * (1 + φ)` and response-specific `φ`.
The [Delta variational example](gllvmtmb-parity.md#fit-delta-variational)
fits one predictor for logit occurrence and the log positive amount.
The [ordinal probit variational example](gllvmtmb-parity.md#fit-ordinal-probit-variational)
uses integer category codes and packs the free log spacings in response order.
The [paired binomial links example](gllvmtmb-parity.md#fit-binomial-links-variational)
uses `link = ProbitLink()` or `link = CLogLogLink()` for the two
Gauss–Hermite fits. The default binomial link is logit.
Use `va_eval_method = :jj` for the explicit binomial logit bound and
`getLV(fit)` for its point scores.

For fixed-effect covariance and intervals on supported fits, use
`vcov(fit)` and `confint(fit)`. The [paired VA-Wald example](gllvmtmb-parity.md#fit-va-wald)
shows how to select coefficients and read the inference report.
The checked complete rank-one Gamma route accounts for fitted response shapes.
The checked rank-one and rank-two NB2 routes account for fitted response sizes,
including when missing responses are retained.

```@docs
Base.summary(::GLLVModels._VariationalFit)
extract_ordination(::GLLVModels._VariationalFit)
getLV(::GLLVModels._VariationalFit)
vcov(::GLLVModels._VariationalFit)
confint(::GLLVModels._VariationalFit)
```

## Structured Covariance Builders

Fit a complete Gaussian table with one quoted `kernel_latent`,
`kernel_indep`, or `kernel_dep` term through ordinary `gllvm`.
The [paired formula example](gllvmtmb-parity.md#fit-single-kernel)
shows the kernel environment, labeling order and fixed attenuation.
For a kernel over responses, see the
[paired coefficient example](gllvmtmb-parity.md#fit-response-kernel-coefficients).
On complete Gaussian long data, the ordinary fitting call accepts
`kernel_slope` for a slope basis and `kernel_coef` for an intercept,
slopes or both. `extract_Sigma` reads their fitted basis covariance. The
[wide response metadata example](gllvmtmb-parity.md#fit-wide-response-metadata)
passes `column_data` for a response-level fixed predictor and its
interaction with a unit-level predictor.
Use [independent response coefficients](gllvmtmb-parity.md#fit-iid-response-coefficients)
when each response has its own coefficient vector and no kernel couples them.
The ordinary `gllvm` formula uses `column_coef` and the covariance is
available from `extract_Sigma`.
The [missing measurements example](gllvmtmb-parity.md#fit-response-coefficients-with-missing)
uses `miss_control` and shows which rows are returned by `fitted`.
The [coefficient prediction example](gllvmtmb-parity.md#predict-response-coefficients)
uses ordinary `predict` on training and fresh data, with the fitted
contrasts and explicit fixed-effect prediction. Fit with `se = true` and
use `predict(fit; se_fit = true)` for training-row fixed-effect uncertainty. The same
fit supports [fixed-effect Wald intervals](gllvmtmb-parity.md#wald-response-coefficients)
through `confint(fit; method = :wald)`. The [model criteria example](gllvmtmb-parity.md#model-criteria-response-coefficients)
uses the ordinary `aic`, `bic` and `dof_residual` calls on the same Gaussian fits.
The [coefficient residual example](gllvmtmb-parity.md#check-response-coefficient-residuals)
shows ordinary `residuals` and a Q–Q plot by response.
The [named kernel SD prior](gllvmtmb-parity.md#named-kernel-sd-prior)
fits a rank-one Gaussian kernel with an explicit Gamma prior on selected
response-specific unique SDs. The example also combines those priors
with fixed-effect Normal and Student-t priors using the same table.
The observation SD is fixed. The missing-response example uses
measured cells in the likelihood and controls reported prediction rows
with `miss_control`.
The [coefficient simulation example](gllvmtmb-parity.md#simulate-response-coefficients)
shows seeded replicates and simulation-rank residuals.
For related responses, the
[paired phylogenetic and animal examples](gllvmtmb-parity.md#fit-related-response-coefficients)
use dense `vcv` or `A` and show the default for `rho` in each model.
The [tree and pedigree examples](gllvmtmb-parity.md#fit-response-coefficients-from-precision)
use the same fitter and explain when a matrix represents precision. Fit with
`se = true` to use `vcov(fit)` for fixed-coefficient covariance or
`vcov(fit; corr = true)` for the corresponding correlation.
The [paired spatial coefficient example](gllvmtmb-parity.md#fit-spatial-response-coefficients)
labels the mesh rows by response and reads the estimated spatial range.
The [paired slope-only examples](gllvmtmb-parity.md#fit-response-column-slopes)
use long data and read the slope covariance with `level = :column_slope`.




### Known sampling covariance (experimental)

`block_V` builds the block-diagonal sampling covariance.
The [Gaussian](gllvmtmb-parity.md#paired-known-sampling-gaussian) and
[Poisson](gllvmtmb-parity.md#paired-known-sampling-poisson) examples use
quoted `gllvm` formulas with `meta_V(V)` and supply the matrix as
`known_V`. They show the row order for both layouts and how to read
the fitted covariance and predictions.
The [exact Gaussian paired-kernel example](gllvmtmb-parity.md#paired-exact-kernel-pair)
fixes the observation SD at zero. It also shows [different ranks and explicit
unit weights](gllvmtmb-parity.md#paired-exact-mixed-kernel-pair) and
[retained missing responses](gllvmtmb-parity.md#paired-exact-kernel-include).

```@docs
block_V
meta_V
meta_known_V
meta
MetaVTerm
GLLVModels._fit_gaussian_known_v
GLLVModels._fit_poisson_known_v
GLLVModels._exact_pair_marginal_nll
GLLVModels._fit_gaussian_exact_pair
```

### Spatial & SPDE Models

In a quoted `gllvm` formula, `spatial(1 | unit, mesh = mesh)` fits independent
fields that share a spatial variance and range. With `0 + response` before
the bar, select `mode = :indep`, `:dep` or `:latent`. With the Gaussian
latent mode, `unique = true` adds response-specific spatial fields on
the same mesh and range. The
[paired spatial example](structured-dependence.md#Spatial-fields-on-a-supplied-mesh)
shows both data layouts.

```@docs
spatial_cov
spde_fem
spde_precision
spde_projector
matern_correlation
spde_mesh_grid
spde_mesh_delaunay
GllvmTMBMesh
make_mesh
get_crs
add_utm_columns
fit_spde_gaussian
fit_spde_latent_gllvm
spatial_latent
spatial_indep
spatial_scalar
spatial_dep
plot_anisotropy
plot_anisotropy2
SPDEIndepFit
predict_spatial
predict(::GLLVModels._SpatialGaussianFormulaFit)
vcov(::GLLVModels._SpatialGaussianFormulaFit)
confint(::GLLVModels._SpatialGaussianFormulaFit)
```

### Phylogenetic & Coevolution Models

```@docs
relatedness_cov
pedigree_to_A
pedigree_to_Ainv_sparse
fit_phylo_gaussian
fit_phylo_glm
fit_coevolution_gaussian
fit_coevolution_blockna
fit_coevolution_glm
make_cross_kernel
augmented_phy
PrecisionPhy
precision_logdet_check
phylo_precision_payload
admit_phylo_precision_payload
random_balanced_tree
sigma_phy_dense
node_grad
node_dσ_phy_only
node_blups
NodePerSpecies
build_node_perspecies
grad_node_perspecies
FelsensteinContrasts
felsenstein_contrast_matrix
felsenstein_contrasts
contrast_transform
EdgePhy
edge_phy
sigma_phy_dense_edge
log_det_Q
solve_Q
Q_times_x
path_membership
simulate_branch_re
branch_re_cache
branch_blups
branch_re_profile_negll
fit_branch_re
fit_branch_re_dense
clade_edges
find_clade_root
clade_detection
build_AnB_sparse
solve_AnB
blup_phylo_sparse
em_fit_phylo
fit_em_phylo
em_observed_information
em_fit_phylo_squarem
fit_phylo_squarem
edge_W_diag
Q_perbranch
simulate_relaxed_bm
estep_edge_moments
shrink_logrates
fit_relaxed_clock
spearman
shrinkage_factor
welch_t
rank_sum_z
excess_kurtosis
qq_max_dev
```

### Likelihood & Gradient Kernels

```@docs
GLLVModels.gaussian_marginal_loglik
GLLVModels.gaussian_profile_nll
GLLVModels.gaussian_nll_packed
GLLVModels.gaussian_lv_nll_packed
GLLVModels.binomial_marginal_loglik_laplace
GLLVModels.binomial_lv_nll_packed
binomial_laplace_grad
GLLVModels.poisson_marginal_loglik_laplace
GLLVModels.poisson_lv_nll_packed
poisson_laplace_grad
GLLVModels.nb_marginal_loglik_laplace
GLLVModels.nb_lv_nll_packed
nb_laplace_grad
GLLVModels.gamma_marginal_loglik_laplace
GLLVModels.gamma_lv_nll_packed
gamma_laplace_grad
GLLVModels.beta_marginal_loglik_laplace
GLLVModels.beta_lv_nll_packed
beta_laplace_grad
GLLVModels.ordinal_marginal_loglik_laplace
GLLVModels.ordinal_lv_nll_packed
GLLVModels.marginal_loglik_laplace
GLLVModels.laplace_loglik_site
GLLVModels.marginal_loglik_laplace_mi
GLLVModels.marginal_loglik_laplace_xs
GLLVModels.laplace_loglik_site_mi
GLLVModels.laplace_loglik_site_xs
gaussian_reml_loglik
gaussian_grouped_intercept_loglik
twolevel_marginal_loglik
unit_latent_unique_marginal_loglik
random_slope_marginal_loglik_laplace
gaussian_pervar_marginal_loglik
compoisson_marginal_loglik_laplace
compoisson_logpdf
compoisson_logz
gaussian_marginal_loglik_sparse_phy
phylo_glm_marginal_loglik
coevolution_glm_marginal_loglik
gaussian_marginal_loglik_contrasts
gaussian_marginal_loglik_edge_phy
mixed_marginal_loglik_laplace
truncated_poisson_marginal_loglik_laplace
GLLVModels.censored_poisson_marginal_loglik_laplace
GLLVModels.censored_bounds_to_YN
truncated_nbinom2_marginal_loglik_laplace
truncated_nbinom2_pertrait_marginal_loglik_laplace
gp1_marginal_loglik_laplace
nb1_marginal_loglik_laplace
nb_grouped_marginal_loglik_laplace
beta_grouped_marginal_loglik_laplace
gamma_grouped_marginal_loglik_laplace
nb1_grouped_marginal_loglik_laplace
tweedie_grouped_marginal_loglik_laplace
studentt_marginal_loglik_laplace
lognormal_marginal_loglik
exponential_marginal_loglik_laplace
tweedie_marginal_loglik_laplace
tweedie_logpdf
gengamma_logpdf
gengamma_independent_loglik
tweedie_cdf
delta_lognormal_marginal_loglik_laplace
hurdle_poisson_marginal_loglik_laplace
hurdle_nb_marginal_loglik_laplace
delta_gamma_marginal_loglik_laplace
beta_hurdle_marginal_loglik_laplace
zip_marginal_loglik_laplace
zi_marginal_loglik_laplace
zinb_marginal_loglik_laplace
zib_marginal_loglik_laplace
row_random_marginal_loglik_laplace
constrained_marginal_loglik_laplace
rrr_marginal_loglik
quadratic_marginal_loglik_laplace
ordered_beta_marginal_loglik_laplace
GLLVModels.ordered_beta_logp
betabinomial_marginal_loglik_laplace
betabinomial_grouped_marginal_loglik_laplace
GLLVModels.betabinomial_logp
GLLVModels.twopart_marginal_loglik_laplace
GLLVModels.twopart_loglik_site
GLLVModels.multinomial_loglik
GLLVModels.multinomial_eta
GLLVModels.unpack_multinomial
GLLVModels.multinomial_pack_len
GLLVModels.proportions
GLLVModels.aghq_grid
GLLVModels.aghq_grid_ok
GLLVModels.aghq_stage1a_marginal_loglik
GLLVModels.aghq_stage1a_loglik_site
GLLVModels.AGHQGrid
beta_marginal_loglik_va
delta_gamma_marginal_loglik_va
poisson_marginal_loglik_va
binomial_marginal_loglik_va
nb_marginal_loglik_va
gamma_marginal_loglik_va
exponential_marginal_loglik_va
spde_gaussian_marginal_loglik
spde_latent_marginal_loglik
GLLVModels.takahashi_selinv
GLLVModels.takahashi_diag
GLLVModels.build_sparse_phy_state
GLLVModels.leaf_block_inv
make_phy
GLLVModels.profile_recover
GLLVModels.profile_ci_derived
GLLVModels.bootstrap_ci_derived
```

---

## Temporal Covariance Source

Fit a standalone Gaussian AR1 or OU temporal source through `gllvm()` in
long or wide data. Long formulas can also add ordinary `unit` or `unit_obs`
terms. See the [paired temporal examples](temporal.md) for
`temporal_indep()`, `temporal_dep()` and `temporal_latent()`.

```@docs
temporal_indep
temporal_dep
temporal_latent
TemporalTerm
fit_temporal_gllvm
TemporalGaussianFit
TemporalContractError
extract_temporal
forecast_temporal
profile_temporal
bootstrap_temporal
compare_temporal
update
```

## Types & Link Functions

### Link Functions

```@docs
LogitLink
ProbitLink
CLogLogLink
IdentityLink
LogLink
InverseLink
GLLVModels.linkinv
GLLVModels.linkfun
GLLVModels.mu_eta
```

### Fit Result Types

```@docs
GllvmFit
GllvmModel
GllvmCovFit
GllvmSpeciesCovFit
PoissonFit
TruncatedPoissonFit
CensoredPoissonFit
NBFit
TruncatedNegBin2Fit
TruncatedNegBin2PerTraitFit
NB1Fit
NBGroupedFit
NBGroupedCovFit
NB1GroupedFit
NB1GroupedCovFit
BinomialFit
BetaFit
BetaGroupedFit
BetaGroupedCovFit
BetaBinomialFit
BetaBinomialGroupedFit
BetaBinomialGroupedCovFit
GammaFit
GammaGroupedFit
GammaGroupedCovFit
GenGammaFit
ExponentialFit
OrdinalFit
OrdinalPerTraitFit
OrdinalPerTraitCovFit
TweedieFit
TweedieGroupedFit
TweediePerTraitPowerFit
StudentTFit
LognormalFit
MultinomialFit
DeltaLogNormalFit
DeltaGammaFit
HurdlePoissonFit
HurdleNBFit
BetaHurdleFit
OrderedBetaFit
ZIPFit
ZiFit
ZI_LAPLACE_EIGMIN_FLOOR
ZIPCovFit
ZINBFit
ZINBCovFit
ZIBFit
ZIBCovFit
GP1Fit
COMPoissonFit
PhyloGaussianFit
PhyloGLMFit
CoevolutionGLMFit
SPDEGaussianFit
SPDELatentFit
TwoLevelFit
UnitLatentUniqueGaussianFit
GaussianREMLFit
GaussianRandomSlopeFit
PoissonRandomSlopeFit
GaussianPerVarFit
FourthCornerFit
ConstrainedOrdinationFit
ConcurrentOrdinationFit
RRRFit
QuadraticFit
RowEffectFit
RowRandomFit
MixedFamilyFit
BranchREFit
BranchRECache
RelaxedClockFit
EMPhyloFit
AnBSparseSolver
AugmentedPhy
GllvmCoefTable
LVSelection
GllvmAnovaTable
CVResult
```

### Integrated species distribution models

Several named data sources observe one ecological predictor per unit
and response. Use ordinary `gllvm(formula, data; family = isdm_sources(...),
response = :response, unit = :unit)` for a non-spatial Laplace point fit.
The [paired count and detection example](gllvmtmb-parity.md#fit-integrated-sources)
fits the same data in R and Julia and shows conditional and fixed-only
prediction. Everything this model reports is relative intensity.

Use `latent(0 + response | unit, d = K)` for one unit-level latent block.
The default unique variance gives a between-unit response covariance of
`Λ Λ' + diag(exp(2 theta_diag_B))` and needs at least `2K + 1` responses
for identification. Set `unique = false` for loadings only. Existing
`fit_isdm_gllvm` calls still use their original defaults.

Use `se = true` when fitting to retain fixed-effect covariance, then
`predict(fit; se_fit = true)` for standard errors on the training rows.
The [paired uncertainty example](gllvmtmb-parity.md#integrated-source-prediction-se)
shows the link and response scales with the same fitted observations.

Use `residuals(fit; seed = 1924)` for conditional randomized quantile
residuals on the retained rows. The [paired diagnostics example](gllvmtmb-parity.md#integrated-source-rq-diagnostics)
shows the uniform scale, response selection and Q–Q panels by response
and observation family.

Use `simulate(fit; nsim, seed)` to redraw scores and observation rows,
or pass `condition_on_RE = true` to hold the fitted unit effects fixed.
The [paired simulation example](gllvmtmb-parity.md#simulate-integrated-sources)
shows how to rank observations against these draws and plot their
normal quantiles.

```@docs
isdm_sources
isdm_source
IsdmSources
IsdmSource
isdm_table
IsdmTable
fit_isdm_gllvm
IsdmFit
vcov(::IsdmFit)
isdm_marginal_loglik_laplace
predict(::IsdmFit)
fitted(::IsdmFit)
simulate(::IsdmFit)
residuals(::IsdmFit)
predictive_check(::IsdmFit)
```

### Family & Distribution Markers

```@docs
StudentTFamily
StudentT
lognormal
Lognormal
multinomial
Multinomial
DeltaLogNormal
DeltaGamma
HurdlePoisson
HurdleNB
BetaHurdle
OrderedBeta
Ordinal
ordinal_logit
OrdinalLogit
ordinal_probit
OrdinalProbit
ZIPoisson
ZINegBin
GLLVModels.ZINB
ZIB
zi_poisson
zi_nbinom2
zi_binomial
ZiPoisson
ZiNbinom2
ZiBinomial
BetaBinom
COMPoisson
GeneralizedPoisson1
exponential
truncated_poisson
TruncatedPoisson
censored_poisson
CensoredPoisson
truncated_nbinom2
TruncatedNegBin2
hurdle_poisson
hurdle_nbinom2
family
NB1
gengamma
GenGamma
```

For zero-truncated Poisson and NB2, pass `rule = :gllvmtmb` to the
constructor to inspect an R descriptor with a non-log link. Use
`family(descriptor)` to read the stored link. Ordinary fitting requires
the log link.

The [paired zero-inflated guide](gllvmtmb-parity.md#fit-wide-zero-inflated)
uses `zi_poisson(link = "log")`, `zi_nbinom2(link = "log")`, and
`zi_binomial(link = "logit")` through ordinary `gllvm`. The family
constructors also accept the corresponding Julia symbols and link objects.
The [paired prediction example](gllvmtmb-parity.md#predict-zi-training) uses
`rule = :gllvmtmb` for R's training scale and `format = :r_table` for keyed
results. The default Julia `predict(fit, Y)` gives expected counts.
For wide and long formula fits, the [new-data example](gllvmtmb-parity.md#predict-zi-newdata)
matches unit modes by label and uses fixed effects for unseen units.
The [seeded residual example](gllvmtmb-parity.md#zi-quantile-residuals)
uses ordinary `residuals` with `rule = :gllvmtmb` and reads the CDF bounds
through `diagnostic_table`. The [paired simulation example](gllvmtmb-parity.md#zi-simulate-ranks)
checks `simulate(fit; rule = :gllvmtmb)` and `residuals` with
`type = :simulation_rank` on the same fitted observations.

## Experimental Poisson quadrature

Ordinary log-link Poisson models can opt into adaptive Gauss–Hermite
quadrature (AGHQ), which integrates over latent scores using a grid adapted to
each site's conditional mode. Responses are rows and sites are columns:

```julia
fit = fit_poisson_gllvm(Y; K=2, aghq=5)
fit.integration.actual                 # :aghq or :laplace
fit.integration.reason                 # stopping or fallback reason (see below)
fit.integration.result                 # retained optimization attempts
predict(fit, Y)                         # conditional rates, including offsets
confint(fit, Y; parm="beta")            # fitted frozen-node objective
```

`aghq=false` remains the default. `aghq=1` follows Laplace; `true` or `:auto`
selects five nodes per axis, declining at 20 response traits. This route is
unpenalized and requires one ordinary loadings-only block, a log link and
1–5 latent dimensions. Predictor-informed latent scores and ineligible direct
requests retain Laplace with a visible reason. Other families and structured
routes are not qualified by this Poisson implementation.

**Laplace is kept when no AGHQ estimate exists.** If the selected quadrature run never
left its start and did not converge, every AGHQ fitter returns the Laplace fit with
`fit.integration.actual == :laplace`, `fit.integration.reason` equal to that run's own
stop reason, and one warning; `fit.integration.result.usable` is `true`, which
distinguishes it from the fallback after a run with no usable result (reason
`:adaptation_failed`). `fit.converged` then refers to the returned Laplace fit, and can
be `true` while `fit.integration.result.selected.converged` is `false`. The ordinal fitter
additionally keeps a converged Laplace fit when its run moved but stopped on
:adaptation_failed or :optimizer_failed; the other fitters keep the moved point in that
case. The unmoved rule is exact: a move of exactly zero is discarded, a small nonzero
move is kept. A request that only evaluates AGHQ at the Laplace estimate
(`aghq_control=(n_adapt=1,)`) therefore returns the Laplace log-likelihood.

Convergence refers to the final **frozen-node surrogate gradient**; it does
not establish stationarity of an objective that differentiates through moving
nodes. Wald and profile intervals use that same frozen objective. Bootstrap
refits retain failed attempts; recovery and coverage validation remain pending.
Stored masks and offsets are used for the original data. For changed data with
nonzero offsets, supply the offset explicitly. Inspect `fit.converged` and
`fit.integration` before interpreting a result.

## Experimental binomial quadrature

For successes out of known trials, supply `N` with the same responses × sites
shape as `Y`. Omit `N` only for Bernoulli observations. The ordinary binomial
route accepts logit, probit and complementary-log-log links, with the same
node controls and frozen-node convergence rule as the Poisson route.

```julia
using GLLVModels
Y = [0 1 2 3 1 2 0 1; 1 2 3 1 0 2 1 3]
N = fill(3, size(Y))
fit = fit_binomial_gllvm(Y; K=1, N=N, aghq=3,
    aghq_control=(n_adapt=30, multistart=false))
probabilities = predict(fit, Y) # probabilities, not expected counts
expected_counts = N .* probabilities
(actual=fit.integration.actual, nodes=fit.integration.k,
 converged=fit.converged, reason=fit.integration.reason)
```

Masks, observed trial counts and offsets are retained. Intervals require the
original observed data and use the final frozen-node objective. For changed
responses or new sites, supply trials and offsets explicitly if the training
model used nonunit trials or nonzero offsets. Finite trial/offset inputs at
masked cells still define predictions and simulation there; invalid masked
trial placeholders cannot define a simulation until valid trials are supplied.

Inspect nonconvergence before interpreting coefficients or intervals. The
original five-node binomial comparison fails convergence in both engines and
has an absolute log-likelihood difference of about 0.00894 (required ≤0.001).
Higher-node diagnostics do not replace that comparison. This is experimental:
it does not establish R parity or validated interval coverage.

### Gaussian integration metadata

`fit_gaussian_gllvm(...; aghq=3)` retains `GllvmFit` and its parameter layout.
The optional `integration` field distinguishes actual quadrature from exact
Gaussian/Laplace fallback and retains node counts, controls, starting vectors,
convergence, caches and observed-input identity. Default `aghq=false` leaves
legacy fitting unchanged. `X=nothing` remains zero mean, and `β_fixed` retains
fixed-zero coefficients. `mask`/missing responses and offsets are supported on
the ordinary loadings-only route. Omitting `mask` when `Y` contains `missing`
derives the mask and logs that once. `Y` must already allow `missing` (for
example `Matrix{Union{Missing,T}}(Y)`, or `allowmissing(Y)` via Missings.jl);
a plain `Matrix{Float64}` cannot be assigned `missing` in Base Julia. See
[Response families](response-families.md) (Gaussian — `Normal()`) for the full workflow.

`getLV`, `predict`, `residuals`, `simulate`, `confint`, `profile_ci` and
`bootstrap_ci` use recorded data and estimator identity. Gaussian `vcov` for a
recorded fit returns the full working-parameter covariance, not only its diagonal;
`confint` transforms residual-SD estimates/bounds to the natural scale while
standard errors remain on the working scale. `bootstrap_ci` returns the same
residual-SD terms on the natural scale (estimate and percentile bounds), with its
`replicates` kept on the working scale. Failed and non-converged bootstrap attempts
are excluded from the bounds and remain visible (`converged`, `n_used`, `n_dropped`).
This is an
experimental option, not a complete R-parity or calibrated-inference claim.
