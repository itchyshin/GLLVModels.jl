# Post-fit extractors

These `extract_*`/`get*` functions are read-only accessors on an already-fitted
model. Every one is a thin reader over a quantity the fit already computed —
none of them re-optimises anything — and most are `gllvmTMB`-style snake_case
mirrors of an accessor Reader may already know from the R package. They are
grouped here by what they read: the implied covariance structure (`Σ_y` at a
tier), loadings, and the tier-scoped summaries (communality, correlation,
proportions, Ω, ICC, repeatability).

## Reports from retained Gaussian fits

For a wide Gaussian fit with `latent(..., unique = false)`, call
`tidy(fit)` for fixed effects and `summary(fit)` for a detailed report.
Use `tidy(fit; conf_int = true, conf_level = 0.90)` for 90% Wald intervals.
A long Gaussian fit made with `keep_data = true` also supports
`tidy(fit)`. Use `summary(fit; report = true)` for its detailed report.

Compare Gaussian fits on the same observed data using `anova(fit1, fit2)`.
The comparison uses the retained observation mask, response and unit labels,
and fixed-effect design. Use a one-axis rank step with the same design for
the default chi-bar-square approximation, or compare nested fixed effects
at the same rank for an ordinary chi-square test.
For an intercept-only Gaussian model, fit `responses(...) ~ 1` on wide
data or use `K = 0` on the ordinary long formula. Comparing that fit
with a model that adds its first latent term reports an LRT without a
rank-test p-value.

## [Poisson quadrature unit scores](@id poisson-quadrature-unit-scores)

Use either formula for a loadings-only Poisson model with one latent axis
and 15 quadrature nodes. The wide table has one row per unit and one
column per response. The long table has `unit`, `response`, and `value`
columns, with one row for each unit and response.

```julia
using GLLVModels
using Distributions: Poisson

wide_fit = gllvm(:(responses(t1, t2, t3) ~ 1 + latent(1 | unit, d = 1, unique = false)),
                 wide; unit = :unit, family = Poisson(), aghq = 15)
long_fit = gllvm(@formula(value ~ 1), long; unit = :unit, response = :response,
                 family = Poisson(), K = 1, aghq = 15)
```

```r
control <- gllvmTMBcontrol(aghq = 15L, aghq_ridge = Inf, se = FALSE)
policy <- miss_control(response = "include")
wide_fit <- gllvmTMB(responses(t1, t2, t3) ~ 1 + latent(1 | unit, d = 1, unique = FALSE),
                     wide, unit = "unit", family = poisson(), control = control, missing = policy)
long_fit <- gllvmTMB(value ~ 0 + response + latent(0 + response | unit, d = 1, unique = FALSE),
                     long, unit = "unit", response = "response", family = poisson(),
                     control = control, missing = policy)
```

Use either fitted model as `fit` below. On an ordinary Poisson quadrature
fit, `getLV(fit)` reads the fitted
conditional modes in unit order. `extract_latent_scores(fit)` gives
the same scores. To label a fit made from a response matrix, pass the
original unit labels:

```julia
scores = getLV(fit; format = :matrix, unit_names = units)
ordination = extract_ordination(fit; unit_names = units, response_names = responses_in_order)
```

The ordination returns the unit modes and response loadings together.
The model has zero mean scores, so its total and innovation scores
agree. To read the zero component, use `component = :mean`.

The R fit already stores its unit and response labels:

```r
scores <- getLV(fit)
ordination <- extract_ordination(fit)
```

Compare unit labels and align loading signs before
comparing scores across languages. A fully unmeasured retained unit
has a zero mode. The quadrature fit supplies point modes and refuses
a request for score standard errors.

## Tiers, and what "level" means

The `level` keyword selects a source of variation, also called a **tier**.
For a Gaussian `GllvmFit`, `:unit` selects the `Λ_B` source and its diagonal
variance; `:unit_obs` selects the `Λ_W` source and its diagonal variance.
Supported levels depend on the fit type: `extract_Sigma` for `GllvmFit`
does not accept `:phy`.

For a `GllvmFit`, each column of `Y` is one unit observed once, so the data
do not separate the `:unit` and `:unit_obs` tiers. With `K_W > 0` (or with
`has_diag = true`, for the diagonal variances) only their sum is
identified, and a tier-scoped value depends on the starting values. Use
`level = :site`, `sigma_y_site` or `correlation` for the identified total.
To separate the tiers, fit [repeated observations of each unit](gllvmtmb-parity.md#paired-replicated-gaussian)
with ordinary `gllvm`, using `unit` and `unit_obs`. The matrix fitter
`fit_twolevel_gaussian` also accepts repeated observations. The
Identifiability section of [Model](model.md) gives the details.

Read between- and within-unit covariance with `extract_Sigma(fit;
level = :unit)` and `extract_Sigma(fit; level = :unit_obs)`.
The [paired wide and long example](gllvmtmb-parity.md#paired-sigma-bw)
shows how to read both components. Existing `extract_Sigma_B` and
`extract_Sigma_W` calls preserve the historical fields. The native
single-tier `GllvmFit` includes observation variance in its within-unit
report. Use `rule = :gllvmtmb` to return `nothing` for the absent fitted
tier. For grouped Beta, `link_residual = :none` selects the latent
covariance used by R's legacy call.

Choose the denominator to match your biological question:

- `extract_communality` and `extract_correlations` default to
  `level = :unit`. They describe the selected source alone and exclude
  Gaussian observation noise `σ_eps²`. `extract_proportions` also defaults to
  `level = :unit` but, as `gllvmTMB` does, counts `σ_eps²` as its `residual`
  component in the denominator. The exception is a Gaussian
  fit with `has_diag = true` and `K_W == 0`: the data identify only the sum
  `σ²_B + σ²_W + σ_eps²`, so the `:unit` source uses the identified
  denominator `sigma_y_site(fit)`, as `gllvmTMB` does, and
  `extract_communality(fit)` equals `communality(fit; denominator = :site)`.
  Plain `communality(fit)` is the same tier-local value as `extract_communality(fit)`.
- `communality(fit; denominator = :site)` and `extract_communality(fit; level = :total)` describe
  the unit latent fraction of `sigma_y_site(fit)`. That denominator includes
  the other site-specific variances and observation noise, but excludes the
  structured phylogenetic block. The analogous `:total` option is available
  for `extract_correlations` and `extract_proportions`.
- `extract_Omega` defaults to `level = :auto`, combining the sources present
  in the fit. That combination excludes observation noise `σ_eps²` only
  when the fit has a genuine `:unit_obs` tier or no diagonal. For a
  Gaussian fit with `has_diag = true` and `K_W == 0` the identified
  total `sigma_y_site(fit)` (including `σ_eps²`) is used, so
  `level = :total` coincides with `:auto`.
  On a phylogenetic `GllvmFit`, pass the same `Σ_phy` used to fit so the
  phylogenetic block is `(Λ_phy_aug Λ_phy_augᵀ) .* Σ_phy`. Omitting it
  leaves that block as the loading Gram.
  The [paired total covariance report](gllvmtmb-parity.md#paired-omega-report)
  uses `rule = :gllvmtmb` on the supported ordinary fitted unit tier.
  It returns named covariance and correlation matrices and lists
  the tiers used. Its `link_residual` option controls the separate
  link-scale variance for binomial and Poisson responses.

For example, with one latent source and no source-specific diagonal
variance, `extract_communality(fit)` is `1.0` wherever that source has
positive variance. This means all variation **within that source** is
shared. It does not mean all response variation is shared: if observation
noise is positive, `communality(fit; denominator = :site)` is smaller than `1.0`. The two
denominators coincide only when the additional variance contributions
are zero. A source with zero total variance has an undefined fraction.

Check the individual accessor's definition when comparing outputs:
`extract_Sigma(fit; level = :unit_obs)` includes observation noise, unlike
the source-only `extract_communality` denominator at that level.
On a `has_diag = true`, `K_W == 0` fit, `extract_Sigma(fit; level = :unit)` is
the identified total `sigma_y_site(fit)`, like the `:unit` extractors above.
Do not add its `:unit_obs` result to it: that variance is already inside.
`extract_ICC_site`, `summary`, `extract_Sigma_table`, `extract_residual_cov`,
`extract_residual_cor`, `getResidualCov`, `getResidualCor`, `plot_Sigma_table`,
`plot_Sigma_heatmap`, `extract_rotated_loadings_table` with
`loading_scale = :standardized`, and `extract_Sigma` at `level = :unit_obs` still
report the fitted split of the diagonal, which is not identified on such a fit.
`extract_Sigma(fit; level = :site)` returns `sigma_y_site(fit)`.

```@docs
extract_Sigma
extract_Sigma_B
extract_Sigma_W
extract_Sigma_table
extract_loadings
extract_rotated_loadings
extract_residual_cov
extract_residual_cor
getResidualCov
getResidualCor
extract_communality
extract_correlations
extract_cross_correlations
extract_proportions
extract_residual_split
extract_Omega
extract_ICC_site
extract_repeatability
extract_cutpoints
extract_ordination
extract_phylo_signal
```

For the ordinary wide Gaussian fit, use `extract_proportions(fit)` for
the long table or `extract_proportions(fit; format = :wide)` for one row
per response. The total includes the fitted Gaussian observation variance.
See the [paired variance plots](@ref fit-variance-views) for the plotted
variance shares and the separate within-tier communalities.

Compare point tables by response name with
`compare_Sigma_table`. The [paired comparison](@ref bridge-covariance-table)
shows the wide and retained long formulas and a reference matrix with
reordered labels.

## Plot fitted covariance against a reference

Use a square reference covariance with one row and column per response.
Supply the response order when the Julia matrix has no names. The figure
uses the covariance tier selected by `level`. For wide Gaussian data,
reuse the fit from the paired [Gaussian workflow](gllvmtmb-parity.md).

```julia
truth = [2.0 0.23 -0.34; 0.23 1.0 0.41; -0.34 0.41 3.0]
figure = plot_Sigma_comparison(fit, truth; truth_names = ("c", "b", "a"))
figure
```

```r
truth <- matrix(c(2, .23, -.34, .23, 1, .41, -.34, .41, 3), 3,
                dimnames = list(c("c", "b", "a"), c("c", "b", "a")))
plot_Sigma_comparison(fit, truth)
```

For the fitted field covariance in the [wide and long spatial
examples](structured-dependence.md), select the spatial tier on either fit
and supply response names from that model, such as `("t1", "t2", "t3")`.
Use `style = :scatter` in Julia or `style = "scatter"` in R for an
estimate-versus-truth plot. The difference segments describe errors
against the supplied reference. For Julia, reuse `figure.data` to inspect
the rows behind the drawing.

```@docs
plot_Sigma_comparison
```

## Ordinal cutpoint tables

The [paired fixed ordinal formulas](gllvmtmb-parity.md#fit-ordinal-probit-and-report-cutpoints)
show how to use the fitted response matrix and labels for a Wald table
from either layout. For [latent ordinal models](@ref ordinal-laplace-layouts),
use each fit's response order when passing the matrix.

For a per-response ordinal fit, `extract_cutpoints(fit)` returns the
cutpoint matrix and category counts. Use `format = :table` to report
the free cutpoints as rows. The first cutpoint of each response is
fixed at zero and is omitted from the table. A response with two
categories contributes no rows. On checked unweighted, unpenalized
Gaussian and ordinary Poisson fits, `extract_cutpoints(fit; format = :r)`
returns the same typed empty columns as R. Retained ordinary Binomial,
NB1, NB2, Beta and Gamma fits also support this report. Use
`keep_data = true` to retain those Julia formula fits. The report
is also available on [zero-inflated count fits](@ref zi-training-design).

For example, use the same Bernoulli outcomes in a wide table (`unit`,
`a`, `b`) or a long table (`unit`, `response`, `value`).

```julia
using GLLVModels, Distributions

wide_fit = gllvm(:(responses(a, b) ~ 1), wide;
                 unit = :unit, family = Binomial(), keep_data = true)
long_fit = gllvm(@formula(value ~ 1), long;
                 unit = :unit, response = :response, family = Binomial(),
                 K = 0, keep_data = true)
extract_cutpoints(wide_fit; format = :r)
extract_cutpoints(long_fit; format = :r)
```

```r
library(gllvmTMB)

wide_fit <- gllvmTMB(responses(a, b) ~ 1, data = wide,
                    unit = "unit", family = binomial())
long_fit <- gllvmTMB(value ~ 0 + response, data = long,
                    unit = "unit", response = "response", family = binomial())
extract_cutpoints(wide_fit)
extract_cutpoints(long_fit)
```

A per-response ordinal quadrature fit also supports the native cutpoints
and the two table formats. Its tables report point estimates and leave
standard errors missing.

```julia
extract_cutpoints(fit, Y; response_names = ["a", "b", "c"])
```

Use the fitted response matrix `Y` for Wald standard errors. Supply
the fitted design `X` for a covariate model and the original mask for
a masked model, unless missing cells are already marked in `Y`.
Without `Y`, the point-estimate table has missing standard errors.
Set `quiet = true` to suppress that note. Use `format = :r` for the
R table's `trait` column.

## Multiple correlation with a nominal trait

For a multinomial trait, `gllvmTMB::extract_cross_correlations()` returns one
multiple correlation per partner trait: how strongly the partner is associated
with the trait's whole block of contrast columns. GLLVModels.jl has **the formula
only**. It cannot fit a multinomial trait with latent variables, so you supply
the trait covariance, for example the `Sigma` that gllvmTMB's `extract_Sigma()`
returns, and say which columns are the contrasts:

```julia
Sigma = [1.0 0.3 0.2; 0.3 2.0 0.5; 0.2 0.5 1.5]   # columns 2 and 3 are the contrasts
extract_cross_correlations(Sigma, [2, 3]; is_covariance = true).table
```

Without `is_covariance = true` the matrix must be a correlation, and a diagonal
that is not 1 is an error. There are no intervals, and no link residual is added;
the `Sigma` from `extract_Sigma()` in R already includes it by default.

On a Gaussian fit, `block_indices` applies the same formula to the fit's own
columns, using the correlation that `extract_correlations` returns at the chosen
level. If the fit has no diagonal term (`has_diag = false`, the default) and the
block spans all `K` latent axes, the result is 1 for every partner whatever the
data. With `K_W > 0` a `GllvmFit` does not identify the `:unit` tier, so do not
interpret the result.

## Residual variance components

`extract_residual_split` reports the implicit distribution or link
variance and the observation-level diagonal separately. Use
`rule = :gllvmtmb` for the named report on ordinary wide Gaussian,
grouped-binomial, log-link Poisson and repeated-occasion Gaussian fits.
Supply the fitted response grid as `y` for Poisson. A Gaussian
`TwoLevelFit` keeps its existing integer response indices without
keywords. See the [paired residual variance example](gllvmtmb-parity.md#paired-residual-split)
for the component definitions and the observation design.

## Other accessors

For `extract_coevolution_modules`,
see [Post-fit tables and prediction](postfit-tables.md) for
`extract_coevolution_modules` itself. For a complete Gaussian fit
with a unit diagonal, [`getREsd`](@ref) reports the SDs of the unit-by-response
random effects. See both layouts and the shared-variance option in
[the independent Gaussian example](gllvmtmb-parity.md#independent-gaussian).
Use [`latent_score_sd`](@ref) for conditional factor-score SDs.

For a [Gaussian `dep()` fit with a known observation SD](gllvmtmb-parity.md#known-scale-gaussian-dep),
`extract_Sigma(fit)` reports the full unit-level covariance and
`GLLVModels.VP(fit)` reports the unit and observation shares.
`extract_Omega(fit; rule = :gllvmtmb)` reports the same fitted unit
covariance for this one-tier model. Its link-residual table excludes
the separate known Gaussian observation SD.

See also: [Covariance & correlation](covariance-correlation.md) ·
[Confidence intervals](confidence-intervals.md) ·
[Derived confidence intervals](derived-confidence-intervals.md).
