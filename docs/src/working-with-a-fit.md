# Working with a fitted model

Once you have a fit from `fit_gaussian_gllvm` or `fit_gllvm(Y; family=…)`, GLLVModels.jl
gives you the standard post-fit toolkit — ordination, predictions, residual
diagnostics, and model-selection criteria — for Gaussian and non-Gaussian fits.

```julia
using GLLVModels, Random
Random.seed!(1)
n, p, K = 120, 6, 2
Λ = 0.8 .* randn(p, K)
Y = Λ * randn(K, n) .+ 0.5 .* randn(p, n)
fit = fit_gaussian_gllvm(Y; K = K)
```

## Ordination: latent scores and loadings

[`ordination`](@ref) rotates centred site scores and loadings together for biplots.
[`getLV`](@ref), [`getLoadings`](@ref), and [`rotation`](@ref) share the
**loading SVD** rotation instead. Pair like with like:

```julia
o = ordination(fit, Y)      # o.sites with o.species (same R)
Z = getLV(fit, Y)           # n×K site scores (loading rotation)
L = getLoadings(fit)        # p×K species loadings (same R as Z)
R = rotation(fit)           # K×K loading SVD rotation
```

With default `rotate = true`, `ordination(...).sites` is not generally equal to
`getLV(fit, Y)`; do not mix `ordination(...).sites` with `getLoadings(fit)` in a
biplot. Pass `rotate = false` on either path for the raw fitted orientation.

Plotting matched site scores and loadings gives the model-based ordination biplot
— sites as points, species as labeled vectors:

![Model-based ordination biplot](assets/ordination_biplot.png)

*Simulated two-block data, two-factor Gaussian GLLVM. The figure uses
`getLV(fit, Y)` with `getLoadings(fit)` (loading rotation).*

For supported one-part non-Gaussian fits, `ordination_uncertainty` gives per-site
score intervals for that point cloud:

```julia
Y_count = rand(0:5, p, n)
count_fit = fit_poisson_gllvm(Y_count; K = K)
u = ordination_uncertainty(count_fit, Y_count;
                            n_boot = 200, rng = MersenneTwister(11))
u.scores     # n×K reference site scores
u.lower      # n×K lower score interval
u.upper      # n×K upper score interval
```

This is a conditional bootstrap of the scores with the fitted parameters held
fixed; it quantifies uncertainty in each site's latent score, not full
refit-level parameter uncertainty. It is routed for the single-`Y` ordination
fits with scalar response means: Poisson, NB2, Beta, Gamma, Exponential, and
Binomial (with `N` when trial counts are needed).

A Gaussian `GllvmFit` (`fit_gaussian_gllvm`, or `fit_gllvm` with
`family = Normal()`) takes a different route. `ordination_uncertainty` returns
the conditional posterior covariance of each site's latent score in the native
`rotate = :none` orientation:

```julia
u = ordination_uncertainty(fit, Y)
u.scores        # n×K posterior means, getLV(fit, Y; rotate = false)
u.cov[:, :, s]  # K×K covariance of site s
u.se            # n×K standard deviations, the square roots of those diagonals
```

With the fitted parameters held fixed, every site shares
`(I + Λ' Σ_ε^{-1} Λ)^{-1}`, where `Σ_ε` is the diagonal residual covariance:
`σ²_eps` on the diagonal, plus `σ²_B + σ²_W` when `has_diag = true`. The default
`parm_uncertainty = true` adds a delta-method term for uncertainty in those
parameters. gllvmTMB's `ordination_uncertainty` always includes that term, so
the default is the setting that corresponds to R. One exception is a fit made
with a finite `loading_ridge`: the fit does not record the ridge, so the
information leaves it out and the standard errors do not match gllvmTMB's. If
the Cholesky factorization of the information fails, `se` and `cov` are `NaN`
and the call warns. That check is numerical: a model that is not identified,
such as four traits with `K = 2` and `has_diag = true`, can pass it by rounding
and return arbitrary, often very large standard errors without a warning. Check
`fit.converged` too, because this function gives no message for a fit that did
not converge.

```julia
u0 = ordination_uncertainty(fit, Y; parm_uncertainty = false)
```

`parm_uncertainty = false` returns the fixed-parameter covariance alone. It
does not match R: its standard errors are smaller than the ones gllvmTMB
reports.

`K = 0`, a within-unit tier, and a phylogenetic block throw an `ArgumentError`.
On the default closed-form route, post-hoc rotations (`rotate = true`,
`:varimax`, `:promax`) also throw. Passing `n_boot` or `rng` uses the same
conditional bootstrap as the non-Gaussian families and returns `lower` /
`upper` score intervals:

```julia
ub = ordination_uncertainty(fit, Y; n_boot = 200, rng = MersenneTwister(11))
ub.lower
ub.upper
```

## Predictions and fitted values

```julia
η = predict(fit, Y; type = :link)        # linear predictor
μ = predict(fit, Y; type = :response)    # response scale
ŷ = fitted(fit, Y)                       # ≡ predict(…; type = :response)
```

For the Gaussian family the link is the identity, so `:link` and `:response`
coincide. For a binary fit `:response` returns fitted probabilities in `[0, 1]`.

**In-sample (conditional) predictions** use `predict(fit, Y; …)` or, for most
fits with fixed covariates, `predict(fit, Y, X; …)`. A Gaussian `GllvmFit` takes
its design as a keyword, `predict(fit, Y; X = X)`. The latent score is
solved at each site from `Y` (Laplace mode), so these values are not defined for
unseen sites without the response matrix.

**Population-level (new-site) predictions** from a design alone — latent held at
its prior mean (`z = 0`) or otherwise not estimated — are implemented only for:

- `GllvmCovFit`: `predict(fit, X; type = :link)` with trait-major design `X`
  `(p, n, q)` (`fit_gllvm_cov`, Poisson / Binomial / Gamma routes);
- `BetaGroupedCovFit`, `GammaGroupedCovFit` and `OrdinalPerTraitCovFit`:
  `predict(fit, X)` with the same trait-major `(p, n, q)` design;
- `RRRFit`: `predict(fit, X)` with an `n×q` site-covariate matrix
  (`fit_rrr_gllvm`; axes are deterministic in `X`);
- Destination-B grouped records: `GroupedGaussianFit`, `PrecisionMultivariateFit`,
  `GroupedNonGaussianFit`, and `JointPhyloGroupedGaussianFit` via
  `predict(fit[, design])` (population mean with random effects at zero).

These fit types do **not** implement `predict(fit, design)`. They raise an
`ArgumentError` that names the supported types and, where one exists, the call for
conditional in-sample predictions:

- NB2 and beta-binomial grouped dispersion with `X`, species-specific `XB`, and constrained ordination: `predict(fit, Y, X)`;
- Gaussian `GllvmFit` and `GaussianPerVarFit`: `predict(fit, Y; X = X)`;
- `FourthCornerFit`: `predict(fit, Y, Xenv, TR)`;
- ZIP, ZINB and ZIB with covariates, and NB1 grouped dispersion with `X`: these have
  no conditional `predict` method either.

Spatial latent fits use `predict_spatial` for new locations.

## Residual diagnostics

`residuals` gives **Dunn–Smyth** randomized quantile residuals by default — the
GLLVM standard, approximately `N(0, 1)` under a correct model and comparable
across families. For discrete families the randomization uses an `rng`; pass a
seeded one to reproduce:

```julia
r  = residuals(fit, Y)                   # Dunn–Smyth
rp = residuals(fit, Y; type = :pearson)
```

A normal quantile–quantile plot of `r` is the usual goodness-of-fit check.

For a Gaussian fit the residual is `(y − μ) / s`, with `s = sqrt(diag(Σ_y_site − ΛΛ'))`
the SD of `y` given the latent scores that `predict` conditions on. It equals `σ_eps` on a
plain fit; with `has_diag = true` or `K_W > 0` it is larger, because the unique and W-tier
variances stay in the residual. gllvmTMB divides by `σ_eps` instead, after putting the
unit-level effects into the fitted mean, so the two packages' residuals differ on those fits.

For a Gaussian fit with missing cells, `fit_gaussian_gllvm` derives a mask from
`missing` in `Y`. **By design**, [`fitted`](@ref) and [`predict`](@ref) still return
finite conditional means at masked cells (the same in-sample predictor as at observed
cells), while [`residuals`](@ref) with `type = :pearson` or Dunn–Smyth returns `NaN`
there because no residual is defined without an observation. Pass the same `mask` when
you need masked post-fit behaviour on integration routes.

## Model comparison

```julia
aic(fit)            # 2k − 2·logLik
bic(fit)            # complete-data fits: k·log(nobs(fit)) − 2·logLik  (p·n cells)
bic(fit, Y)         # same count, inferred from Y; use this (or a mask) when Y is incomplete
bic(fit, n)         # the same with your own count n, for example the number of sites
```

[`nobs`](@ref) counts the observed cells of `Y`, so `p × sites` for complete data, as
gllvmTMB does. A binomial cell is one observation however many trials it has: the number
of trials `N` does not enter `nobs` or `bic`, and neither function takes `N`.
`bic(fit)` uses the training count when the fit records it (Gaussian and complete-data
Laplace scalar-μ fits). Masked or incomplete data need `bic(fit, Y)` (or `bic(fit, n)`).
The forms of `bic` have different penalties, so use the same one for every fit you compare.

`k` is the free-parameter count (loadings counted modulo the `K(K−1)/2` rotational
identifiability). Lower is better — compare fits with different `K` (or different
families) to choose a model.

### Gaussian: zero-mean direct fit vs `fit_gllvm(Normal())`

[`fit_gaussian_gllvm`](@ref) with no covariate design (`X = nothing`) is a **zero-mean**
factor model: per-trait intercepts are not estimated, and `dof` / `aic` / `bic` omit
those `p` parameters. That differs from gllvmTMB's default `value ~ 0 + trait + latent(...)`
and from [`fit_gllvm`](@ref) with `family = Normal()` (which estimates one intercept per
trait and counts them in `k`). At matched log-likelihood, AIC on the zero-mean route is
exactly `2p` below the trait-intercept route. Use `fit_gllvm(Y; family = Normal(), K)`,
a trait one-hot `X`, or `@formula(y ~ 1)` when you want intercepts and twin-comparable
model comparison. The direct fitter **does not centre** `Y`; if trait means are large
relative to within-trait SD, you may see a once-per-session warning — prefer the
`Normal()` route for strongly offset data.

This applies to fits without a phylogenetic or animal block. With one, the species
effect is constant across sites, so large trait means are part of the signal: there is
no warning, and `fit_gllvm(Normal())` estimates one common intercept, not one per trait.

For non-Gaussian fits with `K ≥ 2`, make sure each candidate is the best of several
starts first; a fit stuck at a local optimum (still `converged = true`) distorts the
comparison.

A fit from a variational fitter (`fit_poisson_gllvm_va` and the other `fit_*_gllvm_va`)
reports the maximised ELBO, a lower bound on the log-likelihood. The display labels it, and
`aic` and `bic` warn, because the distance to the log-likelihood differs between models and
data sets. Use Laplace fits to compare models: `gllvm_anova` and
`compare_fits_dep_vs_two_psi` stop with an error on a variational fit.

A Poisson fit with observation `weights` has no log-likelihood, so `aic` and `bic` stop with
an error. Weights that are all 0 or 1 are the exception: they only choose the cells that
enter, and `bic(fit, Y)` then counts the weight-1 cells.

Displaying the fit shows family, dimensions, the log-likelihood, AIC, and
convergence:

```julia
fit        # rich summary in the REPL
```

## Binary fits

Everything above works for a binary fit — pass the integer response matrix:

The family markers come from Distributions.jl, not GLLVModels.jl, and `Yb`
here is the 0/1 matrix obtained by thresholding the `Y` simulated above:

```julia
using Distributions                # Binomial() comes from Distributions
Yb = Int.(Y .> 0)                  # p×n 0/1 response
fitb = fit_gllvm(Yb; family = Binomial(), K = 2)
getLV(fitb, Yb)                 # Laplace-mode scores
predict(fitb, Yb)               # fitted probabilities
residuals(fitb, Yb)             # Dunn–Smyth (set rng to reproduce)
```

## Communality and correlation denominators

This section is about Gaussian fits (`GllvmFit`).
[`communality`](@ref)`(fit)` divides by the variance of the unit tier only: the
loadings and that tier's unique variances. This is what R reports with
`extract_communality(level = "unit")`, and it equals
`extract_communality(fit; level = :unit)`. The default fit has `has_diag = false`;
the value is then exactly 1.0 for every trait, because the unit tier holds nothing
but the loadings.

`communality(fit; denominator = :site)` divides by the per-trait, per-site variance
[`sigma_y_site`](@ref)`(fit)[t, t]` instead: unit-tier loadings, the optional W-tier,
the residual `σ_eps²`, and any diagonal terms the fit carries. This is the
`level = :total` quantity of [`extract_communality`](@ref), and
[`correlation`](@ref) uses the same variances. `sigma_y_site` leaves out the
phylogenetic part, so on a phylogenetic fit it is not the full marginal variance of
a trait. With `has_diag = true` and no W-tier the two denominators are the same.

For a one-part non-Gaussian fit, such as `fitb` above, pass the data:
`communality(fitb, Yb)`. Its denominator uses [`link_residual`](@ref) in place of
`σ_eps²`, and `extract_communality` has no method for such a fit.

## See also

[Get started](quickstart.md) · [Response families](response-families.md) · [Reference](api.md)
