# Working with a fitted model

GLLVModels.jl provides ordination, predictions, residual diagnostics, and
model-selection criteria for Gaussian and non-Gaussian fits. This example
fits a zero-mean Gaussian model with a response matrix and uses that matrix
for the post-fit calculations.

```julia
using GLLVModels, Random
Random.seed!(1)
n, p, K = 120, 6, 2
Λ = 0.8 .* randn(p, K)
Y = Λ * randn(K, n) .+ 0.5 .* randn(p, n)
fit = gllvm(@formula(y ~ 0), Y, NamedTuple(); K)
```

## Fit a zero-mean model from tables

The same model can be fitted directly from tables. A wide table has one row
per sampling unit and six response columns. A long table has one row per
unit and response. Both formulas below use a zero fixed mean, two latent
axes and one shared observation variance.

```julia
ids = 1:n
wide = (; unit = ids, a = Y[1, :], b = Y[2, :], c = Y[3, :],
        d = Y[4, :], e = Y[5, :], f = Y[6, :])
long = (; unit = repeat(ids; inner = p),
        response = repeat(["a", "b", "c", "d", "e", "f"]; outer = n),
        value = vec(Y))

fit_wide = gllvm(
    :(responses(a, b, c, d, e, f) ~ 0 + latent(1 | unit, d = 2, unique = false)),
    wide; unit = :unit,
)
fit_long = gllvm(
    :(value ~ 0 + latent(0 + response | unit, d = 2, unique = false)),
    long; response = :response, unit = :unit,
)
```

Choose the call that fits your table. The remaining examples use the original
fit and its response matrix so they can also illustrate methods that take an
explicit matrix.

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

`K = 0`, a within-unit tier, a phylogenetic block, and post-hoc rotations
(`rotate = true`, `:varimax`, `:promax`) throw an `ArgumentError`. The
bootstrap method above is unchanged.

## Predictions and fitted values

```julia
η = predict(fit, Y; type = :link)        # linear predictor
μ = predict(fit, Y; type = :response)    # response scale
ŷ = fitted(fit, Y)                       # ≡ predict(…; type = :response)
```

For the Gaussian family the link is the identity, so `:link` and `:response`
coincide. For a binary fit `:response` returns fitted probabilities in `[0, 1]`.
Plain latent fits predict in-sample because the latent score is conditional on
the observed response matrix. Covariate fits also support population-level
new-site prediction from a supplied `X` design, with the latent at its prior
mean, and spatial latent fits use `predict_spatial` for new locations.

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

## Model comparison

```julia
aic(fit)            # 2k − 2·logLik
bic(fit, n)         # k·log(n_sites) − 2·logLik   (n_sites passed explicitly)
```

`k` is the free-parameter count (loadings counted modulo the `K(K−1)/2` rotational
identifiability). Lower is better — compare fits with different `K` (or different
families) to choose a model. For non-Gaussian fits with `K ≥ 2`, make sure each
candidate is the best of several starts first; a fit stuck at a local optimum
(still `converged = true`) distorts the comparison. Displaying the fit shows family, dimensions, the
log-likelihood, AIC, and convergence:

```julia
fit        # rich summary in the REPL
```

## Binary fits

Fit the same six binary responses as a wide or long table. Each response
has its own intercept and shares two latent axes with the other
responses. Here each cell is a single Bernoulli trial simulated from its
logistic probability.

```julia
using Distributions, GLLVModels, Random
rng = MersenneTwister(723)
n, p, K = 400, 6, 2
loadings = [0.8 0.0; 1.0 0.15; 0.9 -0.15; 0.1 0.9; -0.1 0.8; 0.2 1.0]
intercepts = [-0.6, 0.3, 0.0, 0.4, -0.4, 0.2]
η = intercepts .+ loadings * randn(rng, K, n)
Yb = Int.(rand(rng, p, n) .< inv.(1 .+ exp.(-η)))
ids = 1:n
labels = ["a", "b", "c", "d", "e", "f"]
binary_wide = (; unit = ids, a = Yb[1, :], b = Yb[2, :], c = Yb[3, :],
                 d = Yb[4, :], e = Yb[5, :], f = Yb[6, :])
binary_long = (; unit = repeat(ids; inner = p),
                 response = repeat(labels; outer = n), value = vec(Yb))
fitb_wide = gllvm(
    :(responses(a, b, c, d, e, f) ~ 1 + latent(1 | unit, d = 2, unique = false)),
    binary_wide; unit = :unit, family = Binomial(),
)
fitb_long = gllvm(
    @formula(value ~ 1),
    binary_long; response = :response, unit = :unit, family = Binomial(), K = 2,
)
```

Both complete-data fits take the original response matrix for these
post-fit calls. Its rows follow the response order a through f, and
its columns follow unit order.

```julia
getLV(fitb_wide, Yb)             # Laplace-mode scores
predict(fitb_long, Yb)            # fitted probabilities
residuals(fitb_long, Yb; rng = MersenneTwister(11))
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

For a one-part non-Gaussian fit, such as `fitb_long` above, use
`communality(fitb_long, Yb)`. Its denominator uses [`link_residual`](@ref) in place of
`σ_eps²`, and `extract_communality` has no method for such a fit.

## See also

[Get started](quickstart.md) · [Response families](response-families.md) · [Reference](api.md)
