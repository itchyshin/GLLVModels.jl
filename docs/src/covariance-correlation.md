# Covariance and correlation

```@raw html
<div class="gllvm-route gllvm-route--interpret">
  <div>
    <span class="gllvm-route__eyebrow">Interpret the shared structure</span>
    <p>Start with model-implied covariance, correlation, and shared variance; those quantities remain meaningful when a loading axis rotates.</p>
  </div>
</div>
```

A fitted Gaussian GLLVM gives you more than latent ordination axes — it gives
the **among-response covariance** those axes imply, and summaries of
how much of each response's variation is
*shared* (communality), and which responses *move together* (correlation).

## The model-implied covariance

For the simple Gaussian fit below, with one latent source, `K` factors and
loadings `Λ`, the responses at a site have covariance

```math
\Sigma_y = \Lambda \Lambda^{\top} + \sigma_\varepsilon^2 I_p.
```

Here `ΛΛᵀ` is the **shared** latent part and `σ_eps² I_p` is independent
observation noise. Additional diagonal variance components enter when
requested in the model. Three extractors describe this covariance:

```julia
using GLLVModels, Random
Random.seed!(1)
p, n, K = 6, 200, 2
Λtrue = 0.8 .* randn(p, K)
Y = Λtrue * randn(K, n) .+ 0.5 .* randn(p, n)   # p × n responses

fit = gllvm(@formula(y ~ 0), Y, NamedTuple(); K)

Σ  = sigma_y_site(fit)    # p×p covariance, including observation noise
c² = communality(fit; denominator = :site)  # per-response shared fraction (ΛΛᵀ)ₜₜ / Σₜₜ ∈ [0,1]
R  = correlation(fit)     # p×p cross-response correlation derived from Σ_y
```

The same zero-mean model can start from a long table. Use one row per
unit and response and keep the intercept excluded with `~ 0`.

```julia
long = (;
    value = vec(Y),
    response = repeat(axes(Y, 1), size(Y, 2)),
    unit = repeat(axes(Y, 2); inner = size(Y, 1)),
)
fit_long = gllvm(@formula(value ~ 0), long; response = :response, unit = :unit, K, keep_data = true)
```


## Reading the results

- **`communality(fit; denominator = :site)`** — for each response, the fraction of its variance
  assigned to the shared latent factors. With `c² ≈ 0.8`, the fitted factors
  account for about 80% of that response's site-specific variance; with
  `c² ≈ 0.1`, they account for about 10%. This describes a variance split,
  not the cause of that variation.
- **`correlation(fit)`** — the model's estimate of which responses co-vary. A
  positive entry indicates that two responses tend to be high or low
  together after accounting for fitted predictors; a negative entry indicates
  that they tend to vary in opposite directions.
- **`sigma_y_site(fit)`** — covariance on the Gaussian response scale,
  including observation noise. In a structured fit it excludes the shared
  phylogenetic block `B`; the full covariance at one site is then `A + B`,
  where this function returns `A` (see [Model](model.md)).

Residual association has several possible causes, including unmeasured
environmental conditions, shared history, sampling effects, and biological
interactions. Its sign alone is not proof of competition, facilitation, or a
trait trade-off. Those interpretations need additional biological evidence
and an appropriate study design.

## Draw the fitted covariance

Use the same plot calls after fitting either a wide or a long Gaussian
table. The heatmap shows point estimates. The interval and confidence-eye
views also show supplied bounds. Point estimates without displayed
intervals remain visible.

```julia
covariance = plot_Sigma_table(fit)
heatmap = plot_Sigma_heatmap(fit_long)
correlations = plot_correlations(fit_long; tier = :all, style = :ellipse)
open(io -> show(io, MIME"image/svg+xml"(), correlations), "correlations.svg", "w")
```

```r
covariance <- plot_Sigma_table(fit)
heatmap <- plot_Sigma_heatmap(fit_long)
correlations <- plot_correlations(fit_long, tier = "all", style = "ellipse")
```

Julia exposes the plotted rows as `correlations.data`. Use `format = :data`
to get the rows and metadata as a named tuple. Use `keep_data = true`
on the long Julia fit to retain its response names, or pass
`trait_names` explicitly. In either language, pass an existing
interval table to draw bounds obtained separately from the fit.

## When you need `unique`

If some responses carry their own variance component beyond the shared factors
(the gllvmTMB `unique()` case), that variance enters the diagonal of `Σ_y`
in addition to observation noise, and `communality(fit; denominator = :site)`
reports the smaller shared fraction.

Do not confuse this with plain `communality(fit)` or `extract_communality(fit)`,
whose default is the selected source alone. Without a diagonal variance within
that source, they return `1.0` for responses with positive source variance, even
when observation noise remains. Use `communality(fit; denominator = :site)` or
`extract_communality(fit; level = :total)` for the fraction including that
noise. [Post-fit extractors](postfit-extractors.md) explains the denominators.

!!! note "Two denominators for communality"
    `communality(fit)` uses R's *tier-local* denominator: the shared part plus
    that tier's unique variance only, as gllvmTMB's `extract_communality()` and
    `profile_ci_communality()` do. `communality(fit; denominator = :site)`
    divides `(Λ_B Λ_B')[t,t]` by the *full* per-site variance `Σ_y_site[t,t]`,
    which includes the residual `σ²_eps`, the diagonal components `σ²_B`, `σ²_W`
    and the W-tier block `Λ_W Λ_W'`. With non-trivial `σ²_eps` or an active W
    tier the two values differ, and the tier-local one is larger. Confidence
    intervals for communality use the `:site` denominator, so they are intervals
    for `communality(fit; denominator = :site)`, not for `communality(fit)`.
    `correlation(fit)` normalises by `Σ_y_site`, against R's tier-local `Σ`; for
    the R-style value use `extract_correlations(fit)`.

## Uncertainty on derived quantities

The extractors above are point estimates. For an interval on a *derived*
quantity — a `Σ_y` entry, a communality, a cross-response correlation — use the
derived-quantity confidence intervals (`confint_derived`, and the
transformed-scale Wald intervals for `[0,1]`- and `[−1,1]`-bounded quantities),
which provide profile-likelihood and parametric-bootstrap intervals.

See also: [Get started](quickstart.md) · [Model](model.md) · [Reference](api.md).
