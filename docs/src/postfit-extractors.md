# Post-fit extractors

These `extract_*`/`get*` functions are read-only accessors on an already-fitted
model. Every one is a thin reader over a quantity the fit already computed —
none of them re-optimises anything — and most are `gllvmTMB`-style `snake_case`
mirrors of an accessor Reader may already know from the R package. They are
grouped here by what they read: the implied covariance structure (`Σ_y` at a
tier), loadings, and the tier-scoped summaries (communality, correlation,
proportions, Ω, ICC, repeatability).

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
To separate the tiers, fit repeated observations of each unit with
`fit_twolevel_gaussian`. The Identifiability section of [Model](model.md)
gives the details.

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
`extract_Sigma_table`, `extract_residual_cov`,
`extract_residual_cor`, `getResidualCov`, `getResidualCor`, `plot_Sigma_table`,
`plot_Sigma_heatmap`, `extract_rotated_loadings_table` with
`loading_scale = :standardized`, and `extract_Sigma` at `level = :unit_obs` still
report the fitted split of the diagonal, which is not identified on such a fit.
`extract_ICC_site` returns `NaN` for every trait on such a fit (there is no
separate within-unit tier, as in gllvmTMB, which returns `NULL`), and
`summary` shows those `NaN`s.
`extract_Sigma(fit; level = :site)` returns `sigma_y_site(fit)`.
For R compatibility, `extract_Sigma_B` and `extract_Sigma_W` wrap
`extract_Sigma` at `level = :unit` and `level = :unit_obs` with
`(Sigma_B, R_B)` and `(Sigma_W, R_W)` field names. The warning above holds for
them too: with `has_diag = true` and `K_W == 0`, `Sigma_B` already contains
`Sigma_W`.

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

## What is not here

`extract_residual_split` exists only for the Gaussian two-level fit
(`TwoLevelFit`), where `σ²_d` is zero; the non-Gaussian `σ²_d` values and the
`GllvmFit` method are not implemented. `extract_coevolution_modules`'s
companion accessor is not implemented either;
see [Post-fit tables and prediction](postfit-tables.md) for
`extract_coevolution_modules` itself, and
[Diagnostics and model comparison](diagnostics.md) for `getREsd`'s replacement
(`latent_score_sd`, on the [SE and profile machinery](se-profile-machinery.md)
page), which needed a rename rather than a straight port — R's `getREsd`
reads TMB random-effect blocks that GLLVModels.jl does not expose the same way.

See also: [Covariance & correlation](covariance-correlation.md) ·
[Confidence intervals](confidence-intervals.md) ·
[Derived confidence intervals](derived-confidence-intervals.md).
