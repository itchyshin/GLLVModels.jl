# Derived confidence intervals

The [Confidence intervals](confidence-intervals.md) page covers Wald, profile,
and bootstrap intervals on a model's own working parameters. This page covers
intervals on **derived, nonlinear** quantities computed *from* a fit —
standardized loadings, two-level repeatability/ICC, random-slope SDs, and
profile bounds on total variance and phylogenetic signal. Every interval here
states its transform explicitly (`:fisher_z` for correlation-scaled
quantities, `:logit` for the ICC, `:log` for SD/variance quantities) in both
the returned `NamedTuple` and the docstring, and no interval is reported when
the point estimate sits on or outside its natural boundary — those cases come
back as `method = :failed` with `NaN` bounds rather than a fabricated
interval.

## [Bootstrap unit covariance](@id bootstrap-unit-covariance)

The native `bootstrap_Sigma(fit)` table reports percentile intervals
for the observation covariance. On the checked wide Gaussian formula,
use `bootstrap_Sigma(fit; rule = :gllvmtmb, level = :unit)` to report
the latent unit covariance. This route requires complete observations,
numeric unit labels and one independent latent axis with
`unique = false`.

Use `what = (:Sigma, :R, :communality)` to request the three summaries
from the same refits. The matrices follow the order in
`responses(...)`. `keep_draws = true` retains each replicate summary.
Check `n_failed` before reading the limits, and inspect
`coverage_ceiling` when using a small number of draws. See the
[paired covariance bootstrap example](gllvmtmb-parity.md#paired-bootstrap-sigma).

## Profile the phylogenetic diagonal share

On a Gaussian fit with both rank-one and diagonal phylogenetic variance,
`profile_phylo_signal(fit; trait_idx, n_grid, conf_level)` profiles the
phylogenetic diagonal as a share of the phylogenetic and cluster
diagonals. The returned `refit_bounds` apply to that share. Use the
[paired diagonal-share example](gllvmtmb-parity.md#paired-phylo-diagonal-profile)
for wide and long formulas. The total signal from `extract_phylo_signal`
includes the loading covariance and can have a different value.
Use `GLLVModels.plot(curve)` to draw the diagonal-share curve
with its refitted interval. The plot can show an endpoint beyond the
sampled profile grid.

## Standardized-loading and raw-loading intervals

`standardized_loading_wald_ci` is a Fisher-z Wald interval on the
*standardized* loading `rho[t,k] = Λ[t,k] / sqrt(Σ_y_site(fit)[t,t])` — the
correlation-like quantity R's `loading_ci(loading_scale = "standardized")`
reports. `raw_loading_wald_ci` is the identity-scale analogue on `Λ[t,k]`
itself. Above the diagonal (`k > t`), where the lower-triangular packing fixes
the loading at 0, `raw_loading_wald_ci` returns that structural zero exactly
(`method = :pinned`), and `standardized_loading_wald_ci` delta-methods it to an
estimate and standard error of 0, both when the observed information is positive
definite; otherwise they fail with `NaN` bounds as the free entries do.
### Confirmatory fits

The [paired wide and long formula examples](gllvmtmb-parity.md#paired-confirmatory-loading-intervals)
show how to fit a Gaussian model with explicit loading pins and report
its intervals. `loading_ci(fit)` gives the raw Wald table.
Use `loading_scale = :standardized` for standardized Wald intervals
or `method = :wald_asym` for the asymmetric standardized intervals.
The Wald calculation uses the covariance of the free parameters.
With usable curvature, a raw pinned loading has zero standard error
and point bounds. A standardized pin can have a nonzero standard error
because the fitted unit variance also enters the calculation.

On the formula fit, `loading_ci(fit; method = :profile)` returns bounds
from the sampled raw loading profile. Explicitly pinned entries have
point bounds and a missing standard error. With `se = false` at fit
time, the profile uses the fallback grid and the Wald report leaves
its uncertainty columns missing. Check `pd_hessian` and `ci_status`
to see which results are available.

For a matrix fit, `loading_ci(fit; y)` accepts the named Wald methods,
and `loading_profile(fit; y)` samples the confirmatory profile.
`loading_profile_exploratory` profiles a raw loading of an unpinned
fit under the built-in lower-triangular constraint.

`flag_unreliable_loadings` takes the fitted model or a named interval
table and flags entries whose intervals overlap `null_region`
(default `(-0.1, 0.1)`). Explicit pins have a missing flag. A supplied
table must contain `estimate`, `lower`, `upper`, `pinned` and
`loading_scale`.

## Two-level repeatability and ICC

`repeatability_wald_ci` and `repeatability_bootstrap_ci` give Wald
(logit-transformed) and bootstrap intervals on `TwoLevelFit`'s per-trait
repeatability `R_t = Σ_B[t,t] / (Σ_B[t,t] + Σ_W[t,t])`; `repeatability_ci`
dispatches between them by `method`. `method = :profile` deliberately throws
[`TwoLevelRepeatabilityProfileWithdrawn`](@ref) rather than silently
substituting a different estimand — R's own profile route for this quantity
was withdrawn because it estimated a diagonal-companion ratio that omits
shared latent variance, and this package does not resurrect it under a
different method name.

## Profile bounds on total variance and phylogenetic signal

`profile_ci_total_variance` profiles the model-implied total variance
`Σ_y_site(fit)[t,t]` directly. `profile_ci_phylo_signal` profiles the
composite phylogenetic-signal ratio `phylo_signal(fit)[t]` (its point estimate
matches [`phylo_signal_wald_ci`](@ref)'s to the bit, since both build on the
same closure). On a fit with no phylogenetic block, `phylo_signal` is
all-`NaN` by contract and this function raises `ArgumentError` rather than
returning a bogus interval.

## Random-slope SD

`slope_sd_ci` is a log-transformed Wald interval on the SD of a random-slope
term, `sqrt(Σ_b[k,k])`, for `GaussianRandomSlopeFit` — the correlated,
multi-slope generalisation of R's single-slope `slope_sd_ci()`.

```@docs
standardized_loading_wald_ci
raw_loading_wald_ci
loading_ci
flag_unreliable_loadings
loading_profile_exploratory
repeatability_wald_ci
repeatability_bootstrap_ci
repeatability_ci
TwoLevelRepeatabilityProfileWithdrawn
profile_ci_total_variance
profile_ci_phylo_signal
slope_sd_ci
```

See also: [Confidence intervals](confidence-intervals.md) ·
[SE and profile machinery](se-profile-machinery.md) ·
[Post-fit extractors](postfit-extractors.md).
