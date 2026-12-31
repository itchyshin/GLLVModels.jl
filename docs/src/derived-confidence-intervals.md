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

Every Wald interval on this page needs a converged fit: on a fit with `converged = false` it
throws an `ArgumentError`. Profile and bootstrap intervals are not refused for that reason (see
[Confidence intervals](confidence-intervals.md)).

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
`loading_ci` is the full per-entry table wrapping both, plus
`loading_profile_exploratory` for the profile-likelihood route on an
exploratory (unpinned) fit.

**Confirmatory fits and the difference from R.** GLLVModels.jl has a
confirmatory fit mode, `fit_gaussian_gllvm(y; K, lambda_constraint = M)`, that
holds the numeric entries of `M` fixed, as R's `lambda_constraint` does. On such
a fit the Wald routes (`loading_ci`, `raw_loading_wald_ci`, `confint`, `vcov`
and the derived-quantity Wald intervals) use the covariance of the free
parameters only: the pinned loadings are not parameters, so their rows and
columns are removed from the observed information before it is inverted, which
is R's `sd_report$cov.fixed`. A pinned entry has `pinned = true`, `se = 0` and
`lower = upper = estimate`, as in R's raw-scale `loading_ci()`. On the
standardized scale a pinned entry keeps `pinned = true` but has a delta-method
`se`, because `Λ[t,k] / sqrt(Σ_y_site(fit)[t,t])` depends on the free
parameters; R likewise keeps the flag without forcing that SE to 0. All of this
holds while the information of the free parameters is positive definite. When it
is not, every Wald route reports `NaN` se and bounds for every entry, the pinned
and structural ones included (`vcov` is all `NaN`), as R's `loading_ci()` returns
`NA` for every row when `pdHess` is `FALSE`; the routes that return a
`pd_hessian` field (`confint`, `raw_loading_wald_ci`,
`standardized_loading_wald_ci`, `flag_unreliable_loadings` and the derived
intervals) set it to `false`, while `loading_ci` rows carry no such field.
`loading_ci(...; method = :profile)` is refused on a pinned fit, because its
refits do not hold the pins; `loading_profile(fit; y)` profiles the
confirmatory model. `loading_profile_exploratory` is a different estimand from
R's `loading_profile()`: it profiles a raw loading under the built-in
lower-triangular constraint, whereas R (and `loading_profile`) profile a loading
under user-specified pins. The two concern the same kind of quantity, but not
the same estimand. Unlike R, `loading_ci` and `loading_profile_exploratory`
also run on an exploratory fit without pins, where the lower-triangular packing
convention (`src/packing.jl`) is the identifiability device; R's
`loading_ci()` refuses such a fit. As in R, a constraint whose only numeric
entry is a structural zero above the diagonal is accepted and fits the ordinary
model.

`flag_unreliable_loadings` is the counterpart of R's `flag_unreliable_loadings()`.
It takes a confirmatory fit, `fit_gaussian_gllvm(y; K, lambda_constraint = M)`,
computes raw Wald intervals on the free loadings from the observed information
with the pinned loadings removed (as R does), and flags each entry whose
interval overlaps a band of negligible values (`null_region`, default
`(-0.1, 0.1)`). Like R, it refuses a fit without pins. It also accepts rows that
already carry `estimate`, `lower`, `upper` and `pinned`.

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

`slope_sd_ci` is a log-transformed Wald interval on random-effect standard
deviations.

For `GaussianRandomSlopeFit` (`fit_gaussian_random_slope`) every trait shares
one covariance `Σ_b`. Each returned row is `sd_b[k] = sqrt(Σ_b[k, k])` for a
column of `Z`.

EXPERIMENTAL: for `PerTraitRandomSlopeFit` (`fit_per_trait_random_slope_gaussian`) each trait
has its own diagonal standard deviations `σ_{t,k}` on the columns of `Z`.
That is the `diag_B_slope` estimand: one standard deviation per trait and
design column (an intercept SD and a slope SD per trait when `Z` is an
intercept column plus a covariate). Rows carry `trait` and `term`.
`scale = :sd` (default) reports `exp(θ̂)`, and `scale = :log` reports
`θ̂ = log(σ)`. Bounds are `θ̂ ± z · se(θ̂)` on the log-SD scale, mapped back
with `exp` when `scale = :sd`. The standard error is the matching diagonal of
the inverse observed Hessian of the marginal negative log-likelihood. This is
gllvmTMB's diagonal route. Its `slope_sd_ci()` also covers slopes with shared
loadings and phylogenetic slopes; those have no counterpart here.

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
