# Diagnostics and model comparison

Use this page after you have fitted a model and understood its main result.
Diagnostics help answer three practical questions:

- Did the optimiser finish at a sensible solution?
- Is a variance or correlation pressed against a boundary, where its estimate
  can be fragile?
- If two models describe the same response matrix, which differences are worth
  investigating?

Start with the fitted object and the response matrix used to fit it:

```julia
checks = fit_diagnostic_table(fit; y = Y)
checks.check
checks.status
checks.message
```

The table reports a passed, failed, or unavailable check. An unavailable check
means that this model type does not expose that calculation; it does not mean
that the model passed by default. The correlation row is unavailable for a
fit that carries loadings only (no residual tier), where the correlation scan
does not run. Read the fit summary, inspect residuals, and
return to the data and scientific question before reporting a result.

For the first Gaussian example, start with the [Quick start](quickstart.md).
For fitted values and residuals, see [Working with a fitted model](working-with-a-fit.md).

## What the detailed checks do

`sanity_multi` and `gllvmTMB_diagnose`/`check_gllvmTMB` run Hessian-based
health checks (positive-definiteness, gradient norm) and a boundary scan on
the implied `Σ_y` (near-zero variances, near-±1 correlations). The
Hessian-based fields are only populated for `GllvmFit` (Gaussian) fits with
`y` supplied — GLLVModels.jl has no generic Hessian path across its ~50
non-Gaussian fit types, so those fields come back `missing` on other families
rather than a guess. `sanity_multi` returns R's flags under R's names
(`converged`, `max_gradient`, `sdreport_ok`, `pd_hessian`, `max_se`,
`rr_B_min_loading`, `rr_W_min_loading`) and writes R's report lines when
given `io = stdout`. R's per-family boundary rows (binomial-prevalence
loading, multinomial degeneracy, ordinal cutpoint span, spatial-domain
diameter) are not ported; only the generic variance/correlation scan is.

`gllvmTMB_check_consistency` re-simulates a fit's own single-tier Gaussian
generative model and tests score-centring across replicate refits via a
Hotelling T² omnibus test. It is scoped to a plain Gaussian generative model
(`K_W == 0`, no diagonal component, no phylogenetic block, no fixed-effect
`β`) — any other model structure raises `ArgumentError` rather than
simulating the wrong generative process. `estimate = TRUE` (R's re-fit
`joint_p_value` route) is not implemented; that field is always `missing`.

`check_auto_residual` checks a fit's declared link against its family; the
family-mixing branch of R's check is vacuously `false` here, since GLLVModels.jl
fit types are one family per whole model (no native per-trait mixed-family
surface).

`diagnose_kernel_separability` does two jobs. On a fitted model it checks
the two-tier `Λ_B` vs `Λ_W` case and reports the smallest principal angle;
single-tier fits report `separable = missing`. For a `GllvmFit`, each column
of `Y` is one unit observed once, so the data never separate `Λ_B` from
`Λ_W`: only `Λ_B Λ_B' + Λ_W Λ_W'` is identified. The reported angle then
reflects the starting values, and `separable = true` does not mean the two
tiers are identified (see the Identifiability section of [Model](model.md)).

On fixed kernels it matches gllvmTMB. Pass two or more square numeric
matrices as extra arguments, as a vector, or as a named tuple such as
`(phylo = K1, spatial = K2)`. Each kernel is symmetrized, then each pair is
scored by the cosine of its off-diagonal entries. The result carries the
symmetric similarity matrix (`1` on the diagonal), the tier names, one row
per pair (`overlap_class` of `near_orthogonal`, `moderate`, or `high`, and
a recommendation), the thresholds, and a short note. Default thresholds are
`near_orthogonal = 0.25` and `high = 0.70`, and a similarity equal to a
threshold takes the higher class. Level names are optional: pass `levels`,
or store matching row and column names on the matrices. When names are
present they must be the same set on every kernel, and each kernel is
reordered to the first kernel's level order before the comparison.

`fit_diagnostic_table` computes its summary rows directly from the raw fit
(unlike R's `diagnostic_table`, which reads metadata already attached by a
prior `predictive_check()`/`residuals()` call).

`predictive_check` simulates from the fit's own family (reusing the existing
per-family `simulate` machinery — no new simulation code) and summarises
against the observed data. Fit types with no `simulate` method raise
`ArgumentError` naming the gap.

`confint_inspect` reports per-term profile-likelihood diagnostics; it does
not wire in bootstrap CIs or render R's comparison plot.

## Residual and PIT diagnostics by family

`GLLVModels.jl` has no unified `check_fit` wrapper, standalone probability
integral transform (PIT) function, or residual plotting helpers
(`plot_Sigma_table`, `plot_Sigma_heatmap`, and `plot_correlations` return
covariance and correlation data only). Residual and PIT checks live on
`residuals(fit, Y; ...)`, alongside `predictive_check` and `check_auto_residual`.

### Supported (`:dunnsmyth` PIT-based residuals and `:pearson`)

Where `type = :dunnsmyth` is available, `residuals` returns normal-scale
quantile residuals `Φ⁻¹(u)` that are approximately `N(0, 1)` under a correct
model:

- **Continuous families (deterministic PIT, no RNG draw)**: `GllvmFit`
  (Gaussian; `:dunnsmyth` and `:pearson` both equal `(y - μ) / sd`, where `sd` is the
  conditional standard deviation given the latent scores: `σ_eps` for a plain fit,
  larger for a fit with a diagonal tier or a within-unit tier),
  `BetaFit`, `BetaGroupedFit`, `GammaFit`, `GammaGroupedFit`, `LognormalFit`,
  `ExponentialFit`, and `StudentTFit`.
- **Discrete count and binomial families (randomized PIT, reproducible with a
  seeded `rng`)**: `PoissonFit`, `BinomialFit` (`type = :dunnsmyth` by default,
  as for every family that accepts `type` except `OrderedBetaFit`; pass `N` when trial counts are not
  stored on the fit — otherwise omitted `N` uses `fit.trials` or all-ones
  trials), `NBFit`, `NB1Fit`, `GP1Fit`, `NBGroupedFit`,
  `NB1GroupedFit`, `NBGroupedCovFit` (requires `X`), `BetaBinomialFit`,
  `BetaBinomialGroupedFit`, `BetaBinomialGroupedCovFit` (requires `X`), and
  zero-truncated counts (`TruncatedPoissonFit`, `TruncatedNegBin2Fit`,
  `TruncatedNegBin2PerTraitFit`).
- **Mixed-atom, covariate, mixed-family, and row-effect fits**: `TweedieFit`,
  `TweedieGroupedFit`, and `TweediePerTraitPowerFit` (randomized at `y = 0`,
  deterministic for `y > 0`),
  `GllvmCovFit` (requires `X`; Poisson, NB2, NB1, Binomial, Beta, Gamma,
  Exponential), `MixedFamilyFit` (per-trait rule across Normal, Poisson,
  Binomial, NB2, Gamma, Beta), and `RowEffectFit` / `RowRandomFit`.

### Restricted support

- **`:dunnsmyth` only**: `OrdinalFit`, `OrdinalPerTraitFit`, and
  `MultinomialFit` raise `ArgumentError` for other `type` values.
  `CensoredPoissonFit` also accepts only `type = :dunnsmyth` (Pearson needs the
  uncensored count). Two-part and
  zero-inflated fits (`DeltaLogNormalFit`, `DeltaGammaFit`, `BetaHurdleFit`,
  `HurdlePoissonFit`, `HurdleNBFit`, `ZIPFit`, `ZINBFit`, `ZIBFit`, `ZiFit`)
  return Dunn-Smyth residuals only and take no `type` keyword.
- **`:pearson` only (no PIT)**: `OrderedBetaFit` supports `type = :pearson`
  only and raises `ArgumentError` for `:dunnsmyth`.
- **Raw population-mean residuals only**: `GroupedGaussianFit`,
  `PrecisionMultivariateFit`, `GroupedNonGaussianFit`, and
  `JointPhyloGroupedGaussianFit` define `residuals(fit)` as unstandardized
  `response - fitted(fit)` with random effects set to zero.
- **Tail clamping**: `TweedieFit`, `TweedieGroupedFit`,
  `TweediePerTraitPowerFit`, and `StudentTFit` clamp `u` to `[1e-12, 1 - 1e-12]`
  (`|z| <= 7.034`), unlike the tail-safe
  path used by Poisson, Binomial, NB2, Beta, Gamma, and two-part fits.

### Unsupported fit types (no `residuals` method)

No `residuals` method exists for `GaussianPerVarFit`, `GaussianREMLFit`,
`TwoLevelFit`, phylogenetic/spatial/temporal fits (`PhyloGaussianFit`,
`EMPhyloFit`, `BranchREFit`, `PhyloGLMFit`, `PhyloLatentPoissonFit`,
`SPDEGaussianFit`, `SPDELatentFit`, `TemporalGaussianFit`,
`GaussianSourcesFit`, `GaussianColumnCoefFit`), `COMPoissonFit`,
`GenGammaFit`, `TruncatedNegBin1Fit`, `MultinomialLatentFit`,
covariate/ordination fits
(`BetaGroupedCovFit`, `GammaGroupedCovFit`, `NB1GroupedCovFit`,
`OrdinalPerTraitCovFit`, `ZIPCovFit`, `ZINBCovFit`, `ZIBCovFit`,
`GllvmSpeciesCovFit`, `ConstrainedOrdinationFit`, `FourthCornerFit`, `RRRFit`,
`QuadraticFit`), random-slope fits (`GaussianRandomSlopeFit`,
`PoissonRandomSlopeFit`, `PerTraitRandomSlopeFit`), `CoevolutionGLMFit`,
`RelaxedClockFit`, `IsdmFit`, `MiDiscreteFit`, `LognormalSourcesFit`,
`PenalizedGaussianSourcesFit`, `SPDEIndepFit`, `UnitTierGaussianFit`,
`UnitLatentUniqueGaussianFit`, standalone AGHQ fits, or structured rank-selection
fits.

## Comparing two fits

`compare_fits_Sigma_table` and `compare_loadings` compare the implied
covariance/loadings of two fits using rotation- and sign-free invariants only
— `compare_loadings` compares `Λ1Λ1ᵀ` vs `Λ2Λ2ᵀ` (Frobenius norm) and
principal angles between column spaces, never a signed entrywise `Λ` diff.
R's own `compare_loadings(Lambda_a, Lambda_b)` takes two loading matrices and
reports the Procrustes rotation, the rotated `Lambda_a`, the Frobenius
distance after alignment and the per-factor correlations; the matrix method
`compare_loadings(Lambda_a, Lambda_b)` returns the same fields.

`compare_fits_dep_vs_two_psi` and `compare_fits_indep_vs_two_psi` bridge any
two same-`p` fits via their implied `Σ_y` and an information-criterion
comparison (`nobs`/BIC). This is a generic two-fit bridge, not R's specific
named "two-ψ" phylogenetic reparameterisation — GLLVModels.jl does not implement a
distinct "two-ψ" model family — so `n` (sample size for BIC) must be passed
explicitly.

## Pre-fit screening

`screen_gllvmtmb` runs before a fit. It is the binomial screen from
gllvmTMB's `screen_gllvmTMB()`: sparse and constant traits, duplicate or
complement pairs, the rank of the fixed design, and exact affine relations
among the responses (a one-hot block is the usual case). `screen_gllvmTMB`
is the same function. `screen_table` pulls one table out of the result.
Nothing here is removed from the data, and nothing is fitted.

Pass a trait × unit matrix, the same orientation as `fit_gllvm`. A gllvmTMB
wide data frame is the transpose of that matrix: one row per unit, one
`traits()` column per response. On a matrix, `intercept = true` is the wide
expansion of `traits(...) ~ 1`, a separate intercept for each trait. On long
`(y, trait)` vectors, `intercept = true` is `y ~ 1`, one shared intercept.
`latent_rank` records the `d` from `latent(1 | unit, d = ...)` and does not
fit that term.

`known_groups`, `Xcoef_fixed`, and `separation = "fixed"` are not in this
slice; those calls raise `ArgumentError`.

```@docs
sanity_multi
gllvmTMB_diagnose
check_gllvmTMB
screen_control
GLLVModels.ScreenControl
screen_gllvmtmb
GLLVModels.screen_gllvmTMB
GLLVModels.GllvmTMBScreen
screen_table
gllvmTMB_check_consistency
check_auto_residual
diagnose_kernel_separability
fit_diagnostic_table
predictive_check
confint_inspect
compare_fits_Sigma_table
compare_loadings
compare_fits_dep_vs_two_psi
compare_fits_indep_vs_two_psi
```

## Renamed in this release

Five functions in `src/diagnostics.jl` and `src/re_sd.jl` were renamed away
from names that shadowed an R function with **different semantics** — the R
function reads a different quantity or has a different call shape — freeing
those names for a future true R-mirror:

| Old name | New name | Why it moved |
| --- | --- | --- |
| `getREsd` | [`latent_score_sd`](@ref) (see [SE and profile machinery](se-profile-machinery.md)) | R's `getREsd(fit, block=)` reads auxiliary TMB random-effect blocks; Julia's reads latent factor-score conditional SDs — a different quantity. |
| `compare_Sigma_table` | [`compare_fits_Sigma_table`](@ref) | R's version compares a fit against a supplied ground-truth matrix; Julia's compares two fits. |
| `compare_dep_vs_two_psi` | [`compare_fits_dep_vs_two_psi`](@ref) | R's version internally refits a named "two-ψ" alternative; Julia's is a generic two-fit bridge. |
| `compare_indep_vs_two_psi` | [`compare_fits_indep_vs_two_psi`](@ref) | Same mismatch, the `indep` counterpart. |
| `diagnostic_table` | [`fit_diagnostic_table`](@ref) | R's version needs metadata already attached by a prior call; Julia's computes from the raw fit. |

Each old name still resolves, via a deprecated forwarding call that emits a
`Base.depwarn` and delegates to the new name — it is not otherwise
documented here. A sixth rename, `profile_targets` →
[`profile_curve_targets`](@ref), is covered on
[SE and profile machinery](se-profile-machinery.md).

See also: [Confidence intervals](confidence-intervals.md) ·
[Post-fit extractors](postfit-extractors.md) ·
[Working with a fit](working-with-a-fit.md).
