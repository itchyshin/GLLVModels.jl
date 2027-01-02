# Confidence intervals

GLLVModels.jl provides three interval constructions — **Wald**, **profile
likelihood**, and **parametric bootstrap** — for the Gaussian engine and the
admitted non-Gaussian CI rows. They quantify different approximations to
uncertainty; none by itself guarantees calibrated coverage for a particular fit
or data set.

## Interval availability summary

The table below summarises current method availability across the Gaussian
engine and selected non-Gaussian routes. Availability means a route is
implemented and callable; none of the methods guarantees calibrated coverage
for a specific fit or data set.

| Family or route | Wald (`:wald`) | Profile (`:profile`) | Bootstrap (`:bootstrap`) | Key notes and limits |
|---|---|---|---|---|
| Gaussian (`GllvmFit`, packed parameters) | Available (`confint`, observed info) | Available (`confint` or `profile_ci`) | Available (`confint` or `bootstrap_ci`) | Applies to unpenalised, unpinned fits; `lambda_constraint` pins allow `:wald` only (free loadings via `loading_profile`); non-PD Hessian returns all `NaN`. |
| Gaussian (`GllvmFit`, derived targets) | Available (`communality`, `icc`, `rho`, `proportion`, `phylo_signal`) | `phylo_signal` only; others withdrawn (refused) | Available (`bootstrap_ci_derived`) | Matches `confint` derived `parm` rules; `calibrated_confset` is experimental and opt-in. |
| Gaussian per-response (`GaussianPerVarFit`) | Unavailable | Unavailable | Unavailable | Not in the `confint` dispatch; no public interval method. |
| Standard non-Gaussian (Poisson, Binomial, NB2/NB1, Gamma, Beta, Exponential, Ordinal) | Available (`confint(fit, Y)`) | Available (`confint(fit, Y)`) | Available (`confint(fit, Y)`) | Uses the Laplace marginal likelihood; Wald refuses unconverged fits (`ArgumentError`); grouped NB2/NB1/Beta/Gamma condition out boundary dispersions. |
| Tweedie (`TweedieFit`, `TweedieGroupedFit`, `TweediePerTraitPowerFit`) | Partial (power `p` held fixed) | Partial (power `p` held fixed) | Available (re-estimates `p` unless fixed) | No interval for power `p`; Wald and profile intervals can be narrower than `gllvmTMB` when `p` is estimated. |
| Student-t (`StudentTFit`) | Available (pinned `nu`; `nu` excluded when estimated) | Available for pinned `nu`; unavailable when `nu` estimated | Available for pinned `nu`; unavailable when `nu` estimated | Estimated `nu` has no reported interval; `nu > 1e6` (`nu_boundary`) is conditioned out of the Wald Hessian. |
| Restricted routes (`CensoredPoissonFit`, `QuadraticFit`, `RowEffectFit`, `X_lv` effects) | Available (`CensoredPoissonFit` requires `LogLink`) | Available | Unavailable for `CensoredPoissonFit`, `QuadraticFit`, `RowEffectFit`; diagnostic for admitted `X_lv` fits | `confint_lv_effects` admits ordinary Gaussian, Poisson, Binomial, NB2, Gamma, Beta, and shared-cutpoint Ordinal fits; its bootstrap refuses `offset`. |

## Experimental calibrated confidence sets

Use [`calibrated_confset`](@ref) for a complete Gaussian response matrix `Y`
with rows for units and columns for traits. Supply a fixed-effect design `X`
with the same unit order, a known unit kernel `K`, known observation
variances `noise`, and the two model ranks. This method is opt-in.

For example, if the first trait is body mass and your analysis supplies ranks
`(2, 1)`, request its repeatability at unit kernel diagonal:

```julia
cs = calibrated_confset(Y, X, K, noise, 1;
                        ranks = (2, 1), target = :repeatability,
                        grid = range(0.0, 1.0; length = 41), seed = 1)
cs.status
cs.components
```

At each candidate, the method simulates from the constrained fit and calibrates
the likelihood-ratio cutoff using the simulated refits. The result reports the
retained grid components and candidate-level diagnostics. Repeatability is
undefined when total variance is zero, and positive known noise makes one
infeasible. Related targets include structured variance, communality, and
correlation. Coverage after rank selection and coverage between grid points
require separate validation.

## Non-Gaussian families — one entry point

For a fitted non-Gaussian model, all three methods are reached through a single
R-style call:

```julia
using GLLVModels, Distributions

fit = fit_gllvm(Y; family = Poisson(), K = 2)

# Julia defaults to Wald; R `gllvmTMB` defaults to profile (see gllvmtmb-parity.md).
confint(fit, Y; method = :wald)                          # observed-information Wald
confint(fit, Y; method = :profile,  parm = "beta[1]")    # profile-likelihood (LRT)
confint(fit, Y; method = :bootstrap, n_boot = 500)       # parametric bootstrap
```

`Y` is the same response matrix you fitted — it is needed to reconstruct the
marginal likelihood. The call returns a `NamedTuple` with `term`, `estimate`,
`lower`, `upper`, and `method` (plus method-specific extras below).

If you fitted a `Y` with `missing` cells and the fit type takes a `mask` here, pass that
same `Y`. The `missing` cells are treated as unobserved, as in the fitter, and the
intervals are the same as with a completed `Y` and `mask = observed_mask(Y)`. Six
fit types take no `mask` here but do read the `missing` cells of `Y` in the same way:
`TweedieFit`, `BetaBinomialFit`, `OrderedBetaFit`, `RowEffectFit`, `GllvmCovFit` and
`OrdinalPerTraitCovFit`. If you gave their fitter a `mask`, put `missing` in the cells it left
out and pass that `Y`. The bootstrap refits leave the same cells out. For these six, `confint`
and `vcov` refuse a `Y` that does not reproduce the fit's log-likelihood, for example a complete
`Y` with a fit made with `mask`. When `Y` is complete and the response is continuous you get a
warning instead, because a `Y` that was rounded after the fit also differs a little.
The other fit types without a `mask` are listed in [`confint`](@ref).

A fit made with an `offset` (the known additive term in `η = β + offset + Λz`, such
as log-exposure or effort) is inferred on that offset: pass the same one,
`confint(fit, Y; offset = O)`, as you pass `N` and `mask`. The Wald Hessian, the
profile refits and the bootstrap all use it. A fit object does not store the
offset, so `confint` checks that the objective it rebuilds reproduces the fit's own
log-likelihood and refuses (with an `ArgumentError`) when it does not, for example
when the offset is left out, instead of returning the intervals of an offset-free
model. The check compares like with like, so offset-free fits from the variational
fitters (`fit_*_gllvm_va`) and `hessian = :fisher` fits of the delta-gamma,
truncated NB2 and ZIP (without covariates) families are not refused. It cannot see a wrong offset at cells that
do not enter the likelihood (masked cells; the `y = 0` cells of hurdle and
separate-predictor delta fits, where the offset sits on the positive part only), and
the bootstrap draws do use the offset there. AGHQ Poisson and binomial fits keep
their offset and need no keyword. The same keyword is accepted by `vcov`,
`coef_table` and `confint_lv_effects` (Wald and profile; the bootstrap of
`confint_lv_effects` refuses an offset but still checks the fit, so an offset fit is
not bootstrapped as if it had none). See [`confint`](@ref) for the fit types that
take an offset.

The generic entry point currently accepts the fitted types in its `_CIFit`
dispatch: ordinary family fits (including Poisson, Binomial, NB/NB1, GP1,
Beta, Gamma, Exponential, Tweedie, Beta-Binomial, row-random, lognormal,
truncated-count, and Student-t routes); two-part fits; grouped-dispersion and
grouped-dispersion-covariate fits; `OrdinalFit`, per-trait ordinal fits,
`MultinomialFit`, `GllvmCovFit`, `ZIPCovFit`, `ZINBCovFit`, `OrderedBetaFit`,
`QuadraticFit`, and `RowEffectFit`. Availability of a meaningful endpoint still
depends on the selected fit, term, convergence, and curvature diagnostics.
`ZIPCovFit` / `ZINBCovFit` need the design via `X`
(`confint(fit, Y; method=…, X=X)`); term names add free dual slopes
`gammaz[k]` / `gammac[k]` (`ZINBCovFit` also reports shared scalar `r` on the
log scale). `GaussianPerVarFit` is not in this dispatch and currently has no
public CI method.

### Term names

| Family group | Names |
|--------------|-------|
| GLM families | `beta[t]`, `Lambda[i,k]`, and a dispersion `r` / `phi` / `alpha` |
| Grouped NB2/NB1/Beta/Gamma/Tweedie | `beta[t]`, `Lambda[i,k]`, and group-level dispersion `r[g]` / `phi[g]` / `alpha[g]` |
| Two-part families | `betaz[t]` (occurrence / zero-inflation logits), `betac[t]` (value / count intercepts), `Lambda[i,k]`, and `sigma` / `alpha` / `r` |
| Ordinal (`OrdinalFit`, shared cutpoints) | `Lambda[i,k]`, `tau[c]` (cutpoints) |
| Ordinal (`OrdinalPerTraitFit` / `OrdinalPerTraitCovFit`, per-trait cutpoints) | `beta[t]`, `Lambda[i,k]`, `tau[t,c]` for `c ≥ 2` (`tau[t,1] = 0` fixed); with covariates also `gamma[k]` |

Dispersion parameters are estimated on the log scale internally; their interval
**bounds are reported on the natural (positive) scale**.

`parm` subsets the terms: an exact name (`"beta[1]"`, `"r"`), a group (`"beta"`,
`"Lambda"`, `"betac"`, `"tau"`), or a vector of these.

## The three methods

### Wald — `method = :wald`

The Hessian of the negative Laplace log-likelihood is formed by **central finite
differences** at the MLE (the Laplace inner mode-finder is not forward-AD-
friendly, matching how the fitters themselves are optimised), then inverted for
the asymptotic covariance; `lower/upper = θ̂ ± z·SE`. Returns an extra
`pd_hessian::Bool` flagging whether the FULL joint observed information was
positive definite. Cheapest method; assumes approximate normality on the
working scale. For the model parameters, `confint(fit, Y; method = :wald)` and
`vcov(fit, Y)` throw an `ArgumentError` when `fit.converged` is `false`. The exception is a
Student-t fit with an estimated `ν` above 1e6 (`fit.nu_boundary` is `true`). That limit
always sets `converged = false`, and the Wald route conditions such a `ν` out. The flag then
does not show whether the optimiser also failed for another reason. A second exception is a
zero-inflated NB2, hurdle NB2 or row-effect fit whose only fault is a flagged NB2 size
(`fit.size_flagged`): only `r` loses its standard error (see below).

**Per-parameter degradation at a boundary (T14 F1, 2026-09-02).** If the fit flags a
grouped NB2/NB1/Beta/Gamma dispersion parameter at its `dispersion_boundary` (the
Poisson / near-Bernoulli / near-deterministic limit) — whether or not the joint
Hessian happens to pass a Cholesky — or the joint Hessian is not PD for any other
numerically flat direction, `pd_hessian` is `false`,
but the CI no longer NaNs *every* parameter. The known-boundary parameters
(plus any further direction needed for the remaining sub-Hessian to pass a
positive-definiteness check) are conditioned out; the rest of the parameters
(β, γ, Λ, and any non-boundary dispersion) get finite bounds from that reduced
Hessian's inverse. The extra `boundary_terms::Vector{String}` names exactly
which terms were conditioned out (empty when `pd_hessian == true`). This
mirrors R's `sdreport()`, which NaNs only the degenerate block rather than the
whole covariance matrix. The same holds for an NB2 size `r` that the data cannot
estimate, which these fits also report as `converged = false`: the zero-inflated and
hurdle NB2 fits, and the constrained, species-covariate, fourth-corner and row-effect
fits. For the zero-inflated, hurdle and row-effect fits, the Wald call is still made when
that flagged size is the only fault of the fit; otherwise it is refused, as for any
unconverged fit. At another limit that sets `fit.converged = false` (NB2 `r`, Beta `phi` or
Gamma `alpha` below 1e-6, NB1 `phi` above 1e6) it is refused too. `confint_constrained`,
`confint_speciescov` and `confint_fourthcorner` do not check `converged`: they always make
the call, and only leave a flagged size without a standard error. Note this boundary conditioning applies to the
family/grouped-dispersion route (`confint(fit::_CIFit, Y; ...)`,
`src/confint_family.jl`). The Gaussian path (`confint(fit::GllvmFit; ...)`,
`src/confint.jl`) does not condition out boundary terms. It reports every
bound as NaN, with `pd_hessian = false`, only when the Hessian cannot be
computed, is non-finite, or fails a Cholesky factorisation (so an indefinite
Hessian is all-NaN). If the Hessian is positive definite but a diagonal entry
of its inverse is non-finite or non-positive, only that entry's bounds are NaN
and `pd_hessian = false`; the other parameters are still reported.

### Profile likelihood — `method = :profile`

Uses a likelihood-ratio construction: the deviance `D(c) = 2(ℓ̂ − ℓ_p(c))` is
compared with a χ²₁ cutoff, and the reported interval is
`{c : D(c) ≤ qchisq(level, 1)}`. Each side is located by
**bracket-then-bisection**, re-optimising the other parameters at every
candidate. This can represent asymmetry that a local Wald approximation misses,
but it remains conditional on successful constrained refits and the usual
likelihood-ratio approximation; it is not an exact or coverage-guaranteed
interval. Returns a per-term `status` (`:profile` / `:partial` / `:failed`).
Use `profile_iterations`, `profile_g_tol`, `profile_max_expand`, and
`profile_max_bisect` to tune the constrained-refit and bracketing budget when a
profile canary needs tighter or cheaper refits. On a Gaussian `GllvmFit` the
constrained refits also continue from a stop that still has log-likelihood to
gain, so loading intervals do not depend on the units of `y`.

### Parametric bootstrap — `method = :bootstrap`

Simulates `n_boot` datasets from the fitted model, refits each, and takes
percentile bounds. It can be useful where a local quadratic approximation is
unpersuasive, but it is not a gold standard or a coverage guarantee: results
also depend on the fitted model, the number of replicates, and successful
refits.

```julia
confint(fit, Y; method = :bootstrap, n_boot = 1000, parallel = true)
```

Set `parallel = true` to run replicates over `Threads.@threads`. **Each
replicate seeds its own RNG (`seed + b`)**, so the result is independent of
thread scheduling — multi-core and single-core give identical bounds. Returns an
extra `n_converged::Int` (replicates whose refit failed or changed dimension are
dropped). Inspect it before interpreting the percentile bounds. Start Julia
with `julia -t auto` to use multiple threads.

### Tweedie: Wald and profile intervals hold the power fixed

The Tweedie fitters estimate the power `p` unless you fix it, but the Hessian and
the profile treat it as known. The interval terms are `beta`, `Lambda` and `phi`;
there is no interval for the power. This is so for `fit_tweedie_gllvm` and for every
form of `fit_tweedie_gllvm_grouped`.

gllvmTMB estimates one `phi` and one power per trait. Its model with trait intercepts and
`latent(0 + trait | site, d = K, unique = FALSE)` is
`fit_tweedie_gllvm_grouped(Y; K, power_group = :species)` here. For that pair the estimates
and the log-likelihood agree, but the Wald intervals are narrower than gllvmTMB's, which
includes the power in its standard errors. (Without `unique = FALSE`, gllvmTMB adds a
variance per trait, so that is another model.)

For that pair `phi` is affected most. In small simulated data sets (60 or 150 sites)
the standard error of `log(phi)` was between 0 and 59 % smaller than in
gllvmTMB, with large differences between data sets; those of the intercepts and the
loadings were mostly within 3 %, and at most about 20 % smaller. Taking the power out of
gllvmTMB's own information matrix gave the Julia values. How often the narrower
intervals miss the true value has not been studied.

`fit_tweedie_gllvm` and the default `fit_tweedie_gllvm_grouped` share one estimated power
across traits. That is a different model, so do not compare its estimates or its interval
widths with a gllvmTMB fit that has one power per trait: its intervals can be narrower or
wider. See
[Tweedie power contracts](tweedie-power.md).

`method = :bootstrap` estimates the power again in every replicate (unless you fixed
it in the fit), so its intervals do include that uncertainty.

## Gaussian engine

The Gaussian fit keeps its own dedicated functions (it has the richest parameter
structure — `σ_eps`, between/within tiers, phylogenetic blocks):

```julia
fit = fit_gaussian_gllvm(y; K = 2)
confint(fit; y = y)                       # Wald (observed information)
profile_ci(fit, "sigma_eps"; y = y)       # profile likelihood
bootstrap_ci(fit; y = y, n_boot = 500)    # parametric bootstrap
```

All three report the SD terms (`sigma_eps`, `sigma_B[t]`, `sigma_W[t]`) on the raw
positive scale, so the same term name means the same quantity across methods; the
signed `sigma_phy[t]`, `beta` and `Lambda_*` terms are reported as they are.
`bootstrap_ci` leaves out refits that errored or did not converge when it takes the
percentiles, and returns `n_used` and `n_dropped` (it warns when more than half of
the refits are dropped).

The dropped refits are not removed from the output: `replicates` keeps one row per
refit and `converged` flags each row, so filter on `converged` before using
`replicates` directly. On the plain Gaussian path, refits that did not converge keep
finite rows and refits that errored get `NaN` rows. For fits with an AGHQ integration
record (for example Gaussian fits with missing responses), non-converged refits also
get `NaN` rows, so `NaN` there does not mean the refit errored. Only the percentile bounds, `n_used` and `n_dropped` apply
the exclusion.

and derived-quantity CIs (`Σ_y` entries, communality, correlation, phylogenetic
signal H²) via [`confint_derived`-family helpers](covariance-correlation.md).

### One call for the Gaussian fit: `method` and derived `parm`

`confint(fit, y; method, parm)` reaches the same three methods, and the derived
quantities, without choosing among the helper functions:

```julia
confint(fit, y; parm = "sigma_eps", method = :profile)        # profile_ci for each term
confint(fit, y; parm = "Lambda", method = :bootstrap, n_boot = 500)
confint(fit, y; parm = "communality")                         # transformed Wald, every trait
confint(fit, y; parm = "rho[1,2]", method = :bootstrap, n_boot = 500)
confint(fit, y; parm = "icc[2]", method = :wald)
confint(fit, y; parm = "phylo_signal[1]", method = :profile)
```

A call either runs the method it names or throws an `ArgumentError` that lists
the methods available for that fit and `parm`; it never hands back a Wald
interval for a profile or bootstrap request, and a keyword the route does not use
is refused by name. The default is still `method = :wald`.

| `parm` | quantity | `:wald` | `:profile` | `:bootstrap` |
|--------|----------|---------|------------|--------------|
| `"communality[t]"` | `communality(fit; denominator = :site)[t]` | `communality_wald_ci` (logit) | withdrawn (refused) | `bootstrap_ci_derived` |
| `"icc[t]"`, `"repeatability[t]"` | `extract_ICC_site(fit)[t]` | `icc_wald_ci` (logit) | withdrawn (refused) | `bootstrap_ci_derived` |
| `"rho[i,j]"`, `"correlation[i,j]"` | `correlation(fit)[i,j]` | `correlation_wald_ci` (Fisher-z) | withdrawn (refused) | `bootstrap_ci_derived` |
| `"proportion:<component>[t]"` | `proportions(fit; component)[t]` | `icc_wald_ci` (logit) | withdrawn (refused) | `bootstrap_ci_derived` |
| `"phylo_signal[t]"` | `phylo_signal(fit)[t]` | `phylo_signal_wald_ci` (logit) | `profile_ci_phylo_signal` | `bootstrap_ci_derived` |
| any term name (`"sigma_eps"`, `"Lambda"`, ...) | the packed parameter | observed information | `profile_ci` | `bootstrap_ci` |

`"icc[t]"` and `"repeatability[t]"` are refused with an `ArgumentError` on a fit with
`has_diag = true` and `K_W = 0`: that fit has no separate within-unit tier, the split of
the variance between the unit and within-unit tiers is not identified, and
`extract_ICC_site` returns `NaN`.

The derived intervals are the direct functions' own, value for value. The component of a `proportion` is
one of `shared`, `unique_B`, `unique_W`, `unique_Wd`, `residual`. gllvmTMB's tier
spellings (`communality:unit:t`, `rho:unit:i,j`, `proportion:shared_unit:t`) are
refused with an error: they name gllvmTMB's aligned estimands
(`extract_communality`, `extract_correlations`, `extract_proportions`), which
differ from `communality(fit; denominator = :site)`, `correlation(fit)` and `proportions(fit)`. The bootstrap
runs one set of refits per requested quantity, as gllvmTMB does, so ask for the
traits you need. gllvmTMB withdrew its profile interval for icc, communality,
rho and proportion; `confint(...; method = :profile)` refuses those `parm`
values with an `ArgumentError`, as in gllvmTMB (the penalty-based
`profile_ci_derived` function remains available as an exploratory
internal call, but not through `confint`). A fit made with `lambda_constraint`
pins takes `method = :wald` only, and its Wald intervals use the covariance of
the free parameters, as gllvmTMB's `cov.fixed` does: a pinned loading has
`se = 0` and `lower = upper = estimate`. If that information is not positive
definite, every SE and bound is `NaN`, the pinned loadings' included, as in
gllvmTMB's `loading_ci()`. See [`confint`](@ref) for the keywords.

### Confirmatory fits and `loading_profile` (D3 Stage 1)

`fit_gaussian_gllvm(y; K, lambda_constraint = M)` fits a **confirmatory**
ordinary Gaussian model: `M` is a `p × K` matrix of raw `Λ` values (`NaN` =
free, numeric = pinned at that value), mirroring R gllvmTMB's
`lambda_constraint = list(unit = M)`. `loading_profile(fit; y, ...)` then
profiles a grid over each **free** entry of such a fit, refitting with that
one entry additionally pinned at each grid value — the confirmatory mirror of
R's `loading_profile()`. It requires a confirmatory fit and refuses an
ordinary (unpinned) one; see `loading_profile_exploratory` for the existing
penalty-based profile CI on an unpinned fit's raw loadings.

```julia
fit = fit_gaussian_gllvm(y; K = 2, lambda_constraint = M)   # M: p × K, NaN = free
loading_profile(fit; y = y, n_grid = 11)
```

[`confirmatory_lambda`](@ref) builds that matrix from a group hypothesis
(`loads_on` names the axes each group may load on; other axes are `0`, and
free cells are `NaN`). The default applies no `+1` anchor. `anchors = nothing`
auto-picks a lower-triangle `+1` the way gllvmTMB's `anchors = NULL` does.
[`suggest_lambda_constraint`](@ref) and
[`suggest_lambda_constraints`](@ref) build the identification scaffolds
`:lower_triangular`, `:pin_top_one`, and `:none`. On a Gaussian
[`GllvmFit`](@ref) and on a repeated-measures [`TwoLevelFit`](@ref), the
same functions also build `:varimax_threshold`, `:wald_retention`, and
`:profile_retention`. Pass `y` for the Wald and profile conventions, and
`individual` as well for a two-level fit. `level = :unit_obs` reads the
within-unit loadings. Standardisation uses
`sqrt(diag(Σ_total))` at that level, with the unique diagonal included when
the tier has one, and without the Gaussian observation residual. A
within-unit matrix is fitted with
`fit_twolevel_gaussian(...; lambda_constraint_W = M)`. On a fitted model,
[`suggest_lambda_constraints`](@ref) defaults to
`("varimax_threshold", "wald_retention")`, matching gllvmTMB 0.9.1. Pass `y`
for a Gaussian fit and `y` plus `individual` for a two-level fit. Trait names
and `d` alone still default to the three scaffolds.

```julia
M = confirmatory_lambda(species, group, 2; loads_on = (A = 1, B = 2))
fit = fit_gaussian_gllvm(y; K = 2, lambda_constraint = M)
scaffold = suggest_lambda_constraint(fit; convention = :lower_triangular)
```

**Current scope.** Confirmatory loading profiles are available for the ordinary Gaussian latent-variable model only: no phylogenetic or diagonal terms and no fixed-effect covariates `X`. `lambda_constraint` cannot yet be combined with `aghq`, `mask`, `offset`, or predictor-informed latent scores; such fits are refused with an error. The profile grid spacing follows a Wald-standard-error heuristic rather than R's exact spacing rule, and no cross-package numeric comparison against R's `loading_profile()` output has been published yet.

## Predictor-informed latent-score effects

For fits with `X_lv`, `confint_lv_effects(fit, Y, X_lv)` targets the induced,
rotation-stable trait-effect matrix `B_lv = Lambda * alpha_lv'`. Wald,
profile-likelihood, and bootstrap intervals are native Julia uncertainty
routes for admitted ordinary `X_lv` fits; bootstrap remains a cost-bounded
diagnostic complement rather than the default engine.
The admitted ordinary set currently covers Gaussian, Poisson, Binomial, NB2,
Gamma, Beta, and shared-cutpoint Ordinal fits. Per-trait ordinal bridge
intervals, source-specific structural `X_lv`, mixed-family `X_lv`, and
response-mask `X_lv` intervals remain separate gates.

```julia
ci_all = confint_lv_effects(fit, Y, X_lv; method = :profile)
ci_some = confint_lv_effects(fit, Y, X_lv; method = :profile,
                             profile_indices = [2, 4])
```

`profile_indices` selects entries of `vec(B_lv)` in column-major order, matching
returned names such as `B_lv[2,1]` and `B_lv[4,1]`. It is intentionally only
accepted with `method = :profile`; Wald/bootstrap calls return their full
supported surface.

See also: [Response families](response-families.md) · [Working with a fit](working-with-a-fit.md) · [Reference](api.md).
