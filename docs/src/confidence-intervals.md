# Confidence intervals

GLLVModels.jl provides three interval constructions — **Wald**, **profile
likelihood**, and **parametric bootstrap** — for the Gaussian engine and the
admitted non-Gaussian CI rows. They quantify different approximations to
uncertainty; none by itself guarantees calibrated coverage for a particular fit
or data set.

## Non-Gaussian families — one entry point

Both formulas below fit the same Poisson model with a separate intercept
for each response and no latent variables. With `keep_data = true`,
`confint(fit)` uses the stored counts.

```julia
using GLLVModels
using Distributions: Poisson

wide = (unit = 1:12,
        a = [0, 2, 1, 3, 2, 1, 4, 0, 2, 3, 1, 2],
        b = [3, 1, 5, 2, 2, 4, 3, 4, 1, 5, 2, 3])
long = (unit = vcat(wide.unit, wide.unit),
        response = repeat(["a", "b"]; inner = length(wide.unit)),
        count = vcat(wide.a, wide.b))

wide_fit = gllvm(:(responses(a, b) ~ 1), wide;
                 unit = :unit, family = Poisson(), keep_data = true)
long_fit = gllvm(@formula(count ~ 1), long;
                 response = :response, unit = :unit, family = Poisson(),
                 K = 0, keep_data = true)

wald = confint(wide_fit; method = :wald, parm = "beta[1]")
profile = confint(long_fit; method = :profile, parm = "beta[1]")
boot = confint(long_fit; method = :bootstrap, parm = "beta[1]", n_boot = 40, seed = 17)
```

Here `beta[1]` is the log mean of response `a`. Julia defaults to Wald
intervals. R's `gllvmTMB` defaults to profile intervals. The bootstrap uses
40 refits for a quick example. Use more draws for a reported interval and
check `boot.n_converged`.

Matrix fits can take the fitted response matrix explicitly in
`confint(fit, Y)`. The result includes `term`, `estimate`, `lower`, `upper`,
and `method`.

If you fitted a `Y` with `missing` cells and the fit type takes a `mask` here, pass that
same `Y`. The `missing` cells are treated as unobserved, as in the fitter, and the
intervals are the same as with a completed `Y` and `mask = observed_mask(Y)`. The fit
types that do not take a `mask` are listed in [`confint`](@ref); for those, Wald and
profile intervals on a `Y` with `missing` cells are refused with an `ArgumentError`.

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
| Grouped NB2/NB1/Beta/Gamma | `beta[t]`, `Lambda[i,k]`, and group-level dispersion `r[g]` / `phi[g]` / `alpha[g]` |
| Two-part families | `betaz[t]` (occurrence / zero-inflation logits), `betac[t]` (value / count intercepts), `Lambda[i,k]`, and `sigma` / `alpha` / `r` |
| Ordinal (`OrdinalFit`, shared cutpoints) | `Lambda[i,k]`, `tau[c]` (cutpoints) |

Dispersion parameters are estimated on the log scale internally; their interval
**bounds are reported on the natural (positive) scale**.

`parm` subsets the terms: an exact name (`"beta[1]"`, `"r"`), a group (`"beta"`,
`"Lambda"`, `"betac"`, `"tau"`), or a vector of these.

## Wald intervals for Poisson quadrature

Fit the [wide or long quadrature model](postfit-extractors.md#poisson-quadrature-unit-scores)
and use either result as `fit`. Julia computes Wald intervals from the
saved counts, mask, and fitted quadrature objective. In R, restore the
standard errors first if the fit skipped them.

```julia
se = standard_errors(fit)
intervals = confint(fit; parm = "beta[1]", method = :wald, level = 0.90)
```

```r
fit <- standard_errors(fit)
intervals <- confint(fit, parm = "b_fix[1]", method = "wald", level = 0.90)
```

Julia returns a table of standard errors. R returns the fitted object
with its standard-error report attached. The first coefficient is the
first response's intercept on the log scale.

### Covariance of the fitted intercepts

After the standard-error step above in R, `vcov(fit)` gives the
fixed-effect covariance. On the Julia quadrature fit, it computes the
same block from the saved data. Use `corr = true` in Julia or
`corr = TRUE` in R to read the corresponding correlation matrix.

```julia
covariance = vcov(fit; format = :matrix, response_names = responses_in_order)
correlation = vcov(fit; corr = true)
```

```r
covariance <- vcov(fit)
correlation <- vcov(fit, corr = TRUE)
```

The Julia labels follow the fitted response order. Use `parm = nothing`
to request the full Julia working-scale covariance, including loadings.

### Profile intervals from the saved fit

Julia defaults to Wald. R defaults to profile and can compute these
bounds even if the fit skipped standard errors. Request profile
explicitly in Julia. Both calls below use the fitted quadrature model.

```julia
profile = confint(fit; parm = "beta[1]", method = :profile, level = 0.90)
```

```r
profile <- confint(fit, parm = "b_fix[1]", method = "profile", level = 0.90)
```

The engines can report slightly different endpoints. On the checked
fits, the profile based on independent integration brackets the same
coefficient, with minor differences from both packages' reported
bounds. Supply the original response matrix for a bootstrap interval
in Julia.

## Wald reports for the R Julia engine

Use the [paired confidence-interval example](gllvmtmb-parity.md#bridge-wald-intervals)
to reproduce the Wald report from `gllvmTMB(..., engine = "julia")`.
For a complete Gaussian fit, `confint(fit; rule = :gllvmtmb_julia)`
reports the observation residual SD and loadings. Use `keep_data = true`
when fitting the long formula so the report can use its fitted responses
and design. For an ordinary
unweighted Poisson Laplace fit without offsets or predictor-informed
scores, use `confint(fit, Y; rule = :gllvmtmb_julia)`. Pass the
fitted mask if some measurements were unobserved.

The report is a matrix with `rownames`, `colnames`, `ci_method`,
`ci_status`, and `ci_note` properties. The `parm` selector accepts
exact names or one-based positions and preserves order and repeats.
Ordinary Julia calls still return the native intervals and selectors.
A Julia fit on either route has no stored bridge interval payload.

## The three methods

### Wald — `method = :wald`

The Hessian of the negative Laplace log-likelihood is formed by **central finite
differences** at the MLE (the Laplace inner mode-finder is not forward-AD-
friendly, matching how the fitters themselves are optimised), then inverted for
the asymptotic covariance; `lower/upper = θ̂ ± z·SE`. Returns an extra
`pd_hessian::Bool` flagging whether the FULL joint observed information was
positive definite. Cheapest method; assumes approximate normality on the
working scale.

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
whole covariance matrix. Note this boundary conditioning applies to the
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
profile canary needs tighter or cheaper refits.

Use [`tmbprofile_wrapper`](@ref) with keywords for the R-style
Gaussian profile of a fixed coefficient, residual log-SD, or linear
contrast. It interpolates the crossings from the scan and accepts
a working-scale range and likelihood budget. See the
[Profile a Gaussian coefficient by name or contrast](@ref).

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

and derived-quantity CIs (Σ_y entries, communality, correlation, phylogenetic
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

For centered Gaussian responses, start with the [paired wide and long
formula examples](gllvmtmb-parity.md#paired-confirmatory-loading-profile).
Fit with `gllvm(...; lambda_constraint = (unit = M,))` and call
`loading_profile(fit)` on the fitted object. This formula method uses
`grid_extent` as the full width in fitted standard errors, matching the
checked R examples. The matrix method below keeps its half-width
convention and takes the response matrix through `y`.

Use [the paired loading interval example](gllvmtmb-parity.md#paired-confirmatory-loading-intervals)
for `loading_ci(fit)` or `loading_ci(fit; method = :profile)`.
Use `gllvm(...; se = false)` on this formula route to omit Wald loading
uncertainty. The profile table then uses the fallback grid.

`fit_gaussian_gllvm(y; K, lambda_constraint = M)` fits a **confirmatory**
ordinary Gaussian model: `M` is a `p × K` matrix of raw `Λ` values (`NaN` =
free, numeric = pinned at that value), mirroring R gllvmTMB's
`lambda_constraint = list(unit = M)`. `loading_profile(fit; y, ...)` then
profiles a grid over each **free** entry of such a fit, refitting with that
one entry additionally pinned at each grid value — the confirmatory mirror of
R's `loading_profile()`. It requires a confirmatory fit and refuses an
ordinary (unpinned) one; see `loading_profile_exploratory` for the existing
penalty-based profile CI on an unpinned fit's raw loadings.
The released positional call `loading_profile(fit, trait, axis; y)`
forwards with a warning. Use
`loading_profile_exploratory(fit, trait, axis; y)` for that result.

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
