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

For a Gaussian model with separate unit and observation-record effects,
see the [wide and long simulation examples](gllvmtmb-parity.md#replicated-gaussian-diagnostics).
They show how to inspect marginal simulation ranks and keep the fitted
row keys in the Julia diagnostic table.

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

`gllvmTMB_check_consistency(fit; n_sim=100, seed=nothing)` simulates
measurements at a complete Gaussian fit with one unit latent tier,
no unique diagonal, and response-specific intercepts. For a long
formula, fit with `keep_data = true` to retain the training grid.
The native diagnostic evaluates the marginal score at the fitted
parameters for each draw and tests score centering with Hotelling's T².
`scores` contains one row per replicate. Use `format = :text` to
read the simulation count, p-value and parameter mean scores without
printing the score matrix. Julia flags the standardized score mean.
The joint p-value is unavailable on the native route.

On the checked Gaussian formulas and wide Poisson formula, the
explicit `rule = :gllvmtmb` reproduces the pinned R
simulation-unavailable error. Public `simulate` has its own implementation.
Use [the paired example](gllvmtmb-parity.md#paired-gaussian-consistency)
for the two data layouts and [`gllvmTMB_diagnose`](@ref) for convergence
and gradient checks.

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

`fit_diagnostic_table(fit; y = Y)` computes a Julia summary from the raw fit.
`predictive_check(fit, Y)` summarises simulations from the fitted family
against the observed data.

### Gaussian residual rows and Q–Q plots

Use `keep_data = true` when fitting a long Gaussian formula. A supported
wide Gaussian fit already has its fitting data.

```julia
report = residuals(fit; type = :randomized_quantile, seed = 412)
rows = diagnostic_table(report)
counts = diagnostic_table(report; table = :row_status)
qq = predictive_check(fit; type = :rq_qq, seed = 412)
health = check_gllvmTMB(fit; format = :table)
```

The report keeps the original long-row numbers. A missing response has
`status = "missing_response"`, a zero placeholder in `observed`, and missing
CDF and residual values. The same rows are available from the plot, which
draws the observed residuals by response. For one response or a uniform
probability scale, pass `response = "b"` or `scale = :uniform` to `residuals`.
The table retains the R output labels `trait` and `trait_id`. The continuous
Gaussian CDF has no random draw, so the seed is recorded in the rows.

The explicit fit-health table reports Julia convergence, gradient, Hessian,
largest fixed-effect standard error, and residual SD checks. Its rows use
Julia's fitted evidence. See [the paired example](gllvmtmb-parity.md#check-gaussian-residuals-by-response)
for the R calls and the scope of the comparison.

### Poisson residual rows and rootograms

Pass the fitted response matrix as `y`, with responses in rows. Use
`response_names` to carry the fitted column labels into the report and
`response` to select one or more labels. Both plots use fitted latent
scores by default. The rootogram accepts `condition_on_RE = false` to
simulate new scores and `max_count` to set where the last bin starts.
See the [paired Poisson example](gllvmtmb-parity.md#check-poisson-diagnostics)
for the residual, Q–Q and rootogram calls. These diagnostic tables cover
unit-weight log-link Poisson fits. The reported health check is the
Julia convergence verdict.

For a rank-one Poisson fit with adaptive Gauss–Hermite quadrature, the
same Q–Q call uses conditional rates at the fitted latent modes. Missing
responses occupy rows in the residual table and are excluded from the
plot. Julia and R use their own random streams, so compare their CDF
bounds or reference quantiles when checking agreement for a given seed.

For the same quadrature fit, the rootogram draws from the fitted rates
with `condition_on_RE = true` and redraws the latent scores with
`condition_on_RE = false`. Masked responses are excluded from both
observed and simulated bin totals.

`confint_inspect` reports per-term profile-likelihood diagnostics; it does
not wire in bootstrap CIs or render R's comparison plot.

### Count fits with latent predictors

For an ordinary Poisson or NB2 latent-predictor fit, use
`check_gllvmTMB(fit; format = :table)` to inspect the optimizer
flag, fitted convergence verdict, observed information and
boundary checks. The NB2 rows identify each response's fitted size.
The [paired diagnostics example](@ref nb2-latent-diagnostics)
uses the same model in wide and long data.

## Comparing two fits

`compare_fits_Sigma_table` and `compare_loadings` compare the implied
covariance/loadings of two fits using rotation- and sign-free invariants only
— `compare_loadings` compares `Λ1Λ1ᵀ` vs `Λ2Λ2ᵀ` (Frobenius norm) and
principal angles between column spaces, never a signed entrywise `Λ` diff.
R's own `compare_loadings(Lambda_a, Lambda_b)` takes two loading matrices and
reports the Procrustes rotation, the rotated `Lambda_a`, the Frobenius
distance after alignment and the per-factor correlations; the matrix method
`compare_loadings(Lambda_a, Lambda_b)` returns the same fields.

For a fitted Gaussian `phylo_latent(..., unique = true)` formula,
[`compare_indep_vs_two_psi`](@ref) refits diagonal response covariances.
[`compare_dep_vs_two_psi`](@ref) refits full response covariances when the
unit and cluster selectors name the same column. Each report includes
both covariance components, the relative disagreement and the refit.
Read the likelihood-ratio test alongside convergence and boundary flags.
The [paired two-Psi example](@ref paired-two-psi-comparisons) runs the
wide and long formulas.

Use `compare_fits_dep_vs_two_psi(fit, alt, n)` or
`compare_fits_indep_vs_two_psi(fit, alt, n)` to compare two existing
fits with the same number of responses. Pass the BIC sample size as `n`.

## Pre-fit screening

Use `screen_gllvmTMB(formula, data; family = Binomial())` before fitting.
It reports sparse and constant responses, duplicate or complement pairs,
the rank of the fixed design, and exact affine relations among responses.
See the [wide and long screening formulas](gllvmtmb-parity.md#formula-screen).
Use `screen_table` to read one diagnostic table from the result.

For matrix input, use a response × unit matrix, as in `fit_gllvm`. A gllvmTMB
wide data frame has one row per unit and one column per response.
On a matrix, `intercept = true` corresponds to `responses(...) ~ 1`,
with one intercept per response. On long `(y, trait)` vectors,
`intercept = true` corresponds to `y ~ 1`, with one shared intercept.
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
diagnostic_table
predictive_check
confint_inspect
compare_fits_Sigma_table
compare_loadings
compare_fits_dep_vs_two_psi
compare_fits_indep_vs_two_psi
compare_dep_vs_two_psi
compare_indep_vs_two_psi
```

## Renamed in this release

Five functions in `src/diagnostics.jl` and `src/re_sd.jl` were renamed away
from names that shadowed an R function with **different semantics** — the R
function reads a different quantity or has a different call shape — freeing
those names for a future true R-mirror:

| Old name | New name | Why it moved |
| --- | --- | --- |
| `getREsd(fit, y)` | [`latent_score_sd`](@ref) | Use the new name for conditional factor-score SDs. The one-argument [`getREsd`](@ref) reports the independent unit-by-response block on supported wide and retained long Gaussian fits. |
| `compare_Sigma_table(fit1, fit2)` | [`compare_fits_Sigma_table`](@ref) | Use the new name to compare two fits. Use `compare_Sigma_table(fit, truth)` for a fitted covariance and a supplied reference matrix. |
| `compare_dep_vs_two_psi(fit, alt, n)` | [`compare_fits_dep_vs_two_psi`](@ref) | The one-fit call refits the full-covariance alternative. |
| `compare_indep_vs_two_psi(fit, alt, n)` | [`compare_fits_indep_vs_two_psi`](@ref) | The one-fit call refits the diagonal alternative. |
| `diagnostic_table` | [`fit_diagnostic_table`](@ref) | For a raw fit, use the new name. For an attached Gaussian residual report or Q–Q plot, use `diagnostic_table(report)`. |

Each old fit signature still resolves through a deprecation warning and forwards to the new name. A sixth rename, `profile_targets` →
[`profile_curve_targets`](@ref), is covered on
[SE and profile machinery](se-profile-machinery.md).

See also: [Confidence intervals](confidence-intervals.md) ·
[Post-fit extractors](postfit-extractors.md) ·
[Working with a fit](working-with-a-fit.md).
