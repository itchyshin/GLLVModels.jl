# One Julia workflow

Use `GLLVModels.gllvm` for user-facing fitting and the regular `GLLVModels`
namespace for the fitted workflow. The pinned R package keeps `gllvmTMB()` and
its existing API. This inventory uses R commit
`217a2e6b3408e050da44018af4387ef4a8a3dc96`, Julia baseline
`0425eade529ba63ace3b0c84670b230961e5eddf`, and the Julia prototype at
`f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.

| Surface | Pinned R | Julia baseline and prototype | Public contract to check |
| --- | --- | --- | --- |
| Wide model | `gllvmTMB(traits(...) ~ ..., data = data, unit = "unit")`, Gaussian by default | Native wide `gllvm(@formula(...), Y, data)`, shared residual by default. Unreleased prototype reads a wide table from a quoted formula | Add `gllvm(::Expr, table)`; the two native formula forms and their defaults stay callable |
| Latent term | `d = 1`, `unique = TRUE` for this term | Native rank through `K` or a structured term. Prototype uses `unique = true` and fixes observation residual SD for one row per unit | Teach explicit `d` and `unique`; match covariance and likelihood across engines |
| Group and response names | `unit` explicit or inferred from `site`; long label selector `trait`; wide helper `traits(...)` | Native long selectors `species` and `site`; quoted prototype accepts `unit` and `traits(...)` | The candidates teach `responses(...)` and the explicit long selectors `response` and `unit`. Keep the legacy spellings and defaults. Compare fits by response labels |
| Fixed-effect intervals | `b_fix[i]`, profile by default here, two-column matrix | Native `beta[i]`, Wald by default, named result with interval vectors. Prototype accepted R labels and returned a named matrix | Support `b_fix[i]` on the new fit. Julia defaults to Wald and its standard result; explicit `method = :profile, format = :matrix` matches the checked R call |
| Retained data | Fit retains response rows and design | Plain Gaussian fit may require original `y` and `X`; quoted prototype retains both | The quoted shared-residual fit retains the response and mean design and rejects replacements in interval calls |
| Variance shares | Three named columns when the observation residual is fixed by convention; two with a shared residual | Native `VP` stays qualified and reports the identifiable combined diagonal on its diagonal fit. Prototype reports the R columns | Preserve native behavior. The quoted fit exposes the named columns in the regular namespace |
| Unit covariance | Named `Sigma` and `R` matrices, or unique vector `s`; absent `unit_obs` returns `NULL` | Native extractor has fit-specific tier semantics and symbol selectors; prototype has named arrays and string selectors | Preserve native output. On the new fit accept symbols and R spellings, return named arrays, and use `nothing` for an absent tier |
| Matrix and specialised fitting | Across registered classes and family choices | `fit_gllvm` and specialised fitters cover inputs and controls still missing in `gllvm`; `gllvm(Y)` currently refuses a matrix-first call | Document `gllvm` as the user-facing formula fitter. Keep a legacy entry point callable while its replacement lacks coverage |
| Prediction, simulation, diagnostics, plots, rank and design | See registered methods and exports in `ledger.csv` | Support and returns vary by fit class | Verify each open row and each exercised fit class before deprecating a public path. Keep #2110 under D-394 |

The `GLLVModels.R` prototype never shipped in a tagged version. Its evidence
can move to the public methods without a second live tutorial. Earlier
test results remain available in the check log. The scope of each fitted
verification belongs in `verified-cases.csv`.

## Published calls to migrate

The released baseline `v0.3.0` is
`dc132ec95c90a1172dda90e2f7ba25c885698898`. Qualify a migration by the
old signature and behavior. A change to an existing model or a default
belongs on the open list until it has an explicit option and a test.

| Current Julia call | Replacement or difference to verify | Status |
| --- | --- | --- |
| `fit_gaussian_gllvm(Y; K)` for complete, centred data | `gllvm(@formula(y ~ 0), Y, NamedTuple(); K)` calls the same zero-mean fitter | Verified reader examples and the unrestricted wide and long table fits. |
| `fit_gaussian_gllvm(Y; X, K)` with response intercepts and a shared site slope | `gllvm(@formula(y ~ 1 + x), Y, (; x); K)` builds the same design. | Checked explicit BFGS, a fixed coefficient, a known offset, and a one-iteration cap. Keep the direct fitter for arbitrary `X`. |
| `fit_gllvm(Y; family = Poisson(), K)` for a plain intercept-only fit | `gllvm(@formula(y ~ 1), Y, NamedTuple(); family = Poisson(), K)` | Verified the same fitted likelihood, coefficients, covariance, predictions and latent modes on ordinary, weighted and masked rank-one fits. The matrix call stays available. Test other signatures before applying a forwarding deprecation. |
| `fit_gllvm(Y; family = NegativeBinomial(), K)` | Use `gllvm(@formula(y ~ 1), Y, NamedTuple(); family = NegativeBinomial(), K, disp_group = nothing)` for shared dispersion. The formula default gives per-response dispersion. | Checked complete and masked rank-one fits with an offset. The direct and explicit shared formula calls use the same shared-dispersion fitter. Retained table fits have separate compatibility checks. |
| `fit_gaussian_pervar_gllvm(Y; K)` | Its default is a free per-response diagonal and an intercept-only EM fit for complete data. Quoted `unique = true` fixes observation residual SD. Formula `pervar = true` supplies a design and uses L-BFGS. | The 55-check migration receipt verifies the same estimated-mean model through each algorithm. Keep the matrix EM route for callers that require it. |
| Specialised fitters for structure, integration and rank | Reuse each backend through `gllvm` once the corresponding formula and options express the same model. Matrix-first `gllvm(Y; family, K)` currently has a tested refusal (#1567), so any future matrix form needs an explicit admission rule. | Open |
| Unpublished `GLLVModels.R` examples | Public Gaussian formula and regular post-fit calls. Explicit profile and matrix settings match the prototype result. | Retired in the current candidate. Recipes and historical test receipts remain in the ledger. |

## Released forwarding calls

The v0.3.0 source contains seven `Base.depwarn` forwarders and a separate
warning for the Gaussian `scalar(...)` term. The signatures matter when
a generic now has more than one meaning.

| Released call | Replacement and check |
| --- | --- |
| `getREsd(fit, y)` | `latent_score_sd(fit, y)`. The one-argument `getREsd` method has its own SD estimand. The forwarding check is in `test/test_se_machinery.jl`. |
| `compare_Sigma_table(fit1, fit2)` | `compare_fits_Sigma_table(fit1, fit2)`. `compare_Sigma_table(fit, truth)` compares to a reference matrix. |
| `compare_dep_vs_two_psi(fit, alt, n)` and `compare_indep_vs_two_psi(fit, alt, n)` | The corresponding `compare_fits_*` call. The one-fit calls refit the alternative. |
| `diagnostic_table(fit)` on the raw fit in the released forwarding method | `fit_diagnostic_table(fit)`. The attached-report `diagnostic_table(report)` remains a reader for diagnostics and plots. |
| `profile_targets(fit, selectors; y)` | `profile_curve_targets(fit, selectors; y)`. The legacy warning test also compares the complete curve dictionary. The one-argument readiness call remains available on supported known-SD Gaussian fits. |
| `loading_profile(fit, trait, axis; y)` | `loading_profile_exploratory(fit, trait, axis; y)`. The one-fit confirmatory profile has a separate call shape. |
| Quoted Gaussian `scalar(...)` | `indep(..., common = true)`. The retained alias warns and returns the same fit in `test/auto/test_scalar_gaussian_alias.jl`. |

The diagnostic replacements above have warning and result checks in
`test/test_diagnostics.jl`. The exploratory loading check is in
`test/test_derived_ci_surfaces.jl`. The current public guides document the
[post-fit replacements](../../src/diagnostics.md#Renamed-in-this-release),
[curve and readiness calls](../../src/se-profile-machinery.md#Profile-curves-and-target-readiness),
and [loading intervals](../../src/confidence-intervals.md).
The matrix engines and specialized calls that still represent distinct
models or optimizer settings retain their own entry points. The current
[migration replay](../../dev-log/after-task/2026-12-29-released-forwarders.md)
verified all seven warning methods, the Gaussian alias and retention of all
502 exports from the released module. Both pinned R builds verified the
Gaussian alias against the corresponding `indep(..., common = TRUE)` fit.

## Pinned keys and owner decisions

The current local ledger has 1,425 scoped cases on 275 of the
284 pinned keys. Two cases have [approved R-only scope](r-only-study-printers.md).
The nine remaining keys stay with existing work. They still require
tested evidence before the final integrated run. The 29 December owner
check found the same four PR heads. On the three drafts only the
guard ran. The slope PR still has a failed package shard.

| Pinned R keys | Existing work | Required evidence |
| --- | --- | --- |
| `plot_Sigma_table`, `plot_Sigma_heatmap`, `plot_correlations` | [#2190](https://github.com/itchyshin/GLLVModels.jl/pull/2190), draft `41fa44e30` | The exact draft passes its row checks and has no image display method. The pinned R drawing reference now verifies the forest, Fisher-scale eye, heatmap and ellipse layers on a shared two-tier fixture. Julia drawing remains with the owner. See the [drawing reference](../../dev-log/after-task/2026-12-29-covariance-plot-drawing.md). |
| `plot_anisotropy`, `plot_anisotropy2` | [#2110](https://github.com/itchyshin/GLLVModels.jl/pull/2110), draft `cf3052690`, held by D-394 | Both pinned R builds draw the same equal-axis circles from the saved mesh. The exact Julia draft matches the geometry at each fitted radius. The default drawing, fitted axis labels, and argument checks remain with #2110 under D-394. See the [isotropic-range drawing reference](../../dev-log/after-task/2026-12-29-anisotropy-drawing.md). |
| `slope_sd_ci`, `print.gllvmTMB_slope_ci` | [#2065](https://github.com/itchyshin/GLLVModels.jl/pull/2065), open at `7722752fb` | The isolated owner run reproduces two parameter-recovery failures. A separate dense fit agrees on both likelihoods, and the pinned R slope intervals agree within 7.35e-6 on the SD scale. Ordinary Julia formula admission and the report contract still need the owner route. See the [diagnosis](../../dev-log/after-task/2026-12-29-slope-owner-diagnostic.md). |
| `print.gllvmTMB_ridge_path` | [#2185](https://github.com/itchyshin/GLLVModels.jl/pull/2185), draft `a931a8542` | The exact display patch passed 326 checks in an isolated live-source copy. Local reuse awaits approval. The matrix rank-zero guard belongs to #2282. |
| `aghq_psi_profile` | Existing local draft `2ebd3eacd` | Pinned R accepts wide and long nested fits and produces the draft's three grid rows and statuses when given the same above-floor focal variance. The current Julia long formula reaches loadings-only AGHQ, and the quoted wide formula refuses the AGHQ keyword. The ordinary nested fit and the fitted boundary behavior remain with the existing draft. See the [public admission check](../../dev-log/after-task/2026-12-29-aghq-public-admission.md). |

The current Julia main comparison and the source-hash index for live
changes are recorded in the [baseline refresh](../../dev-log/after-task/2026-12-29-api-baseline-44c8331.md).
The full package and site results apply to their frozen inputs. The
[current main replay](../../dev-log/after-task/2026-12-29-current-main-closeout.md)
reproduces the seven baseline failures on the current parity source.

## Estimator and prior scope

On 29 December, Shinichi confirmed through the DRM lane that MSPL
development is parked. Keep the existing native R/TMB estimator and
the existing Julia defaults. For separation or weak identification,
document supported priors and penalties as explicitly chosen penalized
fits. Their objectives and uncertainty differ from MSPL.

Both GLLVM packages have fixed-effect Normal and Student-t priors and
an explicit coefficient ridge. Paired ordinary evidence covers
rank-zero Gaussian and Binomial fits, including logit and probit and
R-style factor selectors. The paired Gaussian replay also checks a
Gamma prior on natural residual SD. Gaussian loading ridge has its own
formula-path comparison. Report the data likelihood separately from
the penalty and maximized criterion.

Pinned R admits its fixed and natural-SD prior controls on supported
native TMB ML Laplace routes. Those controls refuse the R JuliaCall
engine, with additional estimator and formula restrictions. Ordinary Julia wide and long Gaussian formulas now share the named-kernel
unique-SD Gamma table through `gllvmTMBcontrol(priors = ...)` on the checked
rank-one complete-data model with fixed residual SD. The paired check
compares the objective components, source covariance and conditional
training predictions. The specialist `fit_gaussian_sources` route also
takes fixed Normal or Student-t priors through its shared table. The paired
ordinary mixed table now covers a Normal response intercept, a Student-t
shared slope and two named unique-SD Gamma rows. Reordering a wide response
moves the intercept coordinate while preserving its prior target. The
paired Gamma-only missing-response fits score 60 measured cells under
both policies. The include prediction grid retains all 66 positions,
including a fully unmeasured unit. Other residual-scale and kernel prior
configurations retain separate verification scope.

## Julia reader surfaces

| Surface | Checks |
| --- | --- |
| README, landing page, quick start, vignette and general tutorial | Validate each migrated fit on its original scientific example. Keep differing routes and defaults visible. |
| Help for `gllvm`, `confint`, `VP`, `extract_Sigma` | Render the added methods under the existing generic API entries. Check interval defaults, data retention, and what happens when a covariance tier is absent. |
| Paired Gaussian tutorials | Fit the same two input files in clean R and Julia sessions. Verify both first-effect methods, variance columns and unit covariance in the rendered output. |
| Function guides, feature matrix, examples in tests and release notes | Search for earlier calls. Preserve historical evidence and distinguish compatibility examples from first-choice user examples. |
| Documenter sidebar, bridge choice page and migration notes | Audit visible navigation and actual rendered links. Keep the migration note next to the model and defaults it applies to until each released forwarding path is verified. |

The covariance and morphometrics guides use ordinary `gllvm` with an explicit zero-mean formula on both layouts. Their 38 executed example checks preserve the likelihood, model covariance and site communality. The supported matrix fitter remains callable.

The separate per-response Gaussian migration probe passed 55 checks. The legacy matrix fit profiles response means and uses EM. The ordinary intercept formula uses L-BFGS with the same estimated-mean model. The zero-mean formula fixes those means to zero. Keep the legacy EM call available. See the local pervar-reader-1229 receipt.
