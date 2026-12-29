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
| `fit_gaussian_gllvm(Y; K)` for complete, centred data | `gllvm(@formula(y ~ 0), Y, NamedTuple(); K)` calls the same zero-mean fitter | First-model examples moved. Fitting API with an explicit design or internal controls still needs a coverage audit. |
| `fit_gllvm(Y; family = Poisson(), K)` for a plain intercept-only fit | `gllvm(@formula(y ~ 1), Y, NamedTuple(); family = Poisson(), K)` | Verified the same fitted likelihood, coefficients, covariance, predictions and latent modes on ordinary, weighted and masked rank-one fits. The matrix call stays available. Test other signatures before applying a forwarding deprecation. |
| `fit_gllvm(Y; family = NegativeBinomial(), K)` | Use `gllvm(@formula(y ~ 1), Y, NamedTuple(); family = NegativeBinomial(), K, disp_group = nothing)` for shared dispersion. The formula default gives per-response dispersion. | Both defaults and the explicit shared replacement were tested on one complete rank-one fit. Other signatures remain open. |
| `fit_gaussian_pervar_gllvm(Y; K)` | Its default is a free per-response diagonal and an intercept-only EM fit for complete data. Quoted `unique = true` fixes observation residual SD. Formula `pervar = true` supplies a design and uses L-BFGS. | Open |
| Specialised fitters for structure, integration and rank | Reuse each backend through `gllvm` once the corresponding formula and options express the same model. Matrix-first `gllvm(Y; family, K)` currently has a tested refusal (#1567), so any future matrix form needs an explicit admission rule. | Open |
| Unpublished `GLLVModels.R` examples | Public Gaussian formula and regular post-fit calls. Explicit profile and matrix settings match the prototype result. | Retired in the current candidate. Recipes and historical test receipts remain in the ledger. |

## Pinned keys and owner decisions

The 2026-12-29 local ledger has 1,293 scoped cases on 275 of the
284 pinned keys. Two cases have [approved R-only scope](r-only-study-printers.md).
The nine remaining keys stay with existing work. They still require
tested evidence before the final integrated run.

| Pinned R keys | Existing work | Required evidence |
| --- | --- | --- |
| `plot_Sigma_table`, `plot_Sigma_heatmap`, `plot_correlations` | [#2190](https://github.com/itchyshin/GLLVModels.jl/pull/2190), draft `41fa44e30` | Reuse the existing tested drawing work through the owner route. |
| `plot_anisotropy`, `plot_anisotropy2` | [#2110](https://github.com/itchyshin/GLLVModels.jl/pull/2110), draft `cf3052690`, held by D-394 | Keep the hold until the plot functions draw and have verified output. |
| `slope_sd_ci`, `print.gllvmTMB_slope_ci` | [#2065](https://github.com/itchyshin/GLLVModels.jl/pull/2065), open at `7722752fb` | Reuse the inference and report checks on the pinned fixture through the owner route. |
| `print.gllvmTMB_ridge_path` | [#2185](https://github.com/itchyshin/GLLVModels.jl/pull/2185), draft `a931a8542` | Reuse the report work. The matrix rank-zero guard is a separate #2282 change. |
| `aghq_psi_profile` | Existing local draft `2ebd3eacd` | Verify the zero-variance grid, status and loadings-only admission at pinned R. |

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
