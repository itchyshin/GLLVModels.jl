# One public GLLVM Julia workflow and shared response names

## 1. Goal

Use `gllvm` for the public Julia workflow and keep `gllvmTMB()` in R.
Give both packages the same preferred names for wide and long data,
preserve legacy calls and defaults, and verify the matched fits and
reader-facing material locally.

## 2. Implemented

The candidates accept `responses(...)` for the supported wide formulas.
Existing `traits(...)` calls use the same parser. On long data,
`response` selects the label column and `unit` selects the sampling
unit. The formula names the measured value on its left side. R keeps
`trait` and Julia keeps `species` and `site`. Julia retains the separate
meaning of the grouping vector supplied by earlier grouped calls.

The public Julia Gaussian formula uses ordinary `confint`, `extract_Sigma`
and `GLLVModels.VP` methods. The shared-residual fit retains its data for
intervals. The Julia default is Wald, with explicit profile and matrix
options for the paired R result.

## 3a. Decisions and Rejected Alternatives

Use one documented workflow per language and the same vocabulary for
equivalent inputs. Explicit selectors avoid changing old omitted defaults.
New and legacy spellings of the same selector can agree. A disagreement
raises an error. R keeps its existing rules for `unit` and `site`. Julia uses unit IDs as grouping labels only where a
selected covariance term requires them.

## 4. Files Touched

- Julia formula dispatch, Gaussian fit and covariance methods, and focused
  tests in `src/formula.jl`, `src/r_api*.jl`, `test/test_formula.jl` and
  `test/auto/test_r_api_*.jl`
- R formula grammar, fitting and rank selectors, plus
  `tests/testthat/test-response-naming.R` in the dedicated R candidate
- The API inventory, paired tutorials and oracle scripts. Both sites'
  reader guides, references, navigation and compatibility notes

## 5. Checks Run

R baseline `217a2e6b3408e050da44018af4387ef4a8a3dc96` remains clean.
The Julia candidate starts from `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`
with a local response naming and public workflow diff. The runtime is
R 4.5.3 and Julia 1.13.5 on arm64 macOS.

The R candidate passed 48 assertions, including 14 for one clustered
model. Unit 1 was kept in cluster 2, and the old and new selectors gave
the same likelihood and implied covariance at both levels. Both clean
tutorial sessions ran and rendered, with the same wide and long Gaussian
likelihood within each package. The final Julia run passed 149 focused
assertions, including preservation of legacy grouping vectors and the
cluster-only and precision-only paths. Both candidate Gaussian probes
matched the pinned R likelihood and implied covariance within their
recorded tolerances. The final Julia site built in 495 seconds. All
39 rendered pages passed the reader scan, and four affected links
resolved to the generated Gaussian section ID. The R site passed
with 180 reference topics and 47 article pages, plus their indexes.
Its public-surface check and rendered new-name and compatibility checks
passed.

## 6. Tests of the Tests

The inventory checker fails when one export or one S3 method is removed.
The field selector tests exercise unequal aliases, an absent label
column, and duplicate wide response names. The R tests also verify
selection order and shuffled long data.

## 7a. Issue Ledger

The new spelling, legacy compatibility, matched fits and site checks
are tracked in `.unlazy/public-julia-api/GATES.md`. The full parity
inventory remains open. The held plot work in #2110 and closing-run work
remain with their owners.

## 8. Consistency Audit

Checked the R source pin, the Julia reader surface, and the new names in
both rendered tutorials. Verified the R website pilot's link from
`responses(...)` to the existing help topic. The full rendered sites
have separate checks.

## 9. What Did Not Go Smoothly

The earlier site build was stopped while the goal was paused. The first
grouped implementation also forwarded the unit column as a model effect
on a cluster-only route. Independent review caught that admission error.
The candidate now forwards inferred IDs only for selected unit terms.
The rendered Julia link audit also found that Documenter preserves case
in section IDs. The source links now use the generated ID. The R
build reached its 30-minute estimate with one article left. The final
article and indexes finished in about two minutes using the same staged
R source and installed package.

## 10. Known Residuals

The Julia quoted wide table route currently covers a one-row-per-unit
Gaussian fit with a single latent term. Broader fit classes and the R
helper-specific long selectors still require coverage. The clustered
checks are within each language. Paired clustered numerical parity
remains open.

## 11. Team Learning

A data column can be needed to reshape a model's input without defining
a random effect. Test that distinction when a new keyword shares an
existing model argument's name.

Memory receipt: D-294 and D-392 establish pinned model checks and shared
public names. The GLLVM load-first manifest and file-level preflight
identified active edits. The DRM lane confirmed the shared policy and
kept its project-specific naming separate.

Golden Set: compare the new and legacy selectors on the same observed
values, sorted labels, unit and cluster IDs, covariance and likelihood.
Exercise conflicting selectors and a response label stored in a column
with a different name from the measured value.

## 12. Cross-Product Coverage

The naming checks cover R and Julia, wide and long Gaussian inputs,
legacy and preferred selectors, and within-package unit and cluster
mapping. The remaining cases include non-Gaussian Julia wide-table
formulas, additional rank and post-fit combinations, and cross-engine
clustered numerical comparisons.
<!-- Coverage marker for the report validator: does NOT cover -->
