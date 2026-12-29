# Gaussian OU and AR1 in both data layouts

## 1. Goal

Fit the same standalone Gaussian temporal models with ordinary Julia
`gllvm()` and R `gllvmTMB()`, using the preferred response names in both
layouts.

## 2. Implemented

Julia's quoted wide formula accepts response columns and one intercept per
response. It stacks only the columns used by the temporal model and calls
the existing long-format fitter. The three temporal constructors accept
`time` as a keyword as well as a positional argument. The Julia guide uses the
same downloadable panels in its two language examples. The R article now
uses `response` for the long-format label and still teaches `responses()`
for wide data.

## 3a. Decisions and Rejected Alternatives

Both Julia layouts use the existing Gaussian likelihood and optimizer.
The wide bar has a plain intercept, so there is one fixed intercept for each
named response. The adapter reserves `response` for stable prediction keys
and checks column lengths before stacking. Julia's other temporal defaults and
R's fitting interface keep their established behavior.

## 4. Files Touched

The Julia formula entry point, temporal terms, paired oracle, temporal guide,
two synthetic tutorial assets and the local site builder. The R naming
candidate changes one article. The ledger also records the checked plain
legacy scalar alias and the matrix-input nominal cross-correlation case.

## 5. Checks Run

All 101 paired assertions passed against the frozen R runtime and the two R
naming paths. They cover implied covariance, reported time, measured count,
likelihood, keyed in-sample predictions and forecast refusal. The two fresh
tutorial sessions agree to 1.2e-11 in log likelihood and 1.1e-8 in time
parameters. The R build rendered 369 pages including the updated article.

The 81 native temporal tests passed. Julia rendered 39 pages and 25
navigation targets. The site audit verified both displayed formulas and the
two downloadable fixtures byte for byte.

R pin 217a2e6b3408e050da44018af4387ef4a8a3dc96.
Julia base f2655ddc089f1619e3d5a03acbbef1c1f2571f16.

## 6. Tests of the Tests

An extra value in a response column previously passed through the wide
adapter's zip without an error. The new checks reject that input, an
ambiguous output label, a wide formula with an extra fixed effect and a
wide bar with a long-format term. All prediction comparisons match keys
before comparing values.

## 7a. Issue Ledger

The ledger records 1,105 scoped cases on 215 of 284 keys, leaving 69 keys
without a scoped case. The export and S3 deletion controls passed.
The optional nominal cross-correlation output table stays outside the
candidate while draft #2164 touches the same function.

## 8. Consistency Audit

Independent review traced the wide adapter into the shared long fit and
identified the ragged-input and unstable label cases. The candidate
checks both before it reshapes the data. Both wide covariance reports now
have direct assertions. No native default needed to change.

## 9. What Did Not Go Smoothly

The first R run failed on an escaped literal in a formula rewrite. Exact
string matching fixed that harness. The first pkgdown attempt needed the
existing Pandoc installation on its path. The Julia build started before
the review changes and was restarted to include the final source.

## 10. Known Residuals

The checked wide route fits standalone complete Gaussian panels.
Temporal post-fit helpers, source combinations, and warranted refuses
need their own coverage. The ordinary spatial formula route and the
full clean package suite remain open.

## 11. Team Learning

When the same response format is available through two layouts, compare
the actual fitted covariance and key predictions by series, occasion,
and response. Validate every response column's length before
iterating over several columns together.

Memory receipt: D-392.
Golden Set: Gaussian OU dependent, AR1 rank one with unique variances,
both formula layouts, 1,440 measured rows, retained state counts,
conditional means, forecast refusal, and inconsistent input columns.

## 12. Cross-Product Coverage

Two standalone complete Gaussian temporal models on a 40-series panel,
using the exact named response measurements in both input layouts. This
does NOT cover arbitrary time models, additional covariance sources,
non-Gaussian families, unknown future panels or package-wide inference.
