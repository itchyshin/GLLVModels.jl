# Multinomial contrast residuals

## 1. Goal

Provide the pinned R contrast-level diagnostics through ordinary Julia
`residuals(fit)` for the tested fixed-effect multinomial formula fits.

## 2. Implemented

The default exact report labels measured contrasts `unsupported_family`
and retained unmeasured contrasts `missing_response`. It provides row
identifiers and status while leaving both the CDF and residual slots
missing.

Use `type = :simulation_rank` to compare each observed zero-or-one
contrast with the simulated indicators from its categorical outcome.
The report provides normal quantiles or uniform-scale ranks. A filter
on the fitted contrast labels runs before assigning tie uniforms.
The Julia `response` and `trait` keywords select the same rows.

## 3a. Decisions and Rejected Alternatives

The categorical response has no ordered CDF. Reusing the simulated
one-hot draws preserves the dependence among contrasts for each
observation. The simulation stream uses the supplied seed and the
tie stream uses the seed plus one. The measured contrast rows selected
for a report determine which positions in the tie stream they receive.

## 4. Files Touched

The methods are in `src/r_api_multinomial.jl`. The paired oracles are
`tools/r_oracle/multinomial_residuals.R` and `tools/r_oracle/multinomial_residuals.jl`.
The README, API reference and parity guide include the new diagnostic
route. The simulation stream decision records the formula and R provenance.

## 5. Checks Run

All 304 Julia assertions passed against pinned and naming-candidate R
fixtures. The native matrix, simulation and weighted fit regressions
passed 65, 74 and 179 checks. The exact guide examples agree on report
rows, observed indicators, statuses and uniform ranks. The Julia
example ran with R absent from PATH.

The local Julia site rendered 39 pages. Its navigation audit verified 25
linked pages. The rendered guide includes both contrast residual examples. The
unchanged local R naming-candidate site passed its source and page
audit across 369 rendered pages.

R oracle `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
Julia base `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.

## 6. Tests of the Tests

The R fixture recomputes ranks from the public simulation matrix and a
separate uniform stream. We check that filtering before consuming tie
uniforms yields the documented difference from subsetting a full report.
The normal-scale result is tested independently of the uniform ranks,
and a seeded call leaves the caller's random stream unchanged.

## 7a. Issue Ledger

Four scoped cases record the default exact report, simulation ranks,
contrast selection and draw count behavior. The inventory has 916
verified cases across 175 of 284 pinned keys. Both deletion controls
passed. The all-zero effective weight exception remains open.

## 8. Consistency Audit

Both R reference libraries produced identical round-trip tables. Across
the Julia and R runs, row identity, contrast labels, indicators and
missing status agree before comparing residuals. An observation with a
zero likelihood weight still contributes indicators to the diagnostic.

## 9. What Did Not Go Smoothly

The first R export rounded probabilities to about 15 digits. Errors
that were small for one entry accumulated in a whole-vector comparison.
Writing 17 digits preserved the source precision and cleared the
original tolerance.

## 10. Known Residuals

The next plotting probe produced the 238 plotted points in both R
libraries. The default exact Q–Q object retains its metadata, but
ggplot2 errors when building the layer with no finite residuals.
Julia multinomial predictive plots and broader fit-health parity remain
open.

## 11. Team Learning

Compare the fitted contrast rows and the random tie stream separately.
A matching subset of row IDs can still have different ranks after an
earlier filter. Preserve round-trip precision before diagnosing the
remaining gaps in a seeded comparison.

Memory receipt: D-392 and the ordinary Julia workflow decision.
Golden Set: fixed multinomial contrasts, mixed weights, rows dropped
or retained, both scales and one contrast selection.

## 12. Cross-Product Coverage

The verified methods cover the default unsupported exact report and
simulation-rank contrasts of checked fixed-effect models.

`does NOT cover`

Calibration of the diagnostic, predictive plot parity or multinomial
random effects.
