# Integrated-source randomized quantile diagnostics

## 1. Goal

Match the pinned R exact CDF residuals and normal Q–Q diagnostic
through the ordinary Julia interface for integrated-source fits.

## 2. Implemented

The public residual method uses the fitted Poisson or Bernoulli
cloglog predictor and observation law for each retained row. It
supports the uniform and normal scales, seeded draws, and response
label selection. The public Q–Q diagnostic draws a separate panel
for each response and family and shares its data with
`diagnostic_table`.

## 3a. Decisions and Rejected Alternatives

A seeded response filter precedes randomization, as in R. Filtering
a completed residual table gives different draws. The output keeps
the fitted row indices, so dropped input rows consume no random
draws. Julia preserves the existing diagnostic table field names
and uses `response` as the preferred filter.

## 4. Files Touched

The residual and plot methods are in `src/r_api_diagnostics.jl`.
The native integrated-source tests are in `test/test_isdm.jl`.
The live comparison pair is `tools/r_oracle/isdm_rq_diagnostics.R`
and `.jl`. The API reference and paired guide show the new calls.

## 5. Checks Run

The pinned R and naming builds generated eleven byte-identical
tables. All 133 paired checks, 258 native checks and 260 paired
zero-inflated regression checks passed. The maximum normal-scale
residual difference was 1.69e-5. The matched Q–Q plot draws 177
points across four panels on the dropped-response fit. Both
engine renders were visually inspected.

The clean tutorials compared 180 full-table and 90 selected-response
uniform values, within 1.75e-6, and both tutorial pages rendered.
The local Julia site passed 57 source hashes, 39 pages and 25 navigation targets. The residual guide, API help and existing pinned R references also passed.

The R pin is `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
The Julia base is `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.
Reference main is `36dde4a1a6b024b360dea3f23d1d3f5eb97668bd`.

## 6. Tests of the Tests

The paired tests compare exact fitted-row labels and family IDs,
CDF endpoints, both scales, and the different random draw sequence
after selecting one response. They compare plotted sample and
theoretical quantiles by both labels and count the point elements
in the actual SVG. A point CDF interval does not advance the stream.

## 7a. Issue Ledger

Three scoped cases bring the ledger to 840 across 145 of 284
inventory entries. Another 139 entries have no scoped case.
Both inventory deletion controls passed.

## 8. Consistency Audit

The plotted rows equal the direct normal residual table. Julia
keeps the previous single-row panel layout for the Gaussian and
Poisson diagnostics. The shared CDF randomization helper also
passed the existing zero-inflated residual oracle.

## 9. What Did Not Go Smoothly

The first Julia render laid out all four panels in a row. The
preview clipped the last panel. The integrated-source display now
uses a two-column grid, and the second visual review showed all
the panel labels and points.

## 10. Known Residuals

The Julia integrated-source methods still owe simulation-rank
residuals and predictive checks based on simulation. The full
package suites and final two-site build remain whole-goal gates.

## 11. Team Learning

Check the distinction between original measurement IDs and fitted
row positions. Use matched family and response IDs before comparing
probabilities or plotted quantiles. The random stream check has
to exercise selection as well as the full table.

Memory receipt: D-392, D-394, the routed GLLVM manifest and the
integrated-source handoff. Golden Set: Poisson and detection rows,
both residual scales, seeded filtering, dropped measurements and
the four drawn panels.

## 12. Cross-Product Coverage

The checked scope is exact conditional residuals and Q–Q panels
for fitted integrated-source Poisson and Bernoulli cloglog models.

`does NOT cover`

Simulation-rank residuals, simulated-data predictive checks, or
other fit classes.
