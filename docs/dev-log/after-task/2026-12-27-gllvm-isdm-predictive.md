# Integrated-source rootograms, grouped statistics and density overlays

## 1. Goal

Match the pinned R predictive checks for integrated Poisson count
and Bernoulli cloglog detection fits through ordinary Julia methods.

## 2. Implemented

The integrated-source rootogram plots Poisson count discrepancies
by response, with a tail bin for large counts. Grouped checks show
an observed statistic alongside the simulated median and central
95% interval. The density overlay plots observed and pooled
simulated densities from the same response. Each figure returns
its source data through `diagnostic_table`.

## 3a. Decisions and Rejected Alternatives

The rootogram keeps the existing Julia renderer. The density overlay
uses a directly evaluated binned Gaussian convolution, which gives
the checked R curves without an FFT dependency. All three checks
simulate full retained rows before applying the response filter.
The default still draws the conditional exact-residual Q–Q plot.

## 4. Files Touched

The new methods and renderers are in `src/r_api_isdm_predictive.jl`.
They share retained row metadata with `src/r_api_diagnostics.jl`.
The pinned pair is `tools/r_oracle/isdm_predictive.R` and `.jl`.
The parity guide and included Julia help describe the new calls.

## 5. Checks Run

Pinned and naming-candidate R produced ten byte-identical tables.
All 90 paired assertions, 234 native tests and 95 neighboring
simulation assertions passed. Density heights differed by at
most 2.61e-15. The clean tutorials rendered and matched 2,520
density-input rows exactly. For twelve rootogram rows and two
family summaries, the largest printed numeric gap was 4.62e-14.

The local Julia site passed 59 source hashes, 39 pages and 25
navigation checks. The rendered examples, Julia help and
existing pinned R references passed.

R oracle: `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
Julia base: `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.
Julia reference main: `36dde4a1a6b024b360dea3f23d1d3f5eb97668bd`.

## 6. Tests of the Tests

The rootogram tests compare count labels, values, and drawn bar
extents. Grouped tests cover mean, median, zero fraction and
numeric row order. Density tests compare keyed data, curve heights
and the two actual SVG lines. The rendered panels were inspected.

## 7a. Issue Ledger

Three cases bring the ledger to 846 scoped cases across 145 out
of 284 pinned entries. Another 139 have no scoped case. Both
inventory deletion controls passed.

## 8. Consistency Audit

The paired rootogram excludes the detection rows, while grouped
statistics and densities include them. `group = :response` gives the
same groups as the default. The checked R rule and Julia both
refuse grouping by unit because it is absent from this report's
row metadata. Existing integrated-source simulation and Q–Q
residual regression tests passed.

## 9. What Did Not Go Smoothly

R printed the first oracle at 15 digits. This was enough to obscure
the stricter array checks. Exporting 17 significant digits preserved
the test tolerance. The one-panel preview also showed a clipped
title. Shortening it fixed the display.

## 10. Known Residuals

Other fit classes and predictive calibration remain open. The
full package suites and final two-site pass are whole-goal checks.

## 11. Team Learning

Check plot values and paint them. The same density inputs can
yield different curves if the bandwidth, grid or interpolation
changes. The comparator therefore checks all 512 locations for
each fitted-model curve and reads the actual SVG.

Memory receipt: D-392, D-394 and GLLVM route manifest.
Golden Set: mixed families, dropped rows, response selection,
pooled counts, numeric row keys and density grids.

## 12. Cross-Product Coverage

The checked scope is integrated-source Poisson and Bernoulli
cloglog predictive plots on the measured and selected rows.

`does NOT cover`

Other model families, the held display PR, or simulation-based
calibration.
