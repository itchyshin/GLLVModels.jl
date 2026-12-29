# Seeded simulation for Gaussian response coefficients

## 1. Goal

Match the pinned R draws on the ordinary Julia workflow and draw
the corresponding simulation-rank Q–Q panels from fitted data.

## 2. Implemented

Ordinary `simulate` verifies seeded training and fresh draws on the
checked Gaussian coefficient fits. Ordinary `residuals` accepts
`type = :simulation_rank` for these fits and returns the ranked
observations through `diagnostic_table`. The Q–Q check draws from that table.

## 3a. Decisions and Rejected Alternatives

Use the fitted conditional means when pinned R falls back and
give the same warning. Fresh data uses the fixed predictor means.
Draw a value at each retained position before masking missing
measurements. Use a separate uniform stream for rank jitter at
`seed + 1`, then apply the response selector.

## 4. Files Touched

The ordinary simulation and diagnostics methods live alongside
the response-kernel fitter. The paired probes are
`tools/r_oracle/response_coefficient_simulation.R` and
`tools/r_oracle/response_coefficient_simulation.jl`. The public
guide and API reference document the exact checked calls.

## 5. Checks Run

The clean R pin was `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
Julia ran from base `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.
All 415 long and 52 wide simulation checks passed. Another
490 paired exact residual checks and 42 native fitting checks
passed. Both exact tutorials ran in fresh processes and rendered.
Their largest paired difference was 1.38e-10. The Julia site
verified six source hashes, 39 rendered pages and 25 navigation
targets. The current simulation and previous residual API links
passed. The existing R pkgdown simulation and residual help was checked.

## 6. Tests of the Tests

The first replicate agrees when the caller asks for one draw or
several. Tests compare masks, row indices and the rank jitter
separately. Both renderers drew panels from the checked point data.
The figures were opened to check their labels and scales.

## 7a. Issue Ledger

Seven new cases give 325 scoped cases across 75 of the 284 pinned
entries. Removing a pinned export or S3 method fails the ledger
check as expected. The other 209 entries have no scoped case.

## 8. Consistency Audit

The selected Q–Q figures contain 15 measured points in each of
two panels. The attached report retains two additional masked rows.
Fresh predictions reserve a draw for missing predictor positions.

## 9. What Did Not Go Smoothly

Pinned R's ordinary training simulation warned and returned
conditional draws for all checked coefficient sources. This limits
the interpretation to new measurements at the fitted effects.
The exact conditional call verifies that the warning is absent.

## 10. Known Residuals

Actual marginal coefficient draws and other fitted sources remain
open. Six small pinned R fits verified diagonal-preserving mixing
for dense phylogenetic and animal covariances, including the small
slope-only endpoint ridge. That is probe evidence for the next
Julia checkpoint. The D-394 plot hold remains in place.

## 11. Team Learning

The DRM normal stream gave matching Gaussian draws. GLLVM shared
the rank-jitter and response-selection checks back with DRM.

Memory receipt: D-392. Golden Set: seeded draw order, retained
row masks, runtime warnings, rank tables and drawn Q–Q points.

## 12. Cross-Product Coverage

Checked long Gaussian IID, dense-kernel and slope-only response
coefficients and wide Gaussian dense-kernel coefficients.

`does NOT cover`

Actual marginal coefficient draws, other fitted sources, or final
package acceptance.
