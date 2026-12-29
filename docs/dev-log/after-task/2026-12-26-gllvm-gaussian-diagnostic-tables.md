# Gaussian residual reports and Q–Q plots

## 1. Goal

Use ordinary Julia residual and plotting calls to check the same masked
rank-zero Gaussian model as pinned gllvmTMB.

## 2. Implemented

The residual report preserves the original long rows and their response
labels. Of 180 rows, it marks 20 as missing. The Q–Q plot draws the
160 measured residuals across three response panels and carries the
same row table. Wide Gaussian fits still return a matrix by default.

## 3a. Decisions and Rejected Alternatives

Use explicit `type = :randomized_quantile` on a wide fit for the row
report. The reported CDF on this model is continuous, so a seed
records provenance without changing the fitted residuals. The
explicit health table uses five Julia checks. Its values come from
the fitted Julia objective and curvature.

## 4. Files Touched

The retained row index and wide dispatch are in `src/r_api.jl`. The
report, fit-health table and plot are in `src/r_api_diagnostics.jl`.
`tools/r_oracle` contains the paired fixture checks. The diagnostics
reference, parity guide and parity ledger describe the tested route.

## 5. Checks Run

The R oracle was `217a2e6b3408e050da44018af4387ef4a8a3dc96`. The 104
focused tests and 144 existing Julia diagnostic tests passed. The
native suite exercised the older diagnostic-table forwarding and
the two-argument simulation summary. Both guide blocks ran in fresh
sessions and rendered with the plots embedded. The Julia SVG was
also rasterized and inspected. The ledger passed both deletion
controls.

## 6. Tests of the Tests

The pairing checks the original row IDs and the missing masks as well
as measured values. The Q–Q test takes theoretical and sample
coordinates from the built R plot. It compares those points with the
Julia panel data before checking the rendered markers.

## 7a. Issue Ledger

There are 262 scoped cases across 55 of 284 pinned keys. The new cases
cover the Gaussian residual report, attached tables, the normal Q–Q
plot and five comparable fit-health rows. The full inventory remains open.

## 8. Consistency Audit

The paired tutorial's largest residual difference was 8.41e-6. Its
row IDs, response labels and statuses match exactly. Julia and R passed
the five comparable health checks. The R fit-health table has 12 rows
on this fixture.

## 9. What Did Not Go Smoothly

The first pass applied an absolute tolerance to a whole residual
vector. The corrected comparison checks the maximum pointwise error
against the stated per-residual tolerance.

## 10. Known Residuals

TMB optimizer and restart fields, other plotting modes and diagnostics
for other model classes still need coverage. The next pinned Poisson
probe captured 40 rootogram bins and checked their simulated
frequencies against the fitted conditional Poisson probabilities.

## 11. Team Learning

Check a diagnostic plot at three points. Match the rows attached to
the public plot, compare the fitted plot coordinates, and inspect an
actual render. This catches row-order and drawing defects separately.

Memory receipt: D-392. Golden Set: masked Gaussian slope, one selected
response on the uniform scale, and the native wide residual matrix.

## 12. Cross-Product Coverage

The paired evidence covers an ordinary masked rank-zero Gaussian ML
fit. A separate wide Gaussian fixture checks native matrix forwarding.

`does NOT cover`

Other R fit classes, simulation-rank residuals, count rootograms in
Julia, or the plot work held under D-394.
