# Residual checks for Gaussian response coefficients

## 1. Goal

Match pinned R's exact Gaussian residual report and draw the
same checked Q–Q points for response coefficient fits.

## 2. Implemented

Ordinary Julia `residuals` now returns the Gaussian exact-CDF
report for the checked IID, dense-kernel and slope-only models.
The report supports normal and uniform scales and response
selection. Ordinary `predictive_check` draws the selected
normal Q–Q panels.

## 3a. Decisions and Rejected Alternatives

Use the fitted conditional means and the fitted Gaussian
residual standard deviation throughout. The table keeps
the row indices from the fit. Masked measurements carry a
`missing_response` status and missing residuals. The plot
uses measured rows, with the masked count shown in its caption.

## 4. Files Touched

The response coefficient diagnostic methods share the Gaussian
report builder and Q–Q renderer. Paired tests are in
`tools/r_oracle/response_coefficient_residuals.R` and
`tools/r_oracle/response_coefficient_residuals.jl`. The paired
guide and API reference show the ordinary diagnostic calls.

## 5. Checks Run

The clean R pin was `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
Julia ran from base `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.
All 446 long and 44 wide paired checks passed. All 104
existing Gaussian residual and plot checks passed. The
maximum difference in the standardized residuals was
1.80e-7. Both exact tutorials ran, drew their figures and
rendered with a maximum paired difference of 2.18e-10. The Julia
site verified six source hashes, 39 pages and 25 navigation
targets. The new API link and the existing R help pages were checked.

## 6. Tests of the Tests

Response selection retains the original row IDs. The tests
compare both residual scales, the mask and the observation
placeholder separately. The plot check compares the sample and
theoretical coordinates from both renderers, then opens the
two figures. The visual review used reader, statistical and
renderability perspectives.

## 7a. Issue Ledger

Five additional cases bring the ledger to 318 cases across 75
of 284 pinned entries. They cover the long and wide residual
reports, response selection, diagnostic tables and the Q–Q plot.

## 8. Consistency Audit

The checked include policy keeps 288 rows, comprising 267
measurements and 21 masked measurements. Drop keeps the 267
measured rows. The selected Q–Q figures show two panels with
15 points each. They omit two masked measurements from the
drawing while the attached table retains them.

## 9. What Did Not Go Smoothly

Two initial plot assertions used the wrong masked count and
axis text. The revised checks take the count from the attached
rows and verify the rendered axis label. The numerical
comparison passed independently.

## 10. Known Residuals

The work covers exact Gaussian diagnostics for the checked
response coefficient fits. Simulation-rank residuals, other
plots and fitted uncertainty remain open. In a separate
pinned probe, R's default simulation warned and returned
conditional draws for all three coefficient sources. The
explicit conditional Gaussian draws consumed the masked row
positions before marking them missing. The DRM normal-draw
helper matched 2,400 pinned seeded draws within 1.07e-14.
Fresh simulation also consumed a draw at every prediction
position before carrying forward missing fixed estimates.

## 11. Team Learning

Compare the attached residual table and the displayed point
coordinates independently. All selected rows belong in the
table, and only finite residuals belong in the plot. The
DRM lane received the row-mask and simulation findings.

Memory receipt: D-392. Golden Set: measured and masked rows,
normal and uniform scales, response selection and the
two-panel Q–Q display.

## 12. Cross-Product Coverage

The checked cases cover long Gaussian IID, dense-kernel and
slope-only fits, and wide Gaussian dense-kernel diagnostics.

`does NOT cover`

Simulation-rank diagnostics, interval coverage, other
response families or final package acceptance.
