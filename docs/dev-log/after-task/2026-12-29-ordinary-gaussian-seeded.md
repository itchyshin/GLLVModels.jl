# Seeded simulation for ordinary Gaussian formulas

## 1. Goal

Match fitted-row and fresh-row simulation on ordinary wide and long
Gaussian formulas. Check the matching conditional and marginal
simulation-rank reports while preserving the existing native calls.

## 2. Implemented

The explicit `rule = :gllvmtmb` gives one simulation column per draw
in the fitted row order. It follows the fitted response policy.
Marginal simulation draws one latent score vector per level, then
draws observation errors. Fresh rows draw around their predictions.
Simulation ranks use a separate seeded stream and keep the original
selected row keys.

## 3a. Decisions and Rejected Alternatives

Keep the native wide array and the R Julia-engine rule. The
explicit native R rule matches the R matrix and random stream.
Specify factor order and loading signs when replaying an R fit
with a different level order or axis orientation.

## 4. Files Touched

The ordinary draw and rank methods are in
`src/r_api_wide_gaussian_simulation.jl`, with public dispatch in
`src/r_api.jl` and `src/r_api_diagnostics.jl`. Paired oracle and native
tests accompany a two-layout guide.

## 5. Checks Run

The pinned R build at `217a2e6b3408e050da44018af4387ef4a8a3dc96`
and the response-naming build returned identical tables. Four
combinations of rank and response policy ran on both layouts.
The masked fits have 176 measured outcomes. Include returns 180
rows and drop returns 176. All 232 paired assertions passed.
The largest training simulation gap was 1.49e-5. The rendered guide
passed with 360 training draw rows, six fresh rows and 120 rank
rows. The largest fresh guide gap was 9.75e-6. The 20 native
assertions and 27 neighboring regression checks passed.

## 6. Tests of the Tests

The reference reconstructs conditional innovations directly.
For marginal draws it uses the fitted level indices and loadings
before drawing the observation errors. Fresh data repeat a key and
include an unseen unit. The Julia replay checks the missing mask,
each draw, ranks, and the next caller RNG value separately.

## 7a. Issue Ledger

Four cases bring the ledger to 1,372 cases across 275 pinned keys.
The nine assigned keys retain their current owners.

## 8. Consistency Audit

Row order follows the fitted formula and is distinct from the
factor order used for innovations. The conditional draw for an
unseen unit uses its population mean. The Q–Q methods attach the
same report as the residual call.

## 9. What Did Not Go Smoothly

The first fresh-data probe reused the API selector spelling as the
name of a fitted data column. In the pinned long formula those
words differ. The reference now uses the fitted label column.

## 10. Known Residuals

This report does NOT cover structured, AGHQ or non-Gaussian
simulation. It does not close the independent full-suite gate.

## 11. Team Learning

Compare the fitted row order, unit factor order and axis orientation
independently. An unchanged marginal covariance alone does not prove
that a seeded draw belongs to the same unit.

## 12. Cross-Product Coverage

The reference is native R/TMB for the ordinary Gaussian fits.
This report does NOT cover new behavior for the R JuliaCall adapter.
