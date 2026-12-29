# Fitted values for retained long Gaussian models

## 1. Goal

Read training means through ordinary Julia `predict` and `fitted`
without resupplying the matrix. Match the pinned R order and missing
response policies.

## 2. Implemented

For a long Gaussian formula fit made with `keep_data = true`,
`predict(fit)` returns the original unit and response keys with the
conditional estimates. `fitted(fit)` returns those estimates as a
vector. The same entry points support `re_form = :zero` for population
means. The existing explicit-matrix and fresh prediction calls remain
available.

## 3a. Decisions and Rejected Alternatives

The fitted matrix uses the internal unit and response order. Its
saved training row mapping restores the caller's order before values
are returned. The likelihood mask only filters returned rows under
the fitted drop policy.

## 4. Files Touched

The retained prediction methods are in `src/r_api_gaussian_fresh.jl`.
The oracle is `tools/r_oracle/gaussian_retained_training.{R,jl}`, the
package regression is `test/auto/test_gaussian_retained_training.jl`,
and the worked example is in `docs/src/postfit-tables.md`.

## 5. Checks Run

Both R builds reproduced the exact reference tables. With one missing
response they gave 180 keyed predictions under include and 179 under drop.
Both measured counts are 179. All 36 paired assertions, nine package
regressions and 66 neighboring fresh prediction checks passed. The
largest paired training difference was 7.21e-6. The clean paired
tutorials agree on all 180 training keys and their means within 7.41e-6.
The standalone preview shows the fitted and prediction calls. The parity ledger
validates 1,339 scoped cases across 275 of 284 keys.

## 6. Tests of the Tests

Reversing the original rows separates the order of the returned table
from the order used by the solver. A measured-count assertion is
separate from the returned row count. The included missing cell is
also checked through the fresh conditional entry point.

## 7a. Issue Ledger

GP3 gains retained long training prediction and fitted coverage under
both explicit response policies. Nine keys remain assigned elsewhere.

## 8. Consistency Audit

The same saved matrix and design are used for the conditional
prediction as in the existing explicit-matrix method. The tests
verify identical estimates on the link and response scales.
The final integrated package and documentation gates stay open.

## 9. What Did Not Go Smoothly

The first oracle identity check compared R's stored unit labels with
the source column's numeric type. The corrected comparison checks
ordered labels without requiring identical storage types.

## 10. Known Residuals

The checked path is unpenalized Gaussian with a shared residual and
one unit latent tier. Fresh prediction uncertainty and structured
families remain in their separate parity cases.

## 11. Team Learning

A measured-row count alone cannot distinguish whether an accessor
restores a missing position or silently drops it. Compare keys and
estimated values independently.

## 12. Cross-Product Coverage

The paired checks cover native R/TMB at `217a2e6b3408e050da44018af4387ef4a8a3dc96`
and the naming candidate at `870c1414`. This does NOT cover the JuliaCall
bridge or fresh prediction standard errors.
