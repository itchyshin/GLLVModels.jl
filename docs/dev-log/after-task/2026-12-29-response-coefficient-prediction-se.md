# Training prediction errors for Gaussian response coefficients

## 1. Goal

Match the pinned R prediction standard errors for the checked Gaussian
IID, dense-kernel and slope-only response coefficient models.

## 2. Implemented

Julia accepts `se = true` when fitting these formulas. Use
`predict(fit; se_fit = true)` to obtain the fixed-effect standard error
for each training row. Both training prediction choices use the same
standard errors. Fresh rows retain point prediction.

## 3a. Decisions and Rejected Alternatives

Keep the established point-only Julia fit as the default. Compute
curvature only when requested. The coefficient block of the inverse
joint information accounts for the fitted variance parameters. The
prediction derivative uses the fixed design and holds the fitted
response-column effects fixed, as pinned R does.

## 4. Files Touched

The fit and prediction methods, paired R and Julia checks, native
regression, parity guide, API reference and README were updated. The
verified cases ledger and CP3 record name the covered prediction scope.

## 5. Checks Run

Six pinned R fits and Julia equivalents passed 249 paired checks.
Another 65 native checks passed. Across 12 prediction tables the
largest standard error difference was 1.46e-7. A spatial mesh spot
check matched within 8.89e-9. The exact guide ran in fresh R and Julia
processes and rendered both snippets. Its 288 keyed pairs match within
2.1e-9. Both inventory deletion controls and the reader source check
passed. Logs are in `../gllvm-runtime/response-coefficient-se-1229/`.

## 6. Tests of the Tests

The R oracle reconstructs each standard error from the fitted fixed
design and fixed-coefficient covariance, independently of the
prediction helper. Training and fresh row counts differ, and drop
and include are both exercised. The paired check compares training
key order and error values and verifies that enabling covariance
preserves points and likelihood. A capped Julia fit with indefinite
information preserves its points and reports a warning and missing
errors. A controlled pinned R fit with that information status
returns the same unavailable result.

## 7a. Issue Ledger

CP3 is checked for its three fitted routes. The prediction case brings
the ledger to 1,294 cases across 275 of 284 pinned API keys. The nine
assigned keys remain open.

## 8. Consistency Audit

Both Julia argument spellings return their documented column names.
The fit opt-in leaves point predictions and likelihood unchanged in
the six replayed fits. Training errors use fixed-effect uncertainty
for both Gaussian output scales. Rose found the initial NaN versus NA
representation difference. The capped Julia test now checks missing
values directly.

## 9. What Did Not Go Smoothly

The first bundled replay reused the fresh comparison variable inside
the training check. The complete replay passed after
giving the training reference its own variable. The sparse spatial source
uses first derivatives with CHOLMOD, so its joint information uses
finite differences of those derivatives.

## 10. Known Residuals

Fresh data has point prediction. This check does not extend to
prediction intervals or claim calibrated coverage. The final package
run and both site builds are reserved for the integrated revision.
The report passed its structure check. The repository-wide validator
encountered a malformed gate in the separate Totoro T4 P6 grid ledger.

## 11. Team Learning

When two prediction modes give different estimates, compare their
uncertainty columns independently. Fixed-effect uncertainty can be
identical for both.

## 12. Cross-Product Coverage

The paired check covers the three named response coefficient fits
under both missing-response policies. The spatial mesh was a spot
check. The scope does NOT cover the other API keys or release signoff.
