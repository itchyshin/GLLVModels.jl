# Fresh simulation for retained grouped responses

## 1. Goal

Use ordinary simulation on new rows for retained NB1, NB2, Gamma
and Beta fits. Check response-specific dispersion and fitted unit
modes with repeated keys and unseen or missing unit labels.

## 2. Implemented

Fresh simulation uses the same response lookup and conditional
predictor as the public prediction call. Each draw uses the
selected response's fitted size, shape or precision. Unit
labels that are unseen or missing use the fixed predictor.
A repeated row receives a separate observation draw.

## 3a. Decisions and Rejected Alternatives

Both values of the conditioning flag use the same fresh predictor,
as in pinned R. Simulation accepts the usual retained long table
and preserves its row order. For a single fresh row it keeps R's
single-column result. The existing training stream stays available.

## 4. Files Touched

The fresh prediction and draw methods are in
`src/r_api_count_missing.jl`. The paired scripts, native test,
existing simulation regression and reader guide cover the new path.

## 5. Checks Run

Pinned native R at `217a2e6b3408e050da44018af4387ef4a8a3dc96`
and the response-naming runtime returned the same 32 tables.
The test fits both layouts under include and drop. For each fit
it compares six incoming rows and five draws, then checks one
fresh row in isolation. The fit uses rank zero for NB2 and
rank one for NB1, Gamma and Beta. All 256 paired, eight package
and 162 neighboring fresh count simulation checks passed. All
782 assertions in the existing training simulator replay passed
after correcting the test helper name. The
largest continuous draw difference was 1.97e-6. The rendered
Beta guide matches within 2.11e-7 across 40 draws.

## 6. Tests of the Tests

The pinned oracle reconstructs each draw directly at its fitted
coordinates. The Julia replay checks the selected response
dispersion independently of the seeded output. It also verifies
the caller RNG, singleton shape and unknown-response errors.

## 7a. Issue Ledger

TF21 records the verified fresh grouped-family route. The existing
nine assigned API keys retain their current owners. The four new
scoped cases bring the ledger to 1,386 across 275 of 284 keys.

## 8. Consistency Audit

The fitted dispersion is keyed by response. Julia accepts the same
canonical input label on both layouts, while the R wide prediction
table uses the fitted synthetic label. The official guide shows
that spelling and gives both layout calls.

## 9. What Did Not Go Smoothly

The first Julia oracle compared the fresh string labels directly
to fitted symbol labels in the dispersion assertion. Normalizing
the labels fixed the check. Draws and point predictions had already
matched. The older training oracle still called the former
internal helper for report rows. It now calls the same helper as
the public training simulator.

## 10. Known Residuals

This report does NOT cover nonfinite dispersion, grouped structures
beyond the checked fits, or the final integrated package and site checks. The source
manifest accounts for all 55 changes since the frozen package
sweep across 3,066 current inputs.

## 11. Team Learning

Keep the labelled dispersion check separate from the mean and seed
comparison. Reordering fresh rows can expose a parameter lookup
that accidentally follows the training row order.

## 12. Cross-Product Coverage

The reference is native R/TMB in the clean and naming runtimes.
This report does NOT cover R JuliaCall simulation on fresh data.
