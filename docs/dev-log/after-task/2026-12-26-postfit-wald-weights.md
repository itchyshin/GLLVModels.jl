# Laplace response arguments and weighted counts

## 1. Goal

Explain how to supply the training response and count cells in a weighted fit.

## 2. Implemented

One-argument `vcov` and `stderror` now explain how to supply Y. The matrix
forms of `nobs` and `bic` accept an explicit weight matrix.

## 3a. Decisions and Rejected Alternatives

Each observed positive-weight cell contributes one to the count. Summing
fractional weights would change the count when weights are rescaled. For a
weighted Poisson fit, only the explicit weights call uses the stored weighted
objective. Ordinary likelihood comparisons still raise an error.

## 4. Files Touched

The methods live in `src/postfit.jl`. The Poisson and fit_gllvm docstrings,
README, quick start and `test/auto/test_w19a_postfit_vcov_stderror_nobs_weights.jl`
cover the calls.

## 5. Checks Run

Kohaku, Julia 1.12.7. All 2,783 assignment checks and 54 focused assertions passed. Nine existing regression files passed 1,296 assertions before the final QuadraticFit message and its two focused checks. The report structure passed separately. An existing Totoro checklist lacks a gate ID and blocked repository-wide validation.

## 6. Tests of the Tests

The first run caught three calls into the existing weighted likelihood guard.
The final tests compute the score directly and require the old refusals.
They also check six existing dispatch routes and reject invalid weights
even in masked cells.

## 7a. Issue Ledger

Refs #1584, #1585 and #1538. The other extractors remain separate.

## 8. Consistency Audit

Rose verdict for the draft scope is OK. The quick start and both fitter
docstrings distinguish weighted scoring from ordinary likelihood inference.

## 9. What Did Not Go Smoothly

The first package load lacked a resolved Optim dependency. Instantiating the
Kohaku project fixed it.

## 10. Known Residuals

The caller supplies the training weights. Changing them at extraction time
changes only the count. The method does not refit the model.

## 11. Team Learning

Check the integer-count BIC method before using it as a reference for a new
fit type. It calls the ordinary likelihood accessor.

## 12. Cross-Product Coverage

In gllvmTMB, `R/methods-gllvmTMB.R` counts zero-weight observations in
`nobs` and excludes them in `.gllvmTMB_bic_n`. The explicit Julia weight
keyword follows the latter rule. This check does NOT cover live R comparisons,
the full Julia suite, Aqua, JET, allocations, benchmarks or a Documenter build.
