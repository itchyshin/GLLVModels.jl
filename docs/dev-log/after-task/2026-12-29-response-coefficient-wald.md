# Fixed-effect Wald intervals for Gaussian response coefficients

## 1. Goal

Expose ordinary `confint` for fixed coefficients on the verified
Gaussian response-coefficient fits. Check retained missing outcomes
and reuse the covariance already computed by `se = true`.

## 2. Implemented

The fitted result accepts fixed names, one-based positions and
`b_fix[k]` selectors. Ordinary names and positions preserve repeats.
The R target labels follow the fitted order and collapse repeats,
as in pinned R. The method reuses `stderror` and the existing named
confidence matrix.

## 3a. Decisions and Rejected Alternatives

Use Wald by default for this newly available Julia fit method. The
paired calls specify Wald explicitly because the R generic has other
interval methods. The new method uses the fixed-effect block of the
joint observed information. A fit made without that covariance gives
the existing instruction to enable standard errors.

## 4. Files Touched

The fit-level method lives in `src/r_api_response_kernel.jl`. The
paired scripts, package regression, API reference and reader guide
cover the call. The detailed artifacts are in
`../gllvm-runtime/response-coef-fixed-wald-1230/`.

## 5. Checks Run

Both R builds produced 24 byte-identical tables across six models.
All 110 paired Julia assertions ten focused package checks and 74 neighboring response-kernel
assertions passed. The largest endpoint gap was 5.17e-7. The exact rendered
guide's four printed endpoints agree within 5.22e-9.

## 6. Tests of the Tests

Compute the bounds independently from the fitted estimates and
covariance in both languages. Use a repeated numeric selector, a
repeated coefficient name and a reordered target-label selection
to distinguish the two ordering conventions. Check the error on a
fit with skipped uncertainty.

## 7a. Issue Ledger

CM4 records the three fixed-interval routes. The inventory now has
1,389 scoped cases across 275 keys. The nine assigned keys remain
with their existing owners.

## 8. Consistency Audit

The calls use the existing fixed covariance and names. Missing
outcomes are excluded from the likelihood under both policies.
The guide shows matching explicit method and level in R and Julia.

## 9. What Did Not Go Smoothly

An early R probe showed that repeated ordinary selectors survive but
direct target labels are reduced to the fitted target inventory.
The paired fixtures now exercise those cases separately.

## 10. Known Residuals

The final integrated package and site checks still await the frozen
revision. The current package manifest has 3,067 inputs and 56
differences from the frozen suite, each linked to a focused receipt.

## 11. Team Learning

Retained covariance can support a new reporting signature without
refitting the model. The public test should still check the output
names and selector order, even when the interval formula is simple.

## 12. Cross-Product Coverage

This proof covers native R and ordinary Julia fixed-effect Wald on
the checked IID, dense-kernel and slope-only Gaussian fits. It does NOT cover likelihood profiles, covariance-target intervals or
JuliaCall bridge reports for these models.
