# Ordinary Julia replacement for the deprecated R wide helper

## 1. Goal

Verify that the ordinary Julia wide formula can replace
`gllvmTMB_wide()` on a complete Gaussian matrix, including
the fitted intercept and covariance output.

## 2. Implemented

Ordinary `coef` now returns a copy of the fitted intercepts
from the response-specific diagonal Gaussian fit. The parity guide
shows how to turn a matrix with units in rows into a wide table
for `gllvm`. This reuses the existing Julia fit.

## 3a. Decisions and Rejected Alternatives

Use the single ordinary Julia fitting verb. The fit passes
rank one and `unique = true` explicitly to match the checked R
helper. Both fits use the same fixed observation-residual SD.
Compare the implied unit covariance separately from that SD.

## 4. Files Touched

The coefficient accessor is in `src/r_api.jl`. Paired checks
are in `tools/r_oracle/gaussian_wide_helper.R` and `.jl`.
The README, Julia API help and parity guide describe the call.
The neighboring hurdle formula uses its explicit measurement
mask when `silent = true` to suppress the mask message.

## 5. Checks Run

Four tables matched byte for byte across the pinned R and
response-naming builds. The deprecated R helper warns and
agrees with the ordinary R formula. The Julia likelihood
agreed within 6.03e-9, the largest intercept difference was
1.58e-6, and the largest unit covariance entry difference
was 3.51e-6.

All 10 focused paired checks, 75 native regressions and 70
adjacent hurdle checks passed. The local Julia site passed 67
source hashes, 39 rendered pages and 25 navigation checks.
The rendered migration example and its pinned R help passed.

R is pinned to `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
Julia base is `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.
Julia reference main is `36dde4a1a6b024b360dea3f23d1d3f5eb97668bd`.

## 6. Tests of the Tests

The tests match all 288 measured cells, the response names
and coefficient order, and the fixed residual SD. Mutating
the returned coefficient vector must leave subsequent calls
unchanged. The covariance checks use named axes.

## 7a. Issue Ledger

The new case covers one additional inventory key. The ledger
has 865 scoped cases across 159 of 284 keys. Another 125 keys
have no scoped case. Both deletion checks passed.

## 8. Consistency Audit

The existing shared-residual `coef` method and the underlying
Gaussian fit retain their existing behavior. The wide matrix helper
remains the R reference, and the Julia guide uses `responses` and
`unit`.

## 9. What Did Not Go Smoothly

The initial wide Julia fit had the expected intercepts and
covariance, but the ordinary coefficient method was absent.
An early assertion applied the per-entry tolerance to an
entire matrix norm. The checked test now measures each entry's
error against the same threshold.

## 10. Known Residuals

The checked legacy matrix migration covers complete unweighted
Gaussian data, no fixed covariates and explicit rank one.
Legacy weighting, missing-cell, REML and phylogenetic variants
remain open. The full parity inventory and package suites
remain open.

## 11. Team Learning

A successful fit is insufficient evidence for a migration.
Check every public reader the workflow needs. Here the missing
reader was the ordinary coefficient method.

Memory receipt: D-392 and the GLLVM parity handoff.
Golden Set: the deprecated and ordinary R fits, the Julia
replacement, a labeled covariance matrix and the coefficient
copy check.

## 12. Cross-Product Coverage

Scope is one complete Gaussian matrix workflow, with the same
model and explicit rank across R and Julia.

`does NOT cover`

Other matrix models, legacy missingness and weighting,
interval inference or publication.
