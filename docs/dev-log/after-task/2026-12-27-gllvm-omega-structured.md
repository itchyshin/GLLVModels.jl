# Named Gaussian kernel and phylogenetic covariance

## 1. Goal

Compare the combined response covariance from an ordinary Gaussian
kernel fit or an intercept-only phylogenetic tier with pinned R.

## 2. Implemented

Julia's `extract_Omega` now returns the named report for one
Gaussian kernel and for an intercept-only phylogenetic tier.
The report accepts automatic `phy` selection or the fitted
kernel name. It preserves the selected order and sums repeated
requests. Both axes use the supplied fitted response labels.

## 3a. Decisions and Rejected Alternatives

The phylogenetic report uses the fitted loading Gram. The provider
matrix governs dependence among groups in the fit. A nonconstant
provider diagonal distinguishes these quantities. The covariance
report omits Gaussian observation variance and shows the residual
split when `link_residual` is automatic.

## 4. Files Touched

The methods are in `src/r_api_extractors.jl`. Paired tests are in
`tools/r_oracle/omega_structured.R` and `.jl`. The parity guide
has the ordinary Julia and R fitting and extraction calls.

## 5. Checks Run

571 paired checks passed across one latent, dependent and independent
Gaussian kernel fit and one bare phylogenetic fit. They compare
likelihood, both named axes, covariance, correlations, tier choices,
and notes. The tutorial ran with 16 matched response pairs and a
largest covariance gap of 1.43e-6. Both tutorial pages rendered.

The prior paired covariance and residual split checks passed 691
assertions. The local Julia site verified 50 source hashes,
39 rendered pages, 25 navigation targets, the paired examples
and the existing R reference.

R pin `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
Julia base `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.
Reference main `36dde4a1a6b024b360dea3f23d1d3f5eb97668bd`.

## 6. Tests of the Tests

A repeated fitted source tests that each requested term contributes
once. An explicitly absent within-unit tier results in a zero
covariance and undefined correlations. The nonconstant provider
diagonal would expose row or group scaling in the response report.

## 7a. Issue Ledger

Four new cases bring the ledger to 820 scoped cases across 135 of
284 entries. Another 149 have no scoped case. Both inventory deletion
controls passed.

## 8. Consistency Audit

The paired example uses `gllvm` in Julia and `gllvmTMB` in R.
Both formulas use `responses(...)`. The R rule explicitly selects
the named Julia report, and existing Julia covariance methods
continue to serve their fitted scale.

## 9. What Did Not Go Smoothly

Reading numeric columns into mixed-type vectors changed how the
Julia formula handled the predictor. With numeric predictor and
response vectors and string group labels, the likelihoods and
covariances matched the pinned fits at the original tolerances.

## 10. Known Residuals

The checks cover one fitted kernel at a time. Multi-source reports,
augmented intercept–slope covariance, and mixed response families
remain open. The precision fitter is an existing Julia fitting path.
The new ordinary `gllvm` example uses the named dense kernel.

## 11. Team Learning

Check fitted schema before comparing covariance. A mixed-type CSV
column can change the design despite containing the same printed values.
Compare a kernel loading Gram separately from covariance among units.

Memory receipt: D-392 and the pinned structured covariance evidence.
Golden Set: one nonconstant provider, named and automatic kernel tiers,
repeated requests, absent covariance and exact notes.

## 12. Cross-Product Coverage

Checked Gaussian latent, dependent and independent dense kernels
and one bare phylogenetic fit.

`does NOT cover`

Multiple structured sources, augmented covariance, mixed families,
or full-inventory verification.
