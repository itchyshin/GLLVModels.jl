# Retained latent scores and loadings

## 1. Goal

Expose fitted unit scores and response loadings through the ordinary
Julia API for the checked retained count and Gamma fits.

## 2. Implemented

`getLV`, `getLoadings`, `extract_ordination`, `extract_latent_scores`
and `extract_loadings` now accept these retained fits. The reports use
fitted response labels and unit order. The mean component is zero in
the checked intercept models. Rank-zero fits and absent tiers return
`nothing`.

## 3a. Decisions and Rejected Alternatives

Raw signs come from the Julia fit. Explicit `loading_signs` aligns
axes when comparing independently fitted coordinates. Varimax and
promax order and anchor the axes together. Wide drop removes a wholly
unmeasured unit from the score report. Long drop, and include in both
layouts, retain that unit with zero score. Existing matrix calls
continue to use their original methods.

## 4. Files Touched

The methods are in `src/r_api_count_missing.jl`. The paired fixture
and checker are `tools/r_oracle/retained_getlv.{R,jl}`. A native
Poisson regression is in `test/auto/test_retained_latent_scores.jl`.
The paired guide is in `docs/src/gllvmtmb-parity.md`.

## 5. Checks Run

The R reference is gllvmTMB `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
The pinned and response-naming libraries produced 154 byte-identical
files from 17 converged fits. The rank-one cases cross wide and long
data with include and drop for Poisson, grouped binomial, NB1 and
Gamma. An independently fitted NB2 sentinel uses two axes and 400
observed responses.

Julia 1.13.5 passed all 783 paired assertions and 19 native
regressions. At independently fitted rank-two coordinates, varimax
and promax score and loading gaps stayed below 1.78e-5 and 5.75e-6.
At the same R coordinates both rotations agree within 4.22e-15 on
scores and 7.50e-16 on loadings. The copied paired examples agree
within 3.94e-9 on log likelihood, 3.91e-6 on the first anchored score
and 3.90e-6 on the response-a loading. The Julia example ran with
Rscript absent from its PATH.

The strict Julia site rendered 39 pages and verified 26 navigation
targets, the new guide and public help, and 679 exact build inputs.
The retained R site still matches all 382 source inputs and 369
rendered pages. The ledger deletion controls passed. Logs and input
manifests are in `../gllvm-runtime/retained-getlv-1229/`.

## 6. Tests of the Tests

The fixtures independently shuffle the wide units and long rows.
The wide response columns are reversed. The explicit order option
reverses the fitted score rows without changing their values. The
test verifies rotated scores and loadings separately because either
rotation preserves the fitted latent contribution.

## 7a. Issue Ledger

TF9 records the fitted point-score and loading contracts. TF10
retains marginal score uncertainty as open. The ledger now has
1,271 scoped cases across 273 of 284 pinned keys. The methods are confined
to the retained wrapper. Closing-run #2081 edits the existing core
extractor files and retains its ownership.

## 8. Consistency Audit

The paired scripts check likelihoods, unit membership, axis labels,
loading covariance, and the fitted contribution separately. A
read-only review compared the R axis convention with the reused
Julia rotation helper. R's unique partial argument matching is
still a separate compatibility detail.

## 9. What Did Not Go Smoothly

The first rank-two test applied an entry tolerance to the matrix
norm. The corrected test measures the maximum absolute gap in the
keyed cells and keeps the same numeric limit. Its rotation check
also compares the two component matrices at the same R coordinates.

## 10. Known Residuals

R's marginal score standard errors include fitted-parameter
uncertainty and were finite on all 17 fixtures. Julia's retained
point-score methods report that marginal uncertainty is unavailable.
A separate pinned Poisson proof inverts the joint precision and
reconstructs the same errors from its blocks to within 2.22e-16.
A standalone likelihood and score calculation matches those errors
within 8.89e-8. This is evidence for the next Julia implementation.
The broader full-candidate test and package-wide checks remain open.

## 11. Team Learning

Check the orientation-invariant latent contribution and the
reported rotated coordinates separately. A wrong choice of rotation
can preserve the contribution. File-specific preflights and input
manifests also keep these checks separate from other extractor work.

## 12. Cross-Product Coverage

The label `does NOT cover` applies to marginal score SE, additional
fit classes, release readiness and DRM model behavior.
