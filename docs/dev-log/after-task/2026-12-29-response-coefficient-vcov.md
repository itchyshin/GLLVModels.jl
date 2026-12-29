# Fixed covariance for Gaussian response coefficients

## 1. Goal

Make fixed-effect covariance available through ordinary `vcov` on the
checked Gaussian response-coefficient fits.

## 2. Implemented

Fit with `se = true`. The returned covariance follows the fitted
coefficient order on both axes. `vcov(fit; corr = true)` uses the same
block, and `stderror(fit)` returns the square roots of its diagonal.

## 3a. Decisions and Rejected Alternatives

Use the fixed-effect block of the inverse joint observed information
for both covariance and training prediction errors. The fit still
computes uncertainty only on request. A non-positive information
matrix produces a warning and missing entries. A point fit with
standard errors skipped refuses covariance.

Shinichi's 29 December decision, relayed through the DRM lane,
parks MSPL development. Keep the existing R/TMB and Julia
defaults. Supported priors and penalties define their own fit.

## 4. Files Touched

The covariance method, pinned precision-source and native tests,
paired example, API reference, README, inventory and prior scope
notes were updated.

## 5. Checks Run

The precision-source replay passed 186 Julia checks including 40
new covariance checks. Another 71 native and 249 previous prediction
checks passed. The largest fixed covariance difference across five
paired fits was 3.07e-8. Both copied tutorial snippets ran and rendered
locally. Their twelve matrix entries agree within 3.07e-8. The reader
source check and inventory deletion controls passed. Logs and the
copied snippets are in `../gllvm-runtime/response-coefficient-vcov-1229/`.

## 6. Tests of the Tests

Compare both coefficient axes, the named elements, correlation and
the reported fixed standard errors. The R oracle separately checks
the fitted covariance against the stored free fixed-coefficient
block. The capped Julia fit keeps its labels when every covariance
entry is missing. A controlled R fit with the corresponding
information flag returns the same unavailable result.

## 7a. Issue Ledger

The verified inventory has 1,295 cases across 275 of 284 API keys.
The precision inference entry records the five checked models.
The nine other keys remain assigned. The exact #2065 CI failure is
in its own slope recovery fixture.

## 8. Consistency Audit

Rose verified that the Gram matrix of the triangular solve gives the
fixed block of the inverse joint information. The regression tests
confirm that requesting uncertainty leaves the fitted estimates and
likelihood unchanged for all five cases.

## 9. What Did Not Go Smoothly

The first scratch comparison used an unqualified `coefnames`. The
qualified call verifies the same ordering without assuming an export.
The complete replay passed after that change.

## 10. Known Residuals

The covariance evidence is limited to the checked Gaussian fits.
Broader coefficient intervals and other classes still require their
own evidence. Both complete site builds and package verification
remain for the integrated revision.

## 11. Team Learning

A covariance report can reorder rows or columns independently.
Exercise both named axes before comparing the numbers.

## 12. Cross-Product Coverage

Pinned TMB and Julia match on dense and sparse precision, pedigree,
estimated phylogenetic precision, and a supplied tree. The scope
does NOT cover posterior interval calibration or all source models.
