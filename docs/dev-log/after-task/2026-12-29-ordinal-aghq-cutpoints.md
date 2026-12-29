# Point cutpoints for ordinal quadrature

## 1. Goal

Compare the fitted free cutpoints on the same ordinal-probit model
and report them through the ordinary Julia accessor.

## 2. Implemented

The per-response ordinal quadrature fit returns a native copy of its
cutpoint matrix and category counts. The explicit native and R table
formats return free cutpoint estimates with missing standard errors.
The table can also display the finite point estimates of a checked
unconverged fit.

## 3a. Decisions and Rejected Alternatives

Read the integration actually used and the fit verdict before
comparing cutpoints. R and Julia both used the requested quadrature
but failed the three-node fit on this input. The five-node comparison
uses two converged fits. No Laplace covariance is used for quadrature
cutpoints.

## 4. Files Touched

The accessor is in `src/r_api_fit_display.jl`. The paired
`ordinal_aghq_cutpoints` scripts and reader pages describe its scope.

## 5. Checks Run

The fixed input has 480 measured responses and category counts
four, three and four. The Laplace baseline verifies the archived
cutpoints and Wald standard errors. At five nodes the largest fitted
point difference is 0.000078204 and the likelihood gap is below
0.000000050. All 88 focused Julia assertions passed. The ordinary package
ordinal regression also passed all 32 assertions.

## 6. Tests of the Tests

Independently reconstruct the free cutpoints from the packed log
spacings. Compare labels and values separately. Verify missing
standard errors, silence on request, and copies of the native
matrix and counts.

## 7a. Issue Ledger

The five-node result extends the scoped inventory for
`extract_cutpoints`. OC5 remains open for the other fitted classes.

## 8. Consistency Audit

The fixed first cutpoint remains zero and the shorter response keeps
its missing padding in the native matrix. Only free cutpoints appear
in either formatted table.

## 9. What Did Not Go Smoothly

The three-node fits stopped without convergence in both engines.
Their objectives are finite and their routes are identifiable.
The paired estimate claim uses five nodes.

## 10. Known Residuals

The scope label `does NOT cover` applies to quadrature standard
errors, further links, other node counts and structured-rank fits.

## 11. Team Learning

An integration request and the actual fitted integration may differ.
Extract both fields and the fit verdict before classifying a numerical
comparison.

## 12. Cross-Product Coverage

The paired case uses rank-one complete ordinal-probit data. The scope
label `does NOT cover` applies to masked measurements, fresh data,
predictions or interval coverage.
