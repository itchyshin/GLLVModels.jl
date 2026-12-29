# Public AGHQ variance-profile admission

## 1. Goal

Identify the ordinary formula and boundary behavior the existing nested
Poisson AGHQ profile draft needs to match.

## 2. Implemented

The check fits the same pinned 55-unit fixture through the ordinary wide
and long R entry points. It tests the fitted grid anchor with stored
standard deviations on either side of the R floor. A separate Julia
check exercises the public formula methods on the same table.

## 3a. Decisions and Rejected Alternatives

Keep the variance profile with the existing owner draft. The fitted
variance above the floor belongs on the profile grid. Applying a wider
rounding rule would conceal the difference between the two fitted points.

## 4. Files Touched

The scripts, fitted outputs and receipts are in
`../gllvm-runtime/aghq-public-admission-1230/`. The ledger and engineering
log record the result. The source and owner draft are unchanged.

## 5. Checks Run

The ordinary wide and long R fits used 165 measured cells and the nested
Poisson optimizer. They return the same profile grid and status. The
largest pinned likelihood difference on its grid is 1.37e-12. The
ordinary Julia long formula reaches loadings-only AGHQ with 15 nodes
and can count the same measured responses when supplied the data.
The two R builds return ten byte-identical profile rows in the four
boundary controls.

## 6. Tests of the Tests

The boundary test recalculates the likelihood reference on each scratch
copy after moving the stored focal standard deviation. The public R
profiles leave the original saved coefficients and cached optimizer
point intact. Julia's quoted wide formula refuses the AGHQ keyword
with or without an explicit unique-variance request.

R omits the fitted grid point at standard deviations of 0.99e-6 and
1e-6, and keeps it at 1.01e-6. Setting R's saved focal standard deviation
to the draft's above-floor value reproduces all three Julia grid
points and their statuses, including `better_than_fit` at zero.
The maximum profile NLL difference at those points is 2.69e-10.

## 7a. Issue Ledger

The `aghq_psi_profile` export remains with the archived
`2ebd3eacd` draft. Ordinary nested Julia formula admission, a
comparable fitted boundary and loadings-only admission remain open.
The focused grid and status differences arise from the saved fit.

## 8. Consistency Audit

The R nested optimizer flag permits the profile on this fixture. The
public fit-health verdict remains `not_converged`. Julia's
loadings-only result is useful as an admission control for a different
model and carries no nested variance-profile evidence.

## 9. What Did Not Go Smoothly

The first boundary comparison kept a coefficient name on one expected
numeric vector. The corrected check compares the grid values. The
first Julia check also called `nobs` without the response, which the
public fit refuses when the training data were not retained.

## 10. Known Residuals

No owner source was changed. The final package and site checks await
the integrated candidate.

## 11. Team Learning

Check whether the stored estimate reached its solver floor before
deciding how a boundary value belongs on a profile grid. Use the
objective recomputed at that stored point when checking profile status.

## 12. Cross-Product Coverage

The check covers the specified native R nested fit and Julia formula
admission. It does NOT cover interval calibration or additional AGHQ
families.
