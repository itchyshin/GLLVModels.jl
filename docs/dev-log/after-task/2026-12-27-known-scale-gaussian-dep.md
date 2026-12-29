# Full Gaussian unit covariance with a known observation SD

## 1. Goal

Fit the same complete one-vector-per-unit Gaussian `dep()` model in R
and Julia when the observation SD is known.

## 2. Implemented

Ordinary Julia `gllvm` accepts `dep(1 | unit)` for wide data and
`dep(0 + response | unit)` for long data. The required explicit
argument is `known_sigma_eps`. The fit stores the estimated unit
covariance and the fixed observation scale. The named covariance
and variance-share reports expose those components.

## 3a. Decisions and Rejected Alternatives

The sample covariance determines the fitted marginal covariance. Its
eigenvalues are bounded below by the known observation variance.
The fit decomposes the centered data directly to retain small
variance directions and applies the known floor to structural
null directions. The reported model
dimension counts the full symmetric unit covariance and the response
intercepts. The known observation SD adds no fitted coordinate.

## 4. Files Touched

`src/r_api_dependent_gaussian.jl` implements the fit and its point
reports. `src/r_api.jl` dispatches the formula, and
`src/r_api_independent_gaussian.jl` supplies the shared complete-grid
parser. `src/r_api_extractors.jl` reports its labelled covariance.
The pinned runners are `tools/r_oracle/known_scale_gaussian_dep.R`
and its Julia companion. The README, fitting help, parity guide and
extractor guide show this workflow.

## 5. Checks Run

All 305 known-SD checks, 1,241 independent Gaussian checks and
99 nearby native checks passed. Both pinned R and the naming
candidate produced identical numeric fixtures and refused zero
and invalid scales. The paired covariance gap was at most
7.53e-8 and the largest likelihood gap was below 2e-12.

The exact paired guide ran in clean R and Julia sessions. Both
layouts agreed on 256 measurements and 14 fitted parameters.
The largest likelihood gap was 4.41e-10 and the covariance gap
was 9.48e-7 with the default R optimizer.

All 39 Julia pages rendered locally. The audit checked both
layouts, the named covariance help, the data download and 25
navigation targets. The existing R candidate passed its 369-page audit.

R source pin `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
Julia base `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.

## 6. Tests of the Tests

The paired fixtures distinguish likelihood, covariance, named
shares and fitted counts. The highest supplied SD activates the
covariance bound. A control with a higher SD gives zero unit
covariance, a finite marginal likelihood and undefined correlations.
Rescaling every response and the known SD by 1e80 preserves fitted
correlations and variance shares. Tests with nearly collinear responses and more responses than
units verify a small nonzero direction and a structural zero.
Both R inventory deletion controls
and the altered runtime source control failed as expected.

## 7a. Issue Ledger

Nine new scoped cases cover `dep`, `VP`, both covariance reports
and five likelihood, criterion and count methods. The ledger has 970 cases
over 185 of 284 pinned keys. Ninety-nine keys still have no scoped
case.

## 8. Consistency Audit

The independent reviewer found a lost covariance direction and
an extractor dispatch that assumed a separate diagonal field.
Both cases have focused regression coverage. The independent
Gaussian formulas keep their existing
separate and shared variance results. Named response and unit
orders, both layouts and all 256 measurements were checked. The
physical R checkout advanced independently. The runtime guard
now checks the archived source against the original Git pin and
compares the installed shared library with the archived build.

## 9. What Did Not Go Smoothly

The pinned R fit reported positive-definite numerical information
even when the direct constrained estimate is at the covariance
bound. The likelihood and fitted covariance still agree. The
point-estimate evidence does not establish comparable diagnostics
or Wald intervals.

## 10. Known Residuals

Prediction, inference and convergence reporting remain open for
this route. Declared long factor levels and repeated units need
separate checks. With the observation scale omitted, multiple
pinned R optimizer results share the same likelihood while moving
variance between the unit and observation components. The full
Julia suites and the overall acceptance gates remain open.

## 11. Team Learning

A clean checkout at another revision is a different source from
the installed oracle. Verify the source archive and compiled
library as well as the inventory pin. For conditional predictions,
compare estimates by unit and response before checking output
order. The pinned R long report follows the input row order.
On the checked interior route, R uses the fixed-mean SE for both
conditional and fixed-only point reports.

Memory receipt: D-392 and the GLLVM route manifest.
Golden Set: two layouts at three known SDs, one active bound,
unit covariance, shares and measured and fitted counts.

## 12. Cross-Product Coverage

The paired fits use Gaussian responses, response intercepts,
complete grids, one independent unit per response vector and
a supplied observation SD.

Does NOT cover weighted and missing data, repeated units, the
omitted-scale model, uncertainty, prediction or diagnostics.
