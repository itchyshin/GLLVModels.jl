# Wald intervals for the R Julia engine

## 1. Goal

Read a fitted Gaussian or Poisson model's R Julia-engine Wald
report through ordinary Julia `confint`.

## 2. Implemented

Use `rule = :gllvmtmb_julia` on complete wide Gaussian fits and
the checked ordinary Poisson Laplace fits. It returns a labeled
matrix with method, status and note. Indices and exact terms
preserve the requested order and repeats. A masked Poisson call
takes the original response matrix and training mask.

## 3a. Decisions and Rejected Alternatives

The Gaussian report covers the observation residual SD and
loadings. Native Julia also returns the mean intervals. The R
Julia engine estimates those means but its interval payload
omits them on this route. Select the matching rows from Julia's
fitted-model result and keep its native mean intervals available.

## 4. Files Touched

The ordinary Julia API, the existing interval regression and
the two JuliaCall parity scripts changed. The interval help,
paired tutorial, README and inventory describe the checked route.

## 5. Checks Run

Three genuine JuliaCall fits exercised the Wald and stored
routes at 90% and 95%. The Gaussian report has five terms.
The complete and masked Poisson reports each have eight.
Pinned R and the R naming candidate produced identical tables.
The focused Julia test passed 122 checks.

The 61 neighboring Julia checks passed. The exact R and Julia
tutorial blocks ran in clean sessions and matched their endpoints
within 1.4e-8. The local Julia site rendered all 39 pages, passed
25 navigation targets, and showed the interval help and both
languages' calls on the paired guide.

The R pin is `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
Julia base is `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.
Reference main is `36dde4a1a6b024b360dea3f23d1d3f5eb97668bd`.

## 6. Tests of the Tests

A reordered selector with a repeated term distinguishes an
exact R selection from Julia's native group selection. R
refuses a 95% request for a stored 90% report and recomputes
when Wald is explicitly requested. A Julia unit test gives a
filtered result with finite bounds and an unavailable status
because the full report contains a failed interval.

## 7a. Issue Ledger

Three scoped cases now cover the pinned Julia-engine confint
method. Both inventory deletion controls passed. The ledger
has 869 scoped cases across 161 of 284 keys. Stored Julia
reports, profile, bootstrap and other model classes remain open.

## 8. Consistency Audit

The R output uses exact coordinate labels in both engines.
The paired Gaussian fit and the zero-mean bridge covariance
fit gave the same likelihood and agreed on corresponding bounds.
The chosen report keeps native Julia dispatch on the StatsAPI generic.

## 9. What Did Not Go Smoothly

The exploratory Julia runner initially called the wrong
matrix fitting entry point. It later lacked a qualified Poisson
type, and the first oracle runner imported a dependency directly
from an environment where only the package reexport was available.
The final runner uses the ordinary public workflows and package generic.

## 10. Known Residuals

The checked R fit may store intervals at fit time. The ordinary
Julia fit has no bridge report attached. Its explicit stored
request gives the same refusal as an R bridge fit with no saved
intervals. Profile and bootstrap under the explicit bridge rule
remain open. The general parity audit remains active.

## 11. Team Learning

Check which fitted coordinates the public report actually
includes before deciding which intervals disagree. The Gaussian
comparison needed the native result with its mean rows removed.

Memory receipt: D-392, which preserves established Julia defaults.
Golden Set: same-model Gaussian, complete Poisson and masked Poisson
actual JuliaCall interval fixtures.

## 12. Cross-Product Coverage

This checks the scoped Julia bridge Wald report.

`does NOT cover`

Other families, higher-rank empirical coverage or the full
parity inventory.
