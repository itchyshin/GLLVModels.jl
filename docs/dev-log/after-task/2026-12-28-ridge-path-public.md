# Formula loading ridge path

## 1. Goal

Pair the ordinary Gaussian formula ridge sweep with the pinned R wrapper.
Match the penalty order, loading and communality summaries, and the
unpenalized likelihood at the fitted parameters.

## 2. Implemented

The public Julia ridge path takes complete wide and long Gaussian formulas
with response intercepts and a loadings-only unit term. It accepts numeric
unit weights on the original input rows. The long path accepts the
response selector and its compatible trait spelling.

Every requested scale is passed to the native matrix sweep. The returned
rows retain duplicate scales and preserve the response order for the
chosen formula layout.

## 3a. Decisions and Rejected Alternatives

The complete-unit model has one common covariance matrix and a free mean
for every response. Its fitted means are the response sample means at
every penalty scale. The formula entry subtracts those means before
calling the zero-mean matrix sweep. That takes the profiled mean out of
the objective without changing the covariance penalty.

The finite penalty is the loading sum of squares divided by twice the
square of the scale. The reported likelihood excludes this penalty.

## 4. Files Touched

The ordinary formula adapter lives in `src/r_api_ridge_path.jl`.
The paired oracle checks the formula result and the underlying objective.
The guide and API help explain the formula and matrix entries.

## 5. Checks Run

All 40 paired checks and both clean tutorials passed. The native suite had 207 passes and the known rank-zero error-text failure, reproduced without the new overloads. The local Julia site passed 39 rendered pages and 25 navigation targets. The paired guide, exact help signature, download and report links were checked.

R oracle 217a2e6b3408e050da44018af4387ef4a8a3dc96.
Julia branch codex/api-ledger-1226 at
f2655ddc089f1619e3d5a03acbbef1c1f2571f16 plus local changes.

## 6. Tests of the Tests

Reverse the long input rows and request a different wide response order.
Compare the row keys before comparing the numerical reports. Reconstruct
the Gaussian covariance and the penalty at the R fitted coordinates.
Check the centered native matrix call against the formula call.

## 7a. Issue Ledger

The inventory has 1,176 scoped cases on 250 of 284 pinned entries.
The name inventory deletion controls passed.

## 8. Consistency Audit

The R oracle and naming candidate produced byte-identical fixtures.
The guide likelihoods agree within 3.1e-7. At the shared coordinates
the reproduced likelihood agrees within 1.8e-13. The penalty and
the unpenalized likelihood are checked separately.

## 9. What Did Not Go Smoothly

The existing matrix suite fails one rank-zero error-text assertion.
The same error was reproduced after deleting both formula overloads
in a fresh test process. The separate draft #2282 has the rank-zero
guard in the matrix loop. The matrix source has no local change.

## 10. Known Residuals

Other families, weighted objectives, incomplete grids, covariate fits,
and the R ridge print classifier remain separate cases. The full package
suite is still an open gate.

## 11. Team Learning

Profile the response intercepts before comparing formula-based MAP fits
with a zero-mean matrix fit. Compare the data likelihood separately
from the penalty and the optimizer's stopping point.

Memory receipt: D-392 and the local 2026-12-28 AGENT_LOG entry.
Golden Set: two finite scales, a duplicate scale, the ML endpoint,
response ordering, and shared-coordinate penalty replay.

## 12. Cross-Product Coverage

The gate label `does NOT cover` applies to weighted and incomplete
ridge models, the separate print method, and the closing-run matrix
changes.
