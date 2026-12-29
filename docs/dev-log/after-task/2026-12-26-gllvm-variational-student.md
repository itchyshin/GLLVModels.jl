# Student-t variational fitting with fixed or fitted degrees of freedom

## 1. Goal

Fit the paired wide Student-t identity model through ordinary
`gllvm` at latent ranks one and two.

## 2. Implemented

Use `student()` with `integration = :va` to estimate a separate
scale and degrees of freedom for each response. Use
`student(df = 4.5)` to fix the degrees of freedom for all
responses. The fixed-df point table keeps the scale rows and
omits the df rows. Rank two retains the full score covariance.

## 3a. Decisions and Rejected Alternatives

The exact public constructor name selects the existing Julia
Student-t marker. The explicit variational route estimates its
response scales and, when requested, its response df coordinates.
Those parameters use separate real blocks in the profiler. The
native Student-t likelihood retains its existing defaults.

## 4. Files Touched

`src/va_student.jl` evaluates the quadrature and conditional
scores. The shared variational profiler handles the two real
response blocks. The constructor, dispatch, API and paired
guide document the explicit workflow. The math note identifies
the pinned R objective and fixed-df map.

## 5. Checks Run

The R pin was `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
The Julia base was `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.
Five paired fits passed 302 focused checks. The largest paired
ELBO difference was 2.12e-8. The largest fitted scale and df
differences were 2.62e-6 and 1.05e-4. Both exact tutorial blocks
ran and rendered with a maximum paired difference of 1.49e-5.
Another 1,132 distinct native and neighboring checks passed.
The strict Julia site verified 16 source hashes, 39 pages, 25
navigation targets, the public constructor and its guide link.
The existing R family, variational fit and score pages were checked.

## 6. Tests of the Tests

The retained-coordinate checks compare the estimated and fixed df paths separately.
Automatic derivatives check the posterior score and both model
blocks. The independent 512-bit comparison covers heavy tails
and the nearly Gaussian limit. The paired fixtures use real
responses and retain a wholly unmeasured unit at its prior.

## 7a. Issue Ledger

Seventeen new scoped cases bring the ledger to 534 verified
cases across 107 of 284 entries. The remaining 177 entries have
no scoped check. Both export and S3 deletion controls detect
missing inventory keys.

## 8. Consistency Audit

The point table keeps `log_sigma_student` and fitted
`log_df_student` in response order. The guide interprets the
latter as `log(df - 1)`. Scale stays on its own coordinate
when df is fixed. Unit labels, the positional view, and the
retained grid count were compared independently.

## 9. What Did Not Go Smoothly

The df gradient loses leading digits near the Gaussian limit
when it subtracts two separately evaluated terms. The new
score evaluates their difference with the existing small-ratio
series. The separate high-precision tests cover this limit.

## 10. Known Residuals

The Student constructor and variational fit are checked for
the identity link. R also accepts log and inverse descriptors,
whose behavior outside this route remains open. The full
package suite, remaining variational families, fixed-effect
VA-Wald and final two-site acceptance remain open.

## 11. Team Learning

When an explicit parameter fixes part of a model, check the
fitted estimate table separately from the objective. A fixed
df still changes the likelihood even though the fitted point
table has no df row.

Memory receipt: D-392 and the GLLVM Student-t variational agent log.
Golden Set: both latent ranks, fixed and fitted df, response
scales, missing cells, and near-Gaussian score accuracy.

## 12. Cross-Product Coverage

Wide Student-t identity variational fits at ranks one and two,
complete or masked real responses, fixed or estimated degrees of
freedom, and conditional score posteriors.

`does NOT cover`

Nonidentity descriptors, other remaining variational families,
fixed-effect VA-Wald, calibration or full two-site acceptance.
