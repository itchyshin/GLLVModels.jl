# Retained missing responses on exact Gaussian paired kernels

## 1. Goal

Match the pinned R missing-response policy through ordinary Julia
gllvm for the exact Gaussian two-kernel model.

## 2. Implemented

With include, the likelihood uses the measured principal submatrix
of the full sampling covariance. The input covariance is validated
before subsetting. Both layouts keep missing response positions in
training predictions. The model frame, model matrix, counts, and
likelihood use measured rows. Omitting the control drops missing responses.

## 3a. Decisions and Rejected Alternatives

Store the prediction rows and fixed design separately from the
measured frame and design. Apply the covariance mask to both axes.
Check kernel separability on the measured units within each
response. A difference confined to a wholly unmeasured unit cannot
separate the two unique variances. Use a second deterministic start
for masked rank-one fits and keep the better converged result.

## 4. Files Touched

The exact formula fit and public help, paired R and Julia oracles,
native regression, parity guide, API and structured-dependence
pages, and the verification ledger.

## 5. Checks Run

212 paired assertions and 622 exact-kernel regression assertions
passed. The clean paired guide checked 17 include results and 29
neighboring results. The native and neighboring runner passed 283
assertions.
The pinned and candidate R runs include a single missing outcome,
a wholly unmeasured unit, and a case without known sampling
covariance.

The fresh Julia site verified 39 pages, 25 navigation targets,
both retained-response formulas and the reference links. The
existing 369-page R site passed its audit. Three clean README checks
confirmed matched counts, likelihood and covariance for the new
long and wide quick-start blocks. The package-wide
tests remain in the broader acceptance ledger.

R pin `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
Julia base `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.

## 6. Tests of the Tests

Check measured counts, model frame, both covariance components,
prediction keys, and a covariance with off-diagonal entries.
The include route refuses a sampling matrix already restricted to
measured rows. It also refuses an indefinite full matrix if the
negative direction is entirely missing. Nonfinite weights on
missing positions are ignored. A wide weight on a unit with any
measured response must be finite. A finite zero in include still
refuses under the unit-weight requirement.

## 7a. Issue Ledger

Five scoped records cover the missing control, sampling covariance,
predictions, model frame, and design. The ledger has 1009 cases on
193 of 284 keys. Both pinned name deletion controls passed.

## 8. Consistency Audit

With all three responses missing for one unit, each include layout
predicts 72 positions and fits 69 measurements. Drop gives the same
likelihood on those measurements. Both policies refuse a declared
response with no measured data, and include refuses two kernels
whose measured blocks are proportional for any response.

## 9. What Did Not Go Smoothly

The first clean tutorial ran to a Julia solution 0.291 likelihood
units below the pinned R fit. A second start recovered the pinned
likelihood. On the off-diagonal fixture, R with one start also
selected a worse optimum. R with three starts and Julia found
the same higher likelihood. The comparisons retain their original
tolerances.

## 10. Known Residuals

The full inventory and package-wide suite remain open. The checked
path uses response intercepts, two named kernels with unique
variances, known observation SD zero, and Gaussian ML. Fresh
conditional prediction remains unavailable on the exact route.

## 11. Team Learning

Check separability on the rows that actually inform each variance
component. Agreement in the full kernel matrices can conceal a
proportional measured submatrix, even when prediction rows still
include the distinguishing unit.

Memory receipt: D-392 and the GLLVM route manifest.
Golden Set: one missing response, a wholly unmeasured unit,
off-diagonal covariance, missing-position weights, and explicit
drop and include.

## 12. Cross-Product Coverage

Both long and wide fixed-mean predictions on the exact Gaussian
paired-kernel model, measured post-fit design, and mask-specific
covariance and weight validation.

Does NOT cover other response families, arbitrary fixed effects,
fresh conditional predictions, or other missing-data engines.
