# Missing responses with named Gaussian kernel priors

## 1. Goal

Fit the ordinary named kernel SD prior with missing Gaussian
responses in wide and long data, and compare both missing-response
policies with pinned R.

## 2. Implemented

The fit evaluates the marginal Gaussian likelihood on the measured
cells. The include policy keeps all supplied prediction positions.
The drop policy reports the measured positions. A fully unmeasured
unit can receive conditional predictions through the fitted kernel.

## 3a. Decisions and Rejected Alternatives

Reuse the existing measured-cell Gaussian likelihood and named
prior objective. The checked masked path requires fixed observation
SD and an active named unique-SD prior. The long input keeps each
unit and response pair so the displayed positions can be recovered.

## 4. Files Touched

The source fitter, quoted formula adapter, prediction reader,
paired oracle scripts, guide, reference and parity inventory were
updated.

## 5. Checks Run

Four masked R and Julia fits passed 46 paired assertions, with 99
nearby regressions passing. Every fit used 60 measured cells. The
include and drop tables have 66 and 60 predictions respectively.
The largest differences were 1.03e-7 in the penalized objective
and 4.63e-7 in keyed predictions. The reader source and inventory
deletion checks passed. Both copied guides ran and rendered. The
penalized criterion differed by 1.27e-7, and all 66 keyed predictions
agreed within 3.63e-8. Results are in
`../gllvm-runtime/masked-kernel-prior-1229/`.

## 6. Tests of the Tests

The fixture removes three responses on one unit, plus three
additional cells. The test rebuilds the Gaussian likelihood on
the observed principal submatrix and compares it at the Julia
estimate. It reverses the original long-input rows independently
of the fit grid and checks the displayed order and the pinned
predictions.

## 7a. Issue Ledger

The two case entries record masked fitting and conditional prediction.
The ledger has 1,302 verified cases across 275 pinned names. The nine
assigned names remain open.

## 8. Consistency Audit

Rose checked that the observed responses, design and covariance
use the same indices. The training report takes its order from
the input layout. The complete-data Gaussian objective keeps
its existing route.

## 9. What Did Not Go Smoothly

The first probe keyed the returned rows but did not verify their
sequence. The final replay checks the exact wide row grid and
reversed long input independently of the pinned row order.

## 10. Known Residuals

Free observation SD, other missing-data families and masked mixed
prior tables need separate evidence. The specialist prior type
documentation is in the existing #2168 work. The final integrated
package and site runs remain pending.

## 11. Team Learning

Keep the measurement mask and report positions distinct until
after prediction. A wholly unmeasured group tests this distinction
even when the measured likelihood cannot reveal an ordering error.

## 12. Cross-Product Coverage

Pinned R and ordinary Julia agree on these rank-one, fixed-residual
named-prior observations and predictions. The scope does NOT cover
posterior interval calibration, other source model classes or MSPL.
