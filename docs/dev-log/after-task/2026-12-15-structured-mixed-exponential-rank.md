# After Task | Structured ranks for Gaussian, Poisson and Exponential traits

## 1. Goal

Compare covariance-source ranks for replicated responses containing all
three families and verify the measured information criteria and held-group
scores at the fitted model parameters.

## 2. Implemented

Structured rank selection accepts a per-trait family vector containing
Normal and Poisson markers, with optional Exponential markers. The
Gaussian traits share one fitted residual SD. The Exponential mean uses a
log link with shape fixed at one. The masked and complete objectives use
the normalized log densities and observed curvature. Fold validation
requires measured data for each trait and a positive measured count for
each Poisson trait.

## 3a. Decisions and Rejected Alternatives

Keep the existing Poisson mode calculation for Gaussian and Poisson
responses. For the three-family composition, keep the exact conditioning
on Gaussian cells and solve the Poisson and Exponential part jointly.
Use the existing two-source fixture, retaining its omissions and the
first three response columns. Replace the last two columns with their
positive counterparts from the archived continuous fixture.

## 4. Files Touched

- `src/structured_mixed_rank.jl`, `src/poisson_rank_sources.jl`, and
  `src/structured_rank_selection.jl`
- `test/auto/test_structured_mixed_exponential_rank.jl`
- `README.md`, `docs/src/rank-selection.md`, and the
  `structured-rank-mixed-exponential-{kernel,responses}.csv` tutorial files
- `docs/dev-log/decisions/2026-12-15-structured-mixed-exponential-likelihood.md`,
  `docs/dev-log/check-log.md`, and this report

## 5. Checks Run

Julia 1.13.4 used one Julia thread and one BLAS thread. The focused rank
tests passed 351 assertions across the three-family composition, the legacy
complete and measured Gaussian–Poisson paths, and the neighboring Exponential
and Gamma paths. The standalone Exponential family passed 20 more.
The full fixture qualified four information-criterion candidates
using 392 cells and 21, 25, 26, and 30 free parameters. AIC selected
`(phy=1, tip=1)`. Cell and group BIC selected `(phy=0, tip=2)`. All 16
blocked folds qualified with 294 training and 98 held cells, and 30
training and 10 held groups per fold. Blocked CV selected `(phy=1, tip=1)`.
Both BIC and CV shortcuts exactly reproduced the selector tables and fits.

All 16 Julia training points reproduced their public held scores, with
the largest outer gradient finite-difference error `7.77e-8`. Independent
Python replay at the Julia fitted coordinates agreed within `2.85e-13`
log units. The new production kernel also reproduced all 16 frozen points
within `1.94e-12` of direct joint R and `5.45e-11` of conditional Python.
The local receipts are under
`~/local-scratch/lanes/rank-preview-mixed-exponential-julia/`.
The tutorial's literal Julia code reproduced both winners and all measured
counts. The reader-surface checker passed for 24 source files.

## 6. Tests of the Tests

At the parent revision the new public-entry test failed on the
unsupported family vector. The focused tests check masked response
support, the normalized joint density, and the complete and masked
gradients. Multiplying a held Exponential response by 1.5 changed its
fold score from `-162.18917213803724` to `-162.55913302966013`.
The training estimates and log likelihood were exactly equal.

## 7a. Issue Ledger

Coevolution G25a records the independently reviewed common-coordinate
proof. G25b records the matched fitted exercise and coordinates the
separate R and Julia package work. This report records the local Julia
checks.

## 8. Consistency Audit

The Poisson factorial and Exponential shape-one normalizations were
checked against native Julia component laws. The independent fitted
replay tested training, joint and held scores. The same measured support,
rank counts and training estimates flow through each selector and its
fit shortcut.

## 9. What Did Not Go Smoothly

The unpivoted conditional-covariance Cholesky factorization in the first
Python replay rejected a near-singular fitted point. The source-factor
replay handled the positive semidefinite limit without adding a diagonal
nugget. The initial focused batch also used a misnamed Gamma test path
and then an environment missing a direct Distributions dependency for the
standalone Exponential tests. The corrected test overlay passed the standalone
tests. The first documentation build exceeded its initial estimate during
Julia compilation and was stopped. The original logs are retained.

## 10. Known Residuals

The full Julia package suite and public release qualification remain
separate. This fitted fixture exercise estimates agreement at supplied
coordinates and verifies native selection behavior. Predictive
calibration and broader mixtures remain unmeasured. The report structure
passed. The repository-wide closeout stops on the malformed gate in the
pre-existing `.unlazy/totoro-t4-p6-grid/GATES.md` ledger.

## 11. Team Learning

Memory receipt: the Julia routing note and previous masked mixed and
shape-one Exponential receipts informed the source scope. Derivatives of
the Poisson and Exponential curvature have opposite signs on the log
scale. A shared curvature formula for both would give an incorrect outer
gradient.

Golden Set: 16 archived measured mixed-response training coordinates,
16 newly fitted Julia coordinates, and the matched 392-cell response mask.

## 12. Cross-Product Coverage

Covers the structured Gaussian–Poisson and Gaussian–Poisson–Exponential
public family vectors, the measured information criteria, grouped CV,
and the selected-fit shortcut on the tested composition.

This slice does NOT cover arbitrary mixtures, other links, mixed-model
uncertainty after rank selection or release qualification.
