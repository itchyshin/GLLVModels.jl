# After Task | Structured mixed ranks with Bernoulli traits

## 1. Goal

Fit and compare covariance-source ranks for replicated Gaussian, Poisson,
Exponential and Bernoulli responses. Verify measured information criteria,
held-group scores and the selected-fit shortcuts.

## 2. Implemented

The mixed selector accepts Bernoulli traits with a logit link when all
three previous families are present. Each binary cell has one implicit
trial. Both outcomes must occur in every Bernoulli trait in the measured
full data and in each training fold. Each Bernoulli trait contributes
its intercept or mean coefficients and covariance parameters without an
additional dispersion parameter.

The Gaussian observations are conditioned on exactly. The remaining joint
mode uses the three non-Gaussian densities and observed curvature. For
logit Bernoulli, the curvature is `p(1 - p)` and its derivative in the
predictor is `p(1 - p)(1 - 2p)`.

## 3a. Decisions and Rejected Alternatives

Use the existing G25 measured kernels, group assignments and eight
omissions. Keep the first four response columns and take the fifth from
the archived Bernoulli fixture. Use the `Bernoulli()` family marker with
implicit unit trials. The grouped-binomial single-family interface
retains its own trial specification.

## 4. Files Touched

- `src/poisson_rank_sources.jl`, `src/structured_mixed_rank.jl`,
  and `src/structured_rank_selection.jl`
- `test/auto/test_structured_mixed_bernoulli_rank.jl`
- `README.md`, `docs/src/rank-selection.md`,
  and `docs/src/assets/structured-rank-mixed-bernoulli-responses.csv`
- `docs/dev-log/decisions/2026-12-15-structured-mixed-bernoulli-likelihood.md`,
  `docs/dev-log/check-log.md`, and this report

## 5. Checks Run

The exact frozen production probe replays all 16 G26a parameter points.
The largest disagreement with direct joint R is `3.30e-12` log units and
the largest disagreement with independent conditional Python is
`7.45e-11`. In each case the held binary flip leaves the training score
exactly equal. The smallest absolute held change is `0.9765369`.

The Julia 1.13.4 numerical runs use one Julia thread and one BLAS thread.
All 419 focused assertions passed, including 68 for the new composition.
The final measured grid qualified four information-criterion candidates
with 21, 25, 26 and 30 free parameters and 392 cells each. All 16 CV
folds qualified, using 294 training and 98 held cells per fold. Cell BIC
selected `(phy=0, tip=1)`. AIC, site BIC and blocked CV selected
`(phy=1, tip=1)`. Both BIC and CV shortcuts returned the same tables and
fits as their explicit selectors.

All 16 training-point replays reproduced their public held scores.
The largest outer gradient finite-difference discrepancy was
`9.35e-8`. Independent Python replay agreed within `2.28e-13` log units.
For `(phy=0, tip=1)` in fold 1, flipping trait 5 at measurement 1 from
one to zero changed the held score from `-138.7686482112398` to
`-139.09315606102814`. The training coordinates and native log likelihood
of `-372.57850558470494` were exactly equal. The independent signed flip
difference was `1.14e-13`. The machine-readable receipt is
`refined/grid/measured-held-flip.csv` in the local receipt directory.

The source reader checker passed for 24 files. The tutorial response
columns and omission positions exactly match the archived fixture, and
the literal Julia tutorial reproduced the documented BIC and CV winners
and measured counts.
Local commands and receipts are under
`~/local-scratch/lanes/rank-preview-mixed-bernoulli-julia/`.

## 6. Tests of the Tests

The public-entry regression fails at the G25 parent with an unsupported
family error. The new tests exercise normalization, observed curvature,
outer finite differences, response support, mask handling and withheld
selection when a training fold has one binary outcome. They also exercise
rejection of explicit trial inputs for the mixed Bernoulli composition.

The archived first-grid endpoint at ranks `(phy=1, tip=1)`, fold 2,
reproduces a valid `-2e-5` mean-coordinate perturbation refused by the
initial implementation. The refinement evaluates that exact perturbation
with a central finite-difference discrepancy of `3.97e-9`. The original
inner gradient tolerance remains `1e-10`.

## 7a. Issue Ledger

Coevolution G26a records the independent fixed-coordinate check. G26b
records the paired fitted comparison and the source comparison across
the two native packages.

## 8. Consistency Audit

The package-side example uses the same response rows, kernels and group
folds as the Julia and R fitting drivers. The fixed replay verifies the
Poisson factorial, shape-one Exponential density and unit Bernoulli
probabilities jointly at the supplied coordinates.

## 9. What Did Not Go Smoothly

The initial Julia measured run qualified four information-criterion
candidates, 16 blocked folds and both shortcuts. Its later endpoint
recorder stopped after nine fits on a nonfinite finite-difference side.
The fitted endpoint and its public score were finite. The inner line
search rejected a nearly stationary mode because the expected
improvement was on the scale of floating-point roundoff.

The Bernoulli path can now take a final Newton step in that situation
when the recomputed score satisfies the original stationarity tolerance.
The initial run, recorded rows and rejected perturbation are retained
with their original exit states. The revised run retained all 16
endpoint rows and exited successfully.

## 10. Known Residuals

The full package suite and public release review remain separate.
The report structure passed. The repository-wide closeout stops on an
existing malformed gate in `.unlazy/totoro-t4-p6-grid/GATES.md`.
The fixture exercise measures selection behavior and fixed-coordinate
score agreement. Predictive calibration remains outside this evidence.

## 11. Team Learning

Memory receipt: the previous G25 source-bound rank evidence and the
independently reviewed G26a fixed data define the comparator.
Keep the public fold grid and the post-fit derivative checks in separate
receipts. Their failure states describe different operations.

Golden Set: 16 archived measured mixed-response parameter coordinates
and the four-rank, four-fold fitted comparison on the measured fixture.

## 12. Cross-Product Coverage

Covers the audited four-family vector, measured information criteria,
grouped CV and fit shortcuts. Focused regressions also cover the legacy
mixed and the homogeneous Bernoulli, grouped-binomial and Exponential
entry points.

This slice does NOT cover other mixed-family combinations, other binary
links, mixed grouped trials, uncertainty after selection or calibration.
