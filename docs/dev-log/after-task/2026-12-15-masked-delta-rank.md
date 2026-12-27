# After Task | Measured shared-predictor Delta ranks

## 1. Goal

Compare structured covariance ranks with measured shared-predictor
Delta lognormal and Delta Gamma responses. Fit each blocked-CV model
on measured training cells and score prediction on measured held cells.

## 2. Implemented

A Boolean mask or missing responses omits each cell from both
occurrence and amount likelihoods. Measured zeros contribute to
occurrence. The likelihood gathers measured rows of the group
covariance factor, while the covariance gradient projects back to
the original source coordinates. Intercept and dispersion derivatives
sum over the measured cells for their respective responses.

Each training response needs a measured zero and two distinct positive
amounts. The measured groups must retain replication and permit
identification of both source diagonals. Cell BIC and site BIC use
the measured cell and group totals. Fold diagnostics record counts
of measured cells, groups and zeros. A failed required fold withholds
selection and the shortcut's refit.

## 3a. Decisions and Rejected Alternatives

Unmeasured cells do not enter the mode, curvature or normalizers.
The source projection keeps all measurement columns when forming the
prior. For a group with no measurements of one response, initialization
uses that response's mean working score across its measured cells.
This choice affects the starting loadings only. The objective,
dispersion and variance checks use the same model as the complete route.
The tutorial follows the archived interleaved fold labels.

## 4. Files Touched

- `src/structured_delta_rank.jl`
- `src/structured_rank_selection.jl`
- `test/auto/test_structured_delta_rank.jl`
- `docs/src/rank-selection.md`
- `docs/dev-log/check-log.md`
- `docs/dev-log/after-task/2026-12-15-masked-delta-rank.md`

## 5. Checks Run

Julia 1.13.4 with one Julia thread and one BLAS thread ran
`test/auto/test_structured_delta_rank.jl` using `--project=. --startup-file=no`.
All 210 assertions passed. Julia reported 72.35 s elapsed including
compilation. The reader source check passed for 24 files, and
`git diff --check` passed.

The extracted masked lognormal tutorial example ran in 12.70 s.
All four models were eligible with 424 measured cells. Site BIC chose
`(phy = 1, tip = 0)`. The interleaved mask retained 318 training and
106 held cells per fold. A supplied result with a missing score tested
the fold-table expression.

## 6. Tests of the Tests

For both families, the ragged-cell test contracts an independently
constructed measured covariance against the native family likelihood,
and checks every analytic gradient coordinate with central differences.
An explicit mask over invalid placeholders and an inferred mask over
missing data yield the same fitted parameters. Moving a measured held
amount changes the held score with identical training parameters and
training likelihood. Missing all measured training zeros for a response,
and a fold with no held measurements, each withhold the comparison.

## 7a. Issue Ledger

This is the Julia implementation component of G19b. The coordinating
lane owns the paired production fits and comparison at their saved
training points. G19a supplies same-parameter evidence from the fixed
points.

## 8. Consistency Audit

The focused Delta file includes the complete score and gradient examples
for both families, the positive held-log-density control, shared-predictor
admission checks, and the variance restart. The measured cases exercise
the same diagnostics and preserve the existing complete score fields.
The two source projections remain tied to the original group assignments.

## 9. What Did Not Go Smoothly

The acceptance-ledger check stopped at the existing
`.unlazy/totoro-t4-p6-grid/GATES.md`, where a gate lacks an explicit ID.
The report passed the structure check.

## 10. Known Residuals

The full Julia suite and rendered Documenter build are pending. The
paired production optimization and independent review remain with the
coordinating lane. The local checks do not establish the error between
Laplace and the exact integral, or calibrate rank selection.

## 11. Team Learning

Gather the observed rows of the source lift before computing the
conditional curvature. Use the transpose of that same lift to return the
covariance adjoint to its full group coordinates, and aggregate the
intercept and dispersion adjoints by response.

Memory receipt: Julia routing, the validation harness and the one-core
focused evidence ladder informed the work. Golden Set: the focused file
includes the complete held-score, variance boundary and support controls.

## 12. Cross-Product Coverage

This checkpoint covers intercept-only shared-predictor Delta lognormal
and Delta Gamma information criteria, whole-group blocked CV and the
fitting shortcut on the two-source replicated geometry. It does NOT cover
separate predictors, other structured covariance geometries, the
unstructured Delta APIs or release validation.
