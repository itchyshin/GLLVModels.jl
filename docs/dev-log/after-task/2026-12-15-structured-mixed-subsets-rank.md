# After Task | Gaussian-containing structured rank mixtures

## 1. Goal

Fit the Gaussian–Exponential, Gaussian–Bernoulli,
Gaussian–Poisson–Bernoulli and Gaussian–Exponential–Bernoulli layouts
and compare their measured rank and held-group results across the
structured Julia entry points.

## 2. Implemented

A per-trait family vector still requires Gaussian traits. The other
traits can use any nonempty subset of the established Poisson,
Exponential and Bernoulli markers. Trial counts remain implicit for
mixed Bernoulli traits. The measured support checks, shared Gaussian
residual SD, fixed Exponential shape, and the existing single-family
paths are preserved.

## 3a. Decisions and Rejected Alternatives

Use the archived column positions, group kernels, masks and four folds.
No auxiliary response columns are needed. Each active law contributes
its own normalized conditional log density and observed curvature to
the joint Laplace calculation.

Use the existing Julia mixed residual diagnostic. The rank-zero Julia
pilots record projected binary link-scale SDs on the measured cells for
comparison with the R binary-only screen. The Julia screen does not
use R's loading or rank-zero cutoff.

## 4. Files Touched

- `src/structured_mixed_rank.jl`, `src/poisson_rank_sources.jl`,
  and `src/structured_rank_selection.jl`
- `test/auto/test_structured_mixed_subsets_rank.jl` and the inherited
  mixed Exponential and mixed Bernoulli tests
- `README.md`, `docs/src/rank-selection.md`,
  and `docs/dev-log/decisions/2026-12-15-structured-mixed-family-subsets.md`
- `docs/dev-log/check-log.md` and this report

## 5. Checks Run

Julia 1.13.4 used one Julia thread and one BLAS thread. Focused checks
passed 521 assertions, including 102 for the newly admitted subsets and
419 inherited mixed and homogeneous regressions.

All 64 production fixed-parameter replays agree with the archived R
training, joint, held and held-change references within `1.54e-12` log
units. The maximum gap to independent Python was `6.95e-11`. Every
rank-zero pilot qualified its BIC candidate and four blocked folds
using 392 total cells, 16 free parameters and 294/98 cells per fold.

All 16 information-criterion candidates and 64 blocked folds qualified
in the measured Julia grids. Each layout uses 392 measured cells, 294
training cells and 98 held cells per fold, and 21, 25, 26 and 30 free
parameters across the four candidate ranks. Both public shortcuts
matched each layout's explicit selectors and returned fits.

| Measured composition | Julia cell BIC | Julia blocked CV | R cell BIC | R blocked CV |
|---|---|---|---|---|
| Gaussian–Exponential | (0, 2) | (1, 1) | (0, 1) | (1, 1) |
| Gaussian–Bernoulli | (0, 1) | (0, 1) | (0, 1) | Withheld |
| Gaussian–Poisson–Bernoulli | (0, 1) | (1, 1) | (0, 1) | Withheld |
| Gaussian–Exponential–Bernoulli | (0, 1) | (1, 2) | (0, 1) | (1, 2) |

The Julia endpoint recorder replayed all 64 held scores and passed
all central finite-difference checks, with a maximum gradient gap of
`9.38e-8`. Independent Python replay matched the 16 fitted IC
likelihoods within `1.23e-10` and the 64 fitted held scores within
`1.17e-10` log units. Each fitted layout has a held-only response
perturbation with exactly equal training estimates and likelihood.
The largest independent held-change difference was `1.71e-13`.
The recorded Julia native logs contain zero warning entries.

The local numerical receipts are under
`~/local-scratch/lanes/rank-preview-mixed-subsets-julia/`.

## 6. Tests of the Tests

The initial test failed on the unsupported Gaussian–Exponential family
vector at parent revision `2a818e43`. The new focused tests exercise all
four compositions, their outer gradients, omission handling, and the
training failure when a Bernoulli trait loses one outcome. The two
inherited tests that formerly rejected newly admitted compositions now
check their actual trait markers.

## 7a. Issue Ledger

Coevolution G27a records the independent 64-point check. G27b tracks the
fitted native comparison and its paired review.

## 8. Consistency Audit

The family markers and measured positions were aligned to the archived
columns before fitting. Public BIC and blocked CV use the same trait
families in their explicit and selected-fit routes. The blocked score
is a joint minus training Laplace log likelihood at the training fit.

The R rank-zero mixture screen checks projected link-scale SDs for
binary traits while preserving its loading diagnostic at positive
ranks. Each Julia rank-zero pilot qualified with the existing Julia
mixed residual diagnostic. Its measured projected binary link-scale
SDs are retained per trait in the pilot receipts.

The R Gaussian–Bernoulli grid recorded a nonconverged training fit
for ranks (1, 2), fold 2. Gaussian–Poisson–Bernoulli recorded the
same message for ranks (1, 2), fold 4. Each R grid withheld a CV
winner. These are positive-rank training failures. At ranks (0, 1)
in Gaussian–Exponential, Julia's fitted log likelihood was 1.12745
log units below R's. The independent fitted-coordinate replays
verify the Julia scores at Julia's fitted points. The two engines'
native optima and selected ranks are retained separately.

## 9. What Did Not Go Smoothly

The original admission check required a Poisson trait and required
Exponential whenever Bernoulli was present. The public RED receipt
retains that refusal. The new checks validate Poisson and Exponential
only when the composition uses them.

## 10. Known Residuals

The full package suite and public release review remain separate.
The source reader check passed for 24 files. The report structure
passed. The repository-wide closeout stops on the existing malformed
gate in `.unlazy/totoro-t4-p6-grid/GATES.md`.

## 11. Team Learning

Memory receipt: the pinned G26 score and derivative receipts and the
independently reviewed G27a layout evidence defined the compatibility
checks. Keep observed response-family identity separate from an
optimizer's candidate eligibility.

Golden Set: four fixed-position compositions and 16 frozen points per
composition, with the same measured split and fixed group kernels.

## 12. Cross-Product Coverage

Covers Gaussian-containing mixtures of the three named non-Gaussian
response laws in the tested two-source workflow.

This slice does NOT cover mixtures without Gaussian traits, new links,
multi-trial mixed binary responses, post-selection uncertainty or
predictive calibration.
