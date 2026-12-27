# After Task | Structured rank mixtures of non-Gaussian traits

## 1. Goal

Fit the Poisson–Exponential, Poisson–Bernoulli, Exponential–Bernoulli
and Poisson–Exponential–Bernoulli layouts in Julia. Compare their
information criteria and held-group scores through the explicit rank
selector and the automatic fitted shortcut.

## 2. Implemented

A mixed family vector can combine any two or more of the existing
Normal, Poisson, Exponential and Bernoulli markers. Each trait uses
its own family and link. The mixture estimates a shared residual
SD when Gaussian traits are present. Otherwise the likelihood works
directly in the latent source coordinates with zero dispersion
coordinates. Bernoulli traits retain one implicit trial and must
include both measured outcomes in every training split.

## 3a. Decisions and Rejected Alternatives

The source coordinates, prior curvature and conditional scores use
the same structured mixed likelihood. When Gaussian traits are
present, the mode solver first conditions exactly on those observed
cells. When all traits are non-Gaussian, it solves the mixed observed
curvature directly. The zero-dispersion gradient keeps the
Laplace-determinant derivatives through the mean and covariance.

## 4. Files Touched

- `src/structured_mixed_rank.jl`, `src/poisson_rank_sources.jl`, and
  `src/structured_rank_selection.jl`
- `test/auto/test_structured_mixed_nongaussian_rank.jl` and the
  inherited mixed Exponential and mixed subset tests
- `README.md`, `docs/src/rank-selection.md`, and the
  [likelihood alignment](../decisions/2026-12-15-structured-mixed-nongaussian-likelihood.md)
- `docs/dev-log/check-log.md` and this report

## 5. Checks Run

Julia 1.13.4 used one Julia thread and one BLAS thread. The final
focused checks passed 713 assertions, including 171 for the new
layouts. The loaded selector help and the reader-source check for
24 files both passed.

The production Julia likelihood replayed 64 archived parameters. The
maximum difference across training, joint, held and held-change values
was `1.08e-12` log units against R and `1.40e-10` against independent
Python. The held-only perturbations kept each training score unchanged.

All four rank-zero pilots qualified their BIC candidate and four
blocked folds using 15 free parameters, 392 measured cells and
294 training and 98 held cells per fold. The native selector calls
used 25–38 seconds per layout after startup. The measured grids were
estimated at 6–15 minutes per layout with a cap of 20 minutes each.

The measured Julia grids qualified all 16 information-criterion
candidates and 64 blocked folds. The four candidate parameter counts
were 20, 24, 25 and 29 for each layout. The automatic shortcuts
matched the explicit status, score and refit results.

| Measured composition | Julia cell BIC | Julia blocked CV |
|---|---|---|
| Poisson–Exponential | (0, 1) | (1, 1) |
| Poisson–Bernoulli | (0, 1) | (1, 2) |
| Exponential–Bernoulli | (0, 1) | (1, 2) |
| Poisson–Exponential–Bernoulli | (0, 1) | (1, 1) |

The 64 training-point derivative checks passed with a maximum
central-difference gap of `5.53e-8`. Independent Python replay matched
the 16 full-data IC likelihoods within `3.00e-10` log units and the
64 fitted held scores within `2.73e-10` log units. A held-only change
in each layout changed the score while leaving the training parameters
and training likelihood exactly equal. The held-score changes were
`-0.695150`, `0.333250`, `-0.013436` and `0.190894` log units,
respectively. Each independently replayed change agreed within
`1.14e-13` log units. The native grid logs recorded zero warnings.

The numerical receipts are under
`~/local-scratch/lanes/rank-preview-mixed-nongaussian-julia/`.

## 6. Tests of the Tests

All four layouts were rejected by the public selector at parent
revision `d4244ad5` before this change. The focused checks compare
central-difference and analytic derivatives with complete and masked
data, and verify normalized observation probabilities at zero latent
covariance. A Bernoulli training split with one observed outcome
retains its failed fold and withholds the winner.

The fitted receipt checker rejects altered family labels, parameter
counts, held counts, residual flags, held scores and claims of unchanged
training likelihood when the corresponding receipt field is false.

## 7a. Issue Ledger

Coevolution G28a records the independent 64-point audit. G28b pairs
the native fitted receipts and source review.

## 8. Consistency Audit

The five-trait layout positions, eight omissions, projected kernels,
group ridge and whole-group fold assignments match G28a. The blocked
score uses joint minus training Laplace log likelihood at the
training fit. Every required fold stays in the result, including a
fold whose training estimates cannot be scored.

The paired R explicit tables select the same BIC and CV ranks shown
above, with all 16 IC rows and 64 held folds populated. Across
separately optimized IC fits, the largest likelihood difference
was `9.60e-5` log units at Poisson–Exponential ranks (0, 1).

## 9. What Did Not Go Smoothly

The inherited admission required Gaussian traits and the mixed fit
unconditionally requested a residual SD. The public RED receipt
captures the original refusal.

## 10. Known Residuals

The full package suite, paired production review and public release
remain separate checks. This report passes the structure check. The
repository-wide closeout stops at the pre-existing malformed gate in
`.unlazy/totoro-t4-p6-grid/GATES.md`.

## 11. Team Learning

Memory receipt follows the audited G28a observation-law and measured
layout definitions. The Gaussian residual coordinate depends on the
family vector, while the mode and Laplace correction depend on the
measured cells of the particular likelihood call.

Golden Set uses the four fixed-position compositions and 16 frozen
training points per composition, with the same group kernel and
measured split.

## 12. Cross-Product Coverage

Covers the Poisson, Exponential and one-trial Bernoulli logit
compositions in the tested two-source structured rank workflow.

This slice does NOT cover new response families or links, mixed
multi-trial binary responses, post-selection inference or calibration.
