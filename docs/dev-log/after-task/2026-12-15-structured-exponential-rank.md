# After Task | Structured Exponential rank selection

## 1. Goal

Fit and compare Exponential log-link ranks for two fixed, replicated covariance
sources, using complete or measured responses. Verify the likelihood and fold
scores at both the Julia and R fitted parameter points.

## 2. Implemented

The grouped likelihood reuses the normalized Gamma kernel with shape one.
Its negative conditional curvature is `y / μ` and its derivative in the log
mean is `−y / μ`. Optimization uses the projected source span and the observed
Hessian gradient. Shape has no free coordinate. Complete and masked fold scores
retain the training and held cell counts and the corresponding group counts.

## 3a. Decisions and Rejected Alternatives

Use log means and the existing one-intercept-per-trait specification in
the worked example. Share the Gamma observed-mode calculation and use the
mean and covariance gradients without adding a fixed optimizer coordinate.
The explicit link option accepts `LogLink()`. The tutorial constructs the
same group kernel from `0.65^abs(i-j)` and uses the shared response and omission
tables. The native evidence uses the archived numeric kernel with a `1e-8`
group ridge.

## 4. Files Touched

- `src/poisson_rank_sources.jl` and `src/structured_rank_selection.jl`
- `test/auto/test_structured_exponential_rank.jl`
- `README.md`, `docs/src/rank-selection.md`, and its two Exponential CSV assets
- `AGENTS.md`, `docs/dev-log/check-log.md`, and this report

## 5. Checks Run

Julia 1.13.4 ran with one Julia thread and one BLAS thread in a separate local
environment. Focused tests passed 756 assertions, including 50 Exponential
rank checks, 20 standalone Exponential checks, 144 Gamma checks, 482
noncanonical binomial checks and 60 measured Poisson checks.
Four information-criterion candidates qualified in each condition
with 20, 24, 25, and 29 parameters. Cell BIC chose `(phy=0, tip=1)`. AIC,
site BIC and blocked selection chose `(phy=1, tip=1)` in both conditions.
There were 16 eligible folds in each condition. The complete folds had 300
training and 100 held cells. The measured folds had 294 training and 98 held
cells. The public shortcut reproduced the fold scores and refit coordinates
exactly in each condition.

Every fitted training endpoint reproduced its public held score exactly.
The largest outer gradient finite-difference discrepancy over 32 endpoints
was `2.91e-8`. Julia replayed the R training and held scores at all 32 R
endpoints within `2.01e-10` log units. The working receipts and commands are
under `~/local-scratch/lanes/g24b-exponential-julia/`. The literal tutorial
using the group kernel formula reproduced the measured counts and winners.
The local Documenter build exited zero. The reader-surface checks passed
for 24 source files and 38 rendered pages. Both Exponential download links
resolved in the rendered tutorial, and both CSVs matched their source bytes.

## 6. Tests of the Tests

Against the parent source the masked Exponential admission test fails
with the unsupported-family error. The regression tests check response
support, the measured-only start, the source-span likelihood and gradient,
positive continuous held log densities, and withholding the winner when
one training fold has no measured response for a trait. Tripling one
measured held-only response changed its fold score while the training
parameter vector and training log likelihood stayed exactly equal.

## 7a. Issue Ledger

G24b Exponential source and local Julia fit evidence are recorded here.
R-side implementation and the combined fitted comparison are tracked in
the coevolution rank ledger.

## 8. Consistency Audit

The Gamma comparison at shape one was checked at the same measured
covariance point. All 32 R endpoints were also evaluated in a separate
Julia predictor-coordinate replay. The largest discrepancy between independently
fitted scores arose at `(phy=0, tip=1)`, fold 3. Julia reached higher training
log likelihood by 1.8282 measured and 2.5363 complete log units. The Julia
held log density there was lower by 2.4143 measured and 2.7373 complete log
units. Both optimizers selected the same ranks on the aggregate comparison.

## 9. What Did Not Go Smoothly

The first endpoint recorder used the private fitter's default tolerance of
`1e-5`. The public selector uses `1e-6`. The recorder was rerun with the
public setting, so every exported endpoint reproduces that selector's fold
score. The original logs were retained in the scratch directory.

## 10. Known Residuals

The full package suite, broader family comparisons and public release
qualification remain open. The report structure check passed. The
repository-wide closeout stops on an existing syntax error in
`.unlazy/totoro-t4-p6-grid/GATES.md`, part of a separate study.

## 11. Team Learning

Memory receipt: the package routing note, source-span contract, and archived
paired Exponential likelihood checks informed the model and verification.
Record the rank, free parameter count, observations, and actual optimizer
tolerance together whenever replaying a fitted point.

Golden Set: the two archived complete and measured Exponential grids identify
the 32 fold endpoints used for this fitted replay.

## 12. Cross-Product Coverage

Covers the complete and measured two-source Exponential log-link rank
selector, its information criteria, grouped CV scorer, and fit shortcut.

This slice does NOT cover other links, mixed margins with Exponential traits,
predictive calibration, or uncertainty after rank selection.
