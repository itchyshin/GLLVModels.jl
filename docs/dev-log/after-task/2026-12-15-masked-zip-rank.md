# After Task | Measured zero-inflated Poisson ranks

## 1. Goal

Fit and compare structured zero-inflated Poisson (ZIP) rank candidates
using measured counts. Evaluate whole-group prediction at the training fit.

## 2. Implemented

The selector accepts Boolean masks or derives a mask from missing
responses. The Laplace objective and its gradient gather measured
responses, mean design rows and covariance factor rows. Each measured
zero contributes to the mixture. Cell BIC counts measured responses, site
BIC counts groups with measurements, and the model counts both intercepts
per trait and the parameters of every covariance source.

Blocked CV holds out whole groups, fits on measured training responses,
and evaluates the joint and training likelihoods at those parameters.
Fold rows retain counts and group totals alongside the score or the
failure message. The fitted shortcut uses the same selector.

## 3a. Decisions and Rejected Alternatives

The measured path reuses the signed ZIP likelihood, its derivatives
and the existing precision and log probability gates. The start uses
ZIP moments computed within each measured training trait. Source
diagonals must be identifiable on the measured cells. These choices
extend the complete-data model to omitted observations. Assumptions
beyond that scope were unnecessary.

## 4. Files Touched

- `src/structured_zip_rank.jl`
- `src/structured_rank_selection.jl`
- `test/auto/test_structured_zip_rank.jl`
- `docs/src/rank-selection.md`
- `README.md`
- `docs/dev-log/check-log.md`
- `docs/dev-log/after-task/2026-12-15-masked-zip-rank.md`
- `AGENTS.md`

## 5. Checks Run

On Julia 1.13.4 with one Julia and BLAS thread,
`julia --startup-file=no --project=. test/auto/test_structured_zip_rank.jl`
passed 388 assertions in 43.36 seconds. The complete ZINB2 and
zero-inflated binomial test files passed 802 assertions in 44.84 seconds.
`python3 tools/check_reader_surface.py --landing-contract` passed the
landing contract and scanned 24 reader-facing source files. The
report structure passed. The combined closeout gate stopped on
the existing unrelated ledger `.unlazy/totoro-t4-p6-grid/GATES.md`,
where a gate lacks an explicit ID.

## 6. Tests of the Tests

A mask excludes invalid placeholders from the fit. In the same data,
replacing those placeholders with missing values yields identical
parameters. The frozen point tests reconstruct the measured covariance
directly and compare every outer gradient coordinate against central
differences in both source-span layouts. A changed measured held zero
moves the score while the training coefficients and likelihood stay
identical. A wholly unmeasured held fold and a split group fail the
public selection path at their assigned gates.

## 7a. Issue Ledger

G16b is a local implementation checkpoint. The fitted R and Julia
comparison and full release gates remain open.

## 8. Consistency Audit

The existing complete ZIP fitted and frozen-score checks passed.
Complete ZINB2 and grouped zero-inflated binomial checks cover the
adjacent likelihoods, score guards and selection shortcuts.
Independent review of the measured path is pending.

## 9. What Did Not Go Smoothly

The closeout helper resolved a relative output path under the vault.
The generated untracked template was removed and regenerated with an
absolute path in the package worktree.

## 10. Known Residuals

The full package suite and rendered Documenter build remain pending.
The fitted paired rank and fold grid is owned by the coordinating lane.

## 11. Team Learning

The covariance factor can keep its original columns. Gathering measured
rows preserves the signed conditional precision and lets the adjoint
return to the full source span.

Memory receipt: the Julia route, validation harness, evidence ladder
and lane ownership rules shaped this checkpoint. Golden Set: the
existing complete ZIP points, signed precision errors and positive log
mass controls were exercised by the focused tests.

## 12. Cross-Product Coverage

The focused checks cover measured ZIP information criteria, whole-group
CV and the fitting shortcut for intercept-only ZIP with structured
covariance sources. This checkpoint does NOT cover measured ZINB2 or
zero-inflated binomial support, an independently fitted R comparison,
or calibration of rank selection.
