# After Task | Measured zero-inflated binomial ranks

## 1. Goal

Compare structured ranks for grouped zero-inflated binomial (ZIB) fits,
using each measured success count with its own trial denominator.

## 2. Implemented

A Boolean mask or missing successes or denominators removes both
parts of the measurement. A recorded trial matrix keeps its shape
and uses `missing` at omitted cells. Information criteria count
measured pairs. Whole-group folds report measured cells, groups,
successes and trials. A fold estimates its parameters from the
measured training pairs. Both likelihoods in its held score use
those parameters and their respective measured pairs.

Each training response needs a measured zero and positive success
count and a measured denominator of at least two. Covariance-source
diagonals must remain identifiable on the measured cells. The
signed precision, optimizer convergence, and joint, independent-block
and held log-probability checks govern eligibility.

## 3a. Decisions and Rejected Alternatives

Independent blocks use the covariance support among measured cells.
The block rows index the compressed likelihood. This preserves
direct cross-trait edges from latent sources and separates measured
blocks when an omitted cell was their only connecting vertex. Trial
counts at positions marked observed by an explicit mask must be present.
If the mask is inferred, a success or trial entry of `missing` omits
the pair. The complete fit keeps its integer trial matrix.

## 4. Files Touched

- `src/structured_rank_selection.jl`
- `src/structured_zip_rank.jl`
- `test/auto/test_structured_zib_rank.jl`
- `docs/src/rank-selection.md`
- `docs/dev-log/check-log.md`
- `docs/dev-log/after-task/2026-12-15-masked-zib-rank.md`

## 5. Checks Run

Julia 1.13.4, one Julia thread and one BLAS thread. The focused process
ran the ZIB, ZIP and ZINB2 test files with `--project=. --startup-file=no`.
It passed 431 ZIB assertions (42.52 s), 387 ZIP assertions (14.97 s) and
481 ZINB2 assertions (9.37 s). Of the ZIB assertions, 48 cover the
measured route. Timings include compilation for each test file.

The extracted tutorial site-BIC example ran in 15.22 s. All four
candidates passed with 424 measured cells, and site BIC selected
`(phy = 0, tip = 0)`. Each fold has 318 training cells with 4293
trials and 106 held cells with 1431 trials. The fold-table expression
retained counts and the diagnostic on a supplied missing-score row.

`python3 tools/check_reader_surface.py --landing-contract` passed for
24 reader sources. `git diff --check` passed. The after-task report
passed the structure check. The acceptance-ledger check stopped at
the pre-existing `.unlazy/totoro-t4-p6-grid/GATES.md`, where a gate lacks
an explicit ID.

## 6. Tests of the Tests

Explicit omission of invalid placeholder pairs and omission inferred
from missing successes or trial counts yield identical fits. Increasing
one measured held denominator changes the held score. The training
parameters, recorded trials and likelihood remain identical. A fold
without a measured denominator of at least two withholds the winner
and the shortcut's refit.

A covariance bridge joining two blocks in the complete data disappears
when its cell is omitted. The measured joint mass stays negative, but
one resulting block has positive mass and triggers the rejection.
A tiny direct edge keeps the same measured rows in one block. A
latent edge between disjoint measured traits also joins their rows.

## 7a. Issue Ledger

This is the Julia component of G18b. G18a supplies the prior
same-parameter reference. The coordinating lane owns paired
production receipts and saved-point comparisons.

## 8. Consistency Audit

The complete ZIP, ZINB2 and ZIB tests cover the adjacent native
likelihoods and score guards. The measured ZIP and ZINB2 checks
exercise the shared selector and recorded fold counts. The paired ZIB
example omits the same eight cells as the archived fixture.

## 9. What Did Not Go Smoothly

The preflight identified other active lanes in the Julia repository.
The patch and its checks ran within the assigned isolated worktree.

## 10. Known Residuals

The full suite and rendered Documenter build are pending. This
branch is a local checkpoint. The paired production comparison
and independent review are separate from these focused checks.

## 11. Team Learning

Apply the measurement mask before computing connected components of
the covariance support. Filtering the rows from complete-data blocks
can preserve an omitted vertex's connections and hide an invalid
positive log mass on a separate measured block.

Memory receipt: the Julia route, validation harness and focused evidence
ladder guided this checkpoint. Golden Set: existing signed-curvature,
positive-mass and single-trial controls ran with the adjacent-family checks.

## 12. Cross-Product Coverage

This checkpoint covers measured intercept-only structured ZIB rank
criteria, whole-group scoring and the fitted shortcut. It does NOT cover
the unstructured zero-inflated fitting and bridge APIs, covariate models,
selection calibration, or release validation.
