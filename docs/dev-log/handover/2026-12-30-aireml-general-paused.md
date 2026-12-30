# Handover: AI-REML for every Gaussian model, paused

30 December 2026. Work on this package is paused until 2 January 2027. Plan: `docs/dev-log/plans/2026-12-30-aireml-general.md`
(approved, all eight pull requests).

| Pull request | State |
|:--|:--|
| 1, AI-REML as the default | draft 2341, branch `claude/reml-default-aireml`, checks finished |
| 2, general REML value | this branch, `claude/gaussian-reml-general`, unfinished, no pull request |
| 3 to 8 | not started |

## State of this branch

- It starts from `3b7b3297be` on the PR 1 branch. PR 1 has one later commit, notes only.
- `test/auto/test_gaussian_reml_general.jl`: 557 of 557 pass on the committed files (Mac, Julia 1.13.5, bounds checks on, 3.6 minutes).
- Three reviews found 1 blocker, 10 important and 10 minor points: `docs/dev-log/plans/2026-12-30-gaussian-reml-general-findings.md`.
  The maths of the value and gradient held up.
- An agent changed the source and test for some of them, and was stopped before it reported. Nobody has rechecked those changes.

## Next steps

1. Go through the findings one by one against the current source. First the blocker: the check for lost variances refused
   valid models with about 28 traits or more. Then ill-conditioned X, which gave a wrong value with no warning.
2. Decide what PR 3 and later need from this form: a fixed residual SD, a correlated known sampling covariance, pinned loadings,
   and a sparse precision for trees.
3. Update the after-task report, which describes the state before the review, and the check log.
4. Run Julia 1.10, the documentation build and the full suite. `main` itself fails 5 checks on Totoro with Julia 1.13 (see PR 1).
5. Open the draft on top of PR 1, then start PR 3.
