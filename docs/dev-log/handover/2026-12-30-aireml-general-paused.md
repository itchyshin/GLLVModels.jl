# Handover: AI-REML for every Gaussian model, paused after PR 2

30 December 2026. Work on this package is paused until 2 January 2027, except that Shinichi asked for PR 2 to be finished.
Plan: `docs/dev-log/plans/2026-12-30-aireml-general.md` (approved, all eight pull requests).

| Pull request | State |
|:--|:--|
| 1, AI-REML as the default | draft 2341, branch `claude/reml-default-aireml`, checks finished |
| 2, general REML value | this branch, `claude/gaussian-reml-general`, stacked on PR 1 |
| 3 to 8 | not started; PR 3 waits for Shinichi |

## Before PR 3

1. Read section 4 of `docs/dev-log/after-task/2026-12-30-gaussian-reml-general.md`: what this form cannot express, and the
   limits of the lost-variance check.
2. The step matrix is AI + T/2, with T from the full m x m derivative that `_reml_value_grad!` returns in `dS`. The shortcut
   in DRModels.jl needs square loadings.
3. PR 4 needs pinned loadings, PR 6 a correlated known sampling covariance and dense C summed by level, PR 7 a precision input.
