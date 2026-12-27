# Nominal-block multiple correlation in `extract_cross_correlations`

## 1. Goal

Bring PR #2064 up to date with main, refuse a covariance passed without its flag, and say plainly that this is the formula only.

## 2. Implemented

- Merge of PR head `8d10c3fd5` into main `2567fb2e5`, without conflict.
- `extract_cross_correlations(R, block_idx)` now throws an `ArgumentError` when the diagonal of `R` is not 1 and `is_covariance` is false. Before, it returned wrong numbers without an error. This is `16d192ad4`, cherry-picked.
- The docstrings, the post-fit extractors page and a news fragment say that GLLVModels.jl cannot fit a multinomial trait with latent variables, so the covariance must be supplied.
- After an independent review, `block_indices` on a `GllvmFit` reads `_r_tier_total(fit, lvl)`, the total that `extract_correlations` uses. This changes the result only for `has_diag = true` with `K_W == 0`, where `extract_Sigma` at `:unit` holds a diagonal split that the data do not identify (#701). The docstrings and the page now describe the nominal link residual correctly.

## 3a. Decisions and Rejected Alternatives

`16d192ad4` was cherry-picked, not merged, because its parent is an older local merge. No R comparison was added to the test suite.

Provenance: the formula is the one in `R/extract-correlations.R` of gllvmTMB, as the header of `src/extract_cross_correlations_block.jl` states.

## 4. Files Touched

- `src/extract_cross_correlations_block.jl`
- `src/extractors.jl`
- `test/auto/test_extract_cross_correlations_block.jl`
- `docs/src/postfit-extractors.md`
- `news/cross-correlations-nominal-block-2064.md`
- `docs/dev-log/check-log.d/2026-12-22-cross-correlations-nominal-block.md`
- This report

The README does not mention this function and was not changed.

## 5. Checks Run

Counts and versions are in the [check-log entry](../check-log.d/2026-12-22-cross-correlations-nominal-block.md). All tests that were run on this branch passed.

## 6. Tests of the Tests

The unit-diagonal test errors on the merge without the check (137 passed, 1 error) and passes with it (138 passed). On main the file fails, because the new methods do not exist.

The review planted 17 faults. The first version of the tests missed 7. The tests now catch all 17, and four more: going back to `extract_Sigma`, and three wrong-input faults on `TwoLevelFit`.

## 7a. Issue Ledger

Refs #2064 and #1649. No issue was opened or closed.

## 8. Consistency Audit

Calls with `traits_i` and `traits_j` are bit-identical to main on eight fits. One error type changed: leaving out both keywords, or one of them, gave `UndefKeywordError` and now gives `ArgumentError`.

A one-column `block_indices` call equals the absolute `traits_i` and `traits_j` value, also with `has_diag = true` (#701).

## 9. What Did Not Go Smoothly

The first documentation build stopped because the clone's origin was a local path. With a GitHub origin URL it passed.

## 10. Known Residuals

- On a `GllvmFit` without a diagonal term, a block that spans all `K` latent axes gives 1 for every partner. The docstring and the page say so.
- With `K_W > 0`, a `GllvmFit` does not identify the `:unit` tier, so `block_indices` is not interpretable there. The docstring and the page say so.
- A `Float32` correlation can have a diagonal 6e-8 away from 1. The check (1e-8) refuses it, and `is_covariance = true` accepts it.
- The full test suite was not run.

## 11. Team Learning

Compare a new route with the existing route on a fit with `has_diag = true`, not only on a fit without a diagonal.

## 12. Cross-Product Coverage

Covered: the matrix method, `GllvmFit` and `TwoLevelFit` slice calls, and block calls on both fit types. It does NOT cover a multinomial fit in Julia, intervals, or a link residual.
