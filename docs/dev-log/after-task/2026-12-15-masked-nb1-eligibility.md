# After Task | Masked NB1 fold eligibility test

## 1. Goal

Align the existing NB1 fold test with the integrated observed-cell
selector and retain its failure controls.

## 2. Implemented

The missing-cell case now checks both observed-cell totals, retains
the failed fold scores at a zero-iteration limit and requires an
empty selection.

## 3a. Decisions and Rejected Alternatives

Keep the replicated fixture and the zero-iteration limit. Check the
observed counts and fold status through the same public entry point.

## 4. Files Touched

`test/auto/test_nb2_rank_sources.jl` covers the small replicated
negative binomial fixture. `docs/dev-log/check-log.md` records the change.

## 5. Checks Run

The affected test file runs with Julia bounds checking enabled.
The NB1 eligibility group passes all 14 assertions and the file
passes all 169 assertions.

## 6. Tests of the Tests

Removing one cell from the first held group gives 12 training and
11 held observations in its fold. The counts reverse in the second
fold. A zero-iteration limit produces two absent fold scores.

## 7a. Issue Ledger

Linux package shard 7 on runtime revision `880a2e9b` identified the
old exception assertion. That shard had 5,615 passes, one failure
and five expected broken assertions.

## 8. Consistency Audit

The original complete-response controls still require intact group
folds and positive training support. The separate masked NB1 grid
tests the successful fit and exact shortcut.

## 9. What Did Not Go Smoothly

The focused masked NB1 and NB2 tests exercised the new implementation
without loading the earlier NB1 eligibility tests in the NB2 file.

## 10. Known Residuals

The corrected revision returns to the full Linux package suite.

## 11. Team Learning

When changing family eligibility, search older tests for explicit
rejection assertions in tests shared by closely related families.

Memory receipt: this case now records the failed-fold observation
counts.

Golden Set: the masked NB1 eligibility test and the full existing
negative binomial source test file.

## 12. Cross-Product Coverage

This checkpoint covers a replicated NB1 fold failure in the public
selector. It does NOT cover new response families or predictive scores.
