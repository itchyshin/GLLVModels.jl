# Require all pinned API keys before final GLLVM verification

## 1. Goal

Stop the final local GLLVM verification before package and site checks
if the inventory still has uncovered keys.

## 2. Implemented

The ledger checker now accepts `--require-complete`. It prints each
uncovered R export or S3 method and exits with status 1. The final local
runbook uses the flag before installing the frozen R candidate.

## 3a. Decisions and Rejected Alternatives

The ordinary inventory command still runs on an incomplete inventory.
It remains useful while individual cases are verified. The strict
command applies at the final verification entry point.

## 4. Files Touched

The flag is in `tools/r_oracle/test_ledger.py`. The revised local
runbook is in `../gllvm-runtime/final-verification-plan-1230/`.
Archive hashes and exact receipt links are in
`../gllvm-runtime/exact-review-deltas-1230/`.

## 5. Checks Run

The ordinary ledger command passed with 1,405 scoped cases covering
275 of 284 keys. Strict mode exited with status 1 and printed the
nine assigned keys. The synthetic complete inventory exited with
status 0. The review archive has 3,068 package inputs. All 62 deltas
from the full-suite snapshot have an exact-hash receipt reference.

## 6. Tests of the Tests

The real incomplete inventory and the synthetic complete inventory
exercise both exit paths. Removing an export or an S3 key still
fails the inventory's built-in negative controls.

## 7a. Issue Ledger

The current heads of #2190, #2185, #2065 and #2110 match the previous
receipt. The slope PR’s check failure is unchanged. The archived
AGHQ fit is still assigned. The final integrated package and site
checks remain open.

## 8. Consistency Audit

The strict command uses the same pinned key set and the same case
validation as the ordinary command. The final run retains a separate
review of any owner-approved exception.

## 9. What Did Not Go Smoothly

The ordinary inventory checker could return success with missing keys.
The strict run now treats that state as an error.

## 10. Known Residuals

The mapped baseline failures still need classification on the
final frozen revision. The separate Totoro ledger has a known
syntax error under the repository-wide report check.

## 11. Team Learning

A report that counts missing keys can also keep final verification
from starting while those keys are open.

## 12. Cross-Product Coverage

This checks the inventory entry point and archive receipts. It does NOT cover the outstanding fit or plot behavior, or the final package and
documentation runs.
