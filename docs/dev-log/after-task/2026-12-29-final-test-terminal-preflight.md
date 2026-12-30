# Verify final Julia test completion

## 1. Goal

Verify completion of the final package and core commands before
classifying their failures against Julia main.

## 2. Implemented

The local final runbook now checks the four shard receipts, the core
receipt, terminal counts, the package input hashes, and the exact
failure classifier together. The audit gives distinct results for clean
tests, reproduced baseline failures, new failures, and incomplete runs.

## 3a. Decisions and Rejected Alternatives

Keep each command's raw status. An exact baseline match leaves that
command's failure visible. A test summary without the package
completion message cannot clear the package checks.

## 4. Files Touched

The audit and its controls live with the local final runbook under
`../gllvm-runtime/final-verification-plan-1230/`. The public workflow
ledger records the current scope of the held quadrature draft.

## 5. Checks Run

All eight offline controls returned the expected audit status. The
checks used archived package transcripts and labelled mutations,
without running the final suites. The strict inventory still reports
nine unscoped keys. The four GitHub PR heads and rollups were unchanged
on the 19:10 CST refresh.

## 6. Tests of the Tests

The historical ridge shard returns five failures, with four exact
baseline matches. The audit also detects a new failure after the main summary. A missing status file, truncated log, timeout exit and changed
source hashes each return an incomplete outcome.

## 7a. Issue Ledger

The nine open keys remain with the recorded owners. The ordinary
loadings-only Poisson quadrature model now has both wide and long
front ends. The nested variance-profile admission remains open.

## 8. Consistency Audit

The package and core commands have independent classification results.
The audit uses the saved failure comparator and preserves both raw
status files. Local review and final verification remain distinct.

## 9. What Did Not Go Smoothly

A bare classifier can report no new assertions on a truncated log.
The audit first verifies the terminal result, then reads the assertions.

## 10. Known Residuals

The final package and core commands, paired tutorials, and both site
builds still need to run on the integrated frozen pair.

## 11. Team Learning

Verify terminal run status before interpreting a comparison of failure
bodies. Quality checks may fail after the main package test summary.

## 12. Cross-Product Coverage

The rehearsal covers raw test completion and baseline classification.
It does NOT cover execution of a new package test, core test or site build.
