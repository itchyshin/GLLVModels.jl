# Integrated Julia API package sweep

## 1. Goal

Run the broad package gate on a frozen GLLVM parity candidate
and compare failures with the exact reproduced baselines.

## 2. Implemented

Created a detached local test worktree at base `9830e78a4`
and copied 7,851 checked source and environment inputs.
The worktree remained fixed throughout four package shards.

## 3a. Decisions and Rejected Alternatives

Use four one-thread shards within the local lane limit. The
Q–Q and two reader changes followed the frozen snapshot and
have separate focused tests and a fresh strict site check.

## 4. Files Touched

The frozen worktree, command and transcripts are in the local
parity lane. The acceptance ledger and developer check log
record the results. The package test thresholds are unchanged.

## 5. Checks Run

The four `Pkg.test()` shards finished in 99.2 minutes. They
reported 335,817 passes, eight failures and 100 assertions marked
broken. All 3,047 package input hashes matched before and after.

Three failures are the previously reproduced GP-1 and NB2 cases.
Four are the reproduced Gamma and Beta boundary assertions.
The eighth is the rank-zero ridge-path regression in draft #2282.
The sweep found no additional failure locations. The former
README error and phylogenetic Poisson canary did not recur.

The independent G8 review verified the frozen inputs and pinned
R source and library. See
`../gllvm-runtime/package-integrated-1229/final-summary.log`
and `../gllvm-runtime/integrated-g8-review-1229/G8.md`.

## 6. Tests of the Tests

Match failure file, assertion and fitted value to the saved
exact-main replay. Separately count the known ridge regression.
Compare the full package input manifest to the final one.

## 7a. Issue Ledger

The full package gate stays open. Seven numerical assertions
fail on the checked exact-main baseline. Draft #2282 owns the
separate ridge-path hunk. Both scope and ownership are recorded
in the public API acceptance ledger.

## 8. Consistency Audit

The frozen package sweep and the later live Q–Q and reader
changes have distinct input manifests. The latest sites were
checked against their own inputs. The Q–Q code has 2,853 focused
checks and the two reader examples have 20.

## 9. What Did Not Go Smoothly

The package suite still exits with failure. The new scope tests
passed alongside matching old numerical failures. The integrity
of the final acceptance gate depends on resolving those failures.

## 10. Known Residuals

The scope label `does NOT cover` applies to untested model routes,
pending owner dispositions, and the release gate. The 11 pinned
keys without a scoped test remain listed in the workflow inventory.

## 11. Team Learning

Compare exact inputs before interpreting differences between
a prior suite, a current test snapshot and later focused edits.

## 12. Cross-Product Coverage

The scope label `does NOT cover` applies to DRM and deployment.
