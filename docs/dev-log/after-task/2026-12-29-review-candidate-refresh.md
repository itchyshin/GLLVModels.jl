# Refresh the local R and Julia parity review revisions

## 1. Goal

Capture the verified work since the previous review so the two
packages can be reviewed together at exact source revisions.

## 2. Implemented

The Julia review ref advances from the earlier local snapshot.
The R naming branch now has a separate local review ref at its
current source, tests and documentation. Both refs have archive
input receipts.

## 3a. Decisions and Rejected Alternatives

Build both review commits with temporary Git indexes. The
active source worktrees continue from their existing branches.
The two names refer to an intermediate review for the current
work while the remaining assigned changes are still open.

## 4. Files Touched

The review receipts, exact commit IDs and manifest are in
`../gllvm-runtime/review-candidate-refresh-1230/`.
The acceptance ledger records the new review checkpoint.

## 5. Checks Run

The archive checks compared package inputs and updated files
against the working copies. The inventory verifies 1,395 scoped
cases across 275 of 284 pinned keys. The R oracle's 297 source
and package files match the exact pin, and its installed library
matches the archived binary.

## 6. Tests of the Tests

The inventory checker catches the removal of both an export and
an S3 method. The archive receipts record SHA-256 hashes of the
tested files and verify their contents as read from Git.

## 7a. Issue Ledger

Nine assigned keys remain open. The review revisions record
current evidence, including the pinned oracle and the separated
baseline failure classification.

## 8. Consistency Audit

The primary worktree heads and indexes retain their previous
assignments. The R review archive includes the naming tests
as well as the source and rendered-guide inputs.

## 9. What Did Not Go Smoothly

The older Julia review tree included a generated Python cache
file. The new review tree omits it. A trailing space in the
untracked R oracle script was visible in the review commit
check. Parsing before and after the whitespace fix yielded
identical R expressions.

## 10. Known Residuals

The assigned work still needs integration before the full
package checks, paired tutorials and both final site builds.

## 11. Team Learning

Capture a named source revision before handing review work
between lanes. Comparing only working-tree diffs can miss a
generated file already present in an earlier review commit.

## 12. Cross-Product Coverage

The capture verifies exact source and retains the existing
receipts. It does NOT cover the pending integration checks.
