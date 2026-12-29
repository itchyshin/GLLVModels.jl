# Preparation for the final local parity run

## 1. Goal

Prepare the one-time final package, tutorial, and documentation checks
for the integrated R and Julia candidates.

## 2. Implemented

The local runbook records the commands for the four-shard package suite,
the separate direct core suite, both Gaussian tutorials, and both sites.
A repeatable input receipt captures source heads and file hashes before
and after a run.

## 3a. Decisions and Rejected Alternatives

Use the resolved Julia projects for tutorials and Documenter. Build the
complete R site in a fresh archive of the naming candidate. Classify the
package shards as a group and the core transcript separately, so repeated
baseline failures count once per suite.

## 4. Files Touched

The runbook, source receipts and check outputs are under
`../gllvm-runtime/final-verification-plan-1230/`. The preparation adds
no package behavior changes.

## 5. Checks Run

Two receipts on the worktrees agree on 3,614 Julia inputs, 565 R inputs,
and seven project or manifest files. The R pin matches all 297 archived
files and the installed shared library. The earlier seven baseline
failures all classify exactly. The rendered navigation checks pass on
the earlier 39-page Julia and 369-page R sites.

## 6. Tests of the Tests

The final receipt command refuses the current modified worktrees.
The earlier Julia navigation check fails with the source template's URL
placeholder and passes with the generated configuration. All eight shell
snippets in the runbook pass syntax checks.

## 7a. Issue Ledger

The runtime inventory remains at 1,395 verified cases on 275 of 284 keys.
The owners retain the other nine. The one-time integrated check stays queued.

## 8. Consistency Audit

Julia's tutorial and documentation manifests point to the active lane.
The R build environment resolves the naming package and both the new
`response` selector and the existing `trait` selector. The pinned R
oracle remains separate.

## 9. What Did Not Go Smoothly

The first navigation replay used the source VitePress template, whose
URL base is a placeholder. The runbook now uses Documenter's generated
configuration and its actual base.

## 10. Known Residuals

The prior sharded run took 99.2 minutes. The direct core command and
new site builds need their own estimates and terminal receipts.

## 11. Team Learning

Save the generated site configuration with the rendered pages.
A source configuration can be correct for the build yet unsuitable
for checking the links that the build generated.

## 12. Cross-Product Coverage

This preparation covers the final commands and their input checks.
It does NOT cover a new package run, regenerated sites, or an
integrated parity verdict.
