# Replay the paired zero-inflated training guide at final verification

## 1. Goal

Run the zero-inflated count examples displayed on the site as part of
the final local R and Julia verification.

## 2. Implemented

The runner reads the fit and training-design sections of the Julia
site source and executes the displayed R and Julia code. It uses
the local R candidate and compares its reports with the retained
pinned reference. The Julia example runs with R off its path.

## 3a. Decisions and Rejected Alternatives

The final run uses the library installed from the frozen R archive.
The reference report manifest checks the retained pinned outputs
before they are reused. The displayed code comes from the current
site source, so the runner does not keep a second copy of the guide.

## 4. Files Touched

The runner is `tools/r_oracle/run_zi_training_tutorial.py`. The local
final runbook and pinned table manifest are in
`../gllvm-runtime/final-verification-plan-1230/`.

## 5. Checks Run

The six R examples produced 19 files that matched the pinned tables
byte for byte. Julia passed 84 training-frame and 40 design checks.
The renderer produced both guide headings and their code blocks.
The replay and preview are in `../gllvm-runtime/final-zi-tutorial-replay-1230/`.

## 6. Tests of the Tests

The control changes a grouped-binomial frame and confirms that
the replay refuses it. A separate code check confirms that the
executed fit and report blocks are the visible guide blocks.

## 7a. Issue Ledger

The same nine API keys remain assigned. The final integrated sites
and package checks still depend on resolving those keys.

## 8. Consistency Audit

The paired examples use the same fixtures and the ordinary fit
calls in both layouts. The training report compares counts and
keys separately from the design and residual degrees of freedom.

## 9. What Did Not Go Smoothly

The previous final runbook executed the paired Gaussian tutorials
and checked displayed code on the other pages. The zero-inflated
training example now has its own execution step.

## 10. Known Residuals

The replay ran against the existing local naming candidate. The
final run must use the R library installed from the frozen revision
and build both complete sites.

## 11. Team Learning

Checking the exact rendered code catches stale pages. Executing that
code on the named fixtures also detects missing data setup or a call
that no longer works.

## 12. Cross-Product Coverage

This checks the six complete wide and long zero-inflated examples.
It does NOT cover other tutorials or the final package suite.
