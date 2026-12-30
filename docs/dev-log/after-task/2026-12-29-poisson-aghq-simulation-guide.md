# Replay the Poisson quadrature simulation guide

## 1. Goal

Execute the published Poisson quadrature fitting and simulation examples
on wide and long data, then make the replay part of the final local run.

## 2. Implemented

The runner reads the fitting and simulation blocks from the published
guides. It runs them in the two R libraries and in Julia without R on
its path. The fitting example explicitly imports the Poisson family.

## 3a. Decisions and Rejected Alternatives

Use the published blocks directly, so changes to the examples are
tested. Keep the deliberately reordered and sign-aligned fixture in
the separate simulation oracle. This guide replay also aligns the
marginal unit levels and loading signs before comparing exact counts.

## 4. Files Touched

The runner is in `tools/r_oracle/run_poisson_aghq_simulation_guide.py`.
The fitting block is in `docs/src/postfit-extractors.md`. The local
final-run instructions include the new tutorial command.

## 5. Checks Run

The published blocks ran in ordinary Julia, pinned R and the R naming
candidate. Both layouts matched 1,950 seeded counts and 30 masks.
Exact marginal replay used the fitted R unit order and loading sign.
All 14 shell blocks in the final runbook passed syntax validation.

## 6. Tests of the Tests

The fitting section contains a second code block for extracting scores.
The runner selects the fitting block and checks that there is exactly
one block in each language within that part of the guide.

## 7a. Issue Ledger

The new replay applies to the existing saved Poisson simulation case.
The nine assigned API keys remain open.

## 8. Consistency Audit

The same counts feed both layouts. The long form masks two individual
responses and all three responses for one unit. Both layouts exercise
default marginal and explicit conditional simulation.

## 9. What Did Not Go Smoothly

The fitting section initially supplied two blocks when the runner
expected one. The runner now recognizes the transition from fitting
to extracting scores. The default long marginal calls used different
unit draw orders. Their masks agreed, and the explicit order recovered
exact counts.

## 10. Known Residuals

The final candidate installation, full package checks and both site
builds still await the integrated revision.

## 11. Team Learning

Run the code from the guide itself so that missing imports and changed
selectors fail before the rendered site is accepted.

## 12. Cross-Product Coverage

This covers the published wide and long saved training examples.
It does NOT cover fresh-data simulation or nested quadrature.
