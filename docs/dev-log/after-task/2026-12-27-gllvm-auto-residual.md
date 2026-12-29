# Automatic link-residual diagnostic

## 1. Goal

Match the pinned R diagnostic for automatic link-residual variance,
with existing Julia advisory behavior preserved.

## 2. Implemented

`check_auto_residual(fit; rule = :gllvmtmb)` reports quiet success on
the checked ordinal probit and logit fits, on a fit with Gaussian,
Poisson and Bernoulli responses, and on an all-count integrated-source
fit. On the integrated count and detection fit it refuses the check
and names each response whose observations use both families.

## 3a. Decisions and Rejected Alternatives

The R check groups fitted family IDs within each response. It admits
different families across responses and repeated uses of one family
within a response. Ordinal liability variance already enters once under
the R automatic rule. The one-argument Julia advisory keeps its original
fields and probit message.

## 4. Files Touched

The explicit rule is in `src/diagnostics.jl`. Paired fixtures are in
`tools/r_oracle/auto_residual.R` and `.jl`. The native diagnostic suite
covers both rules on fitted ordinal data. The parity guide shows the
explicit call alongside R.

## 5. Checks Run

Both R runs generated five byte-identical files. The paired Julia suite
passed 48 assertions. All 142 native diagnostic assertions passed.

The exact guide blocks ran in clean sessions and both returned status
`ok`. Both tutorial pages rendered. The local Julia site passed 54 source hashes, 39 rendered pages and 25 navigation targets. The checked guide and existing R reference both contain the diagnostic.

The R pin is `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
The Julia base is `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.
Reference main is `36dde4a1a6b024b360dea3f23d1d3f5eb97668bd`.

## 6. Tests of the Tests

The current native ordinal-probit advisory would fail the R report
assertion. A check that rejects every integrated model would fail the
all-count case. A check that accepts any converged fit would fail the
count and detection refusal. The R fixture also checks quiet success
and R's invisible return.

## 7a. Issue Ledger

Two cases for one inventory entry bring the ledger to 831 scoped cases
across 143 of 284 entries. Another 141 entries have no scoped case.
Both inventory deletion controls passed.

## 8. Consistency Audit

The existing Julia umbrella diagnostic still calls the one-argument
method, so its report retains the same fields and advisory. The new
option reads the family IDs and response IDs stored at fitting time.
Neither rule changes an extractor setting.

## 9. What Did Not Go Smoothly

The first Julia probe used the checkout project without its resolved
dependencies. Running the probe in the retained test environment loaded
the exact worktree and reproduced both family IDs for each response.

## 10. Known Residuals

The integrated-source fixture uses the existing `fit_isdm_gllvm`
entry point. Accepting that family through ordinary `gllvm` remains
open. The complete package suites and final two-site verification
remain gates on the full API migration.

## 11. Team Learning

Compare fitted family IDs per response before issuing a diagnostic.
The same list of families can give different results when assigned
across responses or within one response.

Memory receipt: D-392, the pinned R diagnostic source, the routed
GLLVM manifest and the prior parity checkpoint. Golden Set: ordinal
probit and logit, distinct families across responses, mixed families
within responses, all-count sources and nonfit refusal.

## 12. Cross-Product Coverage

The checked GLLVM cases are ordinal and integrated-source diagnostics,
plus a model with one family per response.

`does NOT cover`

DRM diagnostic rules and the remaining GLLVM fit classes.
