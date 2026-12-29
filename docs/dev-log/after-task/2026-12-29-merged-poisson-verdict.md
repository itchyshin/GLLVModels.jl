# Phylogenetic Poisson convergence check

## 1. Goal

Recheck the phylogenetic Poisson failure from the local Julia package sweep
on the parity candidate with the upstream repair.

## 2. Implemented

Applied the exact patch merged in #2271. The predictor-informed Poisson
fitter uses the shared convergence check for a stalled line search.
The upstream test also uses a stronger signal in its interior-fit fixture.
The patch keeps optimizer settings and test tolerances.

## 3a. Decisions and Rejected Alternatives

Used the verified merge delta instead of reprising the numerical repair.
Its stable patch ID matches the original commit. No assumptions about
acceptance of the other package failures were made.

## 4. Files Touched

- `src/phylo_poisson_xlv.jl`
- `test/test_phylo_poisson_xlv.jl`
- `test/auto/test_xlvverdict_1215.jl`
- `news/xlvverdict-1215.md`
- This report, the local check log, phase snapshot and acceptance ledger.

## 5. Checks Run

Julia 1.13.5 on the Mac, one Julia thread and one BLAS thread, from the
exact parity worktree. The likelihood tests passed 9 checks, the
selected-entry canary passed 27, and the new convergence tests passed 8.
Logs and exact patch are in `../gllvm-runtime/merged-poisson-verdict-1229/`.

## 6. Tests of the Tests

The earlier package sweep failed the selected-entry canary at
`fit.converged`. The updated fixture passes all 27 assertions. Restoring
only the old source in a separate process still passed the eight new
checks on this host. This control did not reproduce the optimizer stall.

## 7a. Issue Ledger

#2271 supplies the merged patch. The repair addresses one of nine Julia
sweep failures. Seven numerical failures and the matrix ridge failure
owned by #2282 remain. The API inventory totals remain 273 of 284 keys
with a scoped case.

## 8. Consistency Audit

Compared the exact patch with the first-parent merge delta, checked
ownership on the four paths and checked the shared helper already used
by the binomial, ordinal, NB2 and Gamma routes. The Beta route has its
own upstream convergence repair in #1816.

## 9. What Did Not Go Smoothly

The old optimizer flag did not fail the new test on this Julia build.
The focused run supports the repaired canary and the fit-to-objective
checks on this host.

## 10. Known Residuals

The current candidate still needs the full package and integration
checks. API rows with open model classes remain in the acceptance ledger.

## 11. Team Learning

Keep an interior-fit canary distinct from a stalled optimizer fixture.
One can remain reproducible when the other depends on the optimizer build.
Memory receipt: active lane preflight, D-392 scope and the existing
ReproGraph acceptance ledger informed this carryover.

## 12. Cross-Product Coverage

This check covers the repaired Julia Poisson canary and the Poisson and
ordinal gradient assertions. It does NOT cover the paired R API,
interval calibration, or the complete Julia package gate.
