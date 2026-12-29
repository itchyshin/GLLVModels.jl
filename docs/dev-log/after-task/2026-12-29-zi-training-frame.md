# Fitted training frames for zero-inflated counts

## 1. Goal

Read the training counts and count-intercept terms from ordinary
zero-inflated fits in wide and long data.

## 2. Implemented

Julia's ordinary `modelframe` and `terms` now read the training grid on
complete zero-inflated formula fits. The long grouped-binomial formula
accepts paired successes and failures. It also accepts a trial total
minus successes in the second argument of `cbind`.

## 3a. Decisions and Rejected Alternatives

The native frame returns separate counts. The R table view returns a
matrix of successes and failures. The original success column with
an explicit trial matrix remains supported, including zero-trial
cells. The new paired long call requires positive totals.

## 4. Files Touched

The formula methods and training-grid accessors are in `src/`. The
paired example is in `docs/src/gllvmtmb-parity.md` and the assertions
are in `tools/r_oracle/zi_training_frame.jl` and
`test/auto/test_zi_training_frame.jl`.

## 5. Checks Run

Both R builds produced 19 byte-identical output files. Julia passed
84 frame and term checks, 40 design checks, 227 retained binomial
checks and six package regression checks. The copied guide rendered
as a local preview. Fixtures, outputs and the preview are saved in
`../gllvm-runtime/zi-training-frame-1230/`.

## 6. Tests of the Tests

Compare the training frame by unit and response on 2,640 cells.
The grouped-binomial matrix must carry the actual failure counts.
Changing the returned frame tests that its columns are independent
of the saved fit.

## 7a. Issue Ledger

This covers the six complete formula routes for the two training
accessors and the long paired binomial call. The nine assigned
inventory keys remain with their owners.

## 8. Consistency Audit

The published code blocks use the same success and failure counts
through fitting, frame extraction and the design. The returned terms
describe the count intercepts. Structural-zero intercepts still
contribute to the fitted parameter count.

## 9. What Did Not Go Smoothly

Julia's `@formula` resolves function names in the calling module.
The quoted `cbind` formula uses the package's existing count-pair
parser and needs no extra function in the caller.

## 10. Known Residuals

The integrated package and site checks are still pending.
The repository-wide acceptance checker also reports a pre-existing
ledger syntax error in the separate Totoro simulation lane. The
report structure and the GLLVM inventory check passed.

## 11. Team Learning

A frame check needs the response labels and both binomial counts.
A comparison of design matrices alone cannot detect a mismatch
in the failures column.

## 12. Cross-Product Coverage

The paired checks cover complete zero-inflated Poisson, NB2 and
grouped binomial formula fits. This does NOT cover missing outcomes
or models with additional fixed predictors.
