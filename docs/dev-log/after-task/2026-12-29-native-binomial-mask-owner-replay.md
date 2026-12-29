# Native binomial residual mask on the owner patch

## 1. Goal

Check the native positional Binomial residual contract in the live
parity engine and on the existing #2194 patch.

## 2. Implemented

An isolated package copy applies the exact #2194 hunk at
`acbc8b29b08a4bdba35a47bcf7aa5969a0fcc979`. The candidate and copy
share 321 of 324 engine inputs. Only the three source files from the
owner patch differ.

## 3a. Decisions and Rejected Alternatives

The existing native residual change remains with #2194. Test it against
the parity engine and compare it with the retained exact CDF report as
a separate public call. The mask convention for native numeric
matrices is `NaN` at unmeasured positions.

## 4. Files Touched

The parity gate and check log record the isolated evidence. The exact
patch, source hashes and checks are under
`../gllvm-runtime/binomial-mask-owner-replay-1230/`.

## 5. Checks Run

The focused native case passes nine checks on each source. The current
engine returns finite residual values at all five masked cells. The
owner patch returns `NaN` at those exact positions for both Pearson and
randomized quantile residuals. Both sources keep the measured zero
finite. All 336 assertions in the exact owner test and 232
retained grouped Binomial comparisons against pinned R also pass.

## 6. Tests of the Tests

The fixture masks two individual cells and one whole unit. The
placeholder at unmeasured cells is zero, and a separate measured cell
has an observed count of zero. The check verifies the layout and
measured residuals independently of the fitted mask.

## 7a. Issue Ledger

BE6 retains the native mask ownership boundary. BE7 refers to the
ordinary retained exact CDF report, where the returned table has its
own missing-value convention.

## 8. Consistency Audit

The exact owner patch changes native positional residuals across
several families. This branch only records the isolated comparison.
The parity engine source and its pinned R reference were preserved.

## 9. What Did Not Go Smoothly

Several source hunks apply at shifted line numbers because the parity
lane has local edits in the same file. The staged comparison confirms
that the applied changes are confined to the three owner paths. The
owner suite emits fit warnings for its rank-one binary and grouped
NB2 fixtures. Its tests address residual masks and placeholder
invariance on those fits.

## 10. Known Residuals

BE6 awaits delivery of the owner patch. The final integrated suite
and site checks still await the frozen revision.

## 11. Team Learning

Place one measured zero beside numeric placeholders in masked cells.
Checking the exact missing positions prevents a filter based on the
response value from passing a mask test.

## 12. Cross-Product Coverage

The native case exercises explicit positional masking of grouped
Binomial counts. This receipt does NOT cover inferential guarantees
for other families or the final integrated candidate.
