# Replay the ridge display owner patch on the local parity source

## 1. Goal

Check whether #2185's existing ridge display can be reused alongside
the separately verified rank-zero guard in the parity lane.

## 2. Implemented

An isolated package copy takes the exact source patch from
`a931a8542644f5d361e9981ff1bfc14facc37a42`. The source hash comparison
covers 324 inputs. The only source difference is `src/ridge_path.jl`.

## 3a. Decisions and Rejected Alternatives

Keep the owner draft as the source of the display. Use the existing
patch rather than starting a second implementation. Local reuse awaits
the requested ownership decision. The other owned keys keep their
current assignments.

## 4. Files Touched

The parity workflow and acceptance log record the exact evidence.
The isolated package, patch, tests and rendered report text are under
`../gllvm-runtime/ridge-display-owner-replay-1230/`.

## 5. Checks Run

The exact owner tests pass 111 assertions and the existing ridge
regression passes 210. Five new isolated checks compare the loaded
Julia display with the native R printer. Both pinned R builds print
the same evidence for the three controlled traits.

## 6. Tests of the Tests

One trait has a converged infinite-scale fit and uses the boundary
comparison. Another has an unconverged infinite-scale fit and uses
elasticity. A third gives insufficient evidence. The three
classification lines match pinned R. Julia's compact display also
passes its existing assertion.

## 7a. Issue Ledger

The ridge printer gains a current isolated verification receipt.
The working candidate still has nine assigned keys pending.

## 8. Consistency Audit

The #2190 plot draft prepares data and so needs actual rendering proof
under D-392. The two #2110 entries remain held under D-394. The ridge
report fixture uses the loaded package method and retains a controlled
fit-error row.

## 9. What Did Not Go Smoothly

The owner patch's final hunk applies three lines later because the
candidate already includes the rank-zero guard. The source comparison
and the passing rank-zero fixture verify the final composition.

## 10. Known Residuals

The isolated patch is outside the integrated candidate. The final
suite and site checks still need the frozen integration.

## 11. Team Learning

Apply the exact owner patch in an isolated copy and check the combined
archive before asking for local reuse. A clean patch apply alone does
not exercise the preserved fit guard or the public report.

## 12. Cross-Product Coverage

The receipt checks native R printing and native Julia ridge paths.
It does NOT cover the other eight assigned API keys or the final
integrated revision.
