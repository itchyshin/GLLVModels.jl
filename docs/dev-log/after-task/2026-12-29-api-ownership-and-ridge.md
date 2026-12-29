# API ownership, private R printers and the ridge guard

## 1. Goal

Assign the remaining public API work to its existing owners, record
the approved R-only printer exceptions and resolve the rank-zero
ridge-path regression using the owner's existing guard.

## 2. Implemented

The public workflow inventory records the nine owned keys and their
exact work. The two private R printer cases have explicit exceptions.
The local Julia candidate applies only the three-line matrix ridge
guard from #2282 at `dfd4b4e769a62533c1fe98d40dbf1eb89a3f23d1`.

## 3a. Decisions and Rejected Alternatives

Keep #2190, #2185, #2065, #2110 and the AGHQ profile draft with
their existing work. D-394 still holds the two anisotropy plots.
The owner approved two R-only exceptions for the private study
printers. Reserve the one final full run for the integrated
candidate that includes the remaining owned work.

## 4. Files Touched

The inventory and scoped cases record the owner decisions. Two R
oracle scripts replay the printers. The ridge change is confined to
the existing matrix loop in `src/ridge_path.jl`.

## 5. Checks Run

Both registered printers match the pinned R source and render the
checked report shapes. The ridge fixture passes 210 checks with
the exact owner's guard. The baseline replay on Julia main
`b4dcbe167` has 506 passes and reproduces the same seven numerical
failures with zero test errors. The older frozen suite has one
additional rank-zero ridge failure.

The targeted Julia replay covers all fourteen files changed after
the previous snapshot. Native and fitted checks ran on the Julia
checkout, and the exact rendered-site input list matched. The
additional README replay passed 24 assertions. The pinned and
ordinary retained Q–Q checks passed all 2,853 assertions, with
byte-identical SVG output.

## 6. Tests of the Tests

Compare the actual patch with the owner hunk and the exact ridge
fixture. Check the pinned R registrations and private status
before comparing print output. Keep the names and line numbers of
the seven upstream failures separate from the candidate regression.

## 7a. Issue Ledger

The ledger has 1,293 scoped cases across 275 of 284 pinned keys.
The nine open keys remain assigned to the identified existing work.
Both ledger deletion controls pass. The full acceptance gate remains
open.

## 8. Consistency Audit

The guard refuses a latent factor count of zero within each requested
ridge grid row. This keeps the existing matrix result and its
ridge-specific error text. The report interface belongs to #2185.

## 9. What Did Not Go Smoothly

A whole-file comparison against the #2282 branch was too broad.
The two branches contain different surrounding code. Checking the
isolated candidate against the parity source shows only the three
owner-supplied added lines.

## 10. Known Residuals

The scope label `does NOT cover` applies to the #2185 display and
the other APIs which await delivery in their existing lanes.

## 11. Team Learning

Classify failures on exact main before deciding which ones the
candidate introduced. A narrow existing owner patch can be tested
in isolation while independent work proceeds.

## 12. Cross-Product Coverage

Pinned R provides the two report oracles and the ridge fixtures.
The scope label `does NOT cover` applies to the final integrated
package run or to a public release.
