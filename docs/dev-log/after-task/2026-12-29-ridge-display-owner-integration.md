# Integrate the approved ridge-path display

## 1. Goal

Reuse the owner patch for the ridge-path printer and verify it with the
existing rank-zero fitting fix.

## 2. Implemented

Applied the exact source and test patch from #2185 at
`a931a8542644f5d361e9981ff1bfc14facc37a42`. The ordinary text display
shows the fitted table and the per-response stability classifications.
The compact display retains its prior form.

## 3a. Decisions and Rejected Alternatives

Shinichi approved reusing the checked patch in the local review
candidate. The owner patch retains the existing rank-zero guard and
is byte-identical to the earlier isolated composed source.

## 4. Files Touched

The existing fit and display methods are in `src/ridge_path.jl`.
The owner tests and paired display fixture now travel with the
candidate. The guide and inventory describe the ordinary report.

## 5. Checks Run

All 111 owner checks, 210 fitting and dispatch checks, and five
paired display checks passed. Both R builds printed identical tables.
The exact baseline-failure mapping still treats the separate ridge
fit regression as repaired.

## 6. Tests of the Tests

The fixture has a converged infinite-scale fit, an unconverged one
and a response with too little finite-scale evidence. The paired check
matches the column names and all three displayed classifications.

## 7a. Issue Ledger

The pinned `print.gllvmTMB_ridge_path` key now has tested coverage.
The strict inventory has 1,432 scopes on 276 of 284 keys.

## 8. Consistency Audit

The exact owner tests were copied without modification. The existing
fit tests exercise rank zero separately from the display. Both R
libraries returned the same text from the controlled input.

## 9. What Did Not Go Smoothly

The fit guard had already moved part of the display patch's source
context. The existing composition applies and matches the isolated
source checked before approval.

## 10. Known Residuals

Eight assigned keys remain. The final integrated run is still
waiting for their tested coverage or written owner dispositions.

## 11. Team Learning

Check the printer and the fit independently when their changes share
one file. A report that displays correctly can still hide a fit regression.

## 12. Cross-Product Coverage

This covers the native ridge-path display and the adjacent Gaussian
fit tests. It does NOT cover rendering for the held plot keys.
