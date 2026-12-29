# Pre-fit screen and latent-rank diagnostic displays

## 1. Goal

Compare the public Julia text displays for the pre-fit screen and
Gaussian latent-rank selection with pinned gllvmTMB. Verify the ridge
display from the separate draft without adding a duplicate implementation.

## 2. Implemented

The Julia screen display shows stored separation counts and up to
five actionable recommendations. Read the full recommendation table
with the existing accessor. The explicit R-style rank report includes
saturation, a unit BIC column when selected, and a message for each
failed fit. The fit results and the default Julia rank text are unchanged.

## 3a. Decisions and Rejected Alternatives

Apply the pinned saturation rule to reported likelihoods. A clearly
worse likelihood stays distinct from a tie. A fit that throws keeps
its attempted rank and error message, with unavailable statistics
displayed as `NA`.

## 4. Files Touched

The new display dispatch uses the existing typed screen and rank
results. The paired guide shows the R print and the ordinary Julia
display. The oracle includes known screen recommendations, two real
Gaussian rank fits, and controlled states for the display differences.

## 5. Checks Run

The 54 focused Julia checks and 15,231 native regressions passed. All nine separate read-only ridge draft checks passed. The paired examples ran. The Julia site passed 39 pages and 25 navigation targets.

R oracle 217a2e6b3408e050da44018af4387ef4a8a3dc96.
Julia branch codex/api-ledger-1226 at
f2655ddc089f1619e3d5a03acbbef1c1f2571f16 plus local edits.
Read-only ridge draft a931a8542644f5d361e9981ff1bfc14facc37a42.

## 6. Tests of the Tests

The failing rank has a row and its error text.
A separate rank loses one likelihood unit and stays unsaturated.
A near-tied rank has an unavailable Hessian and is flagged as saturated.
The screen fixture has seven actionable rows and displays five.

## 7a. Issue Ledger

There are 1,194 scoped cases on 258 of 284 pinned keys. The new
cases cover the screen and rank display rows. Both deletion controls
passed. The ridge print row remains open on this candidate.

## 8. Consistency Audit

Pinned and response-naming R displays are byte-identical for the tested
cases. The paired website example selects rank one in both engines
and prints the same rounded criterion values. The native Julia print
tests exercise the existing labels and the unavailable-Hessian note.

## 9. What Did Not Go Smoothly

The no-warning screen test initially supplied a multidimensional array
as table columns. Converting the Cartesian fixture to ordinary columns
let the public screen run. This required a fixture correction only.

## 10. Known Residuals

This verifies screen rendering and the availability of the reported
Gaussian rank quantities. Fixed-design separation computation has
separate coverage. The ridge draft was verified in an isolated module
and is absent from the parity candidate. The full package gates remain open.

## 11. Team Learning

A rendering test can preserve the failed attempt without retaining a
fit object for that attempt. Probe the ridge boundary with a converged
and an unconverged infinite-penalty-scale refit separately.

Memory receipt: D-392, D-394 and the local GLLVM AGENT_LOG entry.
Golden Set: actionable count, five-row screen limit, Hessian unavailable,
saturation at a tie, clearly worse rank, and retained fitting error.

## 12. Cross-Product Coverage

The gate label `does NOT cover` applies to other rank result classes,
ridge integration, held plot helpers and DRM.
