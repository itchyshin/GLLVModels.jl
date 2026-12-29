# Fitted Gaussian correlation tiles and ellipses

## 1. Goal

Draw the fitted response-correlation views from ordinary
`GLLVModels.plot` and check their data and geometry against pinned R.

## 2. Implemented

The default chart uses between-unit correlations in the upper triangle
and within-unit correlations in the lower triangle when both tiers
are fitted. A single tier fills both triangles. The diagonal stores
one with muted fill and no text label. The ellipse view draws the
same off-diagonal correlations with 80 points per glyph.

The explicit R Julia-engine training-design rule also covers the
checked long Gaussian formula. The ordinary frame, matrix and terms
still read the saved native design.

## 3a. Decisions and Rejected Alternatives

Build the plots from the fitted covariances and shared report-row
definitions. The figure exposes the plotted data and draws as SVG.
The correlation views choose tiers from the fit. The `level` selector
is inert for these types in pinned R. The checked Julia plots accept
point fits and report the tier provenance.

## 4. Files Touched

The new fit plotting method and its renderer live in `src/r_api_fit_plot.jl`.
The paired oracles check rendered cell locations, labels, colors and
ellipse paths. The guide includes both Julia figures and runs wide
and long formulas in both languages. The existing bridge oracle
now exercises the long fit.

## 5. Checks Run

All 366 plot checks, 90 live-bridge checks and 54 native regressions passed. Both paired tutorials ran. The local Julia site passed 39 pages and 25 navigation targets. Both rendered SVG diagrams and the R reference were checked.

R oracle 217a2e6b3408e050da44018af4387ef4a8a3dc96.
Julia branch codex/api-ledger-1226 at
f2655ddc089f1619e3d5a03acbbef1c1f2571f16 plus local edits.

## 6. Tests of the Tests

Change the fitted response order and fit both rank one and rank two.
Check coordinates from the actual R plot layers and the actual SVG.
The rank-one ellipses collapse to lines. The replicated fixture
gives different correlations at the two tiers, so reversing the
triangles changes six plotted cells.

## 7a. Issue Ledger

There are 1,186 scoped cases on 256 of 284 pinned keys.
Both deletion controls passed. The five other fit plot types
have new R reconnaissance and remain open on this generic.

## 8. Consistency Audit

Pinned and response-naming R chart tables are byte-identical.
The native Julia colors agree with the checked R channels within
two RGB units. The paired checks compare fitted estimates and
actual plot geometry separately. Both Julia figures were
inspected in a local browser.

## 9. What Did Not Go Smoothly

The first comparison interpreted numeric-looking plot labels as
numbers and used a vector norm on repeated ellipse coordinates.
The corrected check keeps labels as strings and applies numeric
tolerances per plotted value or point. The replicated R fixture
reports a variance boundary. Its figures show fitted point
estimates. The Julia caption fits without cropping.

## 10. Known Residuals

Bootstrap intervals, additional fit classes and the five other
fit plot types remain open. The full package suite remains open.
The held plotting pull request stays in its own lane.

## 11. Team Learning

Key correlation cells by response labels and fitted tier.
Check the actual drawn polygon vertices as well as the original
data table. Test rank-one and rank-two ellipses separately.

Memory receipt: D-392, D-394 and the local GLLVM AGENT_LOG entry.
Golden Set: permuted labels, rank-one ellipses, two fitted tiers,
muted diagonal, rendered geometry and long JuliaCall refusal.

## 12. Cross-Product Coverage

The gate label `does NOT cover` applies to other plot types, bootstrapped
intervals, the held plotting functions and DRM.
