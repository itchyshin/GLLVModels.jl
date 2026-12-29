# Covariance plot drawing reference for #2190

## 1. Goal

Supply the exact drawn layers the three covariance and correlation
plots in GLLVModels PR #2190 need to match.

## 2. Implemented

Rendered five public R plot variants on one two-tier fixture and saved
the ggplot layer coordinates. Replayed the exact Julia draft and
checked whether the returns draw when shown as SVG or PNG.

## 3a. Decisions and Rejected Alternatives

Keep the three plots with #2190. The nearby Julia SVG functions supply
examples of display integration. The existing loading-eye curve
uses different geometry from the R correlation eye. Reusing that
curve unchanged would alter the drawing.

## 4. Files Touched

The fixture, rendered plots, layer checks and draft replay are in
`../gllvm-runtime/covariance-plot-drawing-1230/`. The ledger and
engineering log record the findings. No production source changed.

## 5. Checks Run

Pinned R and the naming candidate produced byte-identical layer tables
and PNGs. The checks verified two interval segments, four point marks,
400 ribbon coordinates, six heatmap labels, 640 ellipse vertices
and four confidence stars. The exact Julia draft passed all 69
existing tests and 15 fixture-specific assertions.

## 6. Tests of the Tests

The forest segments run from the input lower bounds to the input upper
bounds. The correlation eyes use the width transformed to the Fisher
scale around the fitted estimate. For the estimate 0.60, the forest
segment spans 0.20 to 0.80 and the eye spans approximately 0.2404 to
0.8148. Both tiers are checked independently.

## 7a. Issue Ledger

The prepared Julia rows pass on the shared fixture. The five results
have no SVG or PNG display method. The three keys remain with #2190
under the drawing requirement. The D-394 hold on #2110 stays in effect.

## 8. Consistency Audit

The R heatmap draws point estimates and leaves uncertainty out of the
tiles. The ellipse view draws stars only for cells with intervals
that exclude zero. Pairs lacking an interval remain visible.

## 9. What Did Not Go Smoothly

An initial ellipse orientation check assumed that both drawn coordinate
correlations would exceed 0.5 in magnitude. The fixture includes a
correlation of -0.45. The final check independently reconstructs all
vertices from the fitted ellipse axes.

## 10. Known Residuals

The owner needs drawing tests on the Julia public calls and then the
integrated run. No Julia plot artifact is claimed.

## 11. Team Learning

Use separate tests for interval segments, confidence-eye polygons and
matrix marks. Matching a row with an estimate and bounds cannot establish
that all three drawings communicate the same quantities as R.

## 12. Cross-Product Coverage

This covers the checked R plotting modes and Julia data outputs on the
shared fixture. It does NOT cover drawing in the Julia draft, the two
D-394 anisotropy plots, or the final suite.
