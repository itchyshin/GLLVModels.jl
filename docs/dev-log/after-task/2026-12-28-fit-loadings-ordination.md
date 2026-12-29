# Fitted Gaussian loadings and ordination

## 1. Goal

Draw fitted loadings and ordination with ordinary `GLLVModels.plot`
and compare both views with pinned gllvmTMB.

## 2. Implemented

The heatmap shows raw loadings in fitted response order and marks
explicit fixed loadings. Ordination accepts fitted tier, rotation,
sign anchors and axis selection. Rank one draws score points and
loading stems. Rank two draws arrows, and three axes draw a pair grid.

## 3a. Decisions and Rejected Alternatives

The heatmap uses the raw fitted loadings. The ordination defaults to
the unit tier and grouped varimax rotation. Each of its three panels
uses the same display span for graphical label placement.

## 4. Files Touched

The ordinary plot dispatcher routes to the new loading and ordination
views. The raw heatmap reuses the rotated heatmap renderer.
The paired oracles check the actual layers and the parity guide
shows both views on equivalent wide and long formulas in R and Julia.

## 5. Checks Run

All 314 focused, 366 correlation and 29 native checks passed. Both paired tutorials ran. The local Julia site passed 39 pages and 25 navigation targets. Both rendered SVG diagrams and the R reference were checked.

R oracle 217a2e6b3408e050da44018af4387ef4a8a3dc96.
Julia branch codex/api-ledger-1226 at
f2655ddc089f1619e3d5a03acbbef1c1f2571f16 plus local edits.

## 6. Tests of the Tests

Check coordinates from the actual R plot layers and the actual SVG.
Permute the fitted response order and the displayed axes. Fit both
replicated tiers and use a separate fixed-loading fixture to test the
marker. Compare each rank-three panel to its corresponding R layer.

## 7a. Issue Ledger

There are 1,188 scoped cases on 256 of 284 pinned keys. Both deletion
controls passed. The new checks add two cases to the existing plot key.

## 8. Consistency Audit

The pinned and response-naming R table exports are byte-identical.
The guide uses the ordinary Julia namespace. The rendered site
contains the same SVGs the Julia tutorial writes.

## 9. What Did Not Go Smoothly

The initial rank-three comparison found that using a panel-local span
shifted its labels. A shared span recovered the expected coordinates.
The fixed-loading symbol initially overlapped its value. It now sits
in the tile corner when values are shown.

## 10. Known Residuals

Integration, communality and variance plots remain open, along with
other fit classes and full-suite verification. This pass executed
the R example and checked its existing local reference.

## 11. Team Learning

Check rank, response order and tier independently. Keep geometric
checks for loading labels separate from tests of their fitted values.

Memory receipt: D-392, D-394 and the local GLLVM AGENT_LOG entry.
Golden Set: raw tiles, fixed marks, rank-one stems and rank-three
pair grids.

## 12. Cross-Product Coverage

The gate label `does NOT cover` applies to other plot views, the
held plotting pull request and DRM.
