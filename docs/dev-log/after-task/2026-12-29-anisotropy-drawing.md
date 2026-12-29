# Isotropic spatial range drawing reference for #2110

## 1. Goal

Refresh the held anisotropy helpers against the exact pinned R build
and capture what their two public plot calls draw.

## 2. Implemented

Refitted the draft's Gaussian spatial latent and independent fixtures
using their saved mesh vertices and triangles. Captured the ggplot
path and both R figures for each fit. Replayed the Julia draft in a
detached checkout.

## 3a. Decisions and Rejected Alternatives

Keep D-394 in effect. Both R drawings represent the same isotropic
range assumption. The axes have equal scale and the circle is not an
estimate of directional anisotropy.

## 4. Files Touched

The reference, figures and coordinate checks are in
`../gllvm-runtime/anisotropy-drawing-1230/`. The workflow ledger now
names the distinct drawing and argument requirements. Neither
package's implementation changed.

## 5. Checks Run

Both pinned R builds reproduced all four PNGs and both fitted
coordinate paths byte for byte. All 26 focused Julia draft assertions
passed. Each path has 361 vertices, and the normalized R and Julia
coordinates agree within 3.56e-15. The independently fitted radii
differ by 2.78e-7 and 8.34e-6 for the latent and independent models.

## 6. Tests of the Tests

The ggplot path must use the returned geometry and draw both zero
guides. The base plot must have equal physical units on both axes
and return the geometry invisibly. Dividing by each fitted radius
checks the drawing shape independently of the fitted range.

## 7a. Issue Ledger

Both methods stay with #2110. `plot_anisotropy()` draws by default in R.
The Julia draft defaults to a table and refuses `return_data=false`.
The `plot_anisotropy2()` result also lacks a drawing. R rejects
`model=true` while the draft accepts it as the numeric model.

## 8. Consistency Audit

R reads the coordinate labels from the mesh. The draft requires the
explicit axes to recover `lon` and `lat`. Both R fits use a column named
`response` and the literal `trait` marker inside the spatial term.

## 9. What Did Not Go Smoothly

The older fixture script retriangulated the mesh and changed its node
order on the current fmesher. The verified replay passes the original
triangles. The naming library needed fmesher from the adjacent pinned
library. An initial chart used extended numeric printing, which made
its tick labels too long. The retained PNG uses normal axis labels.

## 10. Known Residuals

The held Julia methods still require drawing, argument parity and a
verification on the integrated candidate.

## 11. Team Learning

Compare the fitted radius separately from the circle shape. Equal
axis scaling, original coordinate labels and draw-by-default behavior
are part of the plotting contract.

## 12. Cross-Product Coverage

This covers two isotropic Gaussian spatial fixtures and their native
R plots. It does NOT cover directional anisotropy, spatiotemporal
models, Julia drawing, or the final integrated suite.
