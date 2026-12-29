# Ordination figures from replicated Gaussian formulas

## 1. Goal

Draw latent scores, response loadings and available covariance
ellipses from the ordinary Julia formula fit in either data layout.

## 2. Implemented

`ordiplot(fit)` draws a displayable SVG for complete replicated
Gaussian data. It accepts the unit and observation-record tiers and
draws the requested fitted axes in their supplied order. The same
method draws optional response-loading arrows and covariance
ellipses. The existing Julia matrix call keeps its defaults and
continues to return its coordinate data.

## 3a. Decisions and Rejected Alternatives

The fitted-coordinate comparison uses the actual R graphics calls.
The Julia figure includes readable ticks, uses equal scales on two
axes, and uses a single score baseline for rank one. Inference
ellipses require two unrotated axes. The R graphics device and
Julia SVG implement their own display styles.

## 4. Files Touched

The Julia replicated fit dispatch and SVG renderer, the matrix
method help, paired graphics oracle, native regression and parity
guide and ledger.

## 5. Checks Run

All 862 geometry checks passed against the pinned R library and
all 862 passed against the corrected naming candidate. The 102
native and neighboring assertions include the legacy Julia matrix
call. Clean examples executed in both languages and wrote wide
and long figures. The Julia guide passed 11 named assertions
and the process confirmed that R was absent from its search path.

The R pin was `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
The local Julia base was `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.
The Julia site rendered 39 pages and passed 25 navigation targets.
The corrected R candidate passed its 369-page site re-audit.

## 6. Tests of the Tests

Capture the points, arrows and ellipse paths that R actually
passes to its graphics device. Compare the rank-two point and
arrow coordinates within 2e-9 at shared fitted parameters.
Each of the 128 record ellipses per layout has 72 vertices.
Check the squared radii against each engine's own covariance
and check the covariance matrices separately. The figure checks
also count the SVG marks and exercise one-axis and rotated
ellipse refusals.

## 7a. Issue Ledger

The export and its multi-fit method now have two scoped test
cases. Both inventory deletion controls passed. The ledger
contains 1,038 cases on 199 of 284 pinned keys.

## 8. Consistency Audit

Visually inspected the rendered two-axis ellipse overlay and
the rank-one label and arrow positions. The four rank-two SVGs
were also parsed to check the actual marks stay in the plotting
frame and carry the requested axis and response labels. The
reader guide links the matrix help to the formula plot and
supplies a drawing example for each of the preceding fits.

## 9. What Did Not Go Smoothly

The first paired run read parameters from an earlier R fit while
the plot probe had refit the data. The corrected oracle captures
the parameters from the object it plots. Each engine's reported
covariance can then be tested apart from the drawing step.

## 10. Known Residuals

Other fitted classes and arbitrary R graphics device arguments
remain open. Julia preserves its coordinate return on the
existing matrix-based method. The full package suite is pending.

## 11. Team Learning

A plot comparison needs both the fitted quantities and the
marks actually drawn. When ellipse vertex grids follow different
eigenvector signs, compare their squared radii using independently
reported covariance and verify the covariance itself.

Memory receipt: D-392 and D-394.
Golden Set: wide and long rank-one and rank-two fits, explicit
reversed axes, record ellipses, and score-only varimax.

## 12. Cross-Product Coverage

Complete replicated Gaussian formula fits, both layouts and tiers,
rank-one defaults, reversed rank-two axes, and the checked
rotation and uncertainty controls. Other model classes are open.
<!-- check-after-task.R scope marker: does NOT cover -->
