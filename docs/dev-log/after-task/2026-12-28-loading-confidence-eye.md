# Loading confidence eyes

## 1. Goal

Draw loading confidence intervals from the ordinary Gaussian fitting
workflow and check the visible marks against pinned gllvmTMB.

## 2. Implemented

`plot_loadings_confidence_eye` draws the fitted estimates and available
intervals from a confirmatory Gaussian formula fit or a supplied loading
table. Each panel shows one latent axis. The caller can add a null-region
band, change the response order and zoom the loading axis.

## 3a. Decisions and Rejected Alternatives

A finite interval determines the lens geometry independently of the
Hessian flag. A finite center and nonzero finite width are required for
a lens. A usable interval with missing SE uses the pinned width rule.
Pinned points retain their own color. A pinned raw loading can have a
nondegenerate interval on the standardized scale. Julia stacks axis
panels and labels the null region in the SVG legend.

## 4. Files Touched

The Julia renderer is in `src/r_api_loading_eye.jl`. The paired oracle
generates the fitted and supplied-table layers. The SVG audit checks the
visible marks. The README, post-fit reference and paired guide link to
the example with both formula layouts.

## 5. Checks Run

All 126 paired assertions and eight package checks passed. Both R
libraries produced identical fixture files. Six Julia SVGs matched the
pinned point, polygon and band geometry. The wide and long guides ran in
fresh processes with a maximum interval difference of 2.34e-7.
The local Julia site passed 39 rendered pages and 25 navigation targets. The confidence-eye SVG and both layout examples render.

R oracle 217a2e6b3408e050da44018af4387ef4a8a3dc96.
Julia branch codex/api-ledger-1226 at
f2655ddc089f1619e3d5a03acbbef1c1f2571f16 plus local changes.

## 6. Tests of the Tests

Check points, lenses and null bands independently. A table with valid
bounds and a false Hessian flag keeps its lenses. Removing bounds leaves
the points. An ordered table changes both response and axis positions.
Changing one lens vertex in a copy makes the SVG audit fail.

## 7a. Issue Ledger

One scoped case brings the inventory to 1,158 cases on 232 of 284 keys.
The pinned inventory deletion checks passed.

## 8. Consistency Audit

On the fitted two-axis example, R and Julia show six lenses and eight
points. The fitted rank-one example has two raw lenses. Its standardized
estimates have zero-width intervals. The test also checks a supplied
nonzero-width standardized interval for a pinned raw loading.

## 9. What Did Not Go Smoothly

The first fitted polygon comparison applied the tolerance to the vector
norm rather than each vertex. The corrected comparison tests individual
positions. The largest fitted polygon difference was 1.20e-5.

## 10. Known Residuals

Pinned R can error on an infinite interval endpoint in a supplied table.
Julia keeps the finite marks. That edge remains outside the paired
contract. Broader fitted classes and the full package suite remain open.

## 11. Team Learning

A pinned coordinate, an available interval and a fitted Hessian verdict
answer different questions. Test each before claiming agreement in the
marks on a confidence plot.

Memory receipt: D-392 and the local 2026-12-28 AGENT_LOG entry.
Golden Set: two-axis wide and one-axis long Gaussian fits, ordered
tables, null bands, missing SE and zero-width intervals.

## 12. Cross-Product Coverage

The gate label `does NOT cover` applies to other fitted classes,
unbounded interval plotting and coverage calibration.
