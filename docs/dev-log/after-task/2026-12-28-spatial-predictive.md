# Gaussian spatial predictive figures

## 1. Goal

Make the ordinary Julia fit-based predictive check work on the verified
Gaussian spatial formula fits. Compare the actual figure layers with pinned R.

## 2. Implemented

The Q–Q plot accepts exact Gaussian residuals and simulation ranks. Grouped
checks draw observed statistics, simulated medians, and central 95% simulation
intervals. The density overlay draws observed and pooled simulation curves.
Users can select a response before plotting or choose marginal training draws.
A Gaussian fit refuses the count rootogram.

## 3a. Decisions and Rejected Alternatives

Reuse the existing Julia figure objects and renderers. Their data tables
remain accessible through diagnostic_table. The selected response rows keep
the fitted input row IDs. The density overlay uses a dashed simulated line
and a solid observed line, so readers can distinguish them without color.

## 4. Files Touched

The Gaussian spatial methods now call the existing Q–Q, grouped and density
renderers. The Julia tutorial includes a Q–Q SVG from the executed example.
The R spatial article includes its own rank example. The oracle reads R
plot layers and checks the Julia renderer's points, lines and intervals.

## 5. Checks Run

The final pinned run passed 172 Julia assertions, including the 97 spatial simulation and residual checks. The native spatial file passed 66 assertions and the shared integrated-source renderer passed 90 neighboring checks. Both guides rendered three figures in fresh sessions. The Julia navigation and reader audit checked 25 targets and 39 pages. The local R site has 369 pages and renders the updated article.

Pinned gllvmTMB revision 217a2e6b3408e050da44018af4387ef4a8a3dc96.
Julia base f2655ddc089f1619e3d5a03acbbef1c1f2571f16.

## 6. Tests of the Tests

Check original row IDs and selected responses first. Compare Q–Q points
and lines, interval ends and observed marks, and both density curves against
the built R layers. Check the emitted SVG coordinates independently of the
returned Julia tables. SVG rounds each coordinate, so the pixel tolerance
applies to individual marks.

## 7a. Issue Ledger

Five scoped cases extend predictive_check and diagnostic_table. The
inventory has 1,129 verified cases on 221 of 284 keys. The deletion controls
passed. PR #2110 remains an open draft under D-394.

## 8. Consistency Audit

The three figure types keep their own scales. I inspected the four paired
diagnostic views and both guides, including the grouped interval label and
distinct density line styles. The Julia Q–Q line shows the part of the
fitted reference line inside its axes. The data and line estimand agree
with pinned R's fit-based plot.

| Figure | Source and scale | What I checked in the render |
|---|---|---|
| Exact Q–Q | One conditional residual per measured row on the standard normal scale | Four response panels, point positions and the reference line. All measured rows appeared. |
| Rank Q–Q | Simulation ranks for one response on the standard normal scale | One selected panel, signed residuals and the reference line. The complete fixture has no missing points. |
| Grouped median | One measured median per response and the central 95% range of simulated medians | Open observed marks, simulated centers and both interval ends. The legend describes the intervals. |
| Density overlay | Measured and pooled simulated responses in the original response units | Both curves are visible. The simulated line is dashed and the observed line is solid. |

The independently fitted tutorial figures also agree in their drawn
coordinates. The largest differences were 0.005 pixels for the Q–Q
points, 7.1e-6 pixels for grouped interval ends and 0.00051 pixels for
the density curves, including SVG rounding.

A separate covariance pilot checks the next public route. Pinned R returns
the field coefficient covariance before mesh projection on the dependent,
latent and augmented fits, with an independently reproduced maximum
difference of 2.1e-13. The Gaussian observation variance is separate.
The fixed-strength scalar and independent fits refuse this covariance
extractor, including the explicit spatial Omega request.

## 9. What Did Not Go Smoothly

The first render test compared an array norm with the rounding bound for
one coordinate. This gave false failures even when all individual marks
matched. The corrected assertion checks the largest per-coordinate error.
R keeps the older trait spelling for its predictive selector.

## 10. Known Residuals

The public Julia spatial covariance extractors are the next checkpoint.
The diagnostic figures provide their own plot data and the Julia fit
verdict. The complete R fit-health report remains open, as do the
full package suites.

## 11. Team Learning

Capture the drawn layer values from both plotting libraries. A correct
prediction table can still produce an incorrectly scaled point, interval
or curve.

Memory receipt: D-392 and D-394.
Golden Set: fitted residuals, marginal rank jitter, grouped response
statistics, density layers, and the Gaussian rootogram refusal.

## 12. Cross-Product Coverage

This result does NOT cover incomplete or non-Gaussian spatial models,
estimated attenuation, composed sources, or the held plot functions.
