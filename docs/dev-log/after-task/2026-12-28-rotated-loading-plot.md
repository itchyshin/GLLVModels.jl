# Rotated loading heatmap

## 1. Goal

Draw the response-by-axis loading matrix from the ordinary Julia fitting
workflow and check the drawn figure against pinned gllvmTMB.

## 2. Implemented

`plot_rotated_loadings` accepts a wide Gaussian fit or a loading table.
The fitted call uses standardized loadings by default. The table call
uses its stored scale. Both offer response ordering, optional value
labels, scale limits and level facets. The figure displays as SVG.

## 3a. Decisions and Rejected Alternatives

Use the fitted Julia loading extractor and the existing table
conventions. Compare chart geometry with pinned ggplot layers. Use the
pinned diverging palette and add a narrow text outline where a white
label would otherwise disappear against a pale tile outside the limits.

## 4. Files Touched

The renderer is in `src/r_api_rotated_plot.jl`. The tools under
`tools/r_oracle/rotated_loadings_plot.*` build the R and Julia fixtures.
`rotated_loadings_svg.py` checks the actual SVG geometry. The README,
post-fit reference and paired guide link to the fitted example.

## 5. Checks Run

All 429 paired Julia assertions and six package checks passed. The pin and the R response
naming candidate produced identical fixture files. Seven exported Julia
SVGs pass the layer and label audit. The fitted and faceted examples
were inspected in a browser. Separate guide processes saved both charts.
The local Julia site passed 39 rendered pages and 25 navigation targets. The SVG and both paired calls render.

R oracle 217a2e6b3408e050da44018af4387ef4a8a3dc96.
Julia branch codex/api-ledger-1226 at
f2655ddc089f1619e3d5a03acbbef1c1f2571f16 plus local changes.

## 6. Tests of the Tests

Check tile positions against tick positions in the SVG. Compare the
three response orders, the raw and standardized inputs, and both facet
settings. A table of 88 cells exercises the automatic value-label cutoff.
Changing an axis percentage in a copied SVG makes the geometry audit fail.

## 7a. Issue Ledger

One scoped case brings the inventory to 1,157 cases on 231 of 284 keys.
The inventory deletion controls passed. The current name checker sees
the ordinary Julia export.

## 8. Consistency Audit

Axis variance shares describe the raw rotated loadings even when the
displayed values are standardized. The fitted values match within
3e-5. The displayed values and labels also agree. The SVG uses Julia
layout and typography.

## 9. What Did Not Go Smoothly

R's generic SVG save tried to load an optional device package. The guide
now supplies the built-in SVG device. A browser inspection also caught
white value labels on pale tiles after applying explicit color limits.
The corrected render keeps those labels readable.

## 10. Known Residuals

Direct fitted input is scoped to the supported wide Gaussian unit fit.
Other callers can use tables from their existing extractor routes. The
full package suite and complete plot-family inventory remain open.

## 11. Team Learning

A matching numeric table can still draw misleading marks. Check data,
drawn geometry and the visible figure, especially with explicit limits
or multiple facets.

Memory receipt: D-392 and the local 2026-12-28 AGENT_LOG entry.
Golden Set: complete Gaussian, raw varimax table, three response orders,
two facets with asymmetric limits and automatic label suppression.

## 12. Cross-Product Coverage

The gate label `does NOT cover` applies to other direct fitted classes,
full chart-family coverage and interval calibration.
