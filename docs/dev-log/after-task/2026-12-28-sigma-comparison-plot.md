# Gaussian fitted covariance comparison figures

## 1. Goal

Draw a comparison of a fitted covariance against a supplied reference
through the ordinary Julia API. Verify the two drawing modes on matching
Gaussian fits and reported comparison rows.

## 2. Implemented

`plot_Sigma_comparison` draws either horizontal error segments from zero
or a scatter plot with a one-to-one line. The scatter segments connect
the reference to the fitted value at each reference coordinate. The SVG
figure carries the plotted table, including unavailable rows, and
reports whether the comparison is complete or partial.

Supply the response order for an unnamed truth matrix. Plot grouping
can follow the fitted covariance tier, a comparison column, or a single
panel. The Julia post-fit guide shows the paired R and Julia calls and
points to the wide and long spatial models.

## 3a. Decisions and Rejected Alternatives

Use a single prepared comparison table for data inspection and the
actual drawing. Each finite row maps to one mark and one segment.
The segment shows estimation error against the supplied matrix.
The renderer needs no additional plotting package.

## 4. Files Touched

The new Julia figure is loaded with the existing covariance comparison
accessor. The R and Julia oracle scripts compare the fitted rows and
the segments built by the pinned R implementation in
`R/plot-covariance-tables.R`. The post-fit guide documents the figure
and how to inspect its data.

## 5. Checks Run

The pinned R library and naming candidate generated identical tables
and layer coordinates for five plots. The Julia paired oracle passed
163 assertions. The existing covariance plot-data tests passed 764.
Both wide and long spatial examples independently fitted the same
model in R and Julia. Each compared three keyed rows, with a maximum
absolute gap of 2.99e-4 on the fitted field covariance scale.
The local Julia site rendered all 39 pages and passed 25 navigation targets. The generated post-fit page contains both comparison calls and the new Julia help.

R oracle 217a2e6b3408e050da44018af4387ef4a8a3dc96.
Julia branch codex/api-ledger-1226 at f2655ddc089f1619e3d5a03acbbef1c1f2571f16 plus local changes.

## 6. Tests of the Tests

Reverse the truth matrix labels so position alone cannot recover the
comparison. Check the reference and estimate, then compare the point
and line layers separately. A row with no finite estimate stays in
the metadata and has no corresponding line or point. A case with
only unavailable comparisons refuses the plot.

## 7a. Issue Ledger

The new case covers one previously open export. The pinned ledger has
1,141 scoped cases across 222 of 284 entries. The name census and
export and method deletion controls passed.

## 8. Consistency Audit

The SVG previews were checked for facet labels, the zero and one-to-one
references, signed segments, and full circles at the correlation
boundary. The same paired wide Gaussian evidence checked the coordinates
of the line and point in the R build. The figure uses response names from
the fitted table.

## 9. What Did Not Go Smoothly

The correlation scatter can put estimates exactly at minus one or one.
A clip region confined to the panel would cut those circles in half.
The displayed region includes five extra pixels on each edge.

## 10. Known Residuals

The R plot also accepts reference objects beyond a square matrix. Those
admission routes remain open, as do the remaining covariance plot
functions. The existing bootstrap draft has its own open scope.

## 11. Team Learning

Compare the display marks against the same fitted rows as the table.
When a valid estimate falls at a scale limit, verify that the display
preserves its full marker.

Memory receipt: D-392.
Golden Set: reversed named truth, exact correlation boundaries, missing
comparison rows, three facet modes and the wide and long spatial fits.

## 12. Cross-Product Coverage

This result does NOT cover alternative truth object types, non-Gaussian
spatial models or uncertainty calibration.
