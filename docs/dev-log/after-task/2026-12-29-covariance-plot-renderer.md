# Draw the three covariance plots from #2190

## 1. Goal

Continue the checked plot-data draft locally and make the ordinary
covariance and correlation plots display their prepared data.

## 2. Implemented

The three public calls return SVG figures with the prepared rows
and metadata. Use `format=:data` for the named tuple. Native
correlation fitting defaults to the unit tier. Use `tier=:all` for
both tiers when the model supplies them.

## 3a. Decisions and Rejected Alternatives

Shinichi authorised local continuation from `41fa44e30`. The change
reuses the owner data preparation and the package's SVG conventions.
The R equations and their pinned source are recorded in the
covariance renderer decision note.

## 4. Files Touched

The owner plot preparation and SVG renderer are in `src/`. The
paired test reads coordinates from the SVGs and compares them to
the recorded R plot layers. The reference guide shows how to draw
and save each figure.

## 5. Checks Run

The 69 owner checks, 764 earlier data checks and 54 SVG and fitted
checks passed. The R comparison verified interval endpoints and
open points, 400 confidence-eye samples, six labelled tiles,
640 ellipse vertices and four stars. A moved SVG endpoint failed
the comparator. All five Julia figures rasterized locally.

## 6. Tests of the Tests

The fixture puts the same response pairs in two tiers with
different correlations and supplies an interval for only one pair
per tier. That catches panel mistakes, incorrect interval ends,
and displays that suppress point estimates with missing bounds.

## 7a. Issue Ledger

The covariance forest and eye, covariance heatmap, and correlation
forest and ellipse close the applicable scopes for the three #2190
keys. The #2110 drawing hold remains in effect.

## 8. Consistency Audit

The visual check covered axis labels, marked and unmarked cells,
readable point estimates, and missing-interval display. The
coordinate comparison checks the displayed SVG marks independently
of the prepared Julia rows.

## 9. What Did Not Go Smoothly

The first fitted-example run exposed that the owner data path
accepted core fit types but did not recognise a fitted formula
object. The ordinary wide and long fitted examples now exercise
the same display entry points as table inputs.

## 10. Known Residuals

The final integration suites and both sites still await the
remaining assigned keys.

## 11. Team Learning

Verify uncertainty geometry on the actual drawing. A prepared row
with correct endpoints is insufficient to establish that an eye,
an ellipse or its significance star was drawn at the right place.

## 12. Cross-Product Coverage

The receipts cover the shown Gaussian fits and the five paired
plot modes. It does NOT cover interval calibration or the separate
anisotropy plots.
