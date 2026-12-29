# Fitted Gaussian integration, communality and variance plots

## 1. Goal

Compare the three fitted variance views in ordinary `GLLVModels.plot`
with pinned gllvmTMB. Use real single-tier and replicated Gaussian fits.

## 2. Implemented

The integration view plots repeatability and each available tier's
communality. The communality view draws the shared and unique shares
for each tier. The variance view includes the fitted observation
variance. It also has a long or wide table for the ordinary wide fit.

## 3a. Decisions and Rejected Alternatives

The pinned R fixture with fixed observation SD 0.3 excludes the fixed
variance from repeatability and includes it in the variance partition.
Communality uses the variance of its selected latent tier.

Use the original data columns for comparison with pinned R. The
Julia legend reads “Response-specific uniqueness”. Bootstrap table rows
are matched by response label and draw independent layers for supplied
intervals and missing bounds.

## 4. Files Touched

The ordinary Julia plot dispatcher routes the new views to
`src/r_api_fit_variance_plot.jl`. The paired oracles check the fitted
quantities, actual layers and SVG coordinates. The guide and help
show the figures and the table options.

## 5. Checks Run

All 233 focused Julia checks passed. The paired R and Julia examples ran. The Julia site passed 39 pages and 25 navigation targets. The three rendered figures and existing local R reference were checked.

R oracle 217a2e6b3408e050da44018af4387ef4a8a3dc96.
Julia branch codex/api-ledger-1226 at
f2655ddc089f1619e3d5a03acbbef1c1f2571f16 plus local edits.

## 6. Tests of the Tests

Raise the fixed observation SD to 0.3.
Shuffled interval table labels and one missing endpoint check the joins.
Measure the position of point, whisker, open ring and stacked rectangles
directly in the SVG and compare these positions with the R layers.

## 7a. Issue Ledger

There are 1,192 scoped cases on 256 of 284 pinned keys. The four new
cases cover the fitted plot generic and the wide proportion table.
Both deletion controls passed.

## 8. Consistency Audit

Pinned and response-naming R table exports are byte-identical.
The rendered Julia reference links to the paired guide and its
figures match the SVGs written by the tutorial.

## 9. What Did Not Go Smoothly

The R whisker layer dodges only the intervals present on that response.
The missing-interval layer centers its rings separately. Each layer has
its own geometry check. The first legend preview showed the old trait
terminology, so the public label was updated and the site rebuilt.

## 10. Known Residuals

Native bootstrap objects, broader fit classes and the full-suite
verification remain open. The R example ran from a clean session and
the existing local R reference was checked. D-394 remains in force.

## 11. Team Learning

Verify the denominator before comparing variance shares. Compare the
rendered points, whiskers and missing values as separate layers.

Memory receipt: D-392, D-394 and the local GLLVM AGENT_LOG entry.
Golden Set: known observation variance, shuffled bounds and separate
point and interval positioning.

## 12. Cross-Product Coverage

The gate label `does NOT cover` applies to untested fit classes,
bootstrap result objects, held plotting helpers and DRM.
