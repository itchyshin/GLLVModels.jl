# Wide companion for the masked Gaussian model

## 1. Goal

Show the same common-slope Gaussian model in wide and long R data.
Keep the checked Julia long fit alongside it and make the first
Gaussian tutorial easy to navigate in either layout.

## 2. Implemented

The R wide formula uses `responses(...)` and `shared(x)` with one row
per unit. It masks the same cells as the long example. The first Gaussian
tutorial links its wide and long sections in both directions.

## 3a. Decisions and Rejected Alternatives

Keep the common slope and the original Gaussian likelihood. A bare
predictor in the wide R formula would give each response its own slope.
The Julia guide links to the wide intercept-only example for that
different model.

## 4. Files Touched

The change is in `docs/src/gllvmtmb-parity.md`. The engineering log and
reader ledger record the exact snippets and their local HTML preview.

## 5. Checks Run

The two R builds report the same fixed effects, standard errors and
likelihood on 160 measured cells. Within R, the wide and long log
likelihoods match and the largest coefficient or standard error gap
is 5.08e-11. All 12 Julia checks pass. The standalone HTML contains the formulas and the two
tutorial links. The reader source audit passes all 27 files.

## 6. Tests of the Tests

The mask comparison uses the original positions of all 180 cells,
including the 20 missing measurements. Both R fits use five fitted
parameters. A least-squares reconstruction gives a separate reference
for the likelihood and standard errors.

## 7a. Issue Ledger

This supplies one reader companion under DOC97. The nine assigned API
keys and the final integrated checks remain open.

## 8. Consistency Audit

Both fits retain a single slope for the three response intercepts.
The original long example remains in place for the following residual
diagnostics. The existing site has all three link target IDs used by
the standalone preview.

## 9. What Did Not Go Smoothly

The pinned R build uses the historical selector spelling. The naming
candidate executes the published block exactly. The least-squares solve
places Julia at the optimum to the checked precision. R stops 6.15e-6
away in the slope, as it did in the saved earlier replay. The fitted
likelihoods differ by 1.80e-9. Both R layouts give the same slope.

## 10. Known Residuals

The final Documenter and pkgdown renders will run on the frozen
integration. The standalone preview verifies the local text and links.

## 11. Team Learning

Compare masks and fixed design columns before treating two formula
layouts as equivalent. Check the attained likelihood separately from
the numerical optimizer's final coefficient values.

## 12. Cross-Product Coverage

This work covers the masked Gaussian common-slope example and the
reader links. It does NOT cover Julia wide common-slope fitting or the
full documentation build.
