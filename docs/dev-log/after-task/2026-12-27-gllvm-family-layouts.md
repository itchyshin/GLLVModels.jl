# Paired response-family and spatial formulas

## 1. Goal

Show long and wide formulas for the same response model on the Julia
family page and the R unit-of-analysis article.

## 2. Implemented

The Julia page now shows how to fit zero-truncated Poisson and
zero-inflated Poisson, NB2 and binomial models in either layout.
The R article uses response and unit columns and shows how to build a
mesh projection in the order of the wide formula's stacked rows.

## 3a. Decisions and Rejected Alternatives

Keep the grouped binomial trial matrix in fitted response and unit
order when switching to long Julia data. In the R article, build a
new projection from the stacked table. Reusing a projection with the
correct number of rows but in the wrong order changed the likelihood
by 4.59 even though both fits converged.

## 4. Files Touched

The Julia family page, two pinned oracle tests and their coverage
records changed. The R candidate article is
`vignettes/articles/unit-of-analysis.Rmd`. DOC97 tracks the remaining
site examples.

## 5. Checks Run

The exact Julia examples passed 20 checks. Each pair matched the
likelihood and implied covariance exactly on 510 truncated Poisson,
360 zero-inflated Poisson, 600 zero-inflated NB2 and 360 grouped
binomial measurements. The pinned Julia positives test passed 31
checks and the zero-inflation test passed 170. Both R libraries
regenerated the same zero-inflation reference.

The R article ran and rendered with pkgdown. Its two spatial forms
had identical likelihoods and 36 matched prediction keys with a
maximum difference of 2.39e-15.

The Julia site built all 39 pages. The 25-target navigation check
and rendered formula checks for both pages passed.

The R oracle is `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
The Julia base is `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.
The Julia reference main is `36dde4a1a6b024b360dea3f23d1d3f5eb97668bd`.

## 6. Tests of the Tests

The spatial probe compared a 12-row projection, a 36-row projection
in the wrong order and a 36-row projection in the fitted order.
The first was refused. The second changed the likelihood. The last
preserved the likelihood and predictions after key alignment.

## 7a. Issue Ledger

The Julia fitting cases gained coverage for their long calls.
Both inventory deletion checks passed. The inventory still has
866 scoped cases across 160 of 284 keys. DOC97 remains open.

## 8. Consistency Audit

The binomial example pairs successes and failures in the wide formula
and uses the paired trial totals in the long fit. The R article keeps
the same response order in its wide formula and projection input.

## 9. What Did Not Go Smoothly

The R spatial parser refused the column name inside the spatial term
and required the literal trait marker. Fresh prediction from the wide
R fit also required a column named trait. The published long fit uses
response as its data column and explains the formula marker. The
comparison supplied the wide model's expected prediction column.

## 10. Known Residuals

The R formula and prediction naming limits remain open. The remaining
worked examples and the full final checks across both sites stay in scope.

## 11. Team Learning

A check of the mesh projection dimensions missed the row-order error.
Compare the fitted point and key-aligned predictions when the package
stacks wide data before fitting.

Memory receipt: DOC97 and the long-and-wide decision.
Golden Set: four family fits and the 36-measurement spatial example.

## 12. Cross-Product Coverage

The verified examples cover the Julia response-family page and the
R spatial article.

`does NOT cover`

Other formula layouts, other model families or the full documentation
acceptance audit.
