# Long and wide formulas in the GLLVM first-fit examples

## 1. Goal

Show both supported table layouts in the first-fit examples and
in the Gaussian variance-share tutorial. Start the site-wide
review from rendered code.

## 2. Implemented

The Julia homepage and quick start now fit the same Gaussian
model from a wide response table and a long measurement table.
The R homepage shows the long companion to its existing repeated
measurement example. Both standalone Gaussian tutorials now show
a long companion for the response-specific diagonal fit. The R
loading-constraint article now shows its oriented fit in both
layouts.

## 3a. Decisions and Rejected Alternatives

Show companion formulas for the same model and data. In the Julia
diagonal-variance example, the long call supplies the observation
residual SD that the wide call computes from the response values.
Use both formulas where the reader can use either one. Make the
reason clear when a worked example belongs in one layout.

## 4. Files Touched

The Julia homepage, quick start and paired Gaussian tutorials contain
the fitting examples. The R naming candidate changes are in
`README.md` and `vignettes/articles/lambda-constraint-suggest.Rmd`.
The acceptance ledger tracks the rendered-page review.

## 5. Checks Run

The two Julia first-fit examples matched on 400 measured cells
each. The R homepage matched on 270. The diagonal Gaussian
likelihoods agreed between layouts within 4e-13 in R and 6e-14
in Julia. The R constrained binomial model agreed on 960 measured
cells, the same constraint matrix, likelihood and covariance.

The local Julia build produced 39 pages. The audit checked
72 source hashes, 25 navigation targets, and both formulas
on the homepage and quick start. The R homepage and
loading-constraint article rendered with pkgdown, and both
standalone Gaussian tutorials rendered with Quarto.

The R oracle is `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
Julia base is `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.
The Julia reference main is `36dde4a1a6b024b360dea3f23d1d3f5eb97668bd`.

## 6. Tests of the Tests

Run the exact example blocks from the edited files. Compare fits
by measured count and likelihood. For the matched variance models,
also compare the implied covariance. Check the rendered code for the
measurement formula and the `response` and `unit` selectors.

## 7a. Issue Ledger

This slice adds reader examples to already supported routes.
The parity inventory remains at 866 scoped cases across 160
of 284 entries. The site-wide long-and-wide review remains open
under DOC97.

## 8. Consistency Audit

The first scan found 151 candidate calls on nine rendered Julia
pages and 169 on 39 rendered R pages. These are review leads.
For example, the R adaptive-quadrature article already has both
forms even though a textual scan of its fitting calls can miss
the long data. The pitfalls page deliberately presents the
stacked rows needed for diagnosis and links to the paired example.

## 9. What Did Not Go Smoothly

A Julia test runner created a module without the usual `eval`
binding. The existing prior-replay example failed there.
Running the tutorial in a normal clean Julia process passed.

## 10. Known Residuals

The rendered scan cannot decide whether two formulas fit the
same model. Review the remaining worked examples section by
section. The targeted R render covers the homepage and the
loading-constraint article. The final full R and Julia site
checks remain open for the full parity inventory.

## 11. Team Learning

Check data shaping and the model defaults together. The Gaussian
diagonal example needs the same explicit observation residual SD
on both paths before it can demonstrate equivalent fits.

Memory receipt: the July 11 long-and-wide decision and the current
DOC97 confirmation.
Golden Set: both Julia first-fit pages, the R homepage, both
Gaussian tutorials and the R loading-constraint article.

## 12. Cross-Product Coverage

This verifies the worked layout companions listed above.

`does NOT cover`

All other site examples, unsupported model layouts,
additional fitting behavior or publication.
