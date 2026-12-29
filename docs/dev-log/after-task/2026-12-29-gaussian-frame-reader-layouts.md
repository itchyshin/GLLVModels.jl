# Gaussian fitted design and frame in both layouts

## 1. Goal

Show readers how to inspect the fitted design matrix, formula
frame and residual degrees of freedom after fitting the same
Gaussian model from either layout.

## 2. Implemented

The paired guide now displays the R and Julia calls for both
fits. It links to the wide and long fitting examples and
explains the row orders of the resulting designs.

## 3a. Decisions and Rejected Alternatives

Reuse the existing 60-unit, three-response fixture. Compare
measured cells by unit and response before comparing design
rows. A formula frame contains the variables used in the
formula. In this model, the fitted row order identifies the
units.

## 4. Files Touched

The examples are in `docs/src/gllvmtmb-parity.md`. The executed
snippets, matched design and frame, and standalone render are
in `../gllvm-runtime/gaussian-frame-reader-layouts-1230/`.

## 5. Checks Run

Both pinned and naming R builds reproduce the same keyed design
and frame for 180 observations, with 173 residual degrees of
freedom. The Julia guide checks the designs, formula terms, frame
alignments, likelihood equality and residual degrees of freedom.
All 11 focused Julia checks passed.

## 6. Tests of the Tests

The R check reads the fitted unit keys and verifies the observed
responses against the source measurements. In Julia, the unique
response and value pairs on this fixture identify the matching
source rows. Check their uniqueness before recovering unit keys.

## 7a. Issue Ledger

This adds evidence to the paired-documentation requirement DOC97.
Nine assigned API keys remain open.

## 8. Consistency Audit

Both Julia fitted formulas expose the response intercept term.
R uses the internal wide response label and the supplied long
response column. After key alignment, each layout gives the
same three indicator columns and the measured response values.

## 9. What Did Not Go Smoothly

The first R check compared R-generated frame row names along
with the data columns. Those row names reflect the construction
order. The revised check matches the actual unit and response
keys and compares the columns.

## 10. Known Residuals

The final integrated Documenter and pkgdown checks remain pending.

## 11. Team Learning

A formula frame can exclude unit IDs even when the model fits
unit effects. Compare design and frame row identities through
their actual fitted order.

## 12. Cross-Product Coverage

This checks both layouts for the worked Gaussian rank-one
example. It does NOT cover covariate contrasts or separate
masking policies beyond the existing tests for those routes.
