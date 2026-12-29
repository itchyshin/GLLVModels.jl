# Fitted design for structured Gaussian sources

## 1. Goal

Read the measured frame, fixed-effect design and residual degrees of freedom
through the ordinary R and Julia methods after a structured Gaussian fit.

## 2. Implemented

Julia returns the fitted numeric design and measured columns in wide cell order
or the original long row order. The retained response labels and predictor
values stay paired with the design. Residual degrees of freedom subtract the
number of free fitted parameters from the measured cell count.

## 3a. Decisions and Rejected Alternatives

The accessor reads the design and predictor values stored at fit time,
including the original factor contrasts. The ordinary Julia frame
uses the current response names. An explicit R frame format gives the legacy
trait label and the wide outcome label expected by old examples.

## 4. Files Touched

The Julia quoted Gaussian formula retains the columns used by the frame.
The ordinary fitted-design accessors, help, README, API page and parity guide
expose the calls. The R naming candidate teaches the same calls in the
structured source article. The paired and native tests record the fitted data
and explicit frame shape.

## 5. Checks Run

All 48 paired, 67 native and eight clean tutorial checks passed. Pinned R
and the two naming variants produced identical normalized frames and designs.
The R site rebuilt the article and checked all 369 pages. Its actual example
prints 1,440 measured rows in both layouts and 1,412 residual degrees of freedom.
Julia verified 39 rendered pages, 25 navigation targets and the link from
its API help to the paired design. Both sites keep their ordinary examples.
The R prediction article hides its old informational site/species message.

R pin 217a2e6b3408e050da44018af4387ef4a8a3dc96.
Julia base f2655ddc089f1619e3d5a03acbbef1c1f2571f16.

## 6. Tests of the Tests

The long factor fixture reverses the row order and uses a nonalphabetical
level order with sum contrasts. The tests multiply the retrieved matrix by
the fitted coefficients and check the fixed predictor. They also mutate the
original table and the returned frame and matrix, then reread the fit.

## 7a. Issue Ledger

Three scoped cases record the design, measured frame and residual count.
The ledger has 1,089 verified cases on 206 of 284 pinned keys. Deleting a
pinned export or S3 key still fails validation.

## 8. Consistency Audit

The quoted wide and shuffled long tests count 256 measured cells each.
The wide model has 240 residual degrees of freedom. The long model has
238 after adding two factor coefficients. The two response naming forms
preserve the same design after header normalization.

## 9. What Did Not Go Smoothly

The next alias probe found that pinned R's covariance accessor refuses
standalone scalar phylogenetic and animal fits. The ordinary fitting calls
and their compatibility aliases still return identical fitted means and
likelihoods. The alias work records that accessor refusal separately.

## 10. Known Residuals

Matrix column labels and explicit contrast overrides in R have separate
coverage work. Fitted terms and the R Julia-engine design methods have separate coverage work. The full package suite and remaining API inventory stay open.

## 11. Team Learning

The measured frame and design must answer the same row-order question as
fitted values. A dimension check cannot find a row permutation or a new
factor contrast.

Memory receipt: D-392.
Golden Set: measured count, shuffled labels, factor design, fixed projection,
legacy layout, and mutation protection.

## 12. Cross-Product Coverage

Complete Gaussian phylo_dep fits with shared numeric and categorical
predictors in the checked wide and long formulas.
<!-- check-after-task.R scope marker: does NOT cover -->
