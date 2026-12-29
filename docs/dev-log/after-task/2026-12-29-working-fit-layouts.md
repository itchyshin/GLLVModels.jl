# Zero-mean Gaussian fits from tables

## 1. Goal

Show wide and long formulas for the same zero-mean Gaussian model used in
the fitted-model guide.

## 2. Implemented

Ordinary `gllvm` now fits free loadings when a quoted complete Gaussian
formula specifies zero fixed means and one latent term with `unique = false`.
The fitted design has zero columns and the formula reports zero fixed means.
The working example uses a shared observation variance and two latent axes.

## 3a. Decisions and Rejected Alternatives

Reuse the complete-data parser that already handles explicitly pinned
loadings. With free loadings, call the same numerical fitter as the matrix
example. This preserves the statistical model used by the subsequent
ordination and prediction examples.

## 4. Files Touched

Updated the quoted Gaussian entry and loading-formula parser, added the
reference replays and a Julia regression, and linked the new guide from the
README and API page.

## 5. Checks Run

Julia passed 25 new formula checks, 87 neighboring checks and 10 checks
of the exact guide code. The final guide regenerated its inputs and
results byte for byte.

The pinned and naming R builds returned byte-identical reference values
for 720 measured cells. The Julia guide's likelihood differed from the
pinned fit by 1.69e-10. The maximum covariance and conditional prediction
gaps were 9.93e-7 and 1.15e-6. The standalone rendered HTML contains the
two executed Julia code blocks, and the reader-surface check passed.

## 6. Tests of the Tests

The original parser refused the wide formula. The R replay reconstructs
the Gaussian likelihood and conditional means directly at each fit, after
joining the measurements and predicted values by unit and response. The
Julia regression reverses the long rows before fitting.

## 7a. Issue Ledger

Two verified cases extend the existing `gllvmTMB` and `latent` inventory
keys. The nine keys assigned to existing owners stay open.

## 8. Consistency Audit

Both layouts produce an empty fixed-effect vector and a measured-cell
design with zero columns. The regression checks ordinary conditional
prediction, zero population means, and Pearson residuals against the
matrix fit.

## 9. What Did Not Go Smoothly

The first wide pilot reached an intercept-only parser requirement. The
replacement shares parsing with the confirmed zero-mean route and
preserves the existing loading constraints.

## 10. Known Residuals

The quoted table form in this checkpoint requires complete data and a
shared observation variance. The final integrated package and site
checks remain pending.

## 11. Team Learning

The same fitted likelihood can cover two different mean models on centered
data. Check that zero fixed means produce zero design columns and that
population predictions are zero.

## 12. Cross-Product Coverage

The scope includes native Julia, native R/TMB and the R naming build for
the complete shared-residual model. It does NOT cover R JuliaCall, missing
responses or separate response-specific residual variances.
