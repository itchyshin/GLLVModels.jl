# R prior-table examples in both layouts

## 1. Goal

Show both table layouts for the three worked models in the R prior-table article.

## 2. Implemented

The named Gaussian kernel fit gains a long formula. The binomial model with
response slopes and the Gaussian residual-SD example gain wide formulas.
Each pair uses its original data and priors.

## 3a. Decisions and Rejected Alternatives

A prior row names the actual fitted design column. The wide wrapper generates
names such as `traita:x` while the long formula uses `responsea:x`.
The article changes only the coefficient selector when that label changes.
The Psi row still targets the named kernel and response.

## 4. Files Touched

The R example file is `vignettes/articles/generalized-prior-table.Rmd`.
The Julia lane records the evidence in DOC97 and its check log.

## 5. Checks Run

Pinned native R and the naming candidate each checked three pairs on 16,
72 and 64 keyed measurements. Within each pair, the coefficients, fitted
link values, prior selections, penalized objective components and checked
covariance components agreed exactly. The prior article was rebuilt
from the checked source using pkgdown.

## 6. Tests of the Tests

The verifier matches unit and response labels before comparing link values.
It checks the prior target, distribution arguments and scale for every
resolved row. It separately checks the Gaussian observation SD and the
kernel's reported unique variances.

## 7a. Issue Ledger

Adds evidence to DOC97. The API inventory has the same set of keys.

## 8. Consistency Audit

The long formulas use the response selector. The wide formulas use
responses and keep the generated design labels in their prior tables.
Both R builds accept the checked model under their corresponding spellings.

## 9. What Did Not Go Smoothly

The first replay treated the unique-variance report as a matrix. The public
extractor returns its diagonal as a named vector. The revised replay checks
the names and values in that vector.

## 10. Known Residuals

This is one article in the layout audit. The full GLLVM parity goal still
requires the assigned API keys and the final integrated checks.

## 11. Team Learning

When a wide wrapper rebuilds the mean design, test prior resolution as
well as the likelihood. Two layouts can use different coefficient names
for the same fitted coordinate.

## 12. Cross-Product Coverage

This comparison covers native R TMB at 217a2e6b and the R naming candidate.
It does NOT cover Julia prior admission, JuliaCall or uncertainty calibration.
