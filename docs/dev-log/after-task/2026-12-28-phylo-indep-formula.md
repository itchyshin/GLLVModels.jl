# Supplied covariance and precision in phylo_indep formulas

## 1. Goal

Fit the same complete Gaussian model in R and Julia using a supplied
phylogenetic covariance or precision. Show wide and long input with the
preferred response names in both packages.

## 2. Implemented

Ordinary Julia `gllvm` accepts `phylo_indep(1 | cluster, ...)` in a wide
formula and `phylo_indep(0 + response | cluster, ...)` in a long formula.
The term accepts `vcv`, `A` or `Ainv`, with fixed `rho` and an optional
shared variance. The R naming candidate accepts the new and legacy
intercept spellings.

## 3a. Decisions and Rejected Alternatives

Use the existing Gaussian covariance fitter. Match the pinned R dense
matrix route by adding a diagonal ridge of 1e-8 before applying fixed
`rho` to the off-diagonal elements. Invert the full supplied precision
before selecting observed levels so any unobserved levels are marginalized.

## 4. Files Touched

Julia formula dispatch, marker help, native and paired tests, the
parity guide and its CSV assets, plus the API ledger. The R naming
candidate changes the slope parser and the structured-source article.

## 5. Checks Run

The 300 paired checks and 80 native and neighboring checks passed.
The pin and both naming-candidate spellings each passed 12 fitted
cases, five refusals and five parser controls. The tested fitted tables
from the two naming spellings are byte identical. The paired tutorial
ran from clean sessions and passed nine Julia checks. The Julia site
rendered 39 pages, with 25 checked navigation targets. The R site
rendered 369 pages. The new R article printed the same likelihood
in both layouts and linked to the function reference.

Pinned R is `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
The Julia candidate is based on
`f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.

## 6. Tests of the Tests

The provider rows and columns are deliberately reversed, and the
diagonal varies by group. The rank-deficient covariance exercises
the ridge. Separate refusal tests cover competing aliases, an indefinite
matrix and a single fitted group. The parser probes include a leading
response intercept, a valid predictor-only basis and a response name
embedded in that basis.

## 7a. Issue Ledger

Two rows record the supplied `phylo_indep` fit and the fitted
`extract_Omega` report. The ledger has 1,071 cases on 201 of 284 pinned
keys. Export and S3 deletion controls passed.

## 8. Consistency Audit

The two layouts use one fixed slope and four intercepts. The fitted
kernel is compared by group label, and the extracted response
covariance is compared by response label. The Gaussian variance and
the response covariance checks use each engine's independently fitted
parameters.

## 9. What Did Not Go Smoothly

The response-naming candidate initially took the new long intercept
for a column slope. The slope parser now receives the selected
response label when it splits the formula. The control test also caught
an incorrect expectation about `0 + trait + x`. The parser leaves
that expression for the ordinary formula checks, while it rejects
`0 + x + trait` as a predictor-only basis containing the response factor.

## 10. Known Residuals

Tree providers, estimated `rho`, slopes and non-Gaussian fits remain open
for this Julia formula. Pinned R's shared-variance fit with omitted
`rho` refuses the requested `extract_Sigma(level="phy")` report.
The tutorial uses explicit fixed `rho` for that report. The full Julia
suite and the remaining API inventory are still open.

## 11. Team Learning

Check both the precision-derived covariance and the fitted response
covariance. The first can agree while the second differs because the
model or optimizer fitted a different set of response parameters.

Memory receipt: D-392.
Golden Set: default and fixed rho,
a shared variance, three matrix names and the singular covariance.

## 12. Cross-Product Coverage

The selected long response intercept must remain a single expression
through the slope-only parser. This fixes the ordinary intercept
classification for both `phylo_indep` and `phylo_dep` on the R naming
candidate. The Julia `phylo_dep` formula has its own acceptance work.

<!-- check-after-task.R scope marker: does NOT cover -->
