# Likelihood weights for retained long Poisson data

## 1. Goal

Fit ordinary long Poisson formulas when likelihood weights differ
between responses of the same unit. Verify that known exposure
and missing-response handling still align with the fitted rows.

## 2. Implemented

The retained formula accepts a named weight column or a vector
in input order. It maps the weights onto the solver's response and
unit axes. The fitted response grid keeps measured zero-weight
counts. The diagnostic uses their fitted conditional means,
and seeded conditional simulation produces values at those rows.

## 3a. Decisions and Rejected Alternatives

Use the existing weighted Laplace fitter and its inference guards.
A zero-weight outcome remains measured but contributes zero to the
objective. A missing outcome stays in include output with its
residual and simulated value missing. Exact unit weights on all
measured rows use the ordinary likelihood route.

## 4. Files Touched

The long formula admission and grid conversion are in
`src/formula.jl` and `src/r_api_count_missing.jl`. The paired
scripts and native test cover the fitted contract. The guide
uses the existing exposure fixture.

## 5. Checks Run

Pinned gllvmTMB at `217a2e6b3408e050da44018af4387ef4a8a3dc96`
and the R response-naming runtime returned eight identical tables.
Julia passed 110 paired, 14 native and 51 neighboring offset checks.
The four fits combine both response policies with ranks zero and
one. Each measures 397 rows, of which 29 have zero weight. The
largest fitted mean gap was 1.33e-5 and conditional draws matched
exactly. Both guide snippets ran. The rendered guide matched its
400 retained rows with a maximum CDF or residual gap of 4.27e-6.

## 6. Tests of the Tests

The fixture reverses the input rows, varies weights within units and
puts missing and zero-weight measured outcomes at different positions.
For rank zero the independent weighted Poisson sum matches the
fitted objective. Named and vector weights agree, and all-zero
measured weights are refused.

## 7a. Issue Ledger

PO10 records the checked weighted long route. Five cases bring the
ledger to 1,377 cases across 275 pinned keys. The nine assigned
keys retain their current owners.

## 8. Consistency Audit

The offset and weight use the same fitted row map. The retained
response counts, model masks, predictions and seeded output are
compared separately. Likelihood, information criteria and Wald
covariance retain their weighted-fit refusal. The local audit accepts
these checked routes. The final integrated gate remains open.

## 9. What Did Not Go Smoothly

The first scratch probe used the earlier response column name while
constructing weights. Checking the fixture header restored the intended
weights before any fit was compared.

## 10. Known Residuals

This report does NOT cover AGHQ, weighted covariate formulas,
or inference on nonunit likelihood weights. Near-unit R weight
admission is outside this check.

## 11. Team Learning

Reverse the original table before comparing likelihood weights.
An unshuffled fixture can hide a reshape that assigns the right
number of weights to the wrong response cells.

## 12. Cross-Product Coverage

Both native R builds and the ordinary Julia route are checked.
This report does NOT cover weighted prediction through R JuliaCall.
