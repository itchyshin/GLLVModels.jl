# Information criteria for Gaussian response coefficients

## 1. Goal

Make AIC, BIC and residual degrees of freedom available on ordinary
Gaussian response-coefficient fits.

## 2. Implemented

The methods use the retained likelihood, fitted parameter count and
observed response count. AIC also accepts a penalty per parameter
through `k`. BIC and residual degrees of freedom use observations
that contribute to the likelihood under both response policies.

## 3a. Decisions and Rejected Alternatives

Use the existing fitted parameter count. Correlated and diagonal
coefficient covariance models have different counts, and estimating
the attenuation adds one parameter. Retained prediction rows add
zero to the measured count.

## 4. Files Touched

The methods live in `src/r_api_response_kernel.jl`. Paired scripts,
guide snippets, the API reference and the local evidence cover their
ordinary use. The artifacts are under
`../gllvm-runtime/response-coef-information-1230/`.

## 5. Checks Run

Both pinned R builds return the same table across twelve fits.
All 84 Julia checks pass, with a maximum difference of 1.59e-11.
The exact rendered guide agrees within 5.69e-13.
The checks use an IID fit, a dense kernel, a diagonal coefficient
covariance, a slope-only fit, a wide metadata design and estimated
phylogenetic attenuation.

## 6. Tests of the Tests

The R and Julia checks compare measured count, retained fitted rows
and parameter count separately. The masked include cases return
288 fitted positions and score 267 observed cells. The scripts also
check the AIC penalty at a non-default value and verify the BIC
penalty from the observed count.

## 7a. Issue Ledger

The training design leaf records the fitted-count comparisons.
The already assigned keys still require owner evidence.

## 8. Consistency Audit

The result uses the existing no-data likelihood method for the
fitted class. The model criteria guide shows the same public calls
for R and Julia with the checked missing-response fit.

## 9. What Did Not Go Smoothly

The wide fit's metadata remain keyed by R's synthetic trait column.
The named Julia metadata use the response column. The paired checks
use each fitted design with its own published selector spelling.

## 10. Known Residuals

The final package and site runs still require the frozen integrated
revision.

## 11. Team Learning

Compare likelihood, the number of measured values and the number of
fitted parameters before comparing information criteria.

## 12. Cross-Product Coverage

This check covers Gaussian response-coefficient models in ordinary
Julia and the pinned R/TMB engine. It does NOT cover likelihood
weights, REML or the JuliaCall bridge on these models.
