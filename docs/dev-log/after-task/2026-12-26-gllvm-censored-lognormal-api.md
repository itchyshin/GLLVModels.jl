# Censored Poisson and lognormal formulas

## 1. Goal

Fit right-censored counts and intercept-only lognormal responses through
ordinary Julia formulas and compare the same models with pinned R.

## 2. Implemented

`censored_poisson()` selects the existing censored count likelihood.
The quoted long formula `cbind(count, flag) ~ 1` fits one intercept per
response. The ordinary long formula also accepts `censored = :flag`.
It reshapes the indicator together with the count. A missing value in
either excludes the measurement.

`lognormal()` uses the existing lognormal fit type. With no latent axis
it estimates a log-scale intercept per response and a common residual
standard deviation. The likelihood includes the change-of-variables
term, and the fitted mean is reported on the original scale.

## 3a. Decisions and Rejected Alternatives

The paired censored examples use long data. The generic R wide pair
parser treats the pair `(0, 0)` as missing. In the censored count
likelihood, this pair represents an observed zero. The checked long
route preserves those rows. Julia's existing explicit censor matrix
continues to work.

The new Julia lognormal constructor rejects non-log links at
construction. Pinned R can construct them and rejects them when
fitting. The timing difference remains in the ledger.

## 4. Files Touched

The Julia formula routes and family constructors are in `src/formula.jl`
and `src/r_api.jl`. The zero-rank calculation uses the existing lognormal
fit type in `src/families/lognormal.jl`. The family reference, API reference,
parity guide and local parity ledgers record the new routes.

## 5. Checks Run

The R pin was `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
The clean pin and the R naming candidate generated identical result
files for the main fixtures. Julia passed 27 lognormal and 17 censored
Poisson checks. A separate latent censored fixture passed 12 checks.
Native formula, lognormal and censored Poisson regressions passed 188
assertions. Both guide blocks ran in clean sessions and rendered.
Their largest difference over four reported quantities was 5.35e-6.
The Gaussian reporting probe passed another 16 checks. The existing Gaussian rank comparison passed 13 checks, and
the chi-bar evaluator matched the R values on 25 inputs. The inventory
passed both deletion controls. The strict local Julia build matched seven
source hashes and passed the rendered checks on 39 pages and 25 navigation
targets. The rendered guide and reference include both constructors.
R website source was unchanged in this checkpoint.

## 6. Tests of the Tests

The censored fixture includes exact zeros, rows with right-censoring
and a run that supplies the rows out of order. The fit refuses an
indicator of 2 and a zero right-censoring limit. A missing indicator
excludes the corresponding count rather than treating it as exact.
The lognormal fixture checks the analytic mean and the log-scale
intercept calculation separately from the numerical R fit.

## 7a. Issue Ledger

The full parity inventory remains open at 241 scoped cases on 49 of
284 keys. Constructor spelling, formula
routes, fitted means, Wald standard errors and Gaussian reporting have
separate scoped cases. The Gaussian reporting comparison uses the
existing Julia core methods with explicit response and design data.

## 8. Consistency Audit

The intercept-only lognormal likelihood gap was 1.79e-9. Its
response-scale prediction means agreed within 5.35e-6 and its Wald
standard errors within 7.73e-9. With one latent axis, the maximum
lognormal covariance entry difference was 1.92e-6. The censored
intercept-only likelihood gap was 7.96e-13 on both complete and
masked data. The complete-data Wald SE difference was 1.68e-9.
The one-axis censored likelihood gap was at most 5.93e-9 and the
maximum implied covariance entry difference was 6.74e-6. Pinned R
refuses censored Poisson offsets. The existing Julia fit accepts
them, and a constant offset shifts the intercepts as expected.

## 9. What Did Not Go Smoothly

The initial lognormal comparison applied a 1e-6 tolerance to the
difference from R's numerical fit. The analytic intercept calculation
checks Julia to 1e-12. The separate R comparison uses 1e-5 on
the intercepts and original-scale predictions. The likelihood
comparison retains its 1e-6 tolerance.

## 10. Known Residuals

The lognormal checks here use complete data. Censored Poisson
prediction, residuals, simulation and richer formulas need separate
comparisons. The direct Julia Gaussian `tidy(fit)` and
`summary(fit)` workflows still need public forwarding and a review
of names and result layout. Ordinary `anova` forwarding and model
comparability are also open. The tested native rank-step comparison
matches the R default chi-bar approximation and explicit chi-square
and no-test choices.

## 11. Team Learning

Carry the censor indicator through the same unit and response ordering
as the count. An exact zero and a zero censoring limit have different
support, so validation must know which observation was censored.

Memory receipt: D-392. Golden Set: complete and masked intercept-only
right-censored counts, exact zeros, shuffled rows, complete lognormal
intercept and latent fits, and Gaussian Wald reports.

## 12. Cross-Product Coverage

The checked R and Julia engines agree on the specified censored and
lognormal fits and fixed-effect uncertainty. The Gaussian probe
checks matched numerical fields in two report shapes.

`does NOT cover`

Masked lognormal fits, other censoring types, general simulation,
the R Julia bridge or the remaining full parity inventory.
