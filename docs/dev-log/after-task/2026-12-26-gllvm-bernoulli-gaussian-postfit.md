# Bernoulli fitting and Gaussian training results

## 1. Goal

Compare the single-trial binomial workflow and expose tested Gaussian
training results through ordinary Julia methods.

## 2. Implemented

The quoted Julia wide formula fits complete 0/1 tables with
`family = Binomial()` and `latent(..., unique = false)`. Legacy
R and Julia calls and both packages' preferred response names were checked.
A wide Gaussian fit with `unique = false` now accepts `predict(fit)`,
`fitted(fit)`, and `residuals(fit)` using its retained training data.

## 3a. Decisions and Rejected Alternatives

For Gaussian fixed-only training predictions, use `re_form = :zero`,
the spelling already used by Julia's iSDM interface. Both programs keep
their existing prediction defaults. Compare loadings through their
implied covariance so axis signs do not affect the check. The initial
scope is complete, unweighted, one-axis fits with one row per unit.

## 4. Files Touched

Implementation and Julia help are in `src/r_api.jl`. The new paired
drivers are `tools/r_oracle/binomial_checkpoint.{R,jl}` and
`tools/r_oracle/gaussian_postfit.{R,jl}`. The design README, Bernoulli
checkpoint, `verified-cases.csv`, the Ultra Plan and the Unlazy ledger
describe the resulting contracts and open cases.

## 5. Checks Run

The R oracle is gllvmTMB 0.9.3 at
`217a2e6b3408e050da44018af4387ef4a8a3dc96`. Julia 1.13.5 loads
the candidate based on `f2655ddc`. The Bernoulli run passed 40 Julia
checks and the R candidate wide and long naming comparison. The
Gaussian training run passed 16 Julia checks and the paired R fit.
The largest absolute Gaussian conditional-mean difference was 2.96e-6.
The Poisson run passed all 39 checks, and the existing Gaussian
interval, warning and variance-partition checks passed all 84.
The inventory checker caught both planted deletions and found
30 scoped cases with valid evidence paths.

## 6. Tests of the Tests

The Bernoulli tests reject grouped trial counts and invalid observations
through the quoted wide route. The Gaussian tests check that conditioning
changes some means and reject unsupported prediction and residual types.
The observed probability bounds check the behavior of each engine's
randomized residuals independently.

## 7a. Issue Ledger

The broader goal remains active. Closing-run PRs and the plot hold
stay with their owners. The first Gaussian simulation reference passed
in R and paired Julia simulation remains a separate checkpoint.

## 8. Consistency Audit

The two Gaussian prediction scales agree under the identity link. The
Gaussian standardized residual test uses the same shared residual
variance in both engines. The Bernoulli likelihood, fitted covariance,
prediction and diagnostics comparisons use the same 480 cells aligned
by unit and response.

## 9. What Did Not Go Smoothly

The preliminary R fit omitted standard-error calculation and its Hessian
summary warned. With the usual R fitting controls, the Hessian and
maximum gradient checks both passed. The Julia diagnostic table records
those two checks as unavailable for the compared `BinomialFit`.

## 10. Known Residuals

The public Bernoulli recipe is for one trial per cell. The quoted Gaussian
post-fit route covers training predictions and residuals with a shared
observation residual. Final site builds and the full family and method
inventory remain open.

## 11. Team Learning

Keep model equivalence, output shape, and diagnostics separate in each
receipt. Compare intervals of conditional probabilities when the two
packages use different random number streams.

Memory receipt: D-294 and D-392 govern exact pins and compatible defaults.
Golden Set: checked wrong trial counts, unsupported prediction settings,
conditional versus fixed means, and both inventory deletion controls.

## 12. Cross-Product Coverage

This check covers complete unweighted Bernoulli and shared-residual Gaussian
training rows at rank one. It does NOT cover new units, offsets, structured
covariance, grouped binomial trials, or simulation-rank residuals.
