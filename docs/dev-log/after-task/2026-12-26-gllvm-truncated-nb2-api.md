# Zero-truncated negative binomial in ordinary Julia fitting

## 1. Goal

Give the positive-count NB2 family the same fitting name in R
and Julia, and verify response-specific dispersion against pinned R.

## 2. Implemented

Julia's `truncated_nbinom2()` selects the existing
`TruncatedNegBin2()` family. The quoted wide `responses(...)`
call estimates separate dispersions and accepts a known offset.
An explicit `disp_group = nothing` fits a common dispersion.
The paired guide uses response columns and an ordinary `gllvm`
call.

## 3a. Decisions and Rejected Alternatives

The checked wide default follows R. The existing Julia long and
matrix routes keep their shared dispersion default. For the
underlying mean, use Julia's `type = :response` or R's
`type = "response"`. Julia's `type = :mean` reports the
mean conditional on a positive count.

R will construct the family object with an identity link and
then refuses it at fitting. Julia refuses the identity link when
it constructs the family. That interface difference stays in
the ledger for a separate decision.

## 4. Files Touched

The constructor and quoted wide route are in `src/r_api.jl`.
The API reference, response-family page and R–Julia guide
describe the new call. The paired fixtures under `tools/r_oracle`
and the two ledgers hold the checks.

## 5. Checks Run

The clean R pin was
`217a2e6b3408e050da44018af4387ef4a8a3dc96`. It and the
R naming candidate generated identical rank-zero and wide fixtures.
Julia passed 21 rank-zero checks and 16 wide checks. The paired
guide ran in fresh sessions and rendered both examples. Its five
reported quantities agreed within 1.87e-7. The inventory passed
both deletion controls. Forty native truncated NB2 regression
assertions passed, along with all 63 checks on the earlier
exponential and truncated Poisson fits. The older embedded RCall cell could not load
because this Julia environment does not have RCall. The paired
checks in this report ran directly against the pinned R library.
The strict Julia site matched five source hashes, rendered 39
pages and verified 25 navigation targets. The rendered guide and
API pages show the constructor and dispersion choices. The R
website source had no changes in this checkpoint.

## 6. Tests of the Tests

The masked fixture has 20 absent measurements. The two fits
keep the same number of measured cells. The formula refuses
a measured zero and a dispersion vector that combines two
responses in one group. The checked native shared dispersion
matches the explicit shared wide fit exactly.

## 7a. Issue Ledger

The broader project remains open with 227 cases across 44 of 284
pinned entries. The checked scopes distinguish
the constructor, rank-zero fitting, latent fitting with a known
offset, prediction and fixed-effect Wald standard errors.

## 8. Consistency Audit

With one latent axis and a known offset, the maximum absolute
likelihood gap was 2.77e-8 and the maximum implied covariance
entry gap was 9.88e-6. For rank-zero fits, the dispersion
difference was at most 6.27e-7 and the fixed-effect Wald standard
error difference was at most 8.24e-7.

## 9. What Did Not Go Smoothly

The initial prediction assertion compared a vector norm against
a per-cell tolerance. Repeated fitted intercept predictions
accumulated error in that norm. The final check measures the
maximum absolute cell difference, which was 1.87e-7 for the
underlying mean and 7.37e-8 for the positive-count mean.

## 10. Known Residuals

Other latent designs, prediction on new data, residuals,
simulation and non-Wald intervals need separate checks.

The next native probes matched pinned R for rank-zero right-censored
Poisson and rank-one lognormal. The lognormal conditional predictions
agreed within 2.26e-5. The lognormal fitter refuses rank zero in
Julia, while R fits it. The public aliases and the censored count
formula still need coverage.

## 11. Team Learning

Check constructor acceptance and fit acceptance separately when
matching a family link. A valid family object in R can carry a
link that the fitter later declines.

Memory receipt: D-392. Golden Set: complete intercept-only
fits, explicit shared dispersion, complete and masked one-axis
fits with a known offset, two prediction scales and fixed-effect
Wald standard errors.

## 12. Cross-Product Coverage

Both engines agree on the checked explicit per-response
dispersion model and the fitted prediction scales recorded above.

`does NOT cover`

New-data and extreme-predictor behavior, the R bridge, other
latent designs or the complete R–Julia parity inventory.
