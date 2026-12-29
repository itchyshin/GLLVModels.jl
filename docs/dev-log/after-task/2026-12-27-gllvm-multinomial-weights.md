# Weighted multinomial formula fits

## 1. Goal

Fit a single unordered categorical response with expanded observation
weights through ordinary `gllvm`, using pinned `gllvmTMB` as the reference.

## 2. Implemented

The formula fit takes one weight per expanded contrast row. The first
weight in each observation's block scales its categorical likelihood.
A zero weight on that first contrast removes the observation's
contribution. The fit still predicts its category probabilities.

The reporting guard checks all measured contrast weights. A meaningful
difference from one on a later contrast can make the likelihood, AIC,
BIC, and coefficient covariance and standard errors unavailable even
when the fitted objective is unchanged.

## 3a. Decisions and Rejected Alternatives

The contrast-level input follows pinned R. The native matrix fit
still optimizes its original unweighted objective. A direct categorical
log-likelihood calculation verifies the weighted objective using only
the measured observations and their first contrast weights.

The Julia route requires some positive effective weight. Pinned R can
report convergence for a constant objective when the first weights all
vanish and later weights are positive. This difference remains open
for owner review.

## 4. Files Touched

The engine and formula adapter are in `src/families/multinomial.jl`,
`src/r_api.jl` and `src/r_api_multinomial.jl`. The paired oracles are
`tools/r_oracle/multinomial_weights.R` and `tools/r_oracle/multinomial_weights.jl`.
The parity guide and README include the weighted example.

## 5. Checks Run

The 179 paired assertions cover both response policies, two Julia
formula spellings, keyed probabilities, fixed-effect estimates and
fit-report availability. The pinned and naming-candidate R fixtures
were identical. The neighboring native matrix, formula and covariance
regressions passed 65, 251 and 325 checks.

Both weighted guide examples ran in clean sessions. The Julia
example compared keyed probabilities with the R output and ran
with R absent from PATH.

The local Julia site rendered 39 pages. Its navigation audit verified 25
linked pages. The rendered guide includes both weighted examples. The
unchanged local R naming-candidate site passed its source and page
audit across 369 rendered pages.

R oracle `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
Julia base `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.

## 6. Tests of the Tests

An observation with a zero first weight and positive later weight
provides a direct check on which term enters the objective. Weights
on only the masked observation check that retaining its prediction
row does not activate the reporting guard. A near-unit weight
checks R's reporting tolerance independently of objective weighting.

## 7a. Issue Ledger

The ledger records eight new scoped cases in existing inventory keys.
There are 909 cases across 175 of 284 pinned keys. Both deletion
controls passed. The all-zero effective case has no accepted exception.

## 8. Consistency Audit

The direct weighted categorical objective, the named fixed effects
and category probabilities agree on the measured fixtures. AIC at
the default and at `k = 3` and BIC agree when the reporting guard
admits them. Native covariance remains available on its checked
unweighted route.

## 9. What Did Not Go Smoothly

Checking just the fitted anchor weights would miss an R refusal.
Changing a later measured contrast left the fitted objective unchanged
and disabled the likelihood and covariance reports. The implementation
records these two facts separately.

## 10. Known Residuals

The constant-objective difference awaits an owner decision. Latent
multinomial fitting and the broader residual and simulation contract
are open.

## 11. Team Learning

When testing weighted categorical fits, vary weights within an
observation as well as across observations. This separates objective
weighting from report eligibility.

Memory receipt: D-392 and the ordinary Julia workflow decision.
Golden Set: unit, mixed, later-contrast-only, masked-only and near-unit
weights with both missing-response policies.

## 12. Cross-Product Coverage

The paired tests exercise point estimates and reporting on one
categorical response with fixed effects.

`does NOT cover`

Latent multinomial fits, general uncertainty coverage or an approved
exception for all-zero effective weights.
