# Standard errors from retained Gaussian fits

## 1. Goal

Use the ordinary Julia `standard_errors(fit)` call on the Gaussian
fits that retain the inputs needed for inference. Check the first
ordinal cutpoint fixture against pinned R.

## 2. Implemented

The Julia call uses the saved response grid and fitted design. For
masked Gaussian fits it uses the stored observation mask. For the
long intercept-only Gaussian prior-table fit, it uses the curvature
of the likelihood plus the prior. Existing explicit-data calls keep
their standard-error table.

## 3a. Decisions and Rejected Alternatives

R updates the fitted object with a standard-error report. Julia
returns the table directly, in the same form as its explicit-data
method. A complete long formula fit must retain its fixed-effect
design. Its size and row order come from the fitted frame. The
penalized Gaussian residual SD has a natural-scale estimate and a
log-scale standard error.

## 4. Files Touched

`src/r_api.jl` supplies the retained-data methods. The API reference,
parity guide, SE help page, and Gaussian tutorials show the one-argument call.
The paired evidence is in `tools/r_oracle/delayed_se.*`,
`training_contrasts.*`, `prior_replay.*`, `ordinal_cutpoints.*` and
`ordinal_latent.*`.

## 5. Checks Run

Pinned R was
`217a2e6b3408e050da44018af4387ef4a8a3dc96`. The response candidate
agrees on the masked, prior-table and ordinal comparison values.
Julia passed 11 deferred standard-error checks, 31 frame and
contrast checks, 37 prior replay and curvature checks, and ordinal checks in
three groups of 15 rank-zero probit, 17 rank-zero logit and 20
latent probit assertions. Both inventory deletion controls passed. Both
Gaussian tutorials ran and rendered, and the printed standard errors
agree within 5e-8. The strict Julia site passed seven source hashes,
39 rendered pages and 25 navigation targets. The API index links to
the single standard-error reference.

## 6. Tests of the Tests

The wide fit agrees with the explicit-data Julia output. A complete
long fit agrees with the original fitted matrix and design. An
ordinary fit without retained data exercises the refusal. The
masked fixture checks the original fitted contrasts. The prior-table
fixture compares against an independently assembled information
matrix at the Julia estimate. The ordinal fit uses empirical probit
quantiles as an independent location check.

## 7a. Issue Ledger

There are 198 scoped cases across 39 of 284 pinned keys. The
remaining 245 keys have no scoped case. Output differences and
unverified classes remain open.

## 8. Consistency Audit

For the wide Gaussian fixed effects, the maximum difference from
R's delayed standard errors was 5.87e-7. The masked fixed-effect
results agreed within 2e-6. For the three prior-table fits, the
largest difference was 3.29e-7 across the two response means and the
log residual SD. The same-point independent curvature checks use
a 1e-12 tolerance. The three free ordinal cutpoints agreed within
1.11e-5 and their standard errors within 4.79e-7 on the rank-zero
fit. For the complete and masked rank-one ordinal fits, the largest
log likelihood gap was 7.96e-9 and the largest implied covariance
gap was 1.82e-5. The independent logit cutpoints and standard
errors agree within 4.54e-6 and 3.24e-7.

## 9. What Did Not Go Smoothly

The first comparison of prior standard errors used a tighter
tolerance across independently estimated parameters. The replacement
check separates agreement at the same parameter point from the gap
between fitted points. A duplicate Documenter entry was resolved
by keeping the reference on the SE help page and linking to it from
the API index.

## 10. Known Residuals

Wide Gaussian fits with estimated response-specific diagonal variance
and other families still need one-argument standard-error coverage.
The native ordinal result returns a cutpoint matrix. R's tidy
cutpoint table, quiet handling and constructor spelling remain open.
The current ordinal comparisons cover ranks zero and one.

## 11. Team Learning

For penalized fits, compare both objective values and curvature at
the fitted point. A numerically close coefficient vector alone does
not establish that the prior was included when calculating uncertainty.

Memory receipt: D-392. Golden Set: retained Gaussian wide and long
fixtures, a measured mask, same-point penalized curvature, and a
mixed-category ordinal anchor.

## 12. Cross-Product Coverage

The standard-error checks cover complete wide and long Gaussian
fits, a masked long fit with sum contrasts, and an intercept-only prior
table. Ordinal evidence covers probit and logit with two, three and
four categories at rank zero, and complete and masked rank-one
probit fits.

`does NOT cover`

Ordinal latent ranks above one, additional links, other prior classes,
or every Gaussian and non-Gaussian fit type.
