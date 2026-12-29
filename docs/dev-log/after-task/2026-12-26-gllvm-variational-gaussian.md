# Gaussian and Lognormal variational fitting

## 1. Goal

Provide ordinary wide `gllvm` calls for the identified Gaussian
and Lognormal variational models checked against pinned R.

## 2. Implemented

Gaussian variational fitting uses the existing response-specific
Gaussian marginal objective and computes the exact conditional
posterior for each unit. Lognormal fitting uses the same model
on log responses. Its returned ELBO includes the original-response
Jacobian for observed cells.

## 3a. Decisions and Rejected Alternatives

Both fits preserve the public missing-response policy and native
likelihood defaults. Complete Gaussian and Lognormal fits in the
paired checks have constant posterior SD. The variational accessor
refuses SD in that case, as pinned R does. The native Gaussian
Ledermann guard remains in force for both families.

## 4. Files Touched

The fitted posterior and log response preparation live in
`src/va_gaussian.jl`. The ordinary variational dispatch and summary
are in `src/r_api_fit_display.jl`. The paired fit checks are
`tools/r_oracle/variational_gaussian.R` and
`tools/r_oracle/variational_gaussian.jl`. The API reference links to
both paired examples.

## 5. Checks Run

Pinned R was `217a2e6b3408e050da44018af4387ef4a8a3dc96`. The Julia
base was `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`. Four Gaussian
and two Lognormal fits passed 192 Julia checks. Another 183 Poisson
and Binomial variational checks passed. The largest ELBO differences
were 3.45e-8 for Gaussian and 6.82e-9 for Lognormal. The paired
tutorials ran and rendered. Their maximum differences were 5.90e-6
for Gaussian and 5.81e-7 for Lognormal. The strict Julia build
verified 11 source hashes, 39 pages, 25 navigation targets and both
tutorial links. The existing local R fit and score references were checked.

## 6. Tests of the Tests

The paired fits check shared and marginal covariance separately.
The Jacobian check reconstructs the Gaussian objective from each
Lognormal fit using only observed log responses. The tests check
a wholly unmeasured unit under include and its removal under drop.

## 7a. Issue Ledger

Twenty-three cases bring the ledger to 431 verified cases across
105 of 284 entries. There are 179 entries without scoped checks.
The two-response Gaussian boundary stays open for an owner decision.

## 8. Consistency Audit

The estimates tables preserve fitted residual log SD on the relevant
response scale. A masked response contributes neither a conditional
density term nor a Jacobian term. The conditional posterior uses
only observations available for that unit.

## 9. What Did Not Go Smoothly

The R two-response Gaussian example returned different shared
covariance decompositions across optimizers. Its implied marginal
covariance and objective agreed. The paired tests record the mismatch
and keep the scope of the implemented route explicit.

## 10. Known Residuals

The public Gaussian and Lognormal fits require the Ledermann bound.
Pinned R admits the underidentified example. The remaining
variational family cases and VA-Wald inference stay open. A masked
rank-one Gamma probe with response-specific shapes independently
matched the pinned ELBO within 3.05e-9. A shared shape lowered
the bound by 33.45 at the retained fit.

## 11. Team Learning

Changing the response scale can leave the fitted posterior coordinates
unchanged while changing the reported objective. Compare the
likelihood or bound on its declared scale independently of the
coordinates and covariance.

Memory receipt: D-392 and the GLLVM Gaussian and Lognormal variational
agent log. Golden Set: exact conditional moments, observed Jacobian,
response-specific scale parameters and the checked posterior SD refusals.

## 12. Cross-Product Coverage

Identifiable wide Gaussian and Lognormal variational fits with one or
two latent axes, complete and retained missing responses, and Gaussian
whole-unit removal.

`does NOT cover`

The underidentified Gaussian boundary, other remaining variational
families, VA-Wald intervals or final two-site acceptance.
