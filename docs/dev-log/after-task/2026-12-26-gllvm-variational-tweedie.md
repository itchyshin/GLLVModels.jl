# Wide Tweedie variational fitting with fixed or estimated power

## 1. Goal

Fit the checked Tweedie model through ordinary `gllvm` at latent
ranks one and two. Pair the fitted points and scores with pinned R.

## 2. Implemented

`tweedie()` with `integration = :va` fits a separate dispersion
and power for each response. `tweedie(p = 1.55)` fixes the power
for all responses and still estimates their dispersions. Measured
zeros contribute to the likelihood. The include policy retains
missing cells and leaves a wholly unmeasured unit at its prior.

## 3a. Decisions and Rejected Alternatives

The constructor accepts the link names recognized by the pinned
R descriptor. The wide fit requires the log link, as does R.
The route shares Julia's existing smooth power map and
differentiated normalizer. It keeps the pinned seven-node rule.
The native likelihood continues to use its existing API.

## 4. Files Touched

The ordinary Julia constructor and fit dispatch connect to the
new `src/va_tweedie.jl` kernel. The paired fixtures check the fit
and its point table. The derivative test, API reference, guide,
README and math note document the parameterization and limits.

## 5. Checks Run

Five paired fits passed 166 fit and retained-coordinate checks.
Another 51 checks covered the scores and power limits, and
803 distinct neighboring regression checks passed. The maximum
paired ELBO, dispersion and fitted power differences were
1.16e-8, 5.47e-6 and 1.80e-6. Both exact tutorials ran and
rendered with a maximum numerical difference of 3.08e-6.
The local Julia site verified 16 source hashes, 39 pages,
25 navigation targets and the public constructor link. The R
family, variational fit and score reference pages were checked.
The clean R pin was `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
The Julia base was `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`
and main was `36dde4a1a6b024b360dea3f23d1d3f5eb97668bd`.
The cached R template matched the pinned source byte for byte.

## 6. Tests of the Tests

The density check sums the positive series from the first term
in 160-bit precision and builds independent numerical derivatives.
The paired retained-coordinate checks use finite differences in
the posterior and outer model coordinates. The checked objective
includes measured zeros and excludes unmeasured cells.

## 7a. Issue Ledger

Seventeen additional scoped cases bring the ledger to 551 cases
across 108 of 284 entries. Another 176 entries have no scoped
case. Both inventory deletion controls passed. DS19 tracks the
small-dispersion series limit alongside the separate #1177 work.

## 8. Consistency Audit

The summary keeps log dispersion in response order. It uses
`logit_p_tweedie` for the bounded power coordinate in the unfixed
fit. The fixed fit omits the power rows. The guide gives the
transform to natural power and uses `responses(...)` and `unit`
in both tutorials.

## 9. What Did Not Go Smoothly

The R descriptor accepted named links beyond log and identity.
A live constructor test caught the initial two-link assumption.
The Julia descriptor now accepts the nine checked R spellings.
The fitter still refuses the identity descriptor on both engines.

## 10. Known Residuals

The differentiated series has a finite summation window. The
wide candidate refuses trial parameters expected to exceed it.
Recheck this numerical region when the density change from #1177
reaches main. The remaining variational families, fixed-effect
VA-Wald, full suite and final two-site acceptance are open.

## 11. Team Learning

Test family descriptors separately from the fitting route. A
constructor can record a link that the current fitter refuses.
Check the natural fitted parameter independently of the name of
its stored transform.

Memory receipt: D-392 and the GLLVM Tweedie variational agent log.
Golden Set: exact zero, positive amounts, fixed or estimated
power, masked cells and both latent ranks.

## 12. Cross-Product Coverage

Wide log-link Tweedie variational fits at ranks one and two with
complete or masked responses, fixed or estimated power and
conditional score posteriors.

`does NOT cover`

Other estimation routes, the very concentrated density series,
fixed-effect VA-Wald or full two-site acceptance.
