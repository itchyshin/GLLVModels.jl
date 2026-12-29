# NB2 variational fitting with separate response sizes

## 1. Goal

Fit the paired NB2 model through ordinary wide `gllvm`, with the same
response-specific sizes and latent posterior as pinned R.

## 2. Implemented

Use `gllvm(formula, data; family = nbinom2(), integration = :va)` for
wide NB2 counts. It estimates one size per response at ranks one and
two. The summary reports `log_phi_nbinom2` in response order. At rank
two the unit posterior retains a full covariance. The included
missing-response policy keeps the prior for a wholly unmeasured unit.

## 3a. Decisions and Rejected Alternatives

The explicit wide fit uses one size per response. The low-level
`fit_nb_gllvm_va` keeps its shared size. The new route shares the
unit posterior solver with Gamma and uses the existing count
quadrature for the shifted softplus expectation.

## 4. Files Touched

`src/va_nb2.jl` evaluates the NB2 conditional expectation. The fit
dispatch uses the response-scale solver in `src/va_gamma.jl`.
The formula docstring, summary help, README, and paired guide
describe the explicit route. The paired tests and the native NB2
regression run the same high-precision scalar checks.
The derivation and R source are in
`docs/dev-log/decisions/2026-12-26-gllvm-variational-nb2.md`.

## 5. Checks Run

Pinned R was `217a2e6b3408e050da44018af4387ef4a8a3dc96`. The Julia base
was `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`. Three paired fits
passed 144 focused checks. Another 159 distinct Gamma, native NB2
and missing-response regressions passed. The largest differences
were 6.26e-8 for the ELBO, 4.41e-4 for the response sizes and 1.44e-5
for the implied response covariance. Both tutorials ran and rendered
in fresh processes with a maximum paired difference of 3.04e-4.
The strict local Julia site verified 14 source hashes, 39 pages and
25 navigation targets, including the NB2 guide and revised summary
help. The existing R family, variational fit and score references
were checked. The live Julia main reference remained
`36dde4a1a6b024b360dea3f23d1d3f5eb97668bd`.

## 6. Tests of the Tests

The fitted-state and refit checks use the same data but answer different questions.
The first evaluates the objective at R's retained posterior and model
parameters. The second compares independently optimized fits.
Automatic differentiation checks both gradient blocks. High-precision
references cover small and large sizes, counts up to one billion,
and the size score near the Poisson limit. The measured-count and
prior checks also use a wholly unmeasured unit.

## 7a. Issue Ledger

Fourteen scoped cases bring the ledger to 459 verified cases across
105 of 284 entries. There are 179 entries without scoped checks.
The ledger still detects deletion of a pinned export or method.

## 8. Consistency Audit

The guide converts each fitted log size to its natural scale. The
posterior retains unit IDs and the full lower Cholesky entry at
rank two. The ELBO, fitted grid count and number of measured values
have separate fields. The existing shared-size fit remains a separate
low-level call.

## 9. What Did Not Go Smoothly

Computing the size derivative as separately scaled slope and
expectation terms cancels their leading parts near the Poisson
limit. The code evaluates their difference before scaling.
The first site run was stopped after finding an outdated family list
in the summary help. The revised help describes the fitted class.

## 10. Known Residuals

In a separate underdispersed-response probe, both fits reached the
Poisson limit without warning. Their ELBOs differ by 1.35e-8, while
the two engines stop at different finite values of the very large
first size. The finite size at that boundary is still an open
comparison. The full package suite and final site acceptance remain
open.
Additional variational families and the fixed-effect Wald route
remain open. The Beta scratch fits matched the pinned R objective
within 2.57e-9 at ranks one and two, with separate response precisions.
The checked large positive logit also exposed a different node value
when the native Beta helper clips the mean.

## 11. Team Learning

At the Poisson limit, a fitted count density can still be
accurate while its size derivative loses useful digits. Verify
the score independently from the density.

Memory receipt: D-392 and the GLLVM NB2 variational agent log.
Golden Set: both ranks, response-specific sizes, retained masks,
full posterior covariance, and high-precision log-size scores.

## 12. Cross-Product Coverage

Wide NB2-log variational fits with complete or masked data, rank
one and rank two, response-specific sizes and conditional
posterior scores.

`does NOT cover`

Other remaining variational families, fixed-effect VA-Wald,
interval calibration or full two-site acceptance.
