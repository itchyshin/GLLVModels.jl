# 2026-12-06 — scorecard EXISTS_ONLY pins (getREsd, ordination_uncertainty)

## Claim

On the scorecard's own Gaussian and Poisson latent fits, log-likelihood, trait intercepts and shared Σ = ΛΛ' agree with gllvmTMB under the scorecard rule. `getREsd` and `ordination_uncertainty` standard errors are not the same estimand, and ordination scores miss that rule on small sites. No package code changed.

## Files

- `test/fixtures/parity_ext_resd_ord_1206/` — R generator, data, R oracle, PROVENANCE
- `test/auto/test_parity_ext_resd_ord_1206.jl` — asserts the quantities that meet the rule
- `docs/dev-log/check-log.md` — this run

`ext_flag_unreliable_loadings` was not touched. Open PR #1657 already scores it PASS (26 quantities, max rel diff 6.38e-6).

## Tests

Julia 1.10.10, `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `JULIA_NUM_THREADS=4`.

- `include("test/auto/test_parity_ext_resd_ord_1206.jl")`: 17 passed, 0 failed, 31.1s
- `include("test/test_ordination_uncertainty.jl")`: 16 passed and 20 passed
- `include("test/test_se_machinery.jl")`: 1096 passed, 0 failed

Full `Pkg.test()` was not run. JET, Allocs and Aqua were not run (no `src/` change).

## R parity

R 4.3.3, gllvmTMB `c6a2bced70daa1b8cdf2e1fa7679a5ec3fe4d4d9`, `TMB::openmp(1)`.

Asserted and within `|a-b| <= 1e-6 + 1e-4*max(|a|,|b|)`: both log-likelihoods, both intercept vectors, both shared Σ matrices, Gaussian `sigma_eps`.

Not asserted: see the PR body `DECISIONS proposal` and `PROVENANCE.txt`.

## Rose verdict

Rose verdict: PASS WITH NOTES — fixture-only; the two extractor rows are not numeric PASS. Do not rescore them to PASS from this PR. `ext_flag_unreliable_loadings` stays the #1657 result.
