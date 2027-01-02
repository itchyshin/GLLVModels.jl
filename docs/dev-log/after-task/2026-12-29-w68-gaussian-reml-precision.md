# Wave 68 Gaussian likelihood precision

## 1. Goal

Advance the exact Gaussian checks in #1280 and #1281 by comparing Julia's
ML and REML objectives at fixed parameters with independent R calculations.

## 2. Implemented

At a site with residual vector `r`, let `D` be the diagonal variance and
`L` the loading matrix. Solve for the conditional mode
`z = (I + L'D⁻¹L)⁻¹ L'D⁻¹r`. The quadratic form equals the sum of
`‖D^(-1/2)(r - Lz)‖²` and `‖z‖²`. The old calculation subtracted two
vectors of order `1/σ²` before taking the weighted residual sum. It lost
precision when the residual lay close to the span of the loadings.

## 3a. Decisions and Rejected Alternatives

Use the sum of squares at every tested scale. A cancellation threshold would
introduce a branch and require a rule for where to switch. The implementation
uses the existing low-rank factor and keeps the same Gaussian likelihood
and parameterization. I selected fixed-parameter checks so the comparison
could isolate the criterion from optimizer differences.

## 4. Files Touched

- `src/likelihood.jl`
- `test/auto/test_w68_gaussian_reml_precision.jl`
- `docs/dev-log/check-log.d/2026-12-29-w68-gaussian-reml-precision.md`
- `docs/dev-log/after-task/2026-12-29-w68-gaussian-reml-precision.md`
- External receipt at `/tmp/codex-w68/logs/prbody-GLLVModels.jl.md`

## 5. Checks Run

- Julia 1.13.5 with bounds checking and one BLAS thread. The nine focused
  files passed 3,345 assertions in 3 minutes 38 seconds. They include 23
  Wave 68 assertions, 2,874 test-assignment assertions, the Gaussian
  likelihood, REML, AI-REML and lognormal tests, and 11 Aqua/JET assertions.
- On the Mac, the median of 200 warmed calls at 12 traits, 120 sites and
  rank two went from 14.0 to 15.1 μs. At 100 traits, 1,000 sites and rank
  three it went from 525 to 475 μs. Allocations matched within each pair
  at 56,640 and 3,290,480 bytes respectively.
- Base R 4.6.2 evaluated the small-SD fixtures by rotating the first two
  traits and integrating the slope in the third trait. The independent
  dense base R result on the stored gllvmTMB 0.9.1 parameters differs
  from the pinned restricted log-likelihood by `2.73e-12`.

## 6. Tests of the Tests

Fourteen new assertions failed on `b4dcbe1`. At residual SD `1e-8`,
Julia returned `172.94571417881707` for REML and base R returned
`174.5082141704646`. The corrected ML and REML values match both base R
and the BigFloat dense likelihood within `1e-9` at all four tested SDs.
The log-SD derivative agrees with a high-precision finite difference.

## 7a. Issue Ledger

- #1280 and #1281 remain open. This commit supplies fixed-parameter
  Gaussian evidence alongside the existing fitted-parameter comparison.
- The Wave 64 AI-REML contrast optimizer is already in PR #2299.
  Wave 68 changes a different source file and tests the evaluator.

## 8. Consistency Audit

Checked the fixed-effects residual, the combined B/W loading matrix and
the separate phylogenetic branch in `src/likelihood.jl`. Checked the call
from `src/reml.jl` and both R pins from
`test/fixtures/gen_gllvm_tmb_wide_followup.R`. Searches for
`gaussian_marginal_loglik\(` in `src/` and
`Gaussian.*closed.form|reml|woodbury` in the reader docs found the existing
model description still applies.

## 9. What Did Not Go Smoothly

Stopped the serial `Pkg.test()` after checking live main CI timings.
Individual shards were taking 43 to 105 minutes, well above the local
estimate for the complete suite. The Totoro socket refused another
session. The resolved package test environment supplied the dependencies
for the focused checks. The vault closeout compiler passed. The extra
checkout-wide validator reported a pre-existing syntax error in
`.unlazy/totoro-t4-p6-grid/GATES.md` after accepting this report's structure.

## 10. Known Residuals

The analytic REML optimizer has its own subtractive quadratic form in
`src/reml.jl`. That file was protected for Wave 68. Fixed-parameter
likelihood agreement therefore leaves the optimizer's behavior at the
smallest tested SDs open.

## 11. Team Learning

Memory receipt: Used the Julia dossier's LOAD-FIRST manifest under
`GLLVM.jl` and the vault note on numerical parity. The reusable check
was to hold R and Julia parameters fixed and test likelihoods against an
independent calculation before interpreting changes in fitted estimates.

Golden Set: outside the scope of this numerical change.

## 12. Cross-Product Coverage

The checks cover complete-data unstructured Gaussian ML and restricted
likelihood evaluation. This evidence does not cover binary REML, priors
with REML, structured dependence, masks, or interval coverage.

Rose verdict (self-audit) PASS WITH NOTES for the fixed-parameter evaluator.
The full-suite run is incomplete. The separate optimizer's accuracy at the
smallest SDs remains open.
