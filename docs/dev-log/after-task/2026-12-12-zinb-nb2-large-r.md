# After Task: Stable ZINB NB2 kernel at large dispersion

## Goal

Stop the ZINB NB2 kernel from rounding to a point mass at zero when the dispersion `r` is large (`r = 2^54` and `r = 1e16`, mean `μ = 1`).

## Implemented

`_tp_pieces(::ZINB)`, the ZINB expected information `_zi_Icc_nb`, and the observed count curvature `_tp_observed_Wc_z(::ZINB)` no longer form `r/(r+μ)` or `(r/(r+μ))^r`. The zero atom is `log P(Y=0) = -μ log1p(μ/r) / (μ/r)`, which is `-r log1p(μ/r)` and tends to `-μ` as `r → ∞`, including when `μ/r` underflows. Positive counts use that same atom plus the rising-factorial / log-beta terms already used by `_nb2_logpdf_mean`. ForwardDiff still differentiates the log-density in `η^c` at moderate `r` and at `r = 2^54`.

## Mathematical Contract

Mean-size NB2: `P(Y=0) = (r/(r+μ))^r = exp(-r log1p(μ/r)) → exp(-μ)` as `r → ∞`, and the `y > 0` log-pmf tends to the Poisson log-pmf `y log μ - μ - log y!`. The ZINB mixture is `P(y=0) = π + (1-π) P_NB(0)` and `P(y>0) = (1-π) P_NB(y)`. No parameterisation change. The Poisson limit is the same limit already documented on `ZINB` (`r→∞ ⇒ ZIP`).

## Files Changed

- `src/families/twopart.jl`: `_nb2_mean_log_p0`, `_nb2_mean_log_pmf`, and the three ZINB call sites.
- `test/auto/test_zinb_nb2_large_r.jl`: regression for the point-mass failure, the ZIP limit, and moderate-`r` agreement.
- `docs/dev-log/check-log.md`: this run's counts.
- This after-task report.

## Tests Added

`test/auto/test_zinb_nb2_large_r.jl` (414 assertions after the fix). It failed on the unmodified kernel (340 passed, 74 failed, exit 1) and passes after the fix (414 passed, 0 failed). Clauses: the test failed before the fix, and it compares the kernel to the in-package ZIP pieces, the Poisson log-pmf, `Distributions.NegativeBinomial` at moderate `r`, ForwardDiff, and a central difference.

## Benchmark Numbers

N/A — no hot-path change. The replacement is a few scalar `log1p` evaluations in the existing per-observation kernel. No timing benchmark was taken.

## R-Parity Verdict

Parity: N/A — this change does not touch the Gaussian marginal, profile-out, init, or CI machinery. The checked limit is Julia's own ZIP / Poisson kernel at `r = 2^54` and `r = 1e16` (`atol = 1e-10` on the site log-density and score; `atol = 1e-8` on the Λ = 0 marginal). No new `gllvmTMB` run.

## JET / Allocs / Aqua Verdicts

- JET: not run. The edit is a scalar density helper; the full package report was not part of this slice.
- Allocs: not run. No inner-loop allocation change was claimed.
- Aqua: not run. No `Project.toml`, export, or docstring-export change.

## Checks Run

Julia 1.10.10, `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`.

New test on unmodified `src/families/twopart.jl`: 340 passed, 74 failed, 0 errored, 414 total, exit 1.

New test after the kernel change: 414 passed, 0 failed, 0 errored, exit 0.

These 16 files, before and after the edit:

`test_twopart_alloc_equiv.jl`, `test_twopart_hessian_kwarg.jl`, `test_twopart_input_check.jl`, `test_twopart_mode_search.jl`, `test_twopart_substrate.jl`, `test_hurdle_nb.jl`, `test_hurdle_poisson.jl`, `test_beta_hurdle.jl`, `test_confint_hessian_twopart_truncnb2.jl`, `test_zero_inflated.jl`, `test_zi_recovery.jl`, `test_zi_twin.jl`, `test_zinb_cov_iterations.jl`, `test_zinb_observed_laplace.jl`, `test_zinb_x_identity.jl`, `test_zip_zinb_stall.jl`.

Before: 808 passed, 0 failed, 0 errored, 0 broken, exit 0.
After: 808 passed, 0 failed, 0 errored, 0 broken, exit 0.

Stale-wording scan (no README or capability-table edit): `rg "r→∞ ⇒ ZIP|r → ∞.*ZIP|point mass at zero"` over `*.md` and `*.jl`. The `ZINB` docstring already states `r→∞ ⇒ ZIP`; that sentence now matches the kernel. No Gaussian-only or speed claim was touched.

## Remaining risks

- `HurdleNB` in `src/families/twopart.jl` still evaluates `(r/(r+μ))^r` and `logpdf(NegativeBinomial(r, r/(r+μ)))`. That is a truncated-count kernel, not the G22-F1 ZINB mixture. It was not changed.
- Full `Pkg.test()` (Aqua/JET) and an R `gllvmTMB` log-likelihood comparison were not run.

## Rose verdict

Rose verdict: PASS WITH NOTES — targeted ZINB/twopart tests match the pre-change 808/0 and the new file is 414/0; full suite, JET, Aqua, and the R bridge were not re-run, and the Hurdle-NB naive power remains.
