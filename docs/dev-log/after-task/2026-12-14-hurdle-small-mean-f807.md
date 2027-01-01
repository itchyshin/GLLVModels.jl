# After Task: hurdle Poisson and NB kernels at a small count mean

## Goal

Remove the cancellation in `1 - p0` from the zero-truncated count part of `HurdlePoisson` and `HurdleNB`.

## Implemented

In `src/families/twopart.jl`: `_tp_pieces(::HurdlePoisson, ...)` forms 1 − e^{−μ} as `-expm1(-μ)` and subtracts `log` of it. `_tp_pieces(::HurdleNB, ...)` takes the truncated mean and variance from `_truncnb2_mean_var` and the log-pmf from `_glm_logpdf(TruncatedNegBin2(r), ...)` (both in `truncated_nbinom2.jl`, called and not edited), which form 1 − p0 as `-expm1(-r log1p(μ/r))` and the pmf from μ/r.

## Mathematical Contract

Unchanged model: P(y = k | y > 0) = f(k | μ) / (1 − f(0 | μ)), score y − μ_tr (times r/(r+μ) for NB2), weight Var_tr (times (r/(r+μ))² for NB2). Only the floating-point evaluation changes. The NB2 variance μ_tr(1 + μ/r − μ p0/(1 − p0)) used by the helper equals the former (V + μ²)/(1 − p0) − μ_tr² with V = μ + μ²/r.

## Files Changed

- `src/families/twopart.jl`
- `test/test_hurdle_poisson.jl`
- `news/hurdle-small-mean-f807.md`

## Tests Added

One testset in `test/test_hurdle_poisson.jl`: log-density, score and weight of both kernels at η^c in (-10, -15, -20, -25, -28, -30) and y in (1, 2) against the same closed form in 256-bit arithmetic (absolute tolerance 1e-12, weight positive), and both public marginals at Λ_c = 0, β^c = -30 against the exact independent log-likelihood (1e-9). On main: 83 of 114 fail. On the branch: 114 of 114 pass. The existing Hurdle-Poisson (171) and Hurdle-NB (24) testsets pass unchanged.

## Benchmark Numbers

None. No fit path gained work that scales with the data beyond an O(p n) input scan.

## R-Parity Verdict

gllvmTMB's zero-truncated Poisson and NB2 (fid 10 and 11) already use `gll_log1mexp_neg_exp`, with a series below log a = -20, after gllvmTMB #1483 and #1363. This change brings the Julia hurdle kernels to the same accuracy. No R run was made.

## JET / Allocs / Aqua Verdicts

Aqua runs inside the full `Pkg.test` (counts in the pull request body). JET and allocation checks were not run separately.

## Checks Run

Totoro, Julia 1.12.6, `--check-bounds=yes`, private depot. The new testset was run against `origin/main` a88b78d8f (fails) and against this branch (passes); numbers are in "Tests Added". Full `Pkg.test` on Julia 1.12.6 and 1.13.4 is reported in the pull request body.

## Consistency Audit

Found in a read of `src/families/twopart.jl`, `zi_twin.jl` and `beta_hurdle.jl` (lane f8-07-1214, 14 Dec 2026). Open issues and open pull requests were searched for the same defect; none covers it. `docs/dev-log/check-log.md` is not edited here: six sibling branches from the same audit would each append to the same lines.

## GitHub Issue Maintenance

No issue opened or closed.

## What Did Not Go Smoothly

The first version only swapped `1 - p0` for `expm1`. The Hurdle-NB log-density then showed an error of 1.4e-3 at η^c = -30 that the old code had hidden: `logpdf(NegativeBinomial(r, r/(r+μ)), y)` forms log(1 − p) from a rounded p, and the old `log1p(-p0)` carried the same rounding with the opposite sign. Reusing the `TruncatedNegBin2` kernel removed both.

## Team Learning

Two errors that cancel look like a correct value until one of them is fixed. Test against an extended-precision reference, not against the neighbouring term.

## Remaining Risks

At ordinary means the values move at rounding level for a moderate r only. For a large r the old Hurdle-NB value was off (at r = 1e8 the largest log-density error was 2.7e-7, 9.4e-7 and 7e-6 on three grids of cells; the last figure is from the review of this change) and moves by that much; Hurdle-NB there now follows the `TruncatedNegBin2` series branch. A Hurdle-NB fit to data near the Poisson limit can stop at another r with nearly the same log-likelihood.

## Known Limitations

`src/families/truncated_poisson.jl` line 23 still forms `denom = 1 - p0`. It is outside this lane's files and is noted as a handoff.

## Next Command

```sh
julia --project=. -e 'using Pkg; Pkg.test()'
```

## Rose Verdict

Not reviewed by Rose. Draft pull request.
