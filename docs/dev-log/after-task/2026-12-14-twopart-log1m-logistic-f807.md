# After Task: log(1 − π) in the two-part kernels at a large occurrence predictor

## Goal

Remove the rounding loss in `log(1 − π)`, π = logistic(η^z), from every two-part and zero-inflated Laplace kernel.

## Implemented

`src/families/twopart.jl` gains `_tp_log1m_logistic(η, π)`: `-(η + log1p(exp(-η)))` for η > 8 (`_TP_LOG1M_STABLE_FROM`) and the old `log1p(-π)` up to 8, where it is accurate to 3e-13. It replaces `log1p(-π)` in the absence branch of `DeltaLogNormal`, `HurdlePoisson`, `HurdleNB`, `DeltaGamma` and (in `src/families/beta_hurdle.jl`) `BetaHurdle`, and in the positive-count branch of `ZIPoisson`, `ZINB` and `ZIB`. The `zi_poisson()` / `zi_nbinom2()` / `zi_binomial()` cells delegate to those three, so they are covered.

## Mathematical Contract

Unchanged model. log(1 − logistic(η)) = −log(1 + e^η) = −η − log(1 + e^{−η}). Only the floating-point evaluation changes: `log1p(-π)` takes 1 − π from a π rounded to about 1e-16, so its error is about eps·e^η (7e-10 at η = 15, 1e-7 at 20, 2e-3 at 30).

## Files Changed

- `src/families/twopart.jl`
- `src/families/beta_hurdle.jl`
- `test/test_twopart_substrate.jl`
- `news/twopart-log1m-logistic-f807.md`

## Tests Added

One testset in `test/test_twopart_substrate.jl` (219 assertions): the η^z-dependent part of the log-density of all eight kernels at η^z from −30 to 30 against −log(1 + e^η) in 256-bit arithmetic (absolute tolerance 1e-12); bit-identity with `log1p(-π)` at η ≤ 8; and one shared-predictor delta-Gamma site taken from a gllvmTMB comparison, where the mode search must converge to the exact-Hessian Newton mode and the site and marginal values must be finite. On main (28236ce91): the assertions at η > 12 fail and the helper is undefined. On the branch: all pass (counts in the pull request body).

## Benchmark Numbers

None. One `log1p` and one `exp` replace one `log1p` per cell on the η > 0 branch.

## R-Parity Verdict

Checked against gllvmTMB 0.9.0 on Totoro. The TMB objective of `delta_gamma()` and `delta_lognormal()` (K = 1 and 2, p = 4, n = 60) was evaluated at 41 parameter points per dataset (the R optimum, 20 moderate and 20 extreme perturbations) and compared with `delta_gamma_marginal_loglik_laplace(...; Λz = Λ)` / the lognormal twin at the same points. On main one K = 2 delta-Gamma point is `-Inf` in Julia and −3903.68 in R; on the branch all 41 points of that dataset agree to 5e-7. On a second set (data in large units, R optimum only) a delta-Gamma point that was `-Inf` in Julia now agrees with R to 3e-12. gllvmTMB itself forms this term on the log scale (TMB `dbinom_robust`).

## JET / Allocs / Aqua Verdicts

Aqua runs inside the full `Pkg.test` (counts in the pull request body). JET and allocation checks were not run separately.

## Checks Run

Totoro, Julia 1.12.6, `--check-bounds=yes`, private depot: `test/test_twopart_substrate.jl` on main and on the branch (numbers above). Full `Pkg.test` on Julia 1.12.6 and the touched test files on 1.13.4 are reported in the pull request body.

## Consistency Audit

All eight `_tp_pieces` methods in `twopart.jl` and `beta_hurdle.jl` were changed together. `log(π)` for a presence is accurate at both ends (π keeps its relative accuracy as η → −30) and is not changed. The Dunn-Smyth residual of `BetaHurdleFit` still passes `log1p(-π)` as a log-mass; it is evaluated at the fitted β^z only and is left for a separate look. Open issues and pull requests were searched; none covers this.

## GitHub Issue Maintenance

No issue opened or closed.

## What Did Not Go Smoothly

The first version switched to the stable form for every η > 0. Fits then moved at rounding level, and one existing test that compares two independently optimised ZIP fits to 1e-6 (`test/test_offset.jl`, scalar offset against no offset) failed by 6e-8. The switch point is now 8, so every existing fit is bit-identical and the change only acts where the old form is wrong. The first news fragment also missed the required bold first line. The symptom looked like the mode-search rounding case of draft #1686, but that branch does not repair it: the noise here is 9e-8, six orders above one ulp of q.

## Team Learning

When a Newton step is refused near the mode, compare the size of the refused gain with the noise of the objective before changing the acceptance rule.

## Remaining Risks

Values at η^z > 8 change by up to the old error (3e-13 at 8, 2e-3 at 30); values up to 8 are bit-identical. Draft #1725 edits the same ZINB positive-count line; whichever merges second has a one-line conflict.

## Known Limitations

Shared-predictor delta fits on data in very large units can still end far below gllvmTMB's optimum for other reasons (start values and the η clamp at ±30); see the lane's RESULT.md.

## Next Command

```sh
julia --project=. -e 'using Pkg; Pkg.test()'
```

## Rose Verdict

Not reviewed by Rose. Draft pull request.
