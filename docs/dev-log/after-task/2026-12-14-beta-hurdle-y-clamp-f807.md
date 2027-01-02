# After Task: Beta-hurdle responses below 1e-6 and above 1 − 1e-6

## Goal

Give an in-support Beta-hurdle response its own density when it lies within 1e-6 of 0 or 1.

## Implemented

`src/families/beta_hurdle.jl`: `_tp_pieces(::BetaHurdle, ...)` and `residuals(::BetaHurdleFit, ...)` take the boundary guard from the plain Beta kernel, `_clamp_y(Beta(), y)` (`[1e-12, 1 − 1e-12]`, `src/families/beta.jl`, called and not edited), in place of `clamp(y, 1e-6, 1 - 1e-6)`. The clamp on the mean μ and the clamps in the fitter's warm start are unchanged.

## Mathematical Contract

Unchanged model: for y > 0 the log-density is log π + log Beta(y; μφ, (1 − μ)φ). The former clamp replaced y by 1e-6 (or 1 − 1e-6) in the density, the score and the residual CDF, which adds (μφ − 1)·log(1e-6 / y) to the log-density of a response y < 1e-6. The guard now only keeps exact 0/1 data, handed straight to the kernel, away from log(0).

## Files Changed

- `src/families/beta_hurdle.jl`
- `test/test_beta_hurdle.jl`
- `news/beta-hurdle-y-clamp-f807.md`

## Tests Added

One testset in `test/test_beta_hurdle.jl` (18 assertions): the Λ = 0 marginal of one cell at y in (1e-7, 1e-8, 1e-10, 1 − 1e-8, 1 − 1e-10) against the exact independent log-likelihood (1e-9); the positive-part value against the plain Beta kernel (1e-10); bit-identity for y in (1e-6, 1e-3, 0.4, 1 − 1e-6); a finite value for y = 1.0 handed to the kernel; Dunn-Smyth residuals strictly ordered across the former clamp at both ends. On main (28236ce91): 6 pass, 12 fail. On the branch: 18 of 18 pass. The file's 62 older assertions pass unchanged.

## Benchmark Numbers

None.

## R-Parity Verdict

gllvmTMB has no Beta-hurdle family. Its Beta branch clamps y at `tiny_y` (`y_safe`, `src/gllvmTMB.cpp`), the convention `_clamp_y(::Beta, y)` already follows; this change brings the hurdle's positive part to the same guard. No R run was made.

## JET / Allocs / Aqua Verdicts

Aqua runs inside the full `Pkg.test` (counts in the pull request body when the run finishes). JET and allocation checks were not run separately.

## Checks Run

Totoro, Julia 1.12.6, `--check-bounds=yes`, private depot: `test/test_beta_hurdle.jl` on main and on the branch (numbers above); `test_confint_bootstrap_verdict_bhob.jl`, `test_twopart_input_check.jl`, `test_twopart_mode_search.jl`, `test_twopart_hessian_kwarg.jl`, `test_curvature_census.jl` and `test_offset.jl` on the branch (results in the pull request body).

## Consistency Audit

The other clamps at [1e-6, 1 − 1e-6] in the package are on the mean μ, on warm-start values, or on simulated draws in `src/confint_family.jl`; none of them changes the density of an observed response. The fitter's warm start still clamps y at 1e-6 when it forms logit(y) for the start values, which only moves the start.

## GitHub Issue Maintenance

No issue opened or closed.

## What Did Not Go Smoothly

The first bit-identity assertion compared against μ = 0.3 exactly while the kernel uses logistic(logit(0.3)), one ulp away; the reference now uses the kernel's own μ.

## Team Learning

A guard written for the boundary should be checked just inside the boundary too.

## Remaining Risks

A fit on data with responses within 1e-6 of 0 or 1 gets a different (correct) log-likelihood and estimates. The test file's own reference code still writes the old clamp, which is a no-op on its interior data.

## Known Limitations

The bootstrap simulators in `src/confint_family.jl` keep Beta draws inside [1e-6, 1 − 1e-6]; that file is outside this lane's area.

## Next Command

```sh
julia --project=. -e 'using Pkg; Pkg.test()'
```

## Rose Verdict

Not reviewed by Rose. Draft pull request.
