# After Task: preserve MethodError on update of a non-replayable GllvmFit

## Goal

PR #1666 added `update(::GllvmFit)`. On a direct `fit_gaussian_gllvm` result
(`replay === nothing`) that method threw `ArgumentError`. The P1 behavioural
twin records that call as `MethodError`. Restore that class without changing
replay of `fit_gllvm(Y; family = Normal())`.

## Implemented

`update(::GllvmFit)` still refits when `fit.replay` is a bundle. When
`replay === nothing` it throws `MethodError(update, (fit,))`. The scorecard
refusal assertion expects that same class. The P1 file and its tolerances
are unchanged.

## Mathematical Contract

No likelihood or parameterisation change. A replay calls the same
`fit_gllvm` trait-intercept route as before.

## Files Changed

- `src/update_fit.jl` — refusal class
- `test/parity/test_scorecard_ext_update.jl` — expected class is `MethodError`
- `docs/dev-log/check-log.md`
- `AGENTS.md` — phase snapshot line

## Tests

Julia 1.10.10, `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`,
`JULIA_NUM_THREADS=1`.

- `test/test_c1_behaviour_p1.jl`: 47 passed, 0 failed, 0 errored, 2m22s
- `test/parity/test_scorecard_ext_update.jl`: 21 passed, 0 failed, 0 errored, 21.2s

Full `Pkg.test`, JET, and Aqua were not run.

## Rose Verdict

Rose verdict: PASS WITH NOTES — the P1 class matches the code and both
focused files pass; the full suite was not run, and a thrown `MethodError`
still lists `update(::GllvmFit)` as a candidate because the method exists
for replayable fits.
