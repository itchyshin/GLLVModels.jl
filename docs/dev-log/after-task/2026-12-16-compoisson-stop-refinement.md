## 1. Goal

Allow the existing natural-coordinate refinement to assess the three observed near-stationary Optim stops. Keep the original raw status and all final scientific checks.

## 2. Implemented

The private fitter retains the raw stop code, flags, reported and replayed packed gradient norms, and separate strict and alternate entry flags. The new route admits only the observed `NoXChange`, `NoObjectiveChange`, and `Iterations` stops with matching clean state and positive completed iterations. It verifies a finite, replayable, nonworsened training loss and both residuals at or below twice the smaller of the caller's tolerance and the default 2e-6. The original strict gradient route and natural-coordinate qualification remain in place.

## 3a. Decisions and Rejected Alternatives

The packed bound is post-diagnostic and depends only on training. The alternate path reuses the existing natural refinement, free information, inward score, curvature, mode and normalization checks. Time, call and line-search failures veto fallback even if Optim reports an iteration code. Unrecognized result layouts retain strict behavior.

## 4. Files Touched

- `src/structured_compoisson_rank.jl`
- `test/auto/test_structured_compoisson_rank.jl`
- `docs/dev-log/check-log.d/2026-12-16-compoisson-stop-refinement.md`
- `docs/dev-log/after-task/2026-12-16-compoisson-stop-refinement.md`

Runtime logs, source hashes, raw and final results and the coordinate comparison are in the coevolution project's ignored `.unlazy/rank-selection/compoisson-boundary/julia/package-g77/` receipt.

## 5. Checks Run

The branch started at `6c9b2ef632a7ba9d65fefe91db28fd34975d3787`. Julia 1.13.4 and Optim 1.13.3 used one Julia and BLAS thread and no NLopt module. The tested implementation SHA-256 was `5dd5e0eaeb330531ef2a4bbba74231149646d1a023f4351b58c83f18ae820f97`.

```sh
env JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 JULIA_LOAD_PATH='@:@stdlib' timeout 240 julia --startup-file=no --project=. -e 'using LinearAlgebra; BLAS.set_num_threads(1); include("test/auto/test_structured_compoisson_rank.jl")'
coevolution="$HOME/Dropbox/Github Local/coevolution"
output="$coevolution/.unlazy/rank-selection/compoisson-boundary/julia/package-g77"
env JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JULIA_LOAD_PATH='@:@stdlib' timeout --kill-after=5s 475s julia --startup-file=no --project=. "$output/replay_training.jl" "$coevolution/scripts/rank-selection/fixture/compoisson-clades" "$output"
```

The focused suite passed 84 checks. The exact package training replay qualified all three folds in 201.42 seconds. The comparison found the same raw codes, iterations, packed norms and raw training objectives as G75 and exact agreement with G75's hypothetical polished training values. No held scores were computed.

A source-separate tightening requires exactly the 11 known Boolean stop fields on alternate admission. The extended focused suite passed 90 checks and 26 frozen Optim tuple controls passed. Reordering all known keys is accepted. Additional, missing or non-Boolean fields are refused. The frozen three tuples admitted by the initial package replay still pass that pure guard, with no second optimizer run. The first revision failed 15 of the frozen schema perturbation checks, demonstrating their discrimination.

## 6. Tests of the Tests

The previous source failed the 28 new guard controls because the eligibility helper was absent. The passed controls exercise all observed stop kinds, matching flags, time/call/line-search and other vetoes, zero iterations, partial or missing flags, loss replay, nonfinite residuals and the exact packed cap under tighter and looser requested tolerances. The existing zero-iteration shortcut still withholds the winner.

## 7a. Issue Ledger

The three raw Optim rows remain ineligible under the original gradient rule. All three qualified through one separate natural-coordinate refinement step. The new stage does not alter the archived G70 grid.

## 8. Consistency Audit

Each training replay used 858 measurements. The two rank-zero fits stayed interior. The rank-(1,1) fit had exact zeros for phy trait 1 and tip trait 3 and maximum feasible active score -9.24354e-4. The largest final free score was 1.962e-8, the smallest free-information eigenvalue across fits was 3.45484 and the largest normalization gap was 2.274e-12.

## 9. What Did Not Go Smoothly

The original raw gradient criterion failed on each targeted fold, as designed for this check. Backtracking's refused native trials remain in the diagnostics.

## 10. Known Residuals

This is a private training qualification. Complete-grid scoring and information-criterion behavior are separate checkpoints.

## 11. Team Learning

Memory receipt: The preflight, scoped file lease, exact source hash, and frozen G75 training-only diagnostics governed this change.

Golden Set: The original package controls and the three exact diagnostic folds were exercised. The complete grid will run only as a separate gate.

## 12. Cross-Product Coverage

This evidence covers a bounded training-only alternate refinement path for three observed Optim statuses and three prespecified cases. It does NOT cover a new complete package grid, new starts, held comparison, information-criterion admission or release.
