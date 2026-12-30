# After task: general Gaussian REML value, gradient and checks (#2172)

Date: 2026-12-30. Branch `claude/gaussian-reml-general`, on top of the PR 1 branch at `3b7b3297be` (draft PR 2341). PR 2 of
the plan in `docs/dev-log/plans/2026-12-30-aireml-general.md`. 

**Unfinished. Work paused on 30 December 2026.** Sections 2 to 6 describe the state before the review. The source and test were
changed after that. Start from `docs/dev-log/handover/2026-12-30-aireml-general-paused.md`.

## 1. Goal

Give the later AI-REML engine one dense-checked value, gradient and reference fit, and a test that says which variances REML
cannot estimate. All of it is internal. Nothing is exported and no fitter changes, so there is no news entry.

## 2. What changed

- `src/gaussian_reml_general.jl` (new): `_REMLTerm`, `_REMLModel`, `_reml_npar`, `_reml_value`, `_reml_value_grad!`,
  `_reml_lbfgs`, `_reml_lost` and `_reml_check`. `_reml_value_grad!` can also return the full derivative for each term's
  covariance, which PR 3 needs.
- `src/GLLVModels.jl`: one include line.
- `test/auto/test_gaussian_reml_general.jl` (new). Its dense side does not load the package.
- `bench/gaussian_reml_general/time_value.jl` (new).

One agent wrote the source and another wrote the test without reading the source. A third joined them.

## 3. Faults found when joining

The first test found one fault: a non-square relatedness matrix gave `DimensionMismatch`, not `ArgumentError`. It was fixed,
and the joined files passed 421 of 421. Further dense checks then found two faults that the test did not reach.

- **Wrong gradient for the residual SDs on the sparse path.** A sparse sum dropped entries that cancelled to exactly zero.
  The selected inverse then missed them. In a balanced ±1 design with two residual SDs, the two entries were off by about 0.08.
  The value and the other entries were right. The sum is now one sparse product, which keeps those entries.
- **A term left out of the lost report.** With two one-level groupings, only the first was called absorbed. Every absorbed
  parameter is now reported.

The test now covers both, the full derivative for each term's covariance, and the three reasons for a loss. Its gradient
limit was tightened from 1e-6 to 1e-8. On the earlier source it gave 443 passes and 2 failures (run before the tightening).

## 4. Checks

All on one Mac, Julia 1.13.5, one thread.

- New test: 445 of 445, with bounds checking, in about 3 minutes on a busy machine.
- On its 200 random designs the largest relative error against the dense calculation was 1e-14 (value) and 1e-13 (gradient).
- `test_aireml_2172.jl` 258 of 258, `test_reml.jl` 23 and 17, `test_reml_default_search.jl` 12 of 12.
- Lost report against a dense classification on 3,000 random designs (1,282 with a loss): the same parameters flagged, and
  the same ones called absorbed or not identified by ML. The labels "confounded" were not checked one by one.
- The same comparison differed on one accepted design, a covariate of size 1e4. The scratch check does not rescale, and the
  test's own dense check agrees with the source that nothing is lost.
- No false alarm on six ordinary designs with 56 to 449 parameters.

Four deliberate faults, one at a time. Each made the new test fail, and the source was restored and compared afterwards.

| Fault | Failing checks |
|:--|--:|
| `logdet(X'V⁻¹X)` dropped | 71 |
| one term's gradient scaled by 0.95 | 3 |
| relatedness ignored in one gradient step | 10 |
| lost-variance test without the projection off X (P = V⁻¹) | 59 |

These counts are from before the 1e-8 tightening. With relatedness ignored, the run took 18 minutes, nearly all of it in two
groups of L-BFGS checks.

## 5. Time

Seconds are the least of 7 calls, K = 2, from `time_value.jl` on a busy machine.

| Design | N | Value | Value and gradient |
|:--|--:|--:|--:|
| site loadings, 5 x 60 | 300 | 0.07 ms | 0.14 ms |
| site loadings, 10 x 120 | 1200 | 0.27 ms | 0.65 ms |
| dense relatedness, 60 levels | 300 | 0.42 ms | 2.1 ms |
| dense relatedness, 120 levels | 1200 | 4.1 ms | 28 ms |
| crossed, 30 and 20 levels | 1200 | 0.39 ms | 1.3 ms |
| p = 20, n = 200, per-trait residual | 4000 | 0.83 ms | 2.1 ms |
| p = 10, n = 10,000 | 100,000 | 19 ms | 41 ms |

The lost check took 0.46 s at N = 100,000 with 20 parameters, and 3.2 s at N = 4000 with 298.

## 6. Choices that differ from the plan's wording

- The lost check does not build the information matrix. It applies `Q dV Q` (Q removes X) to random vectors, which has the
  same null space. With fewer vectors than parameters (at most 32) it could in theory report a loss that is not there.
- `_reml_value` returns `Inf` when a residual variance is below 1e-10 of that cell's random-effect variance.
- The notes on internal functions are comments, not docstrings.

## 7. Limits

- The full test suite, the docs build, Aqua, JET and Julia 1.10 were not run.
- No independent maths review yet. The plan asks for one.
- Against the dense value, the test reaches the sparse path in three built designs and in 2 of the 200 random ones. Large sparse
  fits were timed, not compared with a dense value.
- The L-BFGS reference finds a local optimum and has one start. A fit with a variance near zero can end `converged = false`.
- Lost-check messages that involve several residual groups read awkwardly ("with residual group 1 with residual group 2").
- `src/grouped_nongaussian_fit.jl` also uses the selected inverse. Whether it can lose entries in the same way was not checked.
