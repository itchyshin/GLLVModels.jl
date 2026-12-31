# After task: internal AI-REML search for the general Gaussian model (#2172)

Date: 2026-12-30. Branch `claude/gaussian-aireml-engine`, from `main` at `ce198e7c0a`. PR 3 of the plan in
`docs/dev-log/plans/2026-12-30-aireml-general.md`.

## 1. Goal

One AI-REML search that the later model PRs (4 to 8) can call. It is internal: nothing is exported, no fitting function uses
it yet, and no public behaviour changes, so there is no news entry. It is for exactly Gaussian models only.

## 2. What changed

- `src/gaussian_reml_engine.jl` (new): the average information (AI), the correction T, the search, the check at the end, and
  standard errors.
- `src/gaussian_reml_general.jl`: the gradient code is split so that the engine can reuse one evaluation.
- `src/GLLVModels.jl`: one include line.
- `test/gaussian_reml_dense.jl` (new): the dense reference, moved out of the PR 2 test so that both tests share it.
- `test/auto/test_gaussian_reml_engine.jl` and `bench/gaussian_reml_engine/compare.jl` (new).

No code was copied from another package.

## 3. How it works

- Each step solves with AI + T. After 20 steps it uses the exact curvature. If the search stops short, L-BFGS takes over, and
  `fallback_used` says so.
- A result is `:interior`, `:edge` (a variance or residual SD is zero), `:no_maximum` or `:failed`. The end check tests
  zero variances, zero residuals and saddles before it accepts an answer.
- After an `:edge` result the search runs once more from a second start and keeps the better answer.

## 4. Reviews and what was fixed

Two independent reviews (mathematics; code and tests) and a second mathematics review of the fixes. The formulas were right.
The faults were in the end check, and these are fixed:

- A needed variance could be set to zero when traits differ in scale by about 1000 or more.
- A small but real residual SD could be reported as zero.
- A zero or dependent row of the loadings could hide a saddle.
- Standard errors of a variance far smaller than another in the same trait were up to 27% too small, and some of those fits
  were labelled `:no_maximum`.
- Covariances with a zero-variance trait had standard errors that depended on trait order. They are now `NaN`.

## 5. Checks

On one Mac, Julia 1.13.5, one thread, unless a line says otherwise.

- Engine test: 285 of 285. The same on Totoro with Julia 1.10 and 1.13, on the final source.
- Score, AI, T and the observed curvature match a dense calculation that shares no code with the package.
- `bench/gaussian_reml_engine/compare.jl`, two runs of 500 designs on the final source. The plan asks for at least 99% without
  L-BFGS. Every converged answer is a local maximum.

| First seed | Used L-BFGS | Below L-BFGS | Above L-BFGS | Seconds, AI-REML | Seconds, L-BFGS |
|:--|--:|--:|--:|--:|--:|
| 15001 | 2 | 17 | 14 | 12.9 | 50.7 |
| 17001 | 2 | 18 | 12 | 14.3 | 28.3 |

- Both runs miss a rule that is not in the plan but was set for this bench: at most 15 of 500 may end below the likelihood that
  L-BFGS reaches. These are different local maxima. The times include compilation.
- 28 deliberate faults, one at a time, with a run without a fault as the control (it passes). 27 make the test fail, a wrong T
  included. Two of the 27 were missed at first, so two tests were added (data in units of 1e-10, and traits up to 1000 times apart).
  The one still missed is the rule for which loadings a zero row may use. Without it, 720 fits did not change, because
  the slope check for dependent rows covers the same case.
- Neighbouring REML tests with bounds checks on: `test_gaussian_reml_general.jl` 691 (also on Totoro, both versions),
  `test_aireml_2172.jl` 258, `test_reml.jl` 40, `test_reml_default_search.jl` 12, `test_reml_grad_2172.jl` 74,
  `test_reml_small_residual_2172.jl` 98 and `test_w64_reml_contrasts.jl` 28. All pass.
- Merged with `main` at `06fe8e455e` (Mac): the engine test (285) and `test_gaussian_reml_general.jl` (691) pass.
- Full suite on Totoro: no failure from this branch. It ran commit `3892a6a91b` merged with `main` at `e9435a713e`, in eight parts on
  each Julia version, so it holds the engine and its test before their last fixes. The final versions were rerun alone (above). Failures:
  - Both versions: `test_news_fragments.jl:14`. `news/aireml-contrast-closed-form-2172.md` has no final newline on `main`. The fix is
    commit `d648f8a175` on `claude/bug-batch-gl-20261230`.
  - Julia 1.13 only: `test_spdekappa_1215.jl` lines 45, 47, 50 and 51, and `test_bridge_gaussian_offset.jl:73`. These fail on
    `main` too.

## 6. Limits

- A result is a local maximum. It need not be the highest one.
- `:no_maximum` can also mean that the residual SD is too small to compute (about 1e-5 of the largest effect or less).
- Exactly proportional traits with three factors can end `:failed` at the same likelihood as L-BFGS (7 of 179 designs).
- A constant trait with its own residual ends `:failed`, not `:no_maximum`.
- The exact curvature is slow with many parameters: 5.0 s for 144, and 67 s in a reviewer's fit with 350, where L-BFGS took
  45 s and had not converged.

## 7. Not done

- No model is wired to the engine. That is PR 4 onwards.
- Aqua and JET were not run on their own. No Rose audit.
