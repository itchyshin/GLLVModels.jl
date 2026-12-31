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

- Engine test: 279 of 279, with and without bounds checks.
- Score, AI, T and the observed curvature match a dense calculation that shares no code with the package.
- `bench/gaussian_reml_engine/compare.jl`, 500 designs from seed 15001. The plan asks for at least 99% without L-BFGS:
  2 used it, and both ended `:failed`. Every converged answer is a local maximum.
- The same run misses a rule that is not in the plan but was set for this bench: at most 15 of 500 may end below the likelihood that
  L-BFGS reaches. 17 did, and 14 ended above it. These are different local maxima.
- Time in that run, compilation included: 12.9 s for AI-REML and 50.7 s for L-BFGS.

Not finished when this was written:

- the deliberate faults, one at a time, with a run without a fault as the control (an earlier round had no valid control, so
  it is not counted);
- the neighbouring REML tests and a second set of 500 designs on the final source;
- the final engine source and tests on Totoro, Julia 1.10 and 1.13;
- the full suite on Totoro, both versions. It runs `3892a6a91b` merged with `main` at `e9435a713e`, before the
  last engine fixes.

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
