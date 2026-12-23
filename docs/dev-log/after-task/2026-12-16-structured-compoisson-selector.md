## 1. Goal

Route named, two-source COM-Poisson rank selection through the checked Julia fitter and exercise the existing named fitting shortcut.

## 2. Implemented

The COM-Poisson branch in `select_lv` uses the existing named grid and blocked-fold driver for rank ordering, counts, score accumulation, ties, incomplete selections and refitting. The full-data result contains the fitted package object with an estimated shared exponent, two covariance blocks and the native boundary diagnostics. The existing named `fit_gllvm` method delegates to the selector.

## 3a. Decisions and Rejected Alternatives

The routed scope uses log-rate trait intercepts, one identity group source and one relatedness kernel, two named replicated projections, untied trait-specific variances, and candidate ranks zero or one. The route checks measured count support and shared group geometry before training and refuses information criteria, extra design controls, trials, fixed residual scale, non-log links and a replacement optimizer. COM-Poisson uses the checked default controls of 2e-6 and 110 Optim iterations. Other families retain their existing defaults. The single tested candidate used the four prespecified clade folds and the default package starts.

## 4. Files Touched

- `src/structured_rank_selection.jl`
- `src/structured_compoisson_rank.jl`
- `test/auto/test_structured_compoisson_rank.jl`
- `docs/dev-log/check-log.d/2026-12-16-structured-compoisson-selector.md`
- `docs/dev-log/after-task/2026-12-16-structured-compoisson-selector.md`

The ignored coevolution receipt is under `.unlazy/rank-selection/compoisson-boundary/julia/package-g69/`.

## 5. Checks Run

The focused test command ran on Julia 1.13.4 with one Julia and BLAS thread and passed 19 objective checks and 37 named-selector checks. On the preceding commit, the control failed at the absent COM-Poisson public route.

```sh
env JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 JULIA_LOAD_PATH='@:@stdlib' timeout 240 julia --startup-file=no --project=. -e 'using LinearAlgebra; BLAS.set_num_threads(1); include("test/auto/test_structured_compoisson_rank.jl")'
coevolution="$HOME/Dropbox/Github Local/coevolution"
output="$coevolution/.unlazy/rank-selection/compoisson-boundary/julia/package-g69"
env JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 JULIA_LOAD_PATH='@:@stdlib' timeout 720 julia --startup-file=no --project=. "$output/run_grid.jl" "$coevolution/scripts/rank-selection/fixture/compoisson-clades" "$output"
```

The real `select_lv` call completed in 361.84 seconds for one candidate and four folds plus a full refit. All four folds had 858 training and 286 held counts across 48 and 16 groups. Fold 1 reproduced the G68 held score exactly. The aggregate held loss was 1710.1318376485476 and the largest fitted held gap was 1.1746e-8 across the inverse-free R and compiled TMB references. The post-fit comparison retained four passing rows.

The run was based on `27b0aff5aa9b132edd9fe667ef1a43d797b17f5e` and logged both candidate source hashes. The routed source SHA-256 was `47e0be3ce58a89d3eda36af04b5e7f63d5984116afe01fe9b5cdd0473ec1f311`, and the internal helper SHA-256 was `875efe8ee70b04e410facfe6692e9528738e70b05e6afff5f3ebce8dbf2dba88`. No NLopt module loaded.

## 6. Tests of the Tests

The zero-iteration route control retained both failed fold denominators and withheld the winner. The shortcut returned `nothing` and emitted the same candidate, fold counts and failures through its selection diagnostic. That control used explicit masking of NaN placeholders, with an independently derived missingness mask in the selector call. The real selection verified the fit, tie and score contracts without running a second expensive grid.

## 7a. Issue Ledger

The final full-data refit retained ten refused native conditional-mode trials before convergence. All required fold scores and the full refit succeeded. The package optimizer and native count likelihood were reused from G66.

## 8. Consistency Audit

The full-data refit returned 1,144 measured cells, 13 nominal coordinates and exponent 1.3559382062882126. The log likelihood was -1689.2264737214523. The right-source trait 1 variance was exactly zero, with inward score -1.30461524, free gradient norm 4.22e-8 and smallest free-information eigenvalue 7.74134. Optim returned GradientNorm in 39 iterations.

The protected PRs affect ordinary model selection, its separate CV path and the native COM-Poisson family file. This patch leaves those paths and the open selector draft ref unchanged.

## 9. What Did Not Go Smoothly

The zero-iteration control intentionally produced failed folds. The real run's refit refused ten trial points, and the returned checked fit qualified.

## 10. Known Residuals

Only one public-entry rank configuration ran. Broader candidate competition, other default starts, and full package checks remain for later gates. The comparator used the frozen numerical reference grid and the G68 default-fit receipt.

## 11. Team Learning

Memory receipt: The prior G66–G68 source and runtime receipts, hub lease rules and current repo instructions bound this change to the exact private branch.

Golden Set: This checkpoint used the focused local package controls and one exact user-entry grid; it did not run the broader quality battery.

## 12. Cross-Product Coverage

The evidence covers one complete named blocked-CV candidate and its full-data refit, plus measured masks and shortcut failure handling. It does NOT cover all candidate rankings, public formula fitting, information-criterion estimates, publication, release or interval calibration.
