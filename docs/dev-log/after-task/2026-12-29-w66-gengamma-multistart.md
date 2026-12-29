# Wave 66 generalized-gamma restarts

## 1. Goal

Add restarts to the independent generalized-gamma fit. Check whether restarts recover likelihood and whether R and Julia agree on the fitted model. [#2173](https://github.com/itchyshin/GLLVModels.jl/issues/2173)

## 2. Implemented

`fit_gengamma_independent` accepts `n_init`. Each trait keeps the highest-likelihood converged start, or the best finite fit if every start fails the convergence check. The historical start runs first. A line-search assertion triggers a backtracking retry.

For shape `Q` near zero, the old density subtracted large terms and lost precision. The new evaluation uses the Stirling remainder for the gamma normalizer and gamma-ratio term, and evaluates `exp(w) - 1 - w` with a series near zero. Here `w = Q * (log(y) - location) / σ`. The resulting likelihood and its shape score are continuous through the lognormal limit.

## 3a. Decisions and Rejected Alternatives

The default is one start. Extra starts use the observed spread of each trait on the log scale and alternate shape signs. The negative starts satisfy `1 + σ*Q > 0.5`, away from the edge where the mean ceases to exist. The existing latent-loading restart helper generates loading matrices and this fitter estimates per-trait scale and shape.

## 4. Files Touched

- `src/families/gengamma.jl`
- `test/auto/test_w66_gengamma_multistart.jl`
- `docs/dev-log/check-log.d/2026-12-29-w66-gengamma-multistart.md`
- `docs/dev-log/after-task/2026-12-29-w66-gengamma-multistart.md`
- `/tmp/codex-w66/logs/prbody-GLLVModels.jl.md`

## 5. Checks Run

- Julia 1.13.5 on the Mac, one thread. The focused run passed 3,697 assertions across the new regressions, the frozen R fixture suite, and test-file assignment.
- `GLLVM_TEST_SHARD=214/479` selected four files, including both generalized-gamma files. The 852 assertions passed through both `Pkg.test()` and `julia --project=. test/runtests.jl`.
- `Pkg.test()` on shard `1/479` passed 39 assertions across the Aqua and JET shard and the README examples.
- Julia 1.10.14 on Totoro, one thread, with bounds checking. All 50 new assertions passed.
- Base R 4.6.2 used `dgamma` with the transformation Jacobian and optimized log-location, log-scale and shape from three starts. All three BFGS fits returned convergence code zero. The log-likelihood was 18.85417415660858, within 1e-14 of Julia. The checked-in independent-fit fixture agreed within 6.22e-11.
- With eight iterations per start, the heavy-tailed panel moved from −49.22619373 to −48.47700780 with three starts. Its convergence check still failed.

## 6. Tests of the Tests

On the starting source at `b4dcbe1`, 17 density or derivative assertions failed, and the fit test errored on the unsupported `n_init` keyword. Disabling restart selection in a scratch copy failed exactly the likelihood-gain check among the 50 new assertions.

## 7a. Issue Ledger

Issue #2173 stays open for the other families. The Wave 66 branch holds this family slice locally.

## 8. Consistency Audit

The worked example and API reference use the fitter's docstring. Existing Gamma and lognormal reductions, link invariance, frozen density grids, and adjacent delta, mixture and latent reference tests all passed. The frozen latent test helper uses the old cutoff constant and retains it for replay. Live gllvmTMB `becece83f` has a generalized-gamma constructor, and its multivariate fitter refuses that family. The four repository paths had zero overlaps with the Wave 66 exclusion list.

## 9. What Did Not Go Smoothly

The first run surfaced a HagerZhang assertion on a trial derivative. Backtracking recovered the R optimum on that panel with one start. The heavy-tailed panel gave a separate test where several starts still improved the result at a fixed iteration budget.

## 10. Known Residuals

These data give regression cases for convergence and likelihood recovery. The fitted numerical comparison uses base R because gllvmTMB has no generalized-gamma fitting route. Package validation covered two targeted shards.

Totoro finished the tests. Its SSH connection refused a new session for cleanup, so the disposable copy remains at `/tmp/codex-w66-gg.6cMEpVCI`.

## 11. Team Learning

Memory receipt: The twin numerics dossier and the lane file exclusions led to the independent fit and its frozen R data. The before-change run follows the regression practice in WHAT-WORKS.

Golden Set: Outside this single-family fitting task.

Keep an iteration-capped case alongside the R optimum. It checks candidate selection even when the line-search retry alone reaches the optimum on another panel.

## 12. Cross-Product Coverage

The restart control covers independent traits with the log, identity and inverse links. It does NOT cover formula, masked, latent, delta or mixture fitters. The scalar density checks cover signed shapes and the lognormal limit.

Rose verdict: PASS WITH NOTES. The family scope and R reference are recorded above.
