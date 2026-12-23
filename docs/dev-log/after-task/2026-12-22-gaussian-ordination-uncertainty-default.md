# After task: Gaussian ordination_uncertainty, parameter uncertainty by default

Date: 2026-12-22. Refs #2061, refs #1649.

## What changed

- PR 2061 (head `a3ee747f5`) adds `ordination_uncertainty(fit::GllvmFit, y)`. It is merged here into main `2567fb2e5`.
- The default is now `parm_uncertainty = true`. gllvmTMB's `ordination_uncertainty` always includes uncertainty in the fitted parameters, so the old default `false` gave standard errors smaller than R's.
- `parm_uncertainty = false` stays available. The docstring and `docs/src/working-with-a-fit.md` say that it does not match R.
- `has_diag` fits (commit `8f42e68bd`, picked as `2d2487497`): the information is taken in the identified parameters (mean coefficients, log total residual variance, loadings). Before that, the Hessian of the full parameter vector was singular and every standard error was NaN.
- No new exported name. The only new public surface is the PR's method `ordination_uncertainty(::GllvmFit, y; X, rotate, level, parm_uncertainty, n_boot)`.

## Evidence

All runs on Totoro, one Julia thread and one BLAS thread per process. Julia 1.13.1 and 1.10.12, R 4.6.1, gllvmTMB 0.9.3. Code under test: `af90b8b79`. The runs used `a308fa21b`, `699908cb7` and `15dd47528`, which have the same file trees as `af90b8b79`, `2d2487497` and `d0114476d`; only the commit messages were reworded afterwards.

R against Julia, 16 Gaussian fits, 8 of them with `has_diag`: the 4 scorecard fits (seeds 101, 102, 103), 6 fits on three new seeds (2061001, 2061002, 2061003), and 6 fits on fixed matrices built without random numbers. The tolerance is the scorecard's, `1e-6 + 1e-4 * max(|R|, |Julia|)`, and 1e-6 relative for logLik. It was not changed.

- Default call, R with its default optimiser: logLik 16 of 16, standard errors 1782 of 1782, covariances 2542 of 2542 inside the tolerance. Scores: 1760 of 1782. The 22 misses are in the three K = 2 fits (3 of 400, 7 of 180, 12 of 180), by at most 5.7e-5.
- Default call, R with a tight optimiser (`rel.tol = 1e-14`): everything inside the tolerance, including all 1782 scores. The score misses above come from R stopping early. In 4 of the 16 tight R fits `nlminb` returned a non-zero code; their logLik agrees with Julia to 6e-11 or better.
- `parm_uncertainty = false`: all 1782 standard errors are outside the tolerance, always too small. The shortfall is at most 9.5% on the scorecard data (150 or 200 sites) and reaches 36% on the new seeds (60 sites) and 34% on the fixed 30-site matrix. It grows as the number of sites falls.
- The default call equals the explicit `parm_uncertainty = true` call bit for bit in all 16 fits.
- On the 4 scorecard fits, `parm_uncertainty = false` gives the same scores, standard errors and covariances, bit for bit, as the PR head did by default. The fits themselves are unchanged (same logLik).

Tests:

- `test/test_ordination_uncertainty.jl`: 1784 of 1784 on Julia 1.13.1 and on Julia 1.10.12.
- The same test file on the old code: 66 failures and 52 errors on the PR head merged into main (`d0114476d`), 12 failures with the `has_diag` fix but the old default (`2d2487497`).
- Neighbours on Julia 1.13.1, all pass: `test_ordination_uncertainty_seed_1484` 9, `test_cov_1125y13_ordination_uncertainty` 10, `test_temporal_helper_marker_name_1286` 48, `auto/test_news_fragments` 147, `test_temporal_helpers` 137, `test_extract_latent_scores` 79, `test_se_machinery` 1096.
- `test_quality.jl` with Aqua 0.8.16 and JET 0.13.7 installed: 11 of 11.
- Reader-surface source check: `LANDING_CONTRACT_PASS`, `READER_SURFACE_PASS source_files=25`.
- Documenter build on Julia 1.13.1 with `docs/make.jl --local`: exit 0, and the rendered reader check passed on 39 pages. A first run without `--local` stopped before building, because the scratch clone's git origin is a local path.

The new testset pins the default standard errors to the values gllvmTMB returns for a fixed 5 by 40 matrix, with and without `has_diag`.

## After independent review

Code commit `9e1ba228a`. The estimates and the default are unchanged.

- The warning for an information matrix that is not positive definite had `maxlog = 1`, so only the first such fit in a session warned. It now warns every time.
- Text corrected in the docstring, a code comment, the news fragment and `docs/src/working-with-a-fit.md`: a `has_diag` fit can return `NaN`; a fit made with a finite `loading_ridge` does not match gllvmTMB, because the fit does not record the ridge; `latent_score_sd` reports the square roots of the diagonal; `confint` uses the same Hessian only without `has_diag`.
- Two new testsets: gllvmTMB 0.9.3 standard errors and cross-axis covariances for a fixed 6 by 40 matrix with K = 2, and the NaN path with its warning on two calls in a row.
- `test/test_ordination_uncertainty.jl` now has 1963 checks. All pass on Julia 1.13.1 and 1.10.12, each with and without `--check-bounds=yes`. The seven neighbour files above pass again on 1.13.1 with the same counts, `test_docstring_ref_linebreaks` passes 2, and the reader-surface source check passes.
- Each new check fails when its fault is put back: site and axis order swapped (2 failures), cross-axis part dropped (1), parameter term halved for K = 2 (2), NaN replaced by the fixed-parameter covariance (4), `maxlog = 1` restored (1).
- The reviewer compared 24 more fits with R (K = 1 to 3, 18 with `has_diag`). In the 19 where Julia converged, all 1960 standard errors were inside the tolerance. The other five are `has_diag` fits with K = 2 where Julia did not converge: two gave `NaN`, and three gave finite standard errors that differ from R by up to 0.013. That comes from the fitter on main and is not changed here.

## Changed results

- Main has no Gaussian `GllvmFit` method, so no result on main changes.
- Against the PR head: the default call on a healthy fit now returns larger `se` and `cov` (they include parameter uncertainty) and `parm_uncertainty = true` in the result. `scores` are the same. A `has_diag` fit with `parm_uncertainty = true` returns finite values where the PR head returned NaN, provided the information in the identified parameters is positive definite.
- The bootstrap method for the non-Gaussian fits is not touched.

## Limits

- The full test suite was not run. Only the files above were.
- Julia 1.12 and the scorecard's pinned gllvmTMB 0.9.0 were not run.
- No coverage study. The comparison shows agreement with R, not that either interval is calibrated.
- In the 16 fits above, `has_diag` was compared with R for K = 1 (seven fits) and K = 2 (one fit). The review added more (see above).
- A `has_diag` fit that did not converge can return finite standard errors that differ from R without a message from this method. Check `fit.converged`.
- The positive-definite check is a Cholesky factorization. A `has_diag` fit with more free parameters than the covariance identifies (four traits, K = 2) can pass it by rounding: 5 of 9 converged fits in the second review returned standard errors of 942 to 3736 without a warning. gllvmTMB also returned finite values without a warning on 4 of 6 such data sets. The docstring, the docs page and the news say so.
- Standard errors for a fit with a finite `loading_ridge` do not match gllvmTMB. The reviewer found them up to 2.9% too large at ridge 0.5.
- The default costs about as much as `confint`. The reviewer timed 2.5 s for 30 traits and 300 sites, and 32 s for 60 traits and 400 sites (0.08 s with `parm_uncertainty = false`).
- The Documenter build was not repeated after the review edits.
- `level` is the tier (`:unit`) for this method and the confidence level for the bootstrap method. The return has no `lower` and `upper`. Both come from the PR and match R's return shape; they are not changed here.
- The scorecard row `ext_ordination_uncertainty` still runs the Julia side on a Poisson fit. It was not edited.
- `tools/fold_news.py` stops on main because `CHANGELOG.md` has no `## Unreleased` heading. Not changed here.
- The Phase state snapshot in `AGENTS.md` was not updated.
