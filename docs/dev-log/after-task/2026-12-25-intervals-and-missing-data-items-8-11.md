# After task: intervals that cannot be trusted, and missing data as in gllvmTMB

Date: 2026-12-25. Items 8 and 11 of decision D-388. Refs #1228, #1260, #1369, #2006.

## Goal

Item 8: a standard error or bound that cannot be trusted becomes `NaN` or an error. Item 11: `missing` cells of `Y` are treated as gllvmTMB treats them after the fit too, in predictions, residuals, scores and intervals.

## What came in

Built on `a53f0356462f44efc11db8aa8b700f88f3ee5b82` (main, approved pull requests, batch L).

- Missing data: PRs 1854, 1855, 1860, 1863, 1869, 1910 and 2001, merged through the branch that holds their repairs.
- Intervals from a `Y` with `missing` cells for `TweedieFit`, `BetaBinomialFit`, `OrderedBetaFit`, `RowEffectFit`, `GllvmCovFit` and `OrdinalPerTraitCovFit`. These replace the error of PR 2053 for the six types; the general guard of 2053 stays for all others.
- Refusals and flags: PRs 1608 (with the exemption for a Student-t fit at its Gaussian limit), 1782 (first commit only), 1792, 1880, 1927, 1991 and 2023.

## New or different from the pull requests

- 1792: the test for a positive-definite Hessian is made on the free parameters. The full Hessian is indefinite by construction when a variance is pinned at zero, so the version in the pull request would have refused good fits.
- 1927: the Hessian is scaled to a unit diagonal before the test, and the limit is `n_par * eps()`. The limit in the pull request followed the units of `Y` and `X`.
- 1228: `confint_spde_latent` gives `NaN` standard errors and bounds for `Lambda` and `tau`; `tau` is held at its estimate for the other rows.
- Bootstrap refits of five fit types leave out the `missing` cells of `Y`. `RowEffectFit` has no bootstrap.
- `getLV` and what calls it: a Gaussian fit with one axis, made on complete data, stops when `Y` has a gap.
- A fit made with `mask` and then given the complete `Y` is refused for counts and categories. For a continuous response it warns only (see Limits).
- 1910: a site with no observed cell is refused only by the fixed row-effect fitter, where each site has its own effect. Other fitters keep the site.

## Evidence

Totoro, Linux x86_64, Julia 1.13.1 and 1.10.12, `--check-bounds=yes`, one process per file, `OPENBLAS_NUM_THREADS=1`, `JULIA_NUM_THREADS=1`. Commands and counts are in `docs/dev-log/check-log.md`.

- SPDE intervals: on the base, four simulated data sets of one design gave a standard error of 0.41, `NaN`, 511 and 0.34 for `tau`. In the one data set run on both, the `beta` and `kappa` standard errors agree with the new ones within 3e-6 relative.
- 1927: 36 fits with one trait (8, 40 and 400 sites): `pd_hessian` was `true` in 3 on Julia 1.13 and in 0 on 1.10, and no call threw. Healthy fits in 15 unit combinations: none of 240 (1.13) and 241 (1.10) converged fits lost its standard errors.
- Comparison of `Y` with the fit, 20 data sets each of Tweedie, ordered beta, and Beta and Gamma covariate fits (5 traits, 100 sites, Julia 1.13): the limit accepted 7 of 80 `Y` rounded to 3 significant digits, 2 of 80 at 2 decimals and 78 of 80 at 6 digits. It accepted none of 80 masked fits given the complete `Y`.

## After the independent review

- The refusal of an explicit `mask` advises a `Y` with `missing` cells only for the six fit types that can read one. The 16 types without that route have their former message back.
- `predict`, `fitted` and `residuals` of an NB2 grouped fit with covariates accept counts stored as whole floating-point numbers, as the news said.
- The news for PR 1608 names six more Wald functions that do not check convergence: `confint_spde_latent`, `confint_speciescov`, `confint_fourthcorner`, `confint_rrr`, `confint_constrained` and `flag_unreliable_loadings`. Adding the check to them is not part of PR 1608.

## Limits

- A continuous-response fit made with `mask` and given the complete `Y` still returns intervals that are wrong, with a warning. A strict refusal would also stop most rounded data, the reason PRs 1877 and 1919 are on hold.
- A continuous `Y` that has `missing` cells and was also rounded after the fit is refused.
- A fit at the right maximum that is not reported as converged loses its Wald intervals (PR 1608). One test has such a case: a covariate fit with `X` near 1e4 on Julia 1.10, reported as converged on 1.13. Rescaling `X` avoids it.
- `fit_zi_gllvm` reports a fit as not converged when it stops at its limit for a usable Laplace value, so such a fit has no Wald interval now. On simulated data the fit was not reported as converged in 8 of 10 binomial, 5 of 10 Poisson and 8 of 10 NB2 sets with 3 traits and 60 sites, and in 0, 3 and 1 of 10 with 6 traits and 150 sites (same on both Julia versions).
- An explicit `mask` keyword is still refused for the six fit types.
- In a few one-trait fits rounding hides the singular Hessian, and a large standard error remains (3 of 36 above).
- PRs 1877 and 1919 are held and not included. PR 1318, the other answer to #1260, is not included. The later commits of PR 1782 are not included. PR 1998 is on main in another form.
- R was not run.

## Tests

New: 18 files under `test/auto/`. Changed: `test/test_*` files whose expectation this change replaces; no tolerance was widened. 449 test files were run on each Julia version, 61 of them at the last code commit and 388 at an earlier one; the check log says what changed between the two. Every file passes on both, apart from three that behave the same on the base commit; the check log names them. Four older or new tests failed on the way because of this change and were repaired; the check log says why for each. The docs build and `test_quality.jl` (Aqua, JET) pass. The full suite as one job was not run.

## Next

The `mask` keyword for the six interval types was ruled for later. #1228, #1260 and #1369 can be closed once this is on main.
