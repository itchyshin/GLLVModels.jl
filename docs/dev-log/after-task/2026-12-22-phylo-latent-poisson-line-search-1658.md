# Poisson phylo_latent fit: merge with main, line-search rounding fix and second default start (PR 1658)

## 1. Goal

Bring PR 1658 (`fit_phylo_latent_poisson_gllvm`) up to date with main, fix the one data set on which it stopped early, and pin that data set as a test. Refs #1658.

## 2. Implemented

- Merged PR head `5e4544ee5` into main `2567fb2e5`. The only conflict was in `docs/src/api.md`; both paragraphs are kept.
- `_plp_mode` now accepts a step when `q1 >= q0 - 1e-12 * (1 + abs(q0))`. At the mode a Newton step changes the log posterior by less than its rounding error. The strict test `q1 >= q0` could then refuse all 30 halvings, the marginal became `-Inf`, and the outer search stopped at a point that was not the optimum while reporting `converged = true`.
- One new testset holds the failing data set inline (30 species, 4 traits).
- After review: the default is now two starts, and the fit with the higher log-likelihood is returned. `Lambda = 0` is always a stationary point, so the single fixed start `(0.5, 0, 0, ...)` could end there, or at a lower optimum, with `converged = true`. The second start takes the loadings from an SVD of the centred log species means (`_plp_start_loadings`, internal). A fit given `start` still runs once.
- After review: one test for the second start (30 species, counts 0 to 4) and one for step halving (scorecard counts times 20).

New public names, both from the PR: `fit_phylo_latent_poisson_gllvm` and `PhyloLatentPoissonFit`.

## 3a. Decisions and Rejected Alternatives

- The allowance is the one already used in `src/spde_latent.jl`. The variant in `src/phylo_gamma_xlv.jl` (allow the loss only when the predicted gain is below a noise floor) is stricter but needs a second condition. It was not tried here.
- The stopping rule is unchanged: the search still ends only when the accepted step is below `newton_tol`.
- The five internal fitters with the same strict test were not changed (section 10).
- Two starts, not more: the reviewer found that two remove most of the misses, and each start adds a full fit. A difference under 1e-6 counts as a tie and keeps the fixed start, so fits that were already right do not move.

## 4. Files Touched

- `src/phylo_latent_poisson.jl`
- `test/auto/test_phylo_latent_poisson.jl`
- `docs/src/api.md` (merge conflict only)
- `news/phylo-latent-poisson-gllvm.md`
- `docs/dev-log/decisions/phylo-latent-poisson-v1.md`
- `docs/dev-log/check-log.md`
- This note

The merge also brings in the PR's own files: the source file, fixtures, export lines, news fragment and decision note.

## 5. Checks Run

All on Totoro. Counts and commands are in the check log entry of 2026-12-22.

| check | result |
|---|---|
| PR test file with the fix, Julia 1.13.1 and 1.10.14 | 43 of 43 on both |
| failing data set, logLik | R -189.688688707, Julia -189.688688707 (before the fix -189.797010948) |
| 12 simulated data sets, logLik and Sigma_phy against R | 132 of 132 within tolerance (before the fix 113) |
| scorecard data against R polished to its optimum | 15 of 15 |
| 3 observations per species, rank 1 and rank 2, against polished R | 21 of 21 and 21 of 21 |
| Aqua and JET (`test_quality.jl`) | 11 of 11 |
| after review: PR test file, Julia 1.13.1 and 1.10.14, with and without `--check-bounds=yes` | 48 of 48 in all four runs |
| after review: the 12 simulated sets, scorecard and repeated-observation fits | logLik, beta and Sigma_phy identical to those before the second start |
| after review: 160 new simulated sets against R's default fit | none more than 0.001 log-likelihood units low (8 with the fixed start alone, by up to 234) |
| documentation, repeated after review | full Documenter build on Julia 1.10.14 exit 0; reader-surface checks (source and rendered) exit 0 |

## 6. Tests of the Tests

The new testset was run on the merge without the fix. Four of its five checks fail on Julia 1.13.1 and on 1.10.14: the marginal is `-Inf` at 3 (1.13.1) and 6 (1.10.14) of 200 points around the optimum, and logLik, beta and Sigma_phy miss R. The fifth check, `fit.converged`, passes on the old code, which is the fault being pinned: the old fit claimed convergence.

After review, on Julia 1.13.1, each fault was put back in a scratch copy:

| fault | result |
|---|---|
| fixed start only | 3 checks fail (logLik -136.7017 against R's -135.6719); `converged` passes |
| the worse of the two fits kept | the same 3 checks fail |
| no step halving | 1 check fails (`-Inf` against -6261.5464) |
| strict line search | 4 checks fail |

## 7a. Issue Ledger

Refs #1658. No issue was opened or changed.

## 8. Consistency Audit

The line-search fix: on the scorecard data logLik moves by 3e-12, beta by at most 7e-7 and Sigma_phy by at most 2e-7. Of the 11 healthy simulated data sets, 05, 07 and 11 had also stopped slightly early (logLik low by at most 4.2e-8, 8 Sigma_phy entries just outside tolerance); they now agree with R. The largest move there is 1.5e-4 (data set 05). The other eight move by less than 1e-6, except data set 09, by at most 8.5e-5. The API page, news fragment and decision note agree with the code.

The review found statements that were not true, now corrected: the scorecard beta agrees with R 0.9.0 to 7e-6, not 4e-6; rank 2 on data of true rank 2 had been compared with R; the signs of the loading columns are arbitrary; the test tolerances leave at least one order of magnitude, not two; and the prior block of `H` is `Q (x) I_K` in the order the code uses, not `I_K (x) Q`. The decision note also promised a list of review items that it does not have.

## 9. What Did Not Go Smoothly

The first documentation build stopped because the scratch clone had a local path as its remote. Setting the remote address and building again resolved that.

## 10. Known Residuals

- The same strict test, with no exemption for small steps, is in five internal fitters: `phylo_poisson_xlv.jl`, `phylo_nb_xlv.jl`, `phylo_beta_xlv.jl`, `phylo_binomial_xlv.jl` and `phylo_ordinal_xlv.jl`. On one simulated data set per family the Beta marginal returned `-Inf` at 2 of 300 points near the generating values, and at none after the same change in a scratch copy. The other four showed no failure on their data set.
- `test_phylo_latent_twin.jl` has one failure on Julia 1.13.1 that is also on plain main.
- One simulated data set (10) has a second, lower optimum, 0.0026 log-likelihood units down, that some starts reach. The default fit finds the better one.
- The default can still return a lower optimum with `converged = true`. In the reviewer's 3600 simulated low-count sets, 6 fits ended more than 0.001 log-likelihood units low with two starts and 24 with one. With counts near 1e6, 4 of 40 fits still ended low.
- Two starts take about twice as long: 72 s against 36 s in total over the 160 sets above, and between 1.6 and 2.6 times by group.
- `README.md`, `ROADMAP.md` and the capability tables name only the Gaussian `phylo_latent` fit.
- The feature still has no covariates, standard errors or intervals.

## 11. Team Learning

A line search that compares two objective values needs an allowance for rounding, or an exemption for very small steps. `converged = true` from the outer optimiser does not show that the inner search worked, or that the optimum is the best one.

## 12. Cross-Product Coverage

Covered: Poisson with log link, rank 1 and 2, one and three observations per species, 30 and 40 species. This does NOT cover larger trees, rank above 2, the full package suite, or Julia 1.12.
