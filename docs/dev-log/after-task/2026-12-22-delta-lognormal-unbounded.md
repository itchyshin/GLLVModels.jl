# Delta-lognormal: data for which the likelihood has no finite maximum

## 1. Goal

Say for which data the delta-lognormal likelihood has no finite maximum, for `predictor = :separate` and `:shared`, and make `fit_delta_lognormal_gllvm` report such a fit as not converged with a warning that names the species. Fits on data with a finite maximum must not change.

## 2. Implemented

- The conditions and their proofs are in `docs/dev-log/decisions/2026-12-22-delta-lognormal-unbounded-likelihood.md`. They are exact for `K = 0` and sufficient for `K >= 1`. A separate condition guarantees a finite supremum.
- `src/families/twopart.jl` has three new private helpers. `_dln_equal_positive_species` finds the species whose positive values are all equal on the scale the model sees (`log y - offset`; one positive value counts). `_dln_path_slope` reads the slope of the objective along the path on which such a species' sdlog shrinks. `_dln_unbounded` decides and warns.
- `fit_delta_lognormal_gllvm` calls the check once after the search and returns `converged = false` when it reports. Estimates, `loglik` and the iteration count are returned as before.
- With one sdlog per species the check looks for a species with equal positive values. With one common sdlog it reports only when every species with positive values is like that.
- Under `:separate` every such fit is reported, because no parameter point is a maximum there. Under `:shared` a proper local maximum can exist beside the rising path, so the fit is reported only if the objective still rises along the path at the estimate (by at least half a unit per positive value), or if that sdlog is below 1.5e-154, where the slope can no longer be read.

- `confint(fit, Y; method = :bootstrap)` prints one warning per call and not one per draw. The refits hand the species back through the private keyword `_unbounded_species`, and `_warn_bootstrap_no_maximum` says how many draws were kept, how many were left out for this reason, how many failed otherwise, and which species caused it.

## 3a. Decisions and Rejected Alternatives

- Only the one-species condition is tested. The pair and group conditions hold for most sparse tables (in the simulations, all 24 tables at 15% occupancy with `K >= 1` and no planted defect), and a proper local maximum can exist beside them, so a rule on the data alone would mark nearly every sparse fit.
- Equality is up to rounding: `log y - offset` may spread by at most 1e-13. Exact equality, the first choice, missed equal rates under an effort offset (found in review). Values 1e-12 apart are not equal; they give a finite maximum.
- Under `:shared` the slope is read along the whole path (`beta - c`, the loadings row and the sdlog scaled together). The slope in the log sdlog alone was rejected: for `K = 0` it is zero wherever the sdlog is at its best value for the current predictor, on the rising path as well.
- The numbers are kept and `converged` is set to false with one plain warning. This is the convention of draft PRs 1864, 2014 and 2015. Refusing the fit (as PR 1267 does for Gamma and Beta) and adding a keyword or a field were rejected as larger changes.
- The check runs before the estimates are unpacked. The objective closure in the fitter assigns to the same local names as the estimates, so a call made afterwards changes the returned sdlog. The first version had this fault; the test now pins `loglik` against the objective at the returned estimates.
- Ordered beta, lognormal and delta-Gamma have the same defect and are not changed here.

## 4. Files Touched

- `src/families/twopart.jl`, `src/confint_family.jl` (the bootstrap warning and one paragraph of the `confint` docstring)
- `test/auto/test_delta_lognormal_unbounded_1222.jl` (new, found automatically)
- `docs/dev-log/decisions/2026-12-22-delta-lognormal-unbounded-likelihood.md` (new)
- `news/delta-lognormal-unbounded-1222.md` (new)
- `docs/dev-log/check-log.d/2026-12-22-delta-lognormal-unbounded.md` (new), this report

## 5. Checks Run

The counts are in `docs/dev-log/check-log.d/2026-12-22-delta-lognormal-unbounded.md`. On Totoro with Julia 1.13.1 the new file passes 109 of 109 with and without `--check-bounds=yes`; 25 related files give the same 5124 assertions as the base; `test_quality.jl` passes 11 of 11; 3360 simulated fits keep their numbers bit for bit, and `converged` changes from true to false in 231 of them and from false to true in none. On Julia 1.10.12 the new file passes 109 of 109.

## 6. Tests of the Tests

The first version of the new file gave 38 passed, 16 failed and 2 errors on the base. Its five assertions for a search that ran the sdlog out of the number range failed before that rule was added (80 passed, 5 failed). Ten faults were then planted in the new code, one at a time, on the final source. The file had 85 assertions at first and has 109 now:

| fault | failures of 85 (earlier file) | failures of 109 |
| --- | --- | --- |
| the check never reports | 26 | 32 |
| `:shared` slope always read as rising | 9 | 26 |
| `:shared` slope never read as rising | 13 | 26 |
| offset ignored | 5 | 5 |
| one positive value not counted | 10 | 12 |
| one common sdlog treated like one per species | 4 | 5 |
| cut moved from half to 0.2 of the count | 0 | 4 |
| cut moved from half to 0.8 of the count | 0 | 4 |
| values compared with a tolerance of 1e-8 | 0 | 1 |
| every species listed in the warning | 0 | 1 |

The earlier 85 assertions did not pin the cut, exact equality or the length of the species list: with each of the last four faults in place they still passed 85 of 85. `2a675f715` adds 24 assertions for these, for a slope that cannot be read, and for the slope helper with three species and one latent variable.

A version with the check placed after the estimates are unpacked gave 59 passed, 2 failed and 1 error of 62 at that stage.

## 7a. Issue Ledger

Refs #1243 and #1319. No issue or pull request was opened, changed or commented on.

## 8. Rose Audit

- "No fit with a finite maximum is touched" holds by construction: the data condition proves an infinite supremum. Measured: 0 reports among 972 simulated fits on data with a provably finite maximum and 0 among 1266 fits on data where the conditions decide nothing.
- "The numbers do not change" is measured: 3360 of 3360 simulated fits are bit-identical in `loglik`, estimates and iteration count, and 72 fits with the check switched on and off in one process return identical numbers.
- The report is not complete. Of 394 base fits that said converged while the log-likelihood was still rising, the branch reports 205. The other 189 run away through two or more species at once or through the one common sdlog.
- Under `:separate` any table with a species that has one positive value now returns `converged = false` with the default settings. That changes downstream behaviour: `aic`, `bic` and `loglikelihood` print their existing not-converged warning, and bootstrap refits of such replicates are rejected (one warning per `confint` call gives the number kept). `select_lv` chooses among converged fits only, so it now stops with an error on such a table, and `sanity_multi` no longer passes.
- The conditions for `K >= 1` are sufficient, not necessary. No simulated fit contradicted them, which is evidence and not a proof.

Rose verdict: PASS WITH NOTES. The full suite and the Documenter build were run on 23 December on top of the queued batches; the pull request gives the results. The review compared 16 `:shared` fits with gllvmTMB 0.9.3; the default `:separate` predictor has no counterpart there.

## 9. What Did Not Go Smoothly

- The first version read the objective after the estimates were unpacked and returned an sdlog that was off by a factor exp(-0.001). A test caught it.
- One simulated `:shared` fit had run its sdlog to 1.5e-323 and was not reported by the second version, because a step of 0.001 in the logarithm does not change such a number. The end-of-range rule was added for it.
- The first test file still passed with four planted faults in place (the cut moved either way, equality with a tolerance, the species list not cut at ten). 24 assertions were added for them.
- The overlap with draft PR 1892 was seen late, after the check was built and measured. That draft is written for responses in large units, and its rule was not emulated on the census until the end.
- A first bootstrap comparison (200 serial draws, four cases) overran its estimate and was stopped after two cases; a smaller one replaced it. The last census took 53 minutes against an estimate of 45.

## 10. Known Residuals

- Run-away fits through pairs, larger groups and the one common sdlog are still reported as they were (189 of 394 in the simulations). A rule on the summed slope of all sdlogs below 1e-2 would have seen 366 of the 394 with no report on data with a provably finite maximum. It is not built.
- Draft PR 1892 already holds a rule that would cover them. It reports a converged fit whose gradient residual is above 1e-3 of the objective. Emulated on the same census from the gradient at the returned point, it reports 379 of the 394, all 189 among them, and none of the 965 converged fits on data with a provably finite maximum. Together with this check it reports 394 of 394. Over that rule this check adds 25 fits, all with an sdlog at the end of the number range, where a gradient reads as zero, and a warning that names the cause. On 95 chosen fits run again, the emulation gives the same verdict as the optimiser's own residual in 95. The code of PR 1892 was not run on this base. If both land, this check's verdict should come before the stall verdict, so that a fit explained here does not also get the stall warning, whose advice (rescale the responses) does not apply.
- Draft PR 2014 adds a different check to the same fitter. On its head `9be3c23ee` that check changes the returned sdlog by a factor exp(-1e-4) in 23 of 72 fits, for the closure reason above, and its 1e-6 floor reports 40 fits that sit at a stationary point. The two changes also edit the same last lines of the fitter.
- Bootstrap intervals for the sdlogs stay very wide on data with a rare species, with or without this change, because other replicates run away through pairs.
- `src/structured_delta_rank.jl` has its own objective and was not examined.
- Ordered beta with interior values equal within each species, lognormal with a constant species and `K >= p - 1`, and delta-Gamma with an equal-valued species still return arbitrary stopping points; the lognormal and delta-Gamma fits say `converged = true`.

## 11. Team Learning

A closure that assigns to names of the enclosing function shares those variables, so calling the objective after a fit can change what the function returns. A slope in one scale parameter can read zero on a path along which the likelihood rises without limit; the slope has to be taken along the path. In sparse tables an infinite supremum is the usual case, so a data condition alone cannot decide whether a returned point is usable.

## 12. Cross-Product Coverage

Covered: both predictors, both dispersion modes, `K` from 0 to 3, 3 to 12 species, 30 to 150 sites, occupancy 0.12 to 0.97, response scales 1e-8 to 1e6, five offset shapes (scalar, one per species, p by 1, 1 by n, p by n), the `fit_gllvm` route, Julia 1.13.1 and (new file and three delta files) 1.10.12. This does NOT cover the full package suite, real data, gllvmTMB on the same data, masks (the fitter refuses them), `structured_delta_rank.jl`, tables above 12 species, or Julia 1.12.
