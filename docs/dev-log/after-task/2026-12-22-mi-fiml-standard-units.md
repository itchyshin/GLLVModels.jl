# After task: `fit_gaussian_mi_fiml` fits in standard units

Date: 2026-12-22. Refs #1970, #2070 and #1649.

## Goal

Make the fit of `fit_gaussian_mi_fiml` independent of the units and origin of `y`, `x` and `Z`. On the base (`a16996a22`, main `b88dd16ff` plus the open batches H, I and J) the optimiser ran on the data as given. The review of PR 2070 refitted four data sets with `x` times 1e-6, times 1e5 and as `50 + 0.01 x`: 9 of the 12 fits did not converge and one reported `converged = true` 39.7 log-likelihood units below the maximum. The likelihood itself changes only by a known constant under such a change.

## What changed

`fit_gaussian_mi_fiml` only. The objective `_mi_fiml_nll`, the start values, the optimiser and its options are not edited.

- `_mi_fiml_standardise` builds the data in standard units. `x` and each column of `Z` are centred and divided by their SD. `y` is centred by trait and divided by one common scale, the root mean square of `y` about per-trait least-squares lines on `x` with one slope. It also returns the affine map `θ = A θs + k` from the packed parameters in standard units to the units of the data, and the constant of the log-likelihood.
- The fitter passes the standard-unit data to the warm start and the optimiser, then maps the estimates, the conditional modes of the missing `x` and `logLik` back. An observed `x` is returned as given.
- `_mi_center_scale` gives the mean and SD of a variable, with scale 1 when the SD is zero to rounding or not finite. Draft PR 1970 has a helper of the same name with a plain `s > 0` test. The name and place are kept so that the two can be joined.
- The docstring says that the optimiser works in standard units and that `g_tol` applies on that scale.
- Two side effects, both tested. A complete `y` stored as `Matrix{Union{Missing,Float64}}` now fits; it stopped with a `MethodError`. A constant column of `Z` gets the coefficient 0 and leaves the rest of the fit as it is without that column.

## Maths

`docs/dev-log/decisions/mi-fiml-units.md`. Under `x* = α + c x`, `y*_t = d_t + e y_t` and `z* = h + G'z` the parameters move by an affine map `T` and

```text
ℓ(T(θ); y*, x*, Z*) = ℓ(θ; y, x, Z) − n_x log|c| − N_y log|e|
```

for every `θ`, with `n_x` observed predictor values and `N_y` observed response cells. So the maximum, the information matrix (`V* = J V J'`) and the imputed values (`α + c` times the old value, standard error times `|c|`) all move by known rules. The test checks the identity, the gradient rule and the Hessian rule at random parameter values, not only at the maximum.

## Evidence

Totoro, Linux x86_64, one Julia thread and one BLAS thread per process, Julia 1.13.1 and 1.10.12. The simulations, the gllvmTMB comparison and the trial tree used the source file before a last edit of two text passages (one comment and one docstring sentence, no code line). The unit test, the neighbouring files and the planted faults were run again on the committed file.

Tests.

- New file `test/auto/test_mi_fiml_units.jl`, 941 assertions: 68 on the standard units themselves, 839 on six data cases under up to 11 changes of units, 20 that pin two fits in ordinary units to the values of the base, 14 on inputs with no spread. 941 pass on both Julia versions, with and without `--check-bounds=yes`.
- The same file on the base: 398 pass, 461 fail and 8 stop with an error on 1.13.1 (391, 468 and 8 on 1.10.12). The 20 pins pass on the base.
- Planted faults. 34 one-line faults were put into the change one at a time: a term of the map back wrong or dropped, a centre or a scale left out for `x`, `y` or `Z`, the constant of the log-likelihood wrong, a fall-back removed. The test fails for each of the 34, with 1 to 287 failing assertions, and passes on the unedited file before and after. Three of them, the two fall-backs of the scale of `y` and the rounding guard, are caught by one assertion each.
- The second review planted 33 other faults. The 941 assertions caught 29. They missed an imputed `x` left in standard units at a site with neither a response nor `x`, a rounding guard 1e6 or 1e9 times too wide, and `converged` always true. Nine assertions were added for these, and all 33 are now caught. The file then has 950 assertions: 950 pass on both Julia versions, with and without `--check-bounds=yes`, and on the base 406 pass, 460 fail and 8 stop with an error on 1.13.1 (396, 470 and 8 on 1.10.12). The 16 neighbouring files pass again with the new text: 4,736 assertions with this file, on both Julia versions.
- The 16 other test files that use this fitter or check repository format pass on both Julia versions: 4,703 assertions with the new file, none failed. The counts are those of the base, but for one more in `test_test_file_assignment.jl` (the new test file) and 55 more in `test_news_fragments.jl` (the new fragment).
- A trial tree with this change, the three other source files and the test of draft PR 1970, and the follow-up to PR 2070 (`claude/parity-2070-1222`, head `695ab8529`): PR 1970's test passes 100 of 100 and the PR 2070 follow-up's test 1,323 of 1,323, on both Julia versions. On 1.10.12 with `--check-bounds=yes` that follow-up reports two failing column-swap assertions on its own base; with this change all 1,323 pass there.

Simulation against the base. 1,400 data sets (3 to 8 traits, 30 to 300 sites, 1 to 3 latent axes, 0 to 2 auxiliary covariates, 10 to 40 percent of `x` missing, 0 to 25 percent of the response cells missing, slopes from -1.2 to 10, three missing-data policies), each fitted in ordinary units and in 16 other sets of units.

- Ordinary units, 1,400 data sets. The new log-likelihood is within 1e-6 of the base's in 1,398, higher in 1 and lower in 1. In the 1,395 where both codes are at the best maximum found, the log-likelihoods differ by at most 2.64e-10 and the estimates by at most 2.3e-06 (medians 3e-11 to 2e-09).
- The 5 others have two local maxima. In 3 both codes end on the same lower one (0.0997, 0.603 and 0.216 below the higher). In 1 the base ends on the lower one and the new code on the higher (0.0573 apart). In 1 it is the reverse (0.0046 apart; `b_x` 0.7866 for the new code, 0.8083 for the base). At each of the lower points the gradient is below 1.2e-05 in standard units, the Hessian has no negative eigenvalue, and restarts gain nothing.
- Other units, new code: 21,478 refits. All report `converged = true`, and each is within 6.95e-10 in log-likelihood of the fit of the same data in ordinary units.
- Other units, base: 14,376 refits of 938 of the data sets. 4,174 (29 percent) converged at the best maximum. 2,136 reported `converged = true` below it, 789 of them by more than 1 log-likelihood unit. 7,560 did not converge and stopped below it, and 506 reached it without reporting convergence. 941 returned non-finite or absurd numbers, the largest reported "log-likelihood" being 1.09e289.
- Cost in ordinary units: 123,133 objective calls against 180,320 for the base (0.683 times). Fewer calls in 1,121 of the 1,395 data sets where both are at the best maximum, more in 258, at most 2.41 times. Time on those 1,395 data sets: 147.9 s against 181.3 s.

Strong slopes, a separate run of 160 data sets with slopes 30, -100 and 1000 (15 to 6,667 residual SDs of `y` per SD of `x`), every code in all 17 sets of units.

- Slopes 30 and -100, 118 data sets. In ordinary units both codes converged at the maximum in all 118. In other units the new code did so in 1,822 of 1,822 refits, the base in 330.
- Slope 1000, 42 data sets. Here the optimiser often fails, in both codes. In ordinary units the base converged at the maximum in 29 and the new code in 33. 5 and 4 reached it without reporting convergence. 8 and 5 stopped below it and did not report convergence, 5 and 3 of them more than 1 log-likelihood unit below. No data set that the base solved was lost. In 2 data sets where both codes are stuck the new code stops lower than the base, by 5.4 and 53.6.
- Slope 1000 in other units, 636 refits. The new code converged at the maximum in 483 (base 57), reached it without reporting convergence in 87, and stopped below it in 66. Six of those 66 reported `converged = true`: five were 1.1e-06 to 1.9e-06 below, one was 822 below. The new fit differed between units in 6 of the 42 data sets.
- The stuck points are not maxima. At the 7 examined (3 data sets), one latent axis has taken a huge variance to stand in for the missing `x`: the leading eigenvalue of `ΛΛ'` is 4e4 to 2e7, against 1.1 and 3.2 at the maxima of the two data sets where a fit reached one. A single restart of L-BFGS from each stop point gained 109 to 822 log-likelihood units; four more restarts changed that by less than 1 unit.
- Where both codes are at the maximum in ordinary units (147 data sets), the log-likelihoods differ by at most 4.8e-07 and the estimates by at most 2.0e-04. The new code used 45,726 objective calls against 56,705 (0.806 times), more in 33 data sets, at most 2.09 times.

Choices measured.

- Scale of `y`. Dividing by the total spread of `y` gave the same fits up to slope 10, but there it needed 1.50 times the objective calls of the base on 149 data sets (up to 5.19 times), against 0.74 times (at most 1.44) for the residual spread used here. In the strong-slope run it converged at the maximum in ordinary units in 114 of the 160 data sets, against 151 for the residual spread and 147 for the base, and it reported `converged = true` below the maximum in 14, where the other two did in none.
- `x` only, as in draft PR 1970, on 200 data sets: all 1,600 refits with changed `x` are right, but of the 1,482 with changed `y` or `Z`, 818 are not at a converged maximum. The new code has all 3,082 right. In the strong-slope run the `x`-only variant converged at the maximum in 1,421 of 2,458 refits in other units, the new code in 2,305.

Changes of units that are not in the test file, run once by script on 80 of the simulated data sets with the committed code.

- A change of sign of `y` (80 refits) and of every column of `Z` (61 refits) gave results equal to the last bit after mapping back. A change of sign and scale of `x` and `y` together (80 refits) agreed within 1.1e-11 in log-likelihood and 3.6e-07 in the estimates.
- The two columns of `Z` mixed by a 2 x 2 matrix, in the 30 of these data sets that have two columns: 29 agreed within 3.2e-12 in log-likelihood. The other has two local maxima, and the fit of the mixed columns ended on the higher one, 0.0997 above the fit in ordinary units.

Second review, same day, by a reviewer who did not write the change.

- Own data: 14 kinds of 100 data sets from another generator (2 to 25 traits, 12 to 200 sites, latent axes over- and under-fitted, `K` up to `p`, unequal residual SDs, heavy tails, outliers, yes/no `x`, `x` seen at 3 to 6 sites only, `x` almost determined by `Z`, traits on different scales, data in grams, years and metres), each fitted by both codes in the units given and by the new code in four random changes of units. The best maximum comes from 12 random starts per data set, finished by Newton steps.
- Units given, 1,400 data sets. The new log-likelihood is higher in 85, lower in 13, within 1e-6 in 1,299, and missing in 3 with `K = p`. Of the 85, 71 are in the 100 data sets in grams, years and metres, where the base converged at the best maximum in 24 and the new code in 97. The 13: traits on different scales 5 (by up to 1,337), likelihood without a maximum 5, two local maxima 2, `K = p` 1.
- Other units, 1,344 data sets with `K < p`. The new fit was the same within 1e-6 in all units in 1,323. The 21 others: 13 likelihoods without a maximum, 7 with traits on different scales, 1 with two local maxima 1.44 apart.
- Cost: 0.57 times the objective calls of the base over the 1,400, and 0.83 times without the data in grams, years and metres. More calls in 326. The one kind that is slower as a whole is `x` almost determined by `Z` (residual SD 0.8 or 4 percent of its total SD): 1.53 times the calls, more in 97 of 100, and 3 fits that stop at 1,000 iterations, at the maximum but with `converged = false`, where the base converged. With traits on different scales that flag was lost in 3 of 100 and gained in 3.
- gllvmTMB on eight more data sets: in the seven in ordinary units both codes agree within 3.3e-12 with R's own objective maximised to the end. In the one in grams, years and metres the base stopped 25.35 low without convergence and the new code converged at R's maximum, within 3.3e-9.
- The maths was derived again and checked in 256-bit arithmetic against a likelihood written with dense matrices. No error was found in the map, the constant or the code.

gllvmTMB 0.9.0 (`c6a2bce`, R 4.6.1, TMB 1.9.25) on five data sets.

- Ordinary units: base and new agree with R to the same figures. The log-likelihood is 7.0e-10 to 3.4e-08 above R's. The largest scorecard ratio is 0.93, 0.57, 0.08, 1.92 and 0.09; the 1.92 is one imputed value of the data set with three latent axes, where R stopped with a largest gradient entry of 1.2e-3, and it is the same for the base.
- 29 refits in six other sets of units, mapped back and compared with R's fit in ordinary units: the new code gives the same agreement in all 29. The base converged in 12 and matched in 8.
- gllvmTMB itself depends on units: in 17 of those 29 it stops more than 1e-6 below the maximum, by up to 160 log-likelihood units, 14 times with convergence code 0.

Standard errors. The base has none. With the PR 2070 follow-up in the trial tree, the standard error of an imputed value obeys the rule above to 3.7e-08 relative over 174 fits, except for `x` shifted by 1e6 spreads, where it is off by 5.1e-07 to 4.4e-05. That loss is in the follow-up's Hessian, which is taken in the units of the data; taken in standard units it is 2.0e-08.

## Limits

- The fit can differ from the base's in ordinary units when the likelihood has two local maxima: 2 of the first 1,400 data sets, one in each direction. The base's own choice between the two changes with the units. The new code's did not in those data sets, but it can: one data set of the second review ended 108 times on the higher and 93 times on the lower maximum over 201 sets of units.
- Traits on very different scales: one scale serves all traits, so standard units do not help there. In 100 such data sets, in the units given, the new code ended lower than the base in 5 (by 1,337, 1,145, 21.8, 2.9 and 0.007) and higher in 3. In those 5 neither code reported convergence, but the base had stopped at or near the maximum. Start loadings taken from the spread of `y` about its lines on `x`, a change of two lines that is not part of this branch, removed all 5 losses.
- `K = p - 1` with only 1 to `p + 1` sites that have `x` and every response: the likelihood has no maximum. Both codes then report `converged = true` with `σ_eps` near 0 at an arbitrary point.
- `K = p`, always so with one trait: `σ_eps` and `Λ` are not determined separately. They differ from the base's and between units, and fits can stop with a line-search error or report an absurd log-likelihood, as before.
- When columns of `Z` repeat each other or the intercept, `μ_x` and `γ` differ from the base's; `μ_x + Z γ` and the rest of the fit do not.
- The optimiser runs from one start, as before. Nothing here looks for a second maximum.
- With a slope of 500 or more residual SDs of `y` per SD of `x` the optimiser can stall far below the maximum, as it did before. There the fit still differs between units (6 of 42 data sets), and 1 of 636 refits reported `converged = true` 822 below the maximum. A restart from the stop point cured the cases examined. A restart is not part of this change.
- `g_tol` now applies to the gradient in standard units.
- Values so large that a sum of squares overflows (beyond about 1e150) are left unscaled, as before.
- `fit_gaussian_mi_phylo`, `fit_gllvm_mi` and `fit_gllvm_mi_multi` are not changed and still depend on units.

## Not checked

The full suite, Julia 1.12, macOS, Windows, a GitHub runner and the Documenter build. JET covers two sparse kernels in this repository, not this fitter. PRs 2045 and 1867 also edit the same file: 1867 merges without conflict; 2045 conflicts in six inserted lines, which must read `Zraw` where they read `Zf`. The second review ran both on top of this change that way, on Julia 1.13.1: their tests and this one pass. The changes of sign of `y` and `Z` and the mixing of columns of `Z` have no assertion in the test file; they rest on the proof and on the one run by script above. The phase state snapshot in `AGENTS.md` was not updated.

Rose verdict: PASS WITH NOTES, as a self-audit without a second reviewer. The new tests fail on the base and the planted faults are caught. Notes: one simulated data set in 1,400 ends on a lower local maximum than the base did (0.0046 lower); at slope 1000 the optimiser still stalls in some data sets, and one refit in 636 reported convergence 822 below the maximum; the full suite was not run; `g_tol` changes meaning. The second review found no error in the code. It corrected the text and added nine assertions.

## On top of the queued pull requests (2026-12-23)

The commits were moved from `a16996a22` to `1f5d4846b` (main, PR 2095, two cleanup batches, J and K). The one conflict was the end of `check-log.md`; both sets of lines are kept. K brings PR 1867 (`K > p` is an `ArgumentError`), which merges into the fitter without conflict. Trillium, Linux x86_64, Julia 1.13.0 and 1.10.14.

- `test/auto/test_mi_fiml_units.jl` passes 950 of 950 on both Julia versions, with and without `--check-bounds=yes`. With the new base's source it gives 460 to 476 failures and 8 errors. Its random data are the same on both Julia versions (hashes of all ten data sets, 13 digits).
- Full suite on Julia 1.13.0, 32 shards, before the start values were changed: five assertions fail, in four files, and all five also fail on main (`test_package_rename_alias.jl:18` and `:20`, `test_phylo_latent_twin.jl:90`, `test_destination_b_a4_s4_tree_julia_own_optimum.jl:281`, `test_confint_offset.jl:621`).
- On Julia 1.10.14 the new base fails `test_missing_predictor_fiml.jl:240`: the `K = p` fit there stops with a line-search error. With this change the file passes, 148 of 148. That is another path on that one data set, not a cure: line-search errors with `K = p` are as frequent as before (see "Limits").
- New simulation, 5,600 data sets with new seeds: 200 of each of the 14 kinds above and 2,800 of the first generator, in the units given. 5,463 have `K < p` and a proper maximum. The best maximum found was reached in 5,273 by the base and in 5,400 by the new code. Of the 5,316 in which the base converged, the log-likelihood is within 1e-6 in 5,283, higher in 23 and lower in 10 (6 by more than 1, at most 4.04); 9 of the 10 are on a lower local maximum. 16 lose `converged = true`, 9 of them with `x` almost determined by `Z` and 7 with traits on different scales, and 138 of the 147 others gain it. Objective calls: 0.59 times the base's over all, 0.73 times over the 5,316.
- PR 2045 comes with batch L. In a trial merge the only conflict was its check of `Z`, which must read `Zraw`.
