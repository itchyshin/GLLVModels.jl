# Repairs of wrong output, item 4 of the owner sheet of 23 December

## 1. Goal

Land the repairs that change results users already get (decision D-388, item 4). Fifteen pull requests came in as merges and have their own records. This report covers what was written new on `claude/item4-20261225`: issues #1159, #1220 and #1237, the rule change of #2067, the search near an edge added to #1794, and the repairs after an independent review.

## 2. Implemented

- **#1159.** `bridge_fit` with `family = "gaussian"` and a `mask` estimates one intercept per trait together with the loadings. Before, each mean was fixed at the average over the observed cells.
- **#1220.** When `κ_init` and `τ_init` are left out, the SPDE fitters start at `κ = 1 / extent` and `τ = extent^(α - 1)`. Values given by the caller are used as they are.
- **#1237.** `gllvm(@formula(y ~ 1), ...; family = Gamma())` fits one shape per trait. `disp_group = nothing`, row effects, `X_lv`, and the identity and inverse links keep one shared shape.
- **#2067.** The closed-form restart for `has_phy_unique` always runs, and the better fit is kept.
- **#1794.** `profile_ci_derived` searches between the estimate and the edge of the support when its search ran past the edge. A refit that stalls is tried again without whitening, and a refit from beyond the edge is not the start of the next one.
- **#1209, after the review.** Every beta-binomial fit with cells of negative curvature gives the warning, not only the first in a session. Bootstrap refits stay quiet (internal keyword `_warn_negative_weights`).

## 3a. Decisions and Rejected Alternatives

- The per-trait Gamma fitter returns `loglik = -Inf` for the identity and inverse links. The formula call could stop with an error there. It keeps the shared shape instead, because those calls worked before and row effects and `X_lv` already follow that rule. Help, news and the family page say so.
- For #1209 an `_id` built from the fit would silence a repeated fit of the same data. Dropping `maxlog` is simpler, and the warning is the only sign a user gets.
- For #2067 a cheaper rule (restart only when the new start is already better) was replaced by the owner's choice to restart always.

## 4. Files Touched

`src/bridge.jl`, `src/formula.jl`, `src/fit.jl`, `src/confint_derived.jl`, `src/confint_family.jl`, `src/spde.jl`, `src/spde_fit.jl`, `src/spde_latent.jl`, `src/spatial_modes.jl`, `src/families/beta_binomial.jl`, their tests, news fragments and pages under `docs/src`.

## 5. Checks Run

Totoro, Linux x86_64, Julia 1.13.1 and 1.10.12, `OPENBLAS_NUM_THREADS=1`, `--check-bounds=yes`, one process per file. The counts of test files are in the check-log entry of 25 December.

- SPDE start, 224 fits (Gaussian, independent, latent Gaussian and latent Poisson fields; 8 data sets; coordinates times 0.001 to 10,000), old start against new: 61 higher by more than 0.01, 158 the same, 5 lower. Two of the 5 are old fits with an impossible log-likelihood. The other three are one Poisson data set with several optima, 5.3 units lower. All 224 new fits report convergence, 203 of the old.
- Second start for `has_phy_unique`, 240 simulated fits against `a53f03564`: 1 higher (0.35), none lower, 1.11 times the time.
- Phylogenetic signal near 1, data of `test_derived_decisions.jl`: the upper bound was 0.968 (the estimate itself) on Julia 1.13 and 1 on 1.10. Refits put the crossing at 0.9997 and 0.999992, and the bound is now 0.99984 and 0.99999.

## 6. Tests of the Tests

The independent reviewer put the old behaviour back for #1159, #1220, #1237, #2067 and the near-edge search, one at a time, on Julia 1.13.1; the test file of each failed. For #2067 only the check that the second start runs fails; no test shows a better fit from it. With `maxlog = 1` back and the bootstrap refits not silenced, 9 checks of the beta-binomial test fail.

## 7a. Issue Ledger

Refs #1159, #1209, #1220, #1237, #1794, #2067. None is closed by these commits. gllvmTMB still refuses masked Gaussian fits with `engine = "julia"`; that refusal is in gllvmTMB and was not changed.

## 8. Consistency Audit

The review found three neighbours of the same change: identity-link Gamma formula fits sent to a fitter that cannot handle them, two bridge tests with tolerances widened without need, and one outdated sentence in the identity-link news. All three are repaired. The other test changes of the branch were read again for widened tolerances; none was found.

## 9. What Did Not Go Smoothly

The merge of #1794 with main broke `test_derived_decisions.jl` on Julia 1.10 and `test_parity_omega_phylo_signal.jl` on 1.13; the near-edge search came from that. The two tolerances of the bridge tests had been raised without a measurement: the true differences are at most 3e-16.

## 10. Known Residuals

- Grouped fits with the identity or inverse link return `loglik = -Inf` here. The refusal is in the branch for item 7 of the same sheet, which should land before or with this one. On the joined branch `claude/join-items-20261225` these fits stop with an error.
- `fit_spde_gaussian`, `spatial_indep` and `spatial_scalar` can report `converged = true` on a fit with no spatial field when the response has a very large scale (1,000 to 10,000 times). This is older than the branch and is not repaired.
- No test fits Poisson data that reach the failed-run rule of #2024; the NB2 example does.
- The intercept design of the masked bridge fit is p x n x p, so very large tables need more memory.
- The 2403-fit timing table of #2067 is older than the stop rule of #1632 and should be measured again if #2133 lands.
- Not run: the full suite, R, the Documenter build.

## 11. Team Learning

A default that sends a call to another fitter has to be checked for every keyword the old fitter accepted, not only for the ones that raise an error. A warning that is the only sign of a problem must not have `maxlog = 1`.

## 12. Cross-Product Coverage

Covered: the Gamma formula call without covariates with the log, identity and inverse links; the warning on all three beta-binomial fitters. The slice does NOT cover NB2 formula calls with other links, which go to the grouped fitter as before.
