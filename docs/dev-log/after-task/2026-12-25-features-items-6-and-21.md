# Approved features that leave existing fits unchanged (decision items 6 and 21)

## 1. Goal

Bring the pull requests that the maintainer approved on 25 December 2026 (D-388, items 6 and 21) onto one branch, with the conditions attached to each, so that they can be tested and merged together.

## 2. Implemented

- Merged as they stood, or with small repairs: 1515, 1520, 1650, 1821, 1848, 1852, 1977, 1993, 2081.
- 2080: `what` other than `:Sigma` in `bootstrap_Sigma` now needs `r_compat = true` and is otherwise an error. In the pull request, `what` alone silently changed the level, the number of draws and the seed.
- 1697: marked experimental. The one coefficient that was not compared with R is named.
- 1695: marked experimental. The help explains why the first NB2 size and its standard error differ from gllvmTMB (a trait at the Poisson limit has no finite size). `disp_group` is an option of the one existing fitter, not a second copy of it.
- 1669: `gllvm_tmb_wide` is private and the alias is gone. 1694 (weights) and the weighted comparison of 2092 sit on it.
- 2063 and 2065: marked experimental and compared with gllvmTMB 0.9.3 on fixed data. Their recovery tests use `StableRNG` and more groups. No limit was changed.
- After an independent review, 2065: the likelihood of a group with no more rows than random terms lost every digit when the residual SD went to zero, and the fitter could return a false maximum with `converged = true`. Each group is now evaluated without a difference of large terms. The fit runs from three starts, because the moment start alone could stop at a much lower maximum. A design that cannot separate the residual SD is refused, and a residual SD that runs to zero is reported as not converged, with a warning.
- After the same review, 1821: `confint` and `vcov` accept the `offset` of a `TweedieFit`; it may also be left out. Before, the keyword was refused with the untrue message that the fitter takes no offset.
- 2070 follow-up: the standard error from `imputed` includes the uncertainty of the parameters, as in gllvmTMB. Data that do not reproduce the fit are refused.
- 1139 redone for two fit types: `getLV`, `predict` and `residuals` for `CensoredPoissonFit`, which use the censoring limits, and for `TweediePerTraitPowerFit`.
- Issue 1189, option 1: formula fits keep their coefficient names and species labels, and `coef_table` shows them.

## 3a. Decisions and Rejected Alternatives

- Two results change on purpose: standard errors from `imputed` are larger, and the row names in `coef_table` and `tidy` of a formula fit are the formula's names. `confint` keeps `beta[1]`.
- A `TweedieFit` without an offset is still not checked against `Y`: `confint(fit, 3 .* Y)` returns intervals without a message, as on main. A check would also refuse the unmasked call on a fit made with a `mask`, which `test_confint_mask_refused.jl` expects to work.
- 2068 is not here. It has not been compared with R.
- The replaced comparison in the test of 2070 asks for equal log-likelihoods (1e-10) and equal estimates at one set of parameters (1e-12). The old one compared two separate optimiser runs at 1e-8.
- Reading the approval of issue 1189 as its option 1 is an inference. The ruling names the issue, not the option.

## 4. Files Touched

See `git diff --stat` from `a53f035646`. New source files: `src/unit_tier_gaussian.jl`, `src/per_trait_random_slope.jl`, `src/gllvm_tmb_wide.jl`, `src/formula_names.jl`.

## 5. Checks Run

The versions and counts are in the 2026-12-25 entry of `docs/dev-log/check-log.md`.

## 6. Tests of the Tests

The comparison of 1695 with gllvmTMB failed on ten Beta standard errors after the merge with main, by up to 2 percent. The cause was in the second derivatives of the Beta marginal, for one shared precision as well as for one per trait: the weight kept only one of the two derivative levels. Central differences gave the gllvmTMB values. After the repair all comparisons pass, and a new test compares the second derivatives with central differences.

For the repairs after the review, seven faults were put back one at a time; each makes its test file fail. The earlier Tweedie test passed with the stored offset ignored, so it now compares the standard errors with a reference that depends on the offset.

## 7a. Issue Ledger

refs #1189, #1649, #1934, #1511, #1509.

- Still open on issue 1189: a design rebuilt from a new table takes its factor levels from that table, so a missing level gives a wrong prediction without a message. For a Gaussian formula fit, `getLV` accepts an `X` with the covariates only. Neither is changed here.
- Fits with `pervar = true`, and fits without covariates of a family other than `Normal()`, keep no names.

## 8. Rose Audit

The comparisons with gllvmTMB use one or two data sets per model. They show agreement on those data, not coverage of the intervals. `fit_per_trait_random_slope_gaussian` matches only the diagonal route of gllvmTMB.

Rose verdict: PASS WITH NOTES. The full suite was not run for this report.
