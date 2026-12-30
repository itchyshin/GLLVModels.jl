# Wald refusal on non-converged fits: bridge profile route repaired

## 1. Goal

Finish PR 1608 so that its owner can decide on it. The PR makes the Wald `confint` and `vcov` refuse a fit that did not converge. It also broke the Gaussian bridge call with `ci_method = "profile"` on such a fit.

## 2. Implemented

`_bridge_compute_ci_gaussian` in `src/bridge.jl` takes the profile table's names from `_confint_all_term_names` and its estimates from the packed parameters, back-transformed as before. It no longer calls the Wald `confint`, which also saves one Hessian per profile request.

After the independent review: `tidy` and `summary` keep the estimates of a fit that did not converge, with `NaN` standard errors. The help text of `confint`, `vcov`, `tidy` and `summary` states the behaviour. The error message says "need a converged maximum", because "non-stationary point" was wrong for a beta-binomial fit at its binomial limit. The news entry names which Wald intervals are refused.

## 3a. Decisions and Rejected Alternatives

Replacing the loop by `confint(...; method = :profile)` was rejected. It gives the same table, but the smaller change keeps the existing `profile_ci` loop. `tidy` and `summary` were changed after the review: an empty table means that the fit has no coefficients, which was false here. Letting the error through was the other option. It was rejected because `summary` would then show nothing for a fit whose estimates exist. The other callers use Wald numbers, and what they should return is the owner's choice (section 10).

## 4. Files Touched

- `src/bridge.jl`, `src/postfit_tables.jl`
- `src/confint.jl`, `src/confint_family.jl`, `src/postfit.jl` (help text, message, comment)
- `docs/src/confidence-intervals.md`, `docs/src/postfit-tables.md`
- `test/auto/test_bridge_profile_unconverged_1608.jl`, `test/auto/test_confint_unconverged_fit_780.jl`
- After the merge with batch K: `src/model_selection.jl` (help text, printed note), `test/auto/test_confint_missing_as_mask_1215.jl`
- `news/confint-wald-unconverged-1608.md`
- `docs/dev-log/check-log.d/2026-12-22-confint-wald-unconverged-1608.md`
- This report

## 5. Checks Run

See the check-log entry of the same name for the counts. The full suite ran on `e81f1a2c3`, before the review fixes, and was not repeated. The test files of the changed source files ran on the fixes. After the merge with batch K (`6fb8382a3`) the full suite ran again, see the check-log entry.

## 6. Tests of the Tests

The new test errors on the merge without the repair, with the Wald refusal as the message. On main it fails only in the two assertions that expect the refusal.

Four planted faults, each removing one Gaussian refusal (`confint` and `vcov`, on a plain fit and on a fit that keeps its data record), are all caught by `test_confint_unconverged_fit_780.jl`. Before the review three of them were missed. The `tidy` and `summary` checks fail on the head without that repair.

## 7a. Issue Ledger

refs #1608, refs #780. No issue was closed or opened.

## 8. Consistency Audit

All callers of `confint`, `vcov`, `stderror` and `coef_table` in `src/`, `r/` and `bench/` were read. Only the bridge profile route used a Wald table for names and estimates alone. The scripts in `tools/` and the documentation pages were listed by search, not read one by one. The other bridge families already pass the method through.

## 9. What Did Not Go Smoothly

One probe script had a syntax error and was rerun. The full suite took 77 minutes in total against an estimate of 55, because Totoro was busy. No single shard ran for more than 41 minutes.

## 10. Known Residuals

Owner choices, measured on fits that did not converge:

- `select_lv(...; pd_hessian = true)` gives `missing` and `sanity_multi` gives `max_se = missing`. On main both give a value.
- `confint_inspect` and `standard_errors` raise.
- A bridge call with `ci_method = "wald"` and no `X_lv` raises, so the caller also loses the fit. With `X_lv` it returns the intervals of `confint_lv_effects`, which does not check convergence.
- `loading_ci`, `raw_loading_wald_ci` and `confint(...; parm = "communality")` refuse only on fits that keep a data record (mask, offset or `aghq`; measured for the mask and an `aghq` request). On plain Gaussian fits they still return Wald intervals.
- `slope_sd_ci`, `repeatability_wald_ci`, and `confint` and `vcov` on a `fit_latent_unique_unit_gaussian` fit do not check convergence. Each returned finite Wald numbers on a fit that was stopped early. The last fit type came with batch K.
- `r/gllvmjl.R` and `r/gllvmtmb_julia.R` read `coef_table`, so their coefficient tables now stop with the error (by reading, not run).
- With `aghq = 3` a Poisson fit is often flagged as not converged (18 of 20 data sets in the review), and it then loses its Wald intervals. More nodes help.
- A beta-binomial fit whose dispersion reaches the binomial limit is flagged as not converged and is refused. An NB2 fit at its own limit is flagged as converged and is not.
- Batch #2102 adds Wald intervals for Student-t fits with estimated degrees of freedom. Those fits are flagged as not converged whenever a degree of freedom passes 1e6 (49 of 60 simulated data sets), so with both changes they are refused. This branch now contains #2102, and its two Student-t test files fail here for that reason. What should happen is the owner's choice. The exemption is a single commit on another branch.
- The bridge's `ci_note` does not say that a profile interval comes from a fit that did not converge. Main is the same.

## 11. Team Learning

When a function starts to refuse an input, search for callers that catch `ArgumentError` as well as for callers that fail. The silent ones do not show in a test run.

## 12. Cross-Product Coverage

Covered: Gaussian bridge profile with and without covariates on converged fits, with covariates on fits that did not converge, and with a mask at the level of the internal function. This slice does NOT cover the R package, the documentation build, JET and Aqua beyond what the suite runs, or interval coverage.
