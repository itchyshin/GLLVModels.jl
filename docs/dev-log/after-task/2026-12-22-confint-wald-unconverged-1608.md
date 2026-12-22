# Wald refusal on non-converged fits: bridge profile route repaired

## 1. Goal

Finish PR 1608 so that its owner can decide on it. The PR makes the Wald `confint` and `vcov` refuse a fit that did not converge. It also broke the Gaussian bridge call with `ci_method = "profile"` on such a fit.

## 2. Implemented

`_bridge_compute_ci_gaussian` in `src/bridge.jl` takes the profile table's names from `_confint_all_term_names` and its estimates from the packed parameters, back-transformed as before. It no longer calls the Wald `confint`, which also saves one Hessian per profile request.

## 3a. Decisions and Rejected Alternatives

Replacing the loop by `confint(...; method = :profile)` was rejected. It gives the same table, but the smaller change keeps the existing `profile_ci` loop. No other caller was changed, because the others use Wald numbers and what they should return is the owner's choice (section 10).

## 4. Files Touched

- `src/bridge.jl`
- `test/auto/test_bridge_profile_unconverged_1608.jl`
- `news/confint-wald-unconverged-1608.md`
- `docs/dev-log/check-log.d/2026-12-22-confint-wald-unconverged-1608.md`
- This report

## 5. Checks Run

See the check-log entry of the same name for the counts. The full suite ran on `e81f1a2c3`; later commits change only these two log files.

## 6. Tests of the Tests

The new test errors on the merge without the repair, with the Wald refusal as the message. On main it fails only in the two assertions that expect the refusal.

## 7a. Issue Ledger

refs #1608, refs #780. No issue was closed or opened.

## 8. Consistency Audit

All callers of `confint`, `vcov`, `stderror` and `coef_table` in `src/`, `r/` and `bench/` were read. Only the bridge profile route used a Wald table for names and estimates alone. The scripts in `tools/` and the documentation pages were listed by search, not read one by one. The other bridge families already pass the method through.

## 9. What Did Not Go Smoothly

One probe script had a syntax error and was rerun. The full suite took 77 minutes in total against an estimate of 55, because Totoro was busy. No single shard ran for more than 41 minutes.

## 10. Known Residuals

Owner choices, measured on fits that did not converge:

- `tidy(fit, Y)` returns no rows and `summary(fit, Y)` shows no fixed effects, without a message. On main both list them.
- `select_lv(...; pd_hessian = true)` gives `missing` and `sanity_multi` gives `max_se = missing`. On main both give a value.
- `confint_inspect` and `standard_errors` raise.
- A bridge call with `ci_method = "wald"` raises, so the caller also loses the fit.
- `loading_ci`, `raw_loading_wald_ci` and `confint(...; parm = "communality")` refuse only on fits that keep a data record (mask, offset or `aghq`; measured for the mask and an `aghq` request). On plain Gaussian fits they still return Wald intervals.
- `r/gllvmjl.R` and `r/gllvmtmb_julia.R` read `coef_table`, so their coefficient tables now stop with the error (by reading, not run).
- The docstrings of `confint` and `vcov` do not state the refusal.

## 11. Team Learning

When a function starts to refuse an input, search for callers that catch `ArgumentError` as well as for callers that fail. The silent ones do not show in a test run.

## 12. Cross-Product Coverage

Covered: Gaussian bridge profile with and without covariates on converged fits, with covariates on fits that did not converge, and with a mask at the level of the internal function. This slice does NOT cover the R package, the documentation build, JET and Aqua beyond what the suite runs, or interval coverage.
