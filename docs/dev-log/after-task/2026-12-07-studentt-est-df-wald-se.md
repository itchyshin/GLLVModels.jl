# After Task: Student-t Wald standard errors when degrees of freedom are estimated

## 1. Goal

Scorecard row `fam_student_est_df` is FAIL (`se_missing`) because
`confint` on an estimated-ν `StudentTFit` throws `ArgumentError` before any
standard error exists. Return Wald standard errors for the fixed effects,
loadings and scales, and leave ν out of the reported table, without changing
the fit.

## 2. Implemented

`_family_ci(::StudentTFit)` now packs `log(ν − 1)` when ν was estimated, the
same block `fit_studentt_gllvm` uses. A component with `ν > 1e6` is marked
`boundary` and conditioned out of the observed-information Hessian. An interior
ν stays in that Hessian. `_studentt_wald_sel` then drops every term whose name
starts with `nu` from the Wald table and from `vcov`. `confint` still throws
for `:profile` and `:bootstrap` when ν was estimated. The fitter, its default
`nu = nothing`, and the fixed-ν packing are unchanged.

## 3a. Decisions and Rejected Alternatives

Recorded in the pull request under `DECISIONS (rec)`.

- Wald `confint` and `vcov` of an estimated-ν `StudentTFit` no longer throw.
  They return the fixed effects, loadings and scales. ν is excluded, with one
  warning. Profile and bootstrap still throw.
- The previous `@test_throws ArgumentError` on Wald for free ν, in
  `test/test_second_order_studentt_ci.jl`, is replaced by that contract. No
  tolerance, pin or default was loosened.
- Conditioning out every ν (a plug-in Hessian) misses the R intercept standard
  errors. On this model the β₂ absolute difference was about 3.2e-5, outside
  `1e-6 + 1e-4*max(|a|,|b|)`. Only the flat `ν > 1e6` direction is conditioned
  out. The cutoff is the fitter's existing Gaussian-limit flag, not a new one.
- A plug-in of all ν, and reporting standard errors for ν, were both rejected.
  Trait 1 on this row is about 1e7–1e9 and is not compared (3 Dec decision).

## 4. Files Touched

- `src/confint_family.jl`: estimated-ν Wald packing, boundary flag, selection, docstring.
- `test/test_second_order_studentt_ci.jl`: free-ν Wald expectation.
- `test/auto/test_studentt_est_df_wald_se.jl`: scorecard pin.
- `test/fixtures/fam_student_est_df_se/`: data, R standard errors, provenance, regenerator.
- `docs/src/studentt-parity.md`: Wald note.
- `docs/dev-log/check-log.md`, `AGENTS.md` phase snapshot, this report.

### Test Scope

New pin plus the existing Student-t second-order file. Full suite, JET and Aqua were not run.

## 5. Checks Run

Julia 1.10.14. `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `JULIA_NUM_THREADS=4`.

```sh
julia --project=. --startup-file=no -e 'include("test/auto/test_studentt_est_df_wald_se.jl"); include("test/test_second_order_studentt_ci.jl")'
```

88 passed, 0 failed, 1 skipped (the live R cell, `GLLVM_PARITY_TESTS` unset), exit 0.

Pin file alone: 51 passed, 0 failed. Max relative standard-error difference versus
gllvmTMB 0.9.0 `sdreport` (`c6a2bced70daa1b8cdf2e1fa7679a5ec3fe4d4d9`, R 4.3.3,
TMB 1.9.25): `9.860e-6`. Largest absolute difference `1.067e-6` on `sigma[4]`
(log scale). R logLik `−1068.9467024692576160` passed
`1e-6 + 1e-6*max(|a|,|b|)`.

R calls: `TMB::openmp(1)` after `library(gllvmTMB)`;
`gllvmTMB(value ~ 0 + trait + latent(0 + trait | site, d = 1, unique = FALSE), family = student(), control = gllvmTMBcontrol(n_init = 1L))`.
Julia call: `fit_gllvm(Y; family = StudentTFamily(), K = 1, disp_group = :species)` then `confint(fit, Y; method = :wald)`.

## 6. Tests of the Tests

The pin reads `se.csv` and fails if a term is missing, non-finite, or outside the scorecard tolerance. Profile on the estimated-ν fit must still throw. Fixed-ν Wald and profile tests in the neighbour file still pass.

## 7a. Issue Ledger

Row `fam_student_est_df`: FAIL `se_missing` before this change. The β standard errors now exist and match R inside the scorecard tolerance, which is what `compare.py` needs for `se.b.t*`. The scorecard CSV was not edited and `compare.py` was not re-run, so the published row is still FAIL until the harness is rescored. Expected status after a rescore: PASS. This is not a blanket second-order clearance and not a change to the fit.

## 8. Rose Audit

Claim matches the code: Wald only, ν excluded, flat component conditioned out, fit untouched. The one replaced test expectation is the old throw, called out as a decision. No tolerance was widened. Full suite not run.

Rose verdict: PASS WITH NOTES — nearest tests green; full suite, JET, Aqua and a scorecard rescore were not run.
