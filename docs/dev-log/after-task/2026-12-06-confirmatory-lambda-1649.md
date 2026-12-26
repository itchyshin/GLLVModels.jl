# After Task: confirmatory loading-constraint builders (refs #1649)

## 1. Goal

Give Julia the public builders gllvmTMB calls `confirmatory_lambda`,
`suggest_lambda_constraint`, and `suggest_lambda_constraints`, and pin one
constrained Gaussian fit against gllvmTMB on the scorecard comparator.

## 2. Implemented

`confirmatory_lambda` builds a `p × d` matrix: groups named in `loads_on` are
`0` off their axes, free cells are `NaN`, and `anchors` follows R (`missing`
means no `+1`, `nothing` auto-picks a lower-triangle `+1`).
`suggest_lambda_constraint` implements `:lower_triangular`, `:pin_top_one`,
and `:none`. `suggest_lambda_constraints` compares those scaffolds. The
existing `fit_gaussian_gllvm(...; lambda_constraint = M)` keyword is the
fitter; no new `lambda_constraint` function was added.

## 3a. Decisions and Rejected Alternatives

Free cells stay `NaN` so the matrix is the one the fitter already accepts.
Julia's default `methods` are the three scaffolds. R's default
`c("varimax_threshold", "wald_retention")` would throw until those conventions
exist. Duplicate `loads_on` names raise `ArgumentError`. See the PR
`DECISIONS (rec)`.

## 4. Files Touched

- `src/confirmatory_lambda.jl`, `src/GLLVModels.jl` (include and exports).
- `test/auto/test_confirmatory_lambda_1649.jl`.
- `test/fixtures/gen_confirmatory_lambda_1649.R`,
  `confirmatory_lambda_1649.json`, `confirmatory_lambda_1649_Y.csv`.
- `docs/src/confidence-intervals.md`, `news/confirmatory-lambda-1649.md`.
- This report and `docs/dev-log/check-log.md`.

## 5. Checks Run

Julia 1.10.10, R 4.3.3, gllvmTMB 0.9.1 at
`79f276a56ed3c2c48fadc38c96e6e0feb514a668`, TMB 1.9.25.
`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JULIA_NUM_THREADS=4`.

`julia --project=. --startup-file=no -e 'include("test/auto/test_confirmatory_lambda_1649.jl"); include("test/auto/test_news_fragments.jl"); include("test/test_loading_profile_confirmatory.jl")'`:
confirmatory 54 passed, 0 failed (15 + 27 + 12); news fragments 25 passed;
loading_profile confirmatory internal 10 passed, 1 broken (pre-existing),
0 failed; Stage 1 fit-time `lambda_constraint` 41 passed, 0 failed.

Max absolute differences versus the fixture: logLik `9.30e-11`, `σ_eps`
`5.54e-8`, sign-aligned loadings `9.40e-7`, `ΛΛ' + σ²I` `1.91e-6`, Wald
loading SEs `2.94e-7`.

Full `Pkg.test()`, JET, and Aqua were not run. No `API_STABLE` /
`API_EXPERIMENTAL` list exists in this repo.

## 6. Left

`:varimax_threshold`, `:wald_retention`, and `:profile_retention`. Fitting a
`:unit_obs` constraint. A formula-object entry point. Scorecard rescore is
Claude A's, not this PR.

## 7. Rose verdict

Rose verdict: PASS WITH NOTES — draft slice; data-driven conventions and the
full suite are not in this change; Shinichi decides the API classification.
