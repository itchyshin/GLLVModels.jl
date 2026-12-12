# After Task: retention conventions for suggest_lambda_constraint (refs #1649)

## 1. Goal

Pin `varimax_threshold`, `wald_retention`, and `profile_retention` of
`suggest_lambda_constraint` against gllvmTMB main, on an ordinary Gaussian
fit, without changing the default methods.

## 2. Implemented

On a `GllvmFit` at `level = :unit` with no within-unit block, no per-trait
diagonal, and no phylogenetic term:

- `:varimax_threshold` rotates with `stats::varimax` (`normalize = TRUE`,
  `eps = 1e-5`), orders axes by decreasing `colSums(Λ²)`, sign-anchors, and
  pins `|ρ| < threshold`. `ρ` is standardized by `sqrt(diag(ΛΛ'))`,
  gllvmTMB's `extract_Sigma(part = "total")` when `unique = FALSE`.
- `:wald_retention` holds that rotation fixed, takes the joint delta SE from
  the observed information, and pins `Pr(|ρ| > threshold) < retention_prob`
  on the Fisher-z scale. `K = 1` uses the unrotated loadings.
- `:profile_retention` refits each free lower-triangular entry pinned at 0
  and pins where `2 ΔlogLik` does not exceed `qchisq(retention_prob, 1)`.

`suggest_lambda_constraints` still defaults to
`("lower_triangular", "pin_top_one", "none")`. Trait names and `d` alone
still raise `ArgumentError` for the three data-driven conventions.
`wald_retention` and `profile_retention` take `y` because `GllvmFit` does
not store the response.

## 3. Decisions and Rejected Alternatives

The default methods were not switched to R's
`c("varimax_threshold", "wald_retention")`. A non-positive-definite Hessian
makes `wald_retention` throw; R warns and continues. `rotate_loadings` was
not edited (its varimax tolerance stays `1e-6`); retention uses a private
`eps = 1e-5` copy of `stats::varimax`. See the PR comment under
`DECISIONS proposal`.

## 4. Files Touched

- `src/confirmatory_lambda.jl`
- `test/auto/test_confirmatory_lambda_1649.jl`
- `test/fixtures/gen_confirmatory_lambda_retention_1649.R`
- `test/fixtures/confirmatory_lambda_retention_1649.json`
- `docs/src/confidence-intervals.md`
- `news/confirmatory-lambda-1649.md`
- this report and `docs/dev-log/check-log.md`

## 5. Checks Run

Julia 1.10.14, R 4.3.3, gllvmTMB 0.9.1 at
`79f276a56ed3c2c48fadc38c96e6e0feb514a668`, TMB 1.9.25.
`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JULIA_NUM_THREADS=4`.
`TMB::openmp(1)` before the R fits.

```sh
julia --project=. --startup-file=no -e 'include("test/auto/test_confirmatory_lambda_1649.jl"); include("test/auto/test_news_fragments.jl"); include("test/test_loading_profile_confirmatory.jl")'
```

confirmatory matrix 15 passed; scaffolds 27 passed; constrained Gaussian
pin 12 passed; retention 46 passed, 0 failed. News fragments 33 passed.
`loading_profile` confirmatory internal 10 passed, 1 broken (pre-existing),
0 failed; Stage 1 fit-time `lambda_constraint` 41 passed, 0 failed.

Same process, max `|Julia − R|` on the retention fixture: d = 2 logLik
`3.18e-12`, `σ_eps` `2.15e-8`, sign-aligned `Λ` `1.50e-7`, varimax `ρ`
`3.64e-8`, Wald `ρ` `3.64e-8`, Wald SE `2.90e-7`, salience `6.81e-7`,
profile LR `1.76e-8`. d = 1 logLik `1.85e-13`, sign-aligned Wald `ρ` `0`,
Wald SE `2.73e-17`, salience `0`, profile LR `5.66e-10`. Pins and notes
match exactly (d = 2: 6 / 6 / 5; d = 1: 0 / 0 / 0). The Wald SE relative
gap is 1 only on entries R reports as 0; the absolute gap is inside
`|a-b| <= 1e-6 + 1e-4*max(|a|,|b|)`.

The new tests compare the suggestion, the rotated `ρ`, the delta SE, the
salience probability, and the profile LRs to the gllvmTMB fixture, and
they reject a threshold outside `[0, 1)` and `level = :unit_obs`.

Full `Pkg.test()`, JET, and Aqua were not run. Benchmarks: N/A — the
change adds a suggestion helper, not a hot-path likelihood. Stale-wording
scan: `rg varimax_threshold` over `docs/src` and `news` shows the new
paragraph in `docs/src/confidence-intervals.md` and the news fragment.
`CLAUDE.md` and `AGENTS.md` were not edited (parallel parity lanes).
No issue was opened or commented on, other than the follow-up comment on
draft PR #1675.

## 6. Left

`level = :unit_obs`, `unique = TRUE`, phylogenetic structure, and a
formula-object entry. Scorecard rescore stays on `claude/parity-scorecard-1202`.
The default-method switch is a decision, not this change.

## 7. Rose verdict

Rose verdict: PASS WITH NOTES — the three retention conventions are pinned
for an ordinary Gaussian unit-tier fit; the default is unchanged; the full
suite was not run; unit_obs, unique, formula entry, and the scorecard
rescore remain.
