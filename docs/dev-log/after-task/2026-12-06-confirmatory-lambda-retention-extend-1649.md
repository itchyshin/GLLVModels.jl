# After Task: retention at unit_obs and unique = TRUE (refs #1649)

## 1. Goal

Extend `varimax_threshold`, `wald_retention`, and `profile_retention` past
the ordinary Gaussian `level = :unit`, `unique = FALSE` pin, in this order:
a within-unit Gaussian tier (including fitting that constraint), a
`unique = TRUE` Gaussian whose standardisation matches gllvmTMB
`extract_Sigma(part = "total")`, and a phylogenetic case or a decision
note. Do not change the default methods of `suggest_lambda_constraints`.

## 2. Implemented

`suggest_lambda_constraint` / `suggest_lambda_constraints` now accept a
`TwoLevelFit`. At either level the denominator is
`sqrt(diag(extract_Sigma(fit; level).Sigma))`, which is `ΛΛ' + diag(ψ)`
and does not add an observation residual. That is gllvmTMB's total for
`unique = TRUE` after `sigma_eps` is auto-suppressed.

`fit_twolevel_gaussian` takes `lambda_constraint` (between) and
`lambda_constraint_W` (within). Omitted, the exploratory optimize path is
the one that was already there. A within-unit suggestion is fitted with
`lambda_constraint_W`.

On a `GllvmFit`, the three conventions also run when `has_diag` is true
(unit total `ΛΛ' + diag(σ²_B)`) and when `K_W > 0` at `:unit_obs` (total
`Λ_W Λ_W' + diag(σ²_W)`, with no `σ²_eps`). The ordinary unit,
`unique = FALSE` profile path is still the cold `fit_gaussian_gllvm`
refit. A phylogenetic block still throws `ArgumentError`.

The default `methods` stay `("lower_triangular", "pin_top_one", "none")`.

## 3. Decisions and Rejected Alternatives

No numeric pin for the phylogenetic block: this fitter's `K_phy` /
`has_phy_unique` term is not gllvmTMB's `phylo_latent`. No numeric pin for
single-observation `has_diag = true`: `σ²_B`, `σ²_W`, and `σ²_eps` are not
separately identified. The repeated-measures twin is `fit_twolevel_gaussian`.

At `unit_obs` with `p = 4` and `d = 2`, loadings plus unique variances
exceed the unstructured covariance. `Σ` and the log-likelihood match the
comparator. Raw loadings, varimax `ρ` (max `|Δ| = 0.0169`), and Wald SEs
(Julia about 20× R; R pinned 4 entries, Julia pinned 0) do not, and are
not asserted. The unit-level trait whose loading carries essentially all of
the variance has standardized SE `2.71e-4` in R and `4.63e-7` here; that
one SE and its salience are not asserted. Within-unit profile cells that
the two positive-definite checks do not both accept are not asserted. The
cells both engines completed are inside the comparator.

`fit_gaussian_gllvm(...; lambda_constraint)` stays the ordinary unit gate.
The baseline fixture uses nlminb `rel.tol = 1e-8` because `1e-12` reports
false convergence at the same log-likelihood. The comparator is unchanged.
Default methods were not switched.

## 4. Files Touched

- `src/confirmatory_lambda.jl`
- `src/twolevel.jl`
- `test/auto/test_confirmatory_lambda_1649.jl`
- `test/auto/test_confirmatory_lambda_extend_1649.jl`
- `test/fixtures/gen_confirmatory_lambda_retention_extend_1649.R`
- `test/fixtures/confirmatory_lambda_retention_extend_1649.json`
- `test/fixtures/confirmatory_lambda_retention_extend_1649_Y.csv`
- `test/fixtures/confirmatory_lambda_retention_extend_1649_individual.csv`
- `docs/src/confidence-intervals.md`
- `news/confirmatory-lambda-1649.md`
- `docs/dev-log/check-log.md`

## 5. Tests and Evidence

Oracle gllvmTMB 0.9.1 `79f276a56ed3c2c48fadc38c96e6e0feb514a668`, R 4.3.3,
TMB 1.9.10, Julia 1.10.14. `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`,
`JULIA_NUM_THREADS=4`, `TMB::openmp(1)`.

`|Δ logLik| = 3.67e-6` on the exploratory fit and `6.95e-6` on the
varimax-constrained within-unit refit. Both tier totals `Σ` are inside the
comparator. Unit loadings max `|Δ| = 2.77e-5`, unit `ρ` max `|Δ| = 1.63e-5`,
unit SE on the three non-boundary traits max `|Δ| = 5.23e-6`. Unit profile
likelihood ratios match, including the same skipped cell. The within-unit
varimax mask is the same 3 pins. Four overlapping within-unit profile
likelihood ratios are inside the comparator.

LOCAL-CI is the check-log entry. Neighbors: news fragments 41 passed;
loading_profile internal 10 passed and 1 broken (pre-existing), Stage 1
41 passed; `test/test_twolevel.jl` 134 passed, 0 failed (temporary
environment, because `StableRNGs` is test-only). Full `Pkg.test` was not run.

## 6. Risks and Mitigations

The within-unit varimax mask sits about 0.04 away from the 0.30 cutoff on
its closest pin, while `ρ` itself misses the comparator by 0.017. The mask
is asserted because it matched this fixture; the `ρ` values are not. A
phylogenetic numeric pin needs a model both engines actually share.

## 7. Commit

`refs #1649: extend retention to the within-unit and unique=TRUE Gaussian fits.`
