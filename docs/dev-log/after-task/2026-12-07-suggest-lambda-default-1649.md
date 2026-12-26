# After Task: fit-method default of suggest_lambda_constraints

## Goal

Switch the fitted-model default of `suggest_lambda_constraints` to gllvmTMB 0.9.1's `c("varimax_threshold", "wald_retention")`, and pin that default call to the existing confirmatory-lambda fixtures.

## Implemented

On `GllvmFit` and `TwoLevelFit`, `suggest_lambda_constraints` now defaults to `("varimax_threshold", "wald_retention")`. That is the default in `R/suggest-lambda-constraint.R` at gllvmTMB `79f276a` (roxygen: "The default compares `varimax_threshold` and `wald_retention`"). The singular `suggest_lambda_constraint` default stays `:lower_triangular`: R's `convention` argument is `match.arg` of a vector whose first element is `"lower_triangular"`, and the roxygen marks that convention "(default)". Trait names and `d` alone still default to the three scaffolds, because those two conventions need a fitted model. The three new exports carry an `EXPERIMENTAL:` line at the top of their docstrings. `lambda_constraint` on `fit_phylo_latent_gllvm` was not added.

## Mathematical Contract

No likelihood or packing change. The default comparison is the same varimax standardisation and joint-delta Fisher-z retention already pinned against gllvmTMB, at R's default `threshold = 0.30` and `retention_prob = 0.90`.

## Files Changed

- `src/confirmatory_lambda.jl` — fit-method defaults, docstrings, experimental markers.
- `test/auto/test_confirmatory_lambda_1649.jl` — default call pinned to the stored varimax and Wald blocks.
- `test/auto/test_confirmatory_lambda_extend_1649.jl` — the non-PD formula draw no longer asserts the old scaffold default.
- `docs/src/confidence-intervals.md` — the user-facing default sentence.
- `news/confirmatory-lambda-1649.md` — the same sentence.
- `docs/dev-log/check-log.md` — this run.

## Tests Added

`_cl_assert_r_default` compares a default `suggest_lambda_constraints` call with the fixture blocks for `varimax_threshold` and `wald_retention` (notes, pin counts, and `NaN`/0 masks). Called on the ordinary d = 2 fit, the d = 1 fit, and the two-level unique = TRUE unit tier. Those blocks were produced at R's default threshold and retention probability, so the default call is R's default output. Clause: comparison to the R fixture. The non-PD repeated-measures draw expects `ArgumentError` from the new default (existing non-PD contract) and still checks the scaffolds when they are named.

## Benchmark Numbers

N/A — no hot-path change. The default only selects conventions that already existed.

## R-Parity Verdict

Parity: within tolerance. The default call's masks and notes match the stored gllvmTMB output exactly (`_cl_same_pin`). The numeric Wald and varimax quantities on these fixtures were already inside `|a-b| <= 1e-6 + 1e-4*max(|a|,|b|)` and were not recomputed as a new R fit. Row `miss_confirmatory_lambda`.

## JET / Allocs / Aqua Verdicts

- JET: not run — default selection only; no new numeric kernel.
- Allocs: not run — same reason.
- Aqua: not run — no `Project.toml` or export-list change. The three exports were already public; they gained an experimental docstring line.

## Checks Run

```
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JULIA_NUM_THREADS=4 \
  julia --project=. --startup-file=no -e 'include("test/auto/test_confirmatory_lambda_extend_1649.jl"); include("test/auto/test_confirmatory_lambda_1649.jl")'
```

Julia 1.10.14. EXIT 0.

- retention scope beyond ordinary unit: 21 passed
- confirmatory matrix: 15 passed
- scaffolds: 27 passed
- constrained Gaussian: 12 passed
- ordinary retention: 73 passed
- two-level unique = TRUE: 42 passed

0 failed, 0 errored, 0 broken. Full `Pkg.test()` was not run.

Stale-wording search: `rg "three scaffolds|suggest_lambda_constraints" docs/src news README.md`. The live default sentence is in `docs/src/confidence-intervals.md` and `news/confirmatory-lambda-1649.md`. Older after-task notes still describe the previous default; they are the record of those commits.

## GitHub Issue Maintenance

No issue opened or closed. The note goes on PR #1675. `lambda_constraint` on `fit_phylo_latent_gllvm` stays a later slice.

## What Did Not Go Smoothly

The formula-check repeated-measures draw (seed 164943) has a Hessian that is not positive definite. Calling the new default there throws `ArgumentError`, which is the existing Wald contract. The test records that throw and requests the scaffolds by name. The R pin is on the positive-definite fixtures.

## Team Learning

Confirm the singular and plural defaults separately: R's `match.arg` default is the first element, not the data-driven pair.

## Remaining Risks

- Full `Pkg.test()` was not run.
- A `GllvmFit` still does not store `y`, so the default call needs `y` (and `individual` on a `TwoLevelFit`).
- `fit_phylo_latent_gllvm` still takes no `lambda_constraint`.

## Known Limitations

Trait names and `d` alone do not run R's default methods; they keep the three scaffolds. gllvmTMB's one function aborts if those methods are requested on a formula. The singular default convention remains `:lower_triangular` on every method.

## Next Command

none — this default switch is the approved slice. The phylogenetic `lambda_constraint` keyword is a later slice.

## Rose verdict

Rose verdict: PASS WITH NOTES — full suite not run; the phylogenetic constraint keyword stays a later slice; the trait-name method keeps the scaffold default.
