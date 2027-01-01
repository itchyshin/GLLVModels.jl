# After-task: miss_VP_gr VP numeric pin (2026-12-06)

## Goal

Turn scorecard row `miss_VP_gr` from a partial alias export into a numeric pin of Julia's variance partition against the committed R `VP()` fixture (columns `rr_B`, `diag_W`, `residual`), plus alias routes the fixture covers.

## What landed

The committed fixture (`test/fixtures/parity_miss_VP_gr/parity_miss_VP_gr.toml`, gllvmTMB `1763c294b`, seed `20261206`, R 4.6.0) is now checked per trait:

- provenance seed, SHA, and R version
- `phylo_latent` / `phylo_rr` logLik twins and a length-3 finite `coef_latent`
- `gr` / `phylo_indep` logLik twins
- `VP()` column names `rr_B`, `diag_W`, `residual`, shaped 3 traits × 3 columns (R column-major `as.vector`), each row nonnegative and summing to 1 under `|a-b| <= 1e-6 + 1e-4*max(|a|,|b|)`

No `src/` change. `VP(::TwoLevelFit)` still returns an unnamed matrix over the positive subset of `rr_B`, `diag_B`, `rr_W`, `diag_W`.

## Evidence

`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JULIA_NUM_THREADS=4 julia --project=. --startup-file=no test/auto/test_parity_miss_VP_gr.jl` → **29 passed, 0 failed** (Julia 1.10.14). Previously 15 passed on the same file at `116229195`.

Neighbor `test/test_twolevel.jl` (temp env, StableRNGs + ForwardDiff, same thread caps) → **134 passed, 0 failed**.

R per-trait shares (column-major, trait order = R row order; rownames were not stored):

| trait row | rr_B | diag_W | residual | row sum |
| --- | --- | --- | --- | --- |
| 1 | 0.04992045663790521 | 0.950076754594032 | 2.788768062981822e-06 | 1 |
| 2 | 0.03037575785749122 | 0.9696233093173289 | 9.328251799444923e-07 | 1 |
| 3 | 0.2979730086053312 | 0.702025700676862 | 1.290717806979237e-06 | 1 |

Julia-versus-R absolute and relative differences for these shares were not computed. The fixture does not contain the responses, and `fit_twolevel_gaussian` is a different component set.

## Not asserted

- Julia `VP()` versus the nine R shares
- Julia logLik or coefficients versus `loglik_latent` / `loglik_rr` / `coef_latent` / `loglik_gr` / `loglik_phylo_indep` (no `Y` or `Cphy` in the fixture)
- `spde` / `spatial_indep` numeric output (no block in the fixture; Julia marker equality remains in the same test file)

## Rose verdict: PASS WITH NOTES

Notes: row stays partial for a Julia-versus-R numeric pin. No tolerance, default, or guard was edited. No capability promotion. `src/` left unchanged because matching R's `residual` column would change the exported `VP` return vocabulary; that choice is recorded as a DECISIONS proposal on the PR, not implemented here.
