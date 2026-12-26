# Binomial trial counts in Julia fits, 26 December 2026

## 1. Goal

A count of three successes in ten trials should pass the response check when the caller supplies `Binomial(10)`.

## 2. Implemented

Both fitters expand a trial count above one to a matrix shaped like the response. The formula interface already forwards the family. When selecting the latent dimension, `fit_gllvm` passes the matrix and a plain `Binomial()` marker to each candidate fit.

## 3a. Decisions and Rejected Alternatives

The issue allowed two conflict rules. We reject any second trial matrix, even if its entries agree. This gives the caller one place to change the counts. We treat `N = nothing` as omitted.

## 4. Files Touched

- `src/families/fit_gllvm.jl` and `src/families/covariates.jl`
- `test/auto/test_w19a_binomial_family_trials.jl`
- `README.md` and `docs/src/tutorial.md`
- `docs/dev-log/after-task/2026-12-26-binomial-family-trials.md`

## 5. Checks Run

On Kohaku, Julia 1.12.7 ran the assignment and focused files with `julia --project=.`. All 2,756 assignment checks and 39 focused assertions passed in 105.69 seconds. Eight existing formula, dispatch and binomial files passed 240 assertions in 448.09 seconds. Neither run had failures or errors.

## 6. Tests of the Tests

The fixture contains counts above one. All three calls must reject those counts with plain `Binomial()` and accept them with `Binomial(10)`. The explicit matrix provides the reference estimates.

## 7a. Issue Ledger

Refs #1523. The draft leaves the issue open for review.

## 8. Consistency Audit

Rose checked the formula dispatch, response checks and model selection against the examples. The trial matrix reaches the covariate fit before support validation. Automatic selection sees multiple trials and skips the binary loading penalty.

## 9. What Did Not Go Smoothly

The first binary sample gave an unstable loading. The revised fixture uses 120 sites and a shared latent variable. The binary check now requires both outcomes after an intermediate sample contained only zeros. Kohaku also needed project instantiation after the sync.

## 10. Known Residuals

The report structure passed. The repository validator stopped at a malformed gate in the existing `.unlazy/totoro-t4-p6-grid/GATES.md`. The full package suite and Documenter build remain unchecked. No tolerances changed.

## 11. Team Learning

Check omitted `K` when a family supplies a keyword. Model selection calls the public fitter again and can mistake an inferred keyword for a second user input.

## 12. Cross-Product Coverage

The check covers direct fits, intercept and covariate formulas, and automatic selection with one candidate. It does NOT cover mixed families, structured ranks, priors, post-fit prediction or comparisons with R.
