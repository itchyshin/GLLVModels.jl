# Provenance: parity_screen

R reference: gllvmTMB, source commit `c6a2bce` (R/screen-gllvmTMB.R).
Generated on Totoro on 2026-12-06 with the installed gllvmTMB 0.9.0 (R 4.6.1);
the installed `.screen_trait_status`, `.screen_pair_status`, `.screen_binomial_traits`,
`.screen_binomial_pairs`, `.screen_recommend_from_traits`, `.screen_recommend_from_pairs`,
`.screen_recommendations` and `.screen_not_checked_traits` were checked to be
`identical(deparse(...))` to the same functions sourced from `git show c6a2bce:R/screen-gllvmTMB.R`.

Regenerate: `Rscript gen_parity_screen.R` from this directory (seed 20261206).

Files per case `A`..`E`: `case<X>_data.csv` (unit x trait binary matrix, `NA` = missing),
and R's `screen_table(scr, "traits" | "pairs" | "recommendations")` as `case<X>_<table>.csv`
(`caseE` has no data file; it screens case A with `poisson()`, the NOT_CHECKED path).

| case | n units | what it exercises |
| --- | --- | --- |
| A | 60 | constant trait, rare trait (2 ones), exact duplicate, exact complement, near-duplicate (4 flips) |
| B | 600 | extreme_imbalance, imbalance, strong_association, association, moderate near-duplicate |
| C | 120 | missing cells, no-overlap pair (NOT_CHECKED / no_overlap) |
| D | 40 | invalid value 2: trait FAIL / invalid, pairs NOT_CHECKED |
| E | 60 | non-binomial family, all rows NOT_CHECKED |

The R recommendations CSVs also hold `design` and `response_dependency` rows; the Julia
twin does not produce those scopes, so the test compares the `trait` and `pair` rows only.
