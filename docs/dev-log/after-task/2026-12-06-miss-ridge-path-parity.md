# After-task: miss_ridge_path parity (2026-12-06)

## Goal

Scorecard row `miss_ridge_path`: export `ridge_path` for Gaussian GLLVM and pin R-vs-Julia path values (refs #1649).

## Evidence

- `test/test_parity_miss_ridge_path.jl`: 101/101 with comparator `|a-b| <= 1e-6 + 1e-4*max(|a|,|b|)`.
- Max |Δ| at pin: `max_loading` 3.35e-6, `logLik_at_map` 2.17e-6, `communality` 0.

## Rose

Julia `ridge_path` + fixture parity only; not full formula API or non-Gaussian families.