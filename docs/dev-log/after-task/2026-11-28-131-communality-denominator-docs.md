# After-task: #131 — communality denominator docs (rec B)

Clarify in the user guide when to use `communality` / `correlation` (full
`sigma_y_site` denominator) versus `extract_communality(level = :unit)`.

**Tests:** `test_communality_denominator_docs_131.jl` — 4/4 on has_diag Gaussian.

Rose: PASS — docs only; no estimator change.