# Nominal-block multiple correlation (refs #2064, #1649)

- Julia 1.13.1 on Totoro, four Julia threads, one BLAS thread. The new test file passed 138 of 138 (also 138 of 138 on Julia 1.10). On the merge without the unit-diagonal check it gave 137 passed and 1 error. On main 2567fb2e5 it gave 7 passed, 4 failed and 25 errors, because the new methods do not exist there.
- `test_extractors.jl` 114 of 114 (also on 1.10), `test_extractors_invariants.jl` 69, `test_multinomial.jl` 41, `test_docstring_ref_linebreaks.jl` 2, `test_quality.jl` with Aqua and JET 11, `test_news_fragments.jl` 147.
- 768 calls with `traits_i` and `traits_j` on eight fits (six `GllvmFit`, two `TwoLevelFit`): main and this branch wrote byte-identical output, 300 matrices compared as raw bits and 468 error messages.
- Against stored gllvmTMB 0.9.3 values, 12 of 12 multiple correlations are inside the scorecard tolerance. Julia was given R's fitted covariance, so this checks the formula only.
- Documenter build exit 0 on Julia 1.13. Reader-surface landing contract passed on 25 source files, and the rendered check passed on 39 pages.
- Not run: the full `Pkg.test()`. See the [after-task report](../after-task/2026-12-22-cross-correlations-nominal-block.md).
