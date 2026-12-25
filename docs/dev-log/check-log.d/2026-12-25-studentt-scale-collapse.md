# Student-t: scale collapse and link refusal (refs #1864)

- Kohaku, Linux x86_64, Julia 1.13.1 and 1.10.12, `--check-bounds=yes`, one thread, one process per file. The 41 files are the 38 that name the fitter, its family or its fit type, plus `auto/test_news_fragments`, `test_docstring_ref_linebreaks` and `test_quality` (Aqua and JET). All pass on both versions; one assertion in `test_second_order_studentt_ci.jl` was already marked broken. `test_studentt_boundary_honesty.jl` 75, `auto/test_stsigma_1215.jl` 7, `test_core070_link_boundaries.jl` 21, `test_studentt.jl` 42, `test_studentt_disp_group.jl` 42.
- `test_studentt_boundary_honesty`, `auto/test_stsigma_1215`, `test_core070_link_boundaries`, `test_studentt`, `auto/test_news_fragments` and `test_docstring_ref_linebreaks` ran on the final source. `auto/test_test_file_assignment.jl` passed too. The others ran on a version that differs only in the wording of the warning and of comments, in the test data, and in documentation.
- `python3 tools/check_reader_surface.py --landing-contract`: pass. Full suite and Documenter build: not run.

Simulated fits on Julia 1.13.1. "Converged" is what the optimiser said before the check.

| data | fits | converged | reported | slope rule of PR 1864 |
| --- | --- | --- | --- | --- |
| ordinary, default call, 12 sites | 70 | 38 | 0 | 10 |
| ordinary, default call, 30 sites | 70 | 65 | 0 | 11 |
| ordinary, default call, 100 sites | 70 | 70 | 0 | 4 |
| ordinary, scale and `nu` per trait, 12, 30 and 100 sites | 74 | 13 | 0 | 0 |
| one site | 72 | 68 | 68 | 60 |
| constant matrix or constant trait | 60 | 49 | 49 | 41 |
| 60, 70, 80 or 90% equal responses in one trait | 108 | 98 | 98 | 41 |
| 75% equal responses in every trait, shared scale | 12 | 12 | 9 | 0 |
| ordinary with two outliers of 100, 50 sites | 21 | 21 | 0 | 3 |
| the same with outliers of 1e4 or 1e6 | 38 | 33 | 19 | 13 |

- Default call means a shared scale and `nu` estimated. These 210 data sets are new. On 210 earlier ones, used to choose the rule, 182 fits converged, the slope rule reported 21, and the log-likelihood at `sigma`/e^2 was lower by at least 45 in all of them.
- The three equal-response fits that are not reported have responses in units of 1e-6 and stopped at `sigma` about a quarter of the spread.
- Each of the 19 reported outlier fits has a log-likelihood at least 4.5 higher at `sigma`/e^2, all with a scale per trait.
