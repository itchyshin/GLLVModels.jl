# Student-t: scale collapse and link refusal (refs #1864)

- Kohaku, Linux x86_64, Julia 1.13.1 and 1.10.12, `--check-bounds=yes`, one thread, one process per file, all on the final source. The 42 files are the 38 that name the fitter, its family or its fit type, plus `auto/test_news_fragments`, `auto/test_test_file_assignment`, `test_docstring_ref_linebreaks` and `test_quality` (Aqua and JET). All pass on both versions; one assertion in `test_second_order_studentt_ci.jl` was already marked broken. `test_studentt_boundary_honesty.jl` 98, `auto/test_stsigma_1215.jl` 7, `test_core070_link_boundaries.jl` 21, `test_studentt.jl` 42, `test_studentt_disp_group.jl` 42.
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
| 75% equal responses in every trait, shared scale | 12 | 12 | 12 | 0 |
| ordinary with two outliers of 100, 50 sites | 21 | 21 | 0 | 3 |
| the same with outliers of 1e4 or 1e6 | 42 | 36 | 21 | 15 |

- Default call means a shared scale and `nu` estimated. These 210 data sets are new. On 210 earlier ones, used to choose the rule, 182 fits converged, the slope rule reported 21, and the log-likelihood at `sigma`/e^2 was lower by at least 45 in all of them.
- The row with a scale and `nu` per trait was run on the first version of the check only. Those data have no equal responses, so the later change does not reach them.
- Each of the 21 reported outlier fits has a log-likelihood at least 4.5 higher at `sigma`/e^2, all with a scale per trait.

Zeros in every trait, from data cut off at a point and set to zero there. A shared scale, `nu` estimated and `K = 1` unless the row says otherwise; 5 traits at 60 sites on Julia 1.13.1, or 3 to 4 traits at 20 to 40 sites on 1.13.1 and 1.10.12 together. "Unbounded" counts the data sets whose likelihood is unbounded on the path that the check uses.

| data | fits | unbounded | converged | reported | reported by the first version of the check |
| --- | --- | --- | --- | --- | --- |
| 60% zeros in each trait | 12 | 12 | 12 | 12 | 4 |
| 75% zeros in each trait | 12 | 12 | 12 | 12 | 2 |
| 75% zeros in each trait, `nu = 1.5` | 12 | 12 | 12 | 12 | 2 of 11 |
| one cut-off for all traits, 38 to 79% zeros | 12 | 11 | 12 | 11 | not counted |
| 60% zeros, `K = 0` | 12 | 12 | 12 | 12 | not counted |
| 75% zeros, `K = 0`, units of 1e-6 | 12 | 12 | 12 | 12 | not counted |
| 60% zeros, units of 1000 | 12 | 12 | 5 | 5 | not counted |
| 60% zeros, units of 0.001 | 12 | 12 | 12 | 12 | not counted |
| 55% zeros, scale and `nu` per trait | 12 | 12 | 9 | 9 | not counted |
| 75% zeros, `nu = 1.5`, scale per trait | 12 | 12 | 4 | 4 | not counted |
| 30% or 45% zeros in each trait | 24 | 0 | 24 | 0 | not counted |
| 60% or 75% zeros, `nu = 4` | 24 | 0 | 24 | 0 | not counted |
| 75% zeros, `nu = 4`, scale per trait | 12 | 0 | 10 | 0 | not counted |
| small data, 60% or 75% zeros, `K = 0` or 1 | 152 | 152 | 151 | 151 | not counted |
| small data, one cut-off, `K = 0` or 1 | 56 | 48 | 56 | 48 | not counted |

- The first version of the check looked for ties at the median and did not compare the fit with a point on the path. Its counts are those of the review, on the same data sets.
- The first three rows ran before the path let a latent variable carry a trait. That step changes nothing there, because more than half of the responses are zero in every trait.
- With units of 1000, 7 of 12 fits, and with `nu = 1.5` and a scale per trait 8 of 12, never found a finite likelihood from the default start (`loglik = -Inf`, `converged = false`). That is older and not touched.
- 132 more ordinary fits (`K` of 0 and 2, `:fisher`, scale per trait, units of 1000 and 0.001, rounded data, small noise): 123 converged, 0 reported.
- `K + 1` sites or fewer, `nu = 4`: 3 sites with `K = 2` and a shared scale, and 2 sites with `K = 1` and a scale per trait, 8 data sets each. All 16 fits came back as converged, with `sigma` from 0.0007 to 0.02, and none is reported.
