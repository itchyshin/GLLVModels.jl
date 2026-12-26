# Student-t: scale collapse and link refusal (refs #1864)

- Kohaku, Linux x86_64, Julia 1.13.1 and 1.10.12, `--check-bounds=yes`, one thread, one process per file, on commit 719b27f786. After it only the warning text, a news file and `docs/dev-log` changed; the six files on the check, the link, news, docstring links and package quality were run again on 30ac515fe2 and pass on both versions. The 42 files are the 38 that name the fitter, its family or its fit type, plus `auto/test_news_fragments`, `auto/test_test_file_assignment`, `test_docstring_ref_linebreaks` and `test_quality` (Aqua and JET). All pass on both versions; one assertion in `test_second_order_studentt_ci.jl` was already marked broken. `test_studentt_boundary_honesty.jl` 127, `auto/test_stsigma_1215.jl` 7, `test_core070_link_boundaries.jl` 21, `test_studentt.jl` 42, `test_studentt_disp_group.jl` 42.
- `python3 tools/check_reader_surface.py --landing-contract`: pass. Full suite and Documenter build: not run.

## Third version of the check (the one in the source)

A fit that a rule points at is reported only if a new search from `sigma`/sqrt(e) does not come back to its `sigma`. Default call and `K = 1` unless the row says otherwise; Julia 1.13.1. "Converged" is what the optimiser said before the check.

| data | fits | converged | reported |
| --- | --- | --- | --- |
| 5-point ratings, 80 sites | 30 | 16 | 0 (4 before) |
| 7-point ratings, 80 sites | 30 | 16 | 0 |
| 5-point ratings, 4 traits at 30 sites | 30 | 14 | 0 |
| rounded to whole numbers, 60 sites | 30 | 28 | 0 (at least 1 before) |
| 5-point ratings, `K = 0` or 2 | 24 | 4 | 0 |
| 5-point ratings, `nu = 4`, shared scale or one per trait | 24 | 24 | 1 (a trait with no varying response) |
| 3-point ratings | 12 | 6 | 5 |
| ordinary: 12, 30, 100 sites, `K = 2`, `:fisher`, `nu = 4` with a scale per trait, small noise, one decimal | 200 | 187 | 0 |
| zeros but a bounded likelihood (30 or 45%, or `nu = 4`) | 40 | 39 | 0 |
| one constant trait, shared scale | 8 | 8 | 0 |
| one site, six calls | 48 | 48 | 48 |
| constant matrix, or a constant trait with its own scale | 32 | 28 | 28 |
| 60 to 90% equal responses in one trait, scale per trait | 64 | 62 | 62 |
| many zeros and an unbounded likelihood on the path | 163 | 160 | 159 |

- The one fit with many zeros that is not reported (4 traits, 40 sites, 48% zeros, `sigma` 0.38) is one to which the new search returns, about 5% lower; six more searches from nearby points end between 0.33 and 0.39.
- Three of the five reported 3-point fits have `sigma` below 0.01. The other two have 0.29 and 0.21; searches from nearby points run to 0.002 with 257 and 418 units more.
- Ratings, seeds 909 and 916: the fit stops beside a jump of the objective (largest gradient 530 and 160). Six searches from nearby points end within 5% of its `sigma`, with a log-likelihood from 2.2 lower to 0.7 higher.
- The data of the tests with many zeros, ratings and rounding were nudged by 1e-10 in six further copies each. No verdict changed, although the estimates move by up to 14% for the uneven zeros.
- Remedies in the warning. `nu = 4`: all five data sets tried converge without a report (three of the tests, two 3-point ratings); with `nu = 2`, two of them are still reported. Search stopped too early (outliers of 1e4 or 1e6 with a scale per trait, or noise of 1e-4 or 1e-6): a refit with `β_init` and `Λ_init` of the fit and half its `σ` ended higher for 6 of 7 fits, 5 of them converged after at most three such refits; for the seventh the search fails at its start. With `σ_init` alone (0.3 or 3) the search fails at its start in all of the three outlier cases tried, so the earlier advice "another `σ_init` may help" was wrong.

## Earlier versions of the check

The new search can only take reports away, so the rows below with 0 reported hold for the third version too.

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
