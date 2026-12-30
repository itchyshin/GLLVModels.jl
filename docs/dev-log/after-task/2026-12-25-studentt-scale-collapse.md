# Student-t: a scale that runs to zero, and links other than the identity

## 1. Goal

Finish the two parts of PR 1864 that the owner released: refuse a link other than `IdentityLink()`, and report a fit whose scale has run to zero as not converged, without touching ordinary fits. The `hessian = :fisher` rule of that PR stays out.

## 2. Implemented

- `fit_studentt_gllvm` throws an `ArgumentError` for any other link, before it reads the responses. `docs/dev-log/core070/family-09-link-refusal-2026-12-25.json` records the change of the CORE-070 row `FAMILY-09-REJECT-LINK`.
- `_studentt_scale_collapse` in `src/families/studentt.jl` runs once after the search, on fits the optimiser calls converged. If it reports, the fitter warns, names the scale and the reason, and returns `converged = false`. Estimates, `loglik` and the iteration count are returned as before.
- A scale is reported when the log-likelihood is higher by more than 0.5 with that `σ` divided by e², or when no response under it differs from its trait's value (one site, constant responses).
- It is also reported when so many responses equal the most common value of their trait that the likelihood is unbounded, and either `σ` is below 1e-4 of the typical distance of the others, or a point at `σ`/e² that fits the equal responses exactly has a log-likelihood higher by more than 0.5. With a shared scale, that point lets each latent variable carry one trait.
- Except when no response varies, a fit is reported only if one more search, started at `σ`/√e with all else as fitted, does not come back to its `σ` (it ends more than 10% lower, or the likelihood cannot be computed at the start). A proper local maximum therefore stays converged.

## 3a. Decisions and Rejected Alternatives

- The slope rule of PR 1864 (slope in log `σ` above half a unit per cell) was dropped. The `:observed` objective has small jumps, and a fit that stops beside one has a large slope at an ordinary `σ`.
- "`σ`/e² cannot be computed and `σ` is small beside the spread" was built first and replaced. It missed ties for which the point can be computed but `β̂` is off the shared value by about `σ̂`.
- "`σ` is small beside the spread" alone was rejected, because nearly noise-free data have a small and proper `σ`.
- Data for which the likelihood is unbounded are not enough for a report: a proper local maximum can exist beside the ray. The exception is a scale with no varying response, where no residual exists at all.
- The second version broke that rule: it reported a fit as soon as a point on the unbounded path was higher. Review found 4 of 16 converged fits of 5-point ratings reported, at least two of them clean local maxima. The search from `σ`/√e was added for this.
- A small gradient at the estimate was considered as the sign of a local maximum. It works for the clean cases, but fits of ratings also stop beside jumps of the objective, with a gradient of 160 to 530, and searches from nearby points stay within 5% of their `σ`. The gradient rule would report these; the search does not.
- The first version compared `σ` with 1e-4 of the spread only, and looked for ties at the median. Review found that it missed most fits with zeros in every trait and a shared scale. A looser cut-off of 1e-2 was considered, but it would still miss fits that stop at a larger `σ`; the comparison with a point on the path needs no such number.
- The warning has no `maxlog`, unlike the one for the `ν` boundary, because its text names the scale and the reason for that fit. A bootstrap on such data therefore prints it for each fit.

## 4. Files Touched

- `src/families/studentt.jl`
- `docs/src/response-families.md`
- `test/test_studentt_boundary_honesty.jl`, `test/auto/test_stsigma_1215.jl` (new), `test/test_core070_link_boundaries.jl`
- `docs/dev-log/core070/family-09-link-refusal-2026-12-25.json` (new)
- `news/studentt-link-1215.md`, `news/studentt-scale-collapse-f827.md` (new)
- `docs/dev-log/check-log.d/2026-12-25-studentt-scale-collapse.md` (new), this report

## 5. Checks Run

See `docs/dev-log/check-log.d/2026-12-25-studentt-scale-collapse.md`. The full suite and the Documenter build were not run.

## 6. Tests of the Tests

On the source without the check, `test_studentt_boundary_honesty.jl` gave 37 passed, 18 failed and 20 errors of 75 when the first version was written. The 20 errors are the direct tests of the new function. The testset for ordinary fits passes there, as it should. Its three default-call data sets have slopes of 0.5, 3.1 and 5.3 per cell at the estimate on Julia 1.13.1, so the dropped rule would fail it. On the first version of the check, all four fits with many zeros and a shared scale fail (8 failed tests on Julia 1.13.1), and the 28 direct tests error because the function has a new argument. On the second version, the three rating and rounded data sets fail (6 failed tests); the direct tests error there because of the new `search` argument, and 12 tests fail because the warning is worded differently.

## 7a. Issue Ledger

refs #1864. Nothing was pushed, and no issue or pull request was changed.

## 8. Rose Audit

- The first case of the rule also reports fits that stopped at a `σ` far too large. With outliers of 1e4 or 1e6 in ordinary data and a scale per trait, 21 of 22 fits that the optimiser called converged are reported, each with a log-likelihood at least 4.5 higher at `σ`/e². The warning says this in words that also fit that case.
- A reported fit can have an ordinary-looking `σ`: with 45% zeros in 4 traits and `K = 1`, a fit at `σ` = 0.30 is reported, and the search from a smaller `σ` ends at 0.23 with a log-likelihood 3.2 higher. The warning, docstring, docs page and news say that this can happen and name a larger fixed `nu`, which gave a converged fit for all five data sets tried at `nu = 4`.
- The check costs one more search, only for a fit that a rule points at.
- A fit that stops beside a jump of the objective can keep `converged = true` with a log-likelihood about one unit below that of a nearby search. That is the same for ordinary data and older than this branch.
- Link: with a shared scale, a `LogLink()` call could work, and it is refused now. The news says so.
- The same collapse is known for delta-lognormal, per-species Gaussian and REML fits (draft PR 2014) and is not touched here. That PR uses the slope rule that was dropped here.

## 9. What Did Not Go Smoothly

- The first version of the test for ordinary fits drew its t noise with `rand(TDist(4))`, which gives other data on Julia 1.10; one fit then ran to the older `ν` boundary and the test failed there. The noise is now built from `StableRNG` normal draws.
- The first check of the slope rule used fits with a scale per trait or a fixed `ν` and never the fitter's own default call, so its false alarms were found only in review. The same happened again with the comparison with the unbounded path: its false alarms were counted on data without ties, and review found them on ratings.
- The warning advised another `σ_init` without a run behind it. With outliers that search fails at its start. The advice is now a refit from the fit's own `β` and `Λ` with half its `σ`, which was run.

## 10. Known Residuals

- A run-away fit without equal responses can still say `converged = true`: with `K + 1` sites or fewer (all of 16 fits: 3 sites, `K = 2`, shared scale; 2 sites, `K = 1`, a scale per trait), or with data of exact rank one, `K = 1` and a scale per trait (3 of 3 fits, first version of the check). Exact low rank with a shared scale was not tried.
- Equal responses: a fit with an unbounded likelihood stays converged if the search from `σ`/√e comes back to it. That is meant for proper local maxima, but the check does not prove that the fit is one. Other paths to `σ` = 0 may exist and are not looked for.
- The jumps of the `:observed` objective, beside which ordinary fits can stop, are older and not repaired.
- A tie is an exactly equal value. Values that differ by rounding are not ties.

## 11. Team Learning

Measure a new check on the fitter's own default call first. A rule on a local slope needs a smooth objective; a step of fixed size does not. Test the case that the news names, in the default call, before writing the news. Count false alarms on data that have the feature the rule looks for (here ratings, which have ties), not only on data without it.
