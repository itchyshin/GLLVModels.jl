# Student-t: a scale that runs to zero, and links other than the identity

## 1. Goal

Finish the two parts of PR 1864 that the owner released: refuse a link other than `IdentityLink()`, and report a fit whose scale has run to zero as not converged, without touching ordinary fits. The `hessian = :fisher` rule of that PR stays out.

## 2. Implemented

- `fit_studentt_gllvm` throws an `ArgumentError` for any other link, before it reads the responses. `docs/dev-log/core070/family-09-link-refusal-2026-12-25.json` records the change of the CORE-070 row `FAMILY-09-REJECT-LINK`.
- `_studentt_scale_collapse` in `src/families/studentt.jl` runs once after the search, on fits the optimiser calls converged. If it reports, the fitter warns, names the scale and the reason, and returns `converged = false`. Estimates, `loglik` and the iteration count are returned as before.
- A scale is reported when the log-likelihood is higher by more than 0.5 with that `σ` divided by e², or when no response under it differs from its trait's value (one site, constant responses).
- It is also reported when so many responses equal the most common value of their trait that the likelihood is unbounded, and either `σ` is below 1e-4 of the typical distance of the others, or a point at `σ`/e² that fits the equal responses exactly has a log-likelihood higher by more than 0.5. With a shared scale, that point lets each latent variable carry one trait.

## 3a. Decisions and Rejected Alternatives

- The slope rule of PR 1864 (slope in log `σ` above half a unit per cell) was dropped. The `:observed` objective has small jumps, and a fit that stops beside one has a large slope at an ordinary `σ`.
- "`σ`/e² cannot be computed and `σ` is small beside the spread" was built first and replaced. It missed ties for which the point can be computed but `β̂` is off the shared value by about `σ̂`.
- "`σ` is small beside the spread" alone was rejected, because nearly noise-free data have a small and proper `σ`.
- Data for which the likelihood is unbounded are not enough for a report: a proper local maximum can exist beside the ray. The exception is a scale with no varying response, where no residual exists at all.
- The first version compared `σ` with 1e-4 of the spread only, and looked for ties at the median. Review found that it missed most fits with zeros in every trait and a shared scale. A looser cut-off of 1e-2 was considered, but it would still miss fits that stop at a larger `σ`; the comparison with a point on the path needs no such number.
- The warning has no `maxlog`, unlike the one for the `ν` boundary, because its text names the scale and the reason for that fit. A bootstrap on such data therefore prints it for each fit.

## 4. Files Touched

- `src/families/studentt.jl`
- `test/test_studentt_boundary_honesty.jl`, `test/auto/test_stsigma_1215.jl` (new), `test/test_core070_link_boundaries.jl`
- `docs/dev-log/core070/family-09-link-refusal-2026-12-25.json` (new)
- `news/studentt-link-1215.md`, `news/studentt-scale-collapse-f827.md` (new)
- `docs/dev-log/check-log.d/2026-12-25-studentt-scale-collapse.md` (new), this report

## 5. Checks Run

See `docs/dev-log/check-log.d/2026-12-25-studentt-scale-collapse.md`. The full suite and the Documenter build were not run.

## 6. Tests of the Tests

On the source without the check, `test_studentt_boundary_honesty.jl` gave 37 passed, 18 failed and 20 errors of 75 when the first version was written. The 20 errors are the direct tests of the new function. The testset for ordinary fits passes there, as it should. Its three default-call data sets have slopes of 0.5, 3.1 and 5.3 per cell at the estimate on Julia 1.13.1, so the dropped rule would fail it. On the first version of the check, all four fits with many zeros and a shared scale fail (8 failed tests on Julia 1.13.1), and the 28 direct tests error because the function has a new argument.

## 7a. Issue Ledger

refs #1864. Nothing was pushed, and no issue or pull request was changed.

## 8. Rose Audit

- The first case of the rule also reports fits that stopped at a `σ` far too large. With outliers of 1e4 or 1e6 in ordinary data and a scale per trait, 21 of 22 fits that the optimiser called converged are reported, each with a log-likelihood at least 4.5 higher at `σ`/e². The warning says this in words that also fit that case.
- The new comparison also reports fits that stopped at an ordinary-looking `σ` when the likelihood is unbounded: with 45% zeros in 4 traits and `K = 1`, a fit at `σ` = 0.3 is reported, because the log-likelihood is 49 higher at `σ` = 0.04. Such a fit can be a local maximum; the likelihood has no global one.
- Link: with a shared scale, a `LogLink()` call could work, and it is refused now. The news says so.
- The same collapse is known for delta-lognormal, per-species Gaussian and REML fits (draft PR 2014) and is not touched here. That PR uses the slope rule that was dropped here.

## 9. What Did Not Go Smoothly

- The first version of the test for ordinary fits drew its t noise with `rand(TDist(4))`, which gives other data on Julia 1.10; one fit then ran to the older `ν` boundary and the test failed there. The noise is now built from `StableRNG` normal draws.
- The first check of the slope rule used fits with a scale per trait or a fixed `ν` and never the fitter's own default call, so its false alarms were found only in review.

## 10. Known Residuals

- A run-away fit without equal responses can still say `converged = true`: with `K + 1` sites or fewer (all of 16 fits: 3 sites, `K = 2`, shared scale; 2 sites, `K = 1`, a scale per trait), or with data of exact rank one, `K = 1` and a scale per trait (3 of 3 fits, first version of the check). Exact low rank with a shared scale was not tried.
- Zeros: every fit in the check log with an unbounded likelihood on the path that the check uses, and that the optimiser called converged, is reported. Other paths to `σ` = 0 may exist and are not looked for.
- The jumps of the `:observed` objective, beside which ordinary fits can stop, are older and not repaired.
- A tie is an exactly equal value. Values that differ by rounding are not ties.

## 11. Team Learning

Measure a new check on the fitter's own default call first. A rule on a local slope needs a smooth objective; a step of fixed size does not. Test the case that the news names, in the default call, before writing the news.
