# Student-t: a scale that runs to zero, and links other than the identity

## 1. Goal

Finish the two parts of PR 1864 that the owner released: refuse a link other than `IdentityLink()`, and report a fit whose scale has run to zero as not converged, without touching ordinary fits. The `hessian = :fisher` rule of that PR stays out.

## 2. Implemented

- `fit_studentt_gllvm` throws an `ArgumentError` for any other link, before it reads the responses. `docs/dev-log/core070/family-09-link-refusal-2026-12-25.json` records the change of the CORE-070 row `FAMILY-09-REJECT-LINK`.
- `_studentt_scale_collapse` in `src/families/studentt.jl` runs once after the search, on fits the optimiser calls converged. If it reports, the fitter warns, names the scale and the reason, and returns `converged = false`. Estimates, `loglik` and the iteration count are returned as before.
- A scale is reported in three cases: the log-likelihood is higher by more than 0.5 with that `σ` divided by e²; no response under it differs from its trait's median (one site, constant responses); or so many responses equal the median that the likelihood is unbounded, and `σ` is below 1e-4 of the typical distance of the others.

## 3a. Decisions and Rejected Alternatives

- The slope rule of PR 1864 (slope in log `σ` above half a unit per cell) was dropped. The `:observed` objective has small jumps, and a fit that stops beside one has a large slope at an ordinary `σ`.
- "`σ`/e² cannot be computed and `σ` is small beside the spread" was built first and replaced. It missed ties for which the point can be computed but `β̂` is off the shared value by about `σ̂`.
- "`σ` is small beside the spread" alone was rejected, because nearly noise-free data have a small and proper `σ`.
- Data for which the likelihood is unbounded are not enough for a report: a proper local maximum can exist beside the ray. The exception is a scale with no varying response, where no residual exists at all.

## 4. Files Touched

- `src/families/studentt.jl`
- `test/test_studentt_boundary_honesty.jl`, `test/auto/test_stsigma_1215.jl` (new), `test/test_core070_link_boundaries.jl`
- `docs/dev-log/core070/family-09-link-refusal-2026-12-25.json` (new)
- `news/studentt-link-1215.md`, `news/studentt-scale-collapse-f827.md` (new)
- `docs/dev-log/check-log.d/2026-12-25-studentt-scale-collapse.md` (new), this report

## 5. Checks Run

See `docs/dev-log/check-log.d/2026-12-25-studentt-scale-collapse.md`. The full suite and the Documenter build were not run.

## 6. Tests of the Tests

On the source without the check, `test_studentt_boundary_honesty.jl` gives 37 passed, 18 failed and 20 errors of 75. The 20 errors are the direct tests of the new function. The testset for ordinary fits passes there, as it should. Its three default-call data sets have slopes of 0.5, 3.1 and 5.3 per cell at the estimate on Julia 1.13.1, so the dropped rule would fail it.

## 7a. Issue Ledger

refs #1864. Nothing was pushed, and no issue or pull request was changed.

## 8. Rose Audit

- The first case of the rule also reports fits that stopped at a `σ` far too large. With outliers of 1e4 or 1e6 in ordinary data and a scale per trait, 19 of 20 fits that the optimiser called converged are reported, each with a log-likelihood at least 4.5 higher at `σ`/e². The warning says this in words that also fit that case.
- Link: with a shared scale, a `LogLink()` call could work, and it is refused now. The news says so.
- The same collapse is known for delta-lognormal, per-species Gaussian and REML fits (draft PR 2014) and is not touched here. That PR uses the slope rule that was dropped here.

## 9. What Did Not Go Smoothly

- The first version of the test for ordinary fits drew its t noise with `rand(TDist(4))`, which gives other data on Julia 1.10; one fit then ran to the older `ν` boundary and the test failed there. The noise is now built from `StableRNG` normal draws.
- The first check of the slope rule used fits with a scale per trait or a fixed `ν` and never the fitter's own default call, so its false alarms were found only in review.

## 10. Known Residuals

- A run-away fit without equal responses can still say `converged = true`: data of exact rank one with `K = 1` and a scale per trait, 3 of 3 fits.
- With 75% ties in every trait, a shared scale and responses in units of 1e-6, 3 of 3 fits stopped at `σ` about a quarter of the spread and are not reported.
- The jumps of the `:observed` objective, beside which ordinary fits can stop, are older and not repaired.
- A tie is an exactly equal value. Values that differ by rounding are not ties.

## 11. Team Learning

Measure a new check on the fitter's own default call first. A rule on a local slope needs a smooth objective; a step of fixed size does not.
