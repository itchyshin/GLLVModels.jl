# Hurdle rank formulas through ordinary gllvm

## 1. Goal

Fit the checked replicated hurdle model through the ordinary
Julia formula workflow and compare it with the pinned R call.

## 2. Implemented

Ordinary `gllvm` and `select_lv` now use the existing Julia
structured-rank solver for Poisson, NB2 and Beta hurdles.
The count constructors `hurdle_poisson()` and `hurdle_nbinom2()`
return the established Julia markers. The formula fit retains
the response names and selection report, and exposes the joint
likelihood, measured count and parameter count.

## 3a. Decisions and Rejected Alternatives

Use the existing matrix likelihood and score calculations.
The formula route aligns the supplied phylogenetic covariance
to the unit labels and applies the same 1e-8 ridge as pinned R.
The ordinary unit source uses an identity matrix. The pinned R
formula uses `trait` inside the source bars. Julia accepts
`response` and the legacy `trait` there.

## 4. Files Touched

The entry and grammar changes are in `src/r_api.jl` and
`src/r_api_hurdle_formula.jl`. The paired tests are in
`tools/r_oracle/hurdle_formula.R` and `.jl`. The guide,
rank tutorial, reference, README and one downloadable example
show the ordinary formula. Drafts #2222 and #2248 retain their
independent work on matrix-fit reporting and coefficient access.

## 5. Checks Run

Both R builds produced 20 byte-identical tables. All 69 paired
formula assertions and 187 native regression checks passed.
The clean tutorials agreed on the measured and positive counts
in both Poisson folds. The largest held-score gap was 1.10e-6,
and the full-data Poisson likelihood gap was 1.65e-12.
The NB2 and Beta fixed-rank likelihood gaps were 4.82e-8 and
3.98e-9 in the matrix pilots.

Both tutorial pages rendered. The local Julia site passed 67
source hashes, 39 pages and 25 navigation checks. The rendered
guide shows both formula spellings, includes the matching
downloadable data and links the checked API pages.

The R oracle is `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
The Julia base is `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.
Reference main is `36dde4a1a6b024b360dea3f23d1d3f5eb97668bd`.

## 6. Tests of the Tests

The Julia test reverses the phylogenetic matrix labels for one
Poisson comparison. It checks the held score and counts by fold,
missing and zero cells, bad cluster labels, invalid fold options
and a training part with no positive count. It checks the positive
fit count independently of the total measured count.

## 7a. Issue Ledger

Ten scoped cases add evidence on eight previously untested keys.
The ledger has 864 cases across 158 of 284 keys. Another 126 keys
have no scoped case. Both deletion controls passed.

## 8. Consistency Audit

The ordinary Julia matrix and StatsModels formula calls retain
their existing routes and defaults. The naming candidate and
clean pinned library gave identical tables. The paired code
uses `responses(...)` on both sides and the R source-bar spelling
accepted by the pinned selector.

## 9. What Did Not Go Smoothly

The older Julia parity guide listed R hurdle families as absent.
The pinned R package has a replicated rank route for all three.
That route has a narrower model than an arbitrary two-part fit.

## 10. Known Residuals

Rank-one paired fits, NB2 and Beta blocked validation, and
broader fitted reports remain open. Julia's tested Beta marker is
`BetaHurdle()`. The R `delta_beta` constructor accepts link choices
beyond this rank model. The full inventory and final package
suites are still open.

## 11. Team Learning

Verify how measured zeros and unmeasured cells enter each part.
The Poisson fixture has 198 measured cells, 54 zeros and 144
positive counts. Whole units, including missing cells, retain
their original fold assignments.

Memory receipt: D-392 and the GLLVM API parity handoff.
Golden Set: three hurdle families, two checked Poisson folds,
matrix-label permutation and incomplete candidate reporting.

## 12. Cross-Product Coverage

Verified scope is the three replicated rank-zero formula
families and the checked Poisson blocked comparison.

`does NOT cover`

Rank-one equivalence, interval inference, other covariance
structures, final publication or complete R–Julia parity.
