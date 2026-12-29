# Named total response covariance

## 1. Goal

Match pinned R's `extract_Omega` report for the tested ordinary
unit-tier fits, and verify the existing `block_V` sampling covariance
helper against the current R pin.

## 2. Implemented

Ordinary Julia `extract_Omega(fit; rule=:gllvmtmb)` returns named
covariance and correlation matrices, the tiers used, and diagnostic
notes. The auto link option adds a residual split and the link
variance. Julia retains its native matrix and level choices.

## 3a. Decisions and Rejected Alternatives

Repeated tiers are counted as requested. Link residual variance is
added once, after summing the fitted covariance. For the verified
binomial links the residual is constant within each response. For
Poisson, the report takes the mean of conditional fitted responses
before applying the log-link variance formula.

Automatic tier selection refuses an empty set while an explicitly
requested absent within-unit tier is skipped. With link residuals
omitted, the resulting zero covariance has missing correlations.
The native rank-zero Julia matrix remains available.

## 4. Files Touched

The explicit rule and named report are in `src/extractors.jl` and
`src/r_api_extractors.jl`. The paired checks use
`tools/r_oracle/omega_report.R` and `.jl`. The README, public API,
post-fit reference and parity guide link to the new example.
The existing sampling-covariance generator and tests ran without
source changes.

## 5. Checks Run

The clean R pin and naming candidate generated 167 identical output
files. All 596 focused Julia checks passed on ordinary Gaussian,
grouped binomial with three link choices, and log-link Poisson.
The Gaussian and count fit regressions include 345 native extractor
checks. The separate sampling-covariance test file passed 225 checks,
including 44 `block_V` assertions. Pinned R reproduced all ten
tracked `block_V` cases and passed the eleven matched input refusals.

Both tutorial blocks ran and rendered locally in clean sessions.
All nine two-axis response keys matched, together with their
correlations. The largest covariance difference was 1.25e-6.
The Julia process had neither R nor Rscript on its search path.

The local Julia build verified 50 source hashes, 39 HTML pages and 25
navigation targets. Both links to the paired example and the existing R
covariance reference passed.

The R source pin was `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
The Julia base was `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.
Reference main was `36dde4a1a6b024b360dea3f23d1d3f5eb97668bd`.

## 6. Tests of the Tests

A repeated unit tier checks that the link residual is added only once.
The nonalphabetical Gaussian labels distinguish correct matrix entries
from a coincidentally symmetric matrix in the wrong response order.
The pinned R fixture checks Poisson link variance directly against
per-response means of the conditional predictions.

## 7a. Issue Ledger

Eight new cases bring the ledger to 809 scoped cases across 134 of
284 entries. Another 150 have no scoped case. Both inventory deletion
controls passed. Closing-run covariance wrapper and plotting changes
remain with their owners.

## 8. Consistency Audit

The guide introduces one ordinary Julia call and one R call, with
named response axes in the same order. The Julia native default and
explicit R report are shown side by side. Report layout and the
link-residual convention are tested independently.

## 9. What Did Not Go Smoothly

The first Gaussian pilot compared a whole-matrix norm to an entrywise target.
The maximum entry gap was 1.25e-6 and the Frobenius gap was 2.59e-6.
The final paired test uses an explicit entrywise comparison alongside
the named axes.

## 10. Known Residuals

The new report covers the checked ordinary unit-tier models. A general
structured R report remains open. The native Julia phylogenetic
covariance regressions continue to pass. A separate constructor probe
found that pinned R accepts a known `logit` descriptor for `gengamma`,
then refuses the fit. Julia currently refuses that descriptor at
construction. The constructor row remains open.

## 11. Team Learning

Check response names on both axes and record fitted variance and
link variance separately. Using the same tier twice is a direct check
that the adjustment happens after summation.

Memory receipt: D-392 and the Omega and block_V pinned evidence.
Golden Set: repeated and absent tiers, reordered labels, and a near-boundary sampling covariance.

## 12. Cross-Product Coverage

Ordinary Gaussian, grouped binomial and Poisson unit covariance reports
on the checked fits, plus the existing block sampling covariance helper.

`does NOT cover`

The standalone residual-split generic, broader structured reports,
the generalized-gamma constructor gap or an inventory-wide site build.
