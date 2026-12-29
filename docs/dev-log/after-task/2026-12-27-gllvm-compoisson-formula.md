# COM-Poisson named blocked rank selection from a formula

## 1. Goal

Reach the checked COM-Poisson rank model through ordinary Julia
formulas and compare the selected-fit reports with pinned R.

## 2. Implemented

Both `select_lv` and `gllvm` now accept wide COM-Poisson formulas
with two named kernels. The fitting shortcut retains candidate and
fold results. Coefficients carry response labels, and the fit
exposes its measured count and marginal likelihood. AIC, BIC and
information-criterion degrees of freedom are unavailable on the
formula fit.

## 3a. Decisions and Rejected Alternatives

The formula interface uses the existing matrix solver. It checks
the ranks requested by the candidate grid before checking how many
coordinates the source needs. COM-Poisson can use two non-identity
kernels or unreplicated units. The shared Delta and Tweedie checks
retain their identity and replication requirements.

## 4. Files Touched

The formula route and fit report are in `src/r_api_compoisson_formula.jl`
with ordinary dispatch in `src/r_api.jl`. The COM-Poisson and shared
structured geometry files contain the source-design changes. The
paired tests are `tools/r_oracle/compoisson_formula.R` and `.jl`.
The guide links to a small synthetic count table. The neighboring
Delta draft patch applied cleanly in a dry run.

## 5. Checks Run

Pinned and naming-candidate R produced twelve byte-identical
tables. All 60 paired tests and 600 native tests passed. The
replicated cases included an identity kernel and two non-identity
kernels. Their refit likelihoods differed by at most 1.29e-11.
Both clean tutorials ran and rendered. The tutorial blocked score
matched within 8.53e-11, with two named coefficients and 70 counts.

The local Julia site passed 65 source hashes, 39 pages and 25
navigation checks. The paired guide, linked rank tutorial,
downloadable data and pinned R reference passed.

The R oracle is `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
The Julia base is `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.
The Julia reference main is `36dde4a1a6b024b360dea3f23d1d3f5eb97668bd`.

## 6. Tests of the Tests

The fixtures permute one kernel's matrix order independently from
the other. They verify both fold scores, group counts, measured
counts, named estimates, and invalid folds, criteria and ranks.
The tests also check the unreplicated full-data likelihood at the
R fit coordinates and preserve its incomplete Julia fold.

## 7a. Issue Ledger

Six new scoped cases cover four previously untested keys. The
ledger now has 853 scoped cases across 150 of 284 entries. A
further 134 have no scoped case. Both deletion controls passed.

## 8. Consistency Audit

The native matrix route retains its coefficient vector and
nominal internal coordinate count. The formula wrapper reports
the unavailable information penalty separately. The native
COM-Poisson, Delta, Tweedie and Gaussian tests passed.

## 9. What Did Not Go Smoothly

One unreplicated R fold estimates log-rate intercepts above 50,
outside the Julia limit of 30. Four Julia starts failed the
existing checks. The other fold and the full-data likelihood at
R's fitted coordinates agree. The public selector keeps the
incomplete fold and withholds the selected fit.
The first site preview omitted the count fixture. The fixture now
uses the existing structured-rank filename convention, and the
rendered download was checked byte for byte.

## 10. Known Residuals

The high-rate fold and formula rank-one comparisons remain open.
A separate rank-one R pilot returned incomplete folds after the
information audit. The full package suites and final two-site
pass are whole-goal checks.

## 11. Team Learning

Check the configured rank and projected kernel order before
comparing objectives. An extreme log rate can coexist with a
moderate modal count when the shared dispersion exponent is high.
An independent finite-support sum and mode solve reproduced the R
likelihood at that endpoint within 3.13e-9.

Memory receipt: D-392, D-394 and the GLLVM route manifest.
Golden Set: both kernel designs, independent label order, missing
counts, group-aligned folds and a documented numerical limit.

## 12. Cross-Product Coverage

Verified scope is the named rank-zero COM-Poisson formula
workflow with replicated units and audited convergence.

`does NOT cover`

Rank-one fit equivalence, agreement on the high-rate unreplicated
fold, other family formula rank searches or site publication.
