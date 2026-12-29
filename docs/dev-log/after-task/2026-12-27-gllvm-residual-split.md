# Standalone residual variance and two-level covariance

## 1. Goal

Match pinned R's standalone residual variance report on the checked
Gaussian, grouped-binomial and Poisson designs. Verify the named
covariance report on a two-level Gaussian fit.

## 2. Implemented

Ordinary Julia `extract_residual_split(fit; rule = :gllvmtmb)` reports
implicit distribution or link variance, the observation-level diagonal
and their sum by response. The native `TwoLevelFit` call keeps its
integer response indices. The named `extract_Omega` report now accepts
a fitted two-level Gaussian model and includes the diagonal once per
requested W tier.

## 3a. Decisions and Rejected Alternatives

An independent diagonal at the unit tier contributes to unit covariance.
The standalone observation-level component is zero in that design.
For the checked two-level Gaussian fit, one measurement per response
and occasion makes the within-unit diagonal the observation component.
Pinned R also fits two measurements in each cell, where the fitted
occasion diagonal is excluded from the observation component.

## 4. Files Touched

The report methods are in `src/extractors.jl` and
`src/r_api_extractors.jl`. The paired checks are in
`tools/r_oracle/residual_split.R` and `.jl`. The parity guide,
post-fit reference, API and README link the example.

## 5. Checks Run

The pinned R package and the R naming candidate produced 23 identical
files, including the two generated inputs. The focused Julia run
passed 95 assertions. The two-level fit's maximum residual variance
and total covariance gaps were 2.63e-6 and 3.22e-6.
The native extractor, variance decomposition and documentation
regressions passed 212 checks.

Both tutorial blocks ran in clean sessions and rendered locally.
All three ordered response labels and nine residual values agreed.
Neither R executable was on the Julia process path.

The prior paired Omega regression passed 596 checks. The local
Julia site rendered 39 pages and passed 25 navigation targets,
the new paired example, both links and the existing R reference.
The source snapshot has 50 hashes. Its only adjustment during
the build removed a stale internal comment, with identical code
and docstrings.

The R pin is `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
The Julia base is `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.
Reference main is `36dde4a1a6b024b360dea3f23d1d3f5eb97668bd`.

## 6. Tests of the Tests

The fixture asks for W twice and compares each named axis.
An independently constructed R sum detects a doubled diagonal.
Separate R fits distinguish a single measurement from repeated
measurements in the same cell.

## 7a. Issue Ledger

Seven new cases bring the ledger to 816 scoped cases across 135 of
284 entries. Another 149 have no scoped case. Both inventory
deletion controls passed.

## 8. Consistency Audit

The paired guide uses `gllvm` in Julia and `gllvmTMB` in R,
with `responses(...)` in both. The first column retains the
historical name `trait` for the report contract.

## 9. What Did Not Go Smoothly

The first test tried to call the extractor on the internal
rank-zero fitting object. The verified entry point for that
model is the public wide wrapper. The separate R repeated
measurement fixture reports a boundary warning and provides
evidence for the structural split only.

## 10. Known Residuals

Julia's ordinary formula fitter still needs a matched two-level route.
The structured covariance reports remain open. The R site check uses
the existing reference page with the newly rendered paired tutorial.

## 11. Team Learning

Count measurements per response and occasion before interpreting a
within-unit diagonal as observation error. Check the covariance and
the residual split separately on inputs with and without duplicate cells.

Memory receipt: D-392 and pinned residual split evidence.
Golden Set: single and repeated cells, an explicit unit diagonal,
three binomial links, and conditional Poisson fitted means.

## 12. Cross-Product Coverage

Named residual variance for the checked Gaussian, grouped-binomial
and Poisson designs, plus the named covariance for the repeated-occasion
Gaussian fit.

`does NOT cover`

Julia fitting of repeated measurements in the same response–occasion
cell, ordinary formula fitting of the two-level model, or the final
full-inventory site check.
