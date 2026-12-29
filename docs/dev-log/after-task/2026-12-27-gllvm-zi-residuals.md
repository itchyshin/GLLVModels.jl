# Seeded zero-inflated quantile residuals

## 1. Goal

Match pinned R's conditional randomized quantile residual report for
zero-inflated Poisson, NB2, and grouped binomial fits in ordinary Julia.

## 2. Implemented

`residuals(fit; rule=:gllvmtmb)` returns a report readable with
`diagnostic_table`. It gives the original fitted row number, observed
count, response label, CDF bounds and either normal or uniform
residuals. Quoted wide fits supply the retained measurements and
labels. For a matrix fit, the caller supplies the original matrix.

## 3a. Decisions and Rejected Alternatives

The explicit seed uses the pinned R stream. Response selection occurs
before drawing. A measured zero-trial cell is absent from the R wide
fit, so it is omitted before assigning row numbers. A point CDF
interval keeps its row and consumes no uniform draw. The native
positional residual matrix still uses the caller's Julia RNG and its
existing tail calculation.

## 4. Files Touched

`src/postfit.jl` shares the family distributions and CDF bounds between
the matrix method and the explicit report in `src/r_api_diagnostics.jl`.
The pinned fixtures are `tools/r_oracle/zi_residuals.R` and `.jl`.
The README, API, response-family and parity guides link to the paired
example.

## 5. Checks Run

Both R builds emitted the same 22 tables. The 260 focused checks cover
both scales, row and response identity, the original order of shuffled
grouped-binomial rows, skipped draws, and same-seed reproducibility.
They also compare independently fitted wide models with the R reports.

All 163 paired prediction and 183 native fitter and post-fit checks passed.

Both tutorial blocks ran and rendered in clean sessions. All 120
selected rows matched by fitted row ID, response label and count.
The largest residual probability gap was 6.2e-7, and the largest
CDF bound gap was 7.2e-7. Julia ran without R or Rscript on its
search path.

The local Julia build verified 47 source hashes, 39 HTML pages and 25
navigation targets. The new guide and both links render correctly.
The existing R reference for randomized quantile residuals passed.

The R source pin was `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
The Julia base was `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.
Reference main was `36dde4a1a6b024b360dea3f23d1d3f5eb97668bd`.

## 6. Tests of the Tests

The R fixture reconstructs its draws from the returned CDF bounds.
The Julia fixture compares values at the same fitted R coordinates
as well as from separately fitted wide calls. A shuffled panel detects
changes in row order. A point CDF interval followed by a regular
response detects an extra draw that would shift all later rows.

## 7a. Issue Ledger

Five new cases bring the ledger to 794 scoped cases across 132 of 284
keys. Another 152 keys have no scoped case. The pin and both ledger
deletion controls passed.

## 8. Consistency Audit

The tutorial selects a response by label with `response` in Julia and
the pinned R argument `trait`. The Julia report keeps the pinned
diagnostic column names and still accepts `trait` as a selector. The
native call and the explicit report are shown together.

## 9. What Did Not Go Smoothly

The R diagnostics identify units indirectly through fitted row numbers.
For shuffled long fixtures, the test records the input permutation
and checks measured counts by that original order. Comparing only
the labels would miss a permutation within one response.

## 10. Known Residuals

The verified report uses conditional modes from complete rank-one fits.
Simulation-rank and predictive plots have separate contracts. A
shared-parameter simulation pilot reproduced 7,920 conditional and
marginal draws exactly with existing Julia samplers. The ordinary
simulation method still needs the public route and its checks.

## 11. Team Learning

Compare CDF bounds and random draws independently. A response filter
or point interval can change the RNG position even when every
remaining bound is correct.

Memory receipt: D-392 and the seeded residual evidence.
Golden Set: response selection, shuffled rows, zero trials and point CDF bounds.

## 12. Cross-Product Coverage

Exact conditional quantile residuals for the tested rank-one Poisson,
NB2 and grouped binomial zero-inflated fits, including the checked
wide and explicitly reordered grouped-binomial matrix routes.

`does NOT cover`

Simulation-rank residuals, predictive plots, unsupported model
designs or the final full-inventory site build.
