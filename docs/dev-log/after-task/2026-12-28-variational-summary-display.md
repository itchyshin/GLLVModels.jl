# Variational summary text for fitted GLLVMs

## 1. Goal

Give the ordinary Julia variational fit a compact model-parameter
summary comparable with pinned gllvmTMB.

## 2. Implemented

`summary(fit; format = :text, digits = 3)` reports the family, link,
rank, response and unit counts, evidence lower bound and native
optimizer verdict. It displays fixed intercepts and loading coordinates.
The full point-estimate table retains response scales and per-unit
variational parameters.

## 3a. Decisions and Rejected Alternatives

Select the displayed rows by parameter name. This keeps every fitted
loading in the report when rank or response count changes. Julia
reports its own optimizer verdict. R's successful fitted route applies
an independent health classification. For a retained missing-response
fit, the Julia report includes measured cells and the grid size.

## 4. Files Touched

The ordinary summary in `src/r_api_fit_display.jl` uses the existing
point-estimate table. The paired oracle tests the report on four
matched fits. The rendered guide uses the recorded Gaussian data
and calls both ordinary interfaces.

## 5. Checks Run

All 180 focused checks and 72 native regression checks passed. Both tutorial examples ran, and the Julia site passed 39 pages and 25 navigation targets. The rendered reference and existing local R reference were checked.

R oracle 217a2e6b3408e050da44018af4387ef4a8a3dc96.
Julia branch codex/api-ledger-1226 at
f2655ddc089f1619e3d5a03acbbef1c1f2571f16 plus local edits.

## 6. Tests of the Tests

Check the reported ELBO and the fitted values separately.
The masked rank-two Poisson case retains 1,050 positions and uses
1,041 measurements. Its text keeps both loading axes and sends
750 posterior estimates to the full table. A controlled optimizer
failure changes the verdict while retaining the displayed estimates.
The grouped binomial case uses the requested Jaakkola–Jordan objective.

## 7a. Issue Ledger

There are 1,198 scoped cases on 259 of 284 pinned keys. Four cases
cover the variational-summary print row. Both deletion controls passed.

## 8. Consistency Audit

Pinned and response-naming R report bodies replayed byte for byte.
The guide's two reports show the same Gaussian ELBO to four decimals.
The intercepts agree at the printed precision and the loading columns
agree up to a common axis sign. The native table and compact display
have existing-format checks.

## 9. What Did Not Go Smoothly

The first R grouped-binomial fixture omitted the include policy and
was refused when two missing trial pairs dropped. The matched run
retains them. The initial Julia test spent three minutes in
type inference before reaching the fixtures. The revised test
dispatches each case independently and uses lower compiler optimization.
The full site build rendered the new page before the download audit
found the data file was absent. The fixture-copy step now includes
the CSV. Replaying that step on the local render made the download
match the tutorial input byte for byte.


## 10. Known Residuals

R can include a lengthy saved call in its printed summary. The paired
guide compares the body of the report with that call suppressed.
Other variational families and the full package gates remain open.

## 11. Team Learning

Test the displayed parameter subset and its hidden-row count separately
from the fitted table. Reconstruct implied covariance to compare
independently fitted loadings.

Memory receipt: D-392, D-394 and the local GLLVM AGENT_LOG entry.
Golden Set: Gaussian scales, retained Poisson cells and rank-two
loadings, grouped binomial bound, custom precision, optimizer failure.

## 12. Cross-Product Coverage

The gate label `does NOT cover` applies to R lexical call display,
unchecked variational families, held plotting functions and DRM.
