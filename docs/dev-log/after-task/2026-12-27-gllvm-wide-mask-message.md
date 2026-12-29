# R wide missing-cell notices follow the formula

## 1. Goal

When a wide R formula uses `responses(...)`, report that
spelling when unmeasured cells are kept or dropped.

## 2. Implemented

The R naming candidate reads the marker from the formula
for both notices. A `responses(...)` call reports response
and row cells. A `traits(...)` call keeps its existing
wording.

## 3a. Decisions and Rejected Alternatives

The notice reads the marker before the wide formula is
rewritten. Reading it before rewriting preserves the parser and stored fit fields.

## 4. Files Touched

`R/traits-keyword.R` and `tests/testthat/test-response-naming.R`
in the separate R naming candidate. RESP9 in the shared
acceptance ledger records the verification.

## 5. Checks Run

The R naming suite passed. The added tests check both
policies, both spellings, singular and plural counts, and
equality of the complete rewritten result. The genuine
JuliaCall smoke reported six kept cells under
`responses()`. All of its fit and post-fit checks passed,
including masked Poisson. The vocabulary article and the
`traits` and `gllvmTMB` references refreshed locally and
their link and naming checks passed.

## 6. Tests of the Tests

The warning match checks the actual function spelling and
cell count. The returned rewrite is compared independently
to establish that both paths keep or drop the same cells.

## 7a. Issue Ledger

RESP9 is checked in the public Julia workflow ledger.
This naming fix does not add an inventory key. The clean
R oracle stays at `217a2e6b3408e050da44018af4387ef4a8a3dc96`.

## 8. Consistency Audit

The alias works through the public R Julia-engine formula
call. The refresh keeps links to the combined reference
for `responses(...)` and `traits(...)`.

## 9. What Did Not Go Smoothly

The first interpolation made the plural suffix depend on
the length of the new label. The final notice chooses
singular or plural from the cell count itself.

## 10. Known Residuals

Other parser diagnostics have a separate message-cleanup
lane. The final two-site checks remain part of the
full-inventory acceptance.

## 11. Team Learning

When adding an alias, test visible messages on both
spellings as well as the fitted result.

Memory receipt: D-392 and the GLLVM wide notices and Gaussian simulation agent log.
Golden Set: four missing cells under both policies and both
spellings, one singular drop, and a fitted Poisson model
with six missing cells through genuine JuliaCall.

## 12. Cross-Product Coverage

The checked notice cases cover single or multiple missing
cells with both supported wide formula spellings.

`does NOT cover`

All message wording in R, all fitted model classes, or
final full-inventory acceptance.
