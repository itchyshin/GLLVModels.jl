# Poisson exposures on retained rows

## 1. Goal

Fit a Poisson model with known log exposure through ordinary wide
and long formulas. Keep exposure aligned when an outcome is missing
or when prediction rows are reordered or repeated.

## 2. Implemented

The retained Poisson fit passes exposure to the existing likelihood.
Training predictions, conditional simulation and fixed-effect
uncertainty use the stored exposure. Fresh predictions accept the
original exposure column or a supplied `offset`. An unseen unit uses
its fixed predictor with the new exposure.

## 3a. Decisions and Rejected Alternatives

An explicit fresh offset takes precedence over the named column. The
training exposure must be finite even if the outcome is missing, so
the retained row still has a defined prediction. Exposure stays out of
the fixed-effect design because its coefficient is fixed at one.

## 4. Files Touched

The quoted formula routes and retained report methods live in
`src/formula.jl`, `src/r_api.jl` and `src/r_api_count_missing.jl`.
The public guide and its CSV show both layouts. The Julia regression is
`test/auto/test_retained_poisson_offset.jl`. The paired scripts are
`tools/r_oracle/retained_poisson_offset.R` and its Julia counterpart.

## 5. Checks Run

Pinned gllvmTMB at `217a2e6b3408e050da44018af4387ef4a8a3dc96`
and the R response-naming candidate produced identical references.
Julia passed 84 paired, 51 native and 26 neighboring assertions.
The masked fits used 397 measured counts across 400 retained
positions. The largest absolute training link gap was 1.999e-5.
Both seeded columns matched. Complete fits also checked fixed-effect
covariance and training SEs. Both guide snippets ran, and the six
link predictions agreed within 7.80e-6. The rendered standalone
guide contains both verified snippets and the exact input CSV.

## 6. Tests of the Tests

The guide repeats a known unit with an exposure raised by 0.7.
Both link predictions differ by exactly 0.7 to numerical tolerance.
The unseen unit probe agrees with the population predictor. Fresh
rows without exposure are refused, and the native residual test
checks the fitted Poisson CDF directly.

## 7a. Issue Ledger

Five scoped cases add evidence under existing keys. The nine
assigned keys retain their existing owners. PO9 records the
retained exposure check; the broader PO7 diagnostic gate is open.

## 8. Consistency Audit

Both formulas reuse the same Poisson likelihood and seed stream.
Stored predictors and the covariance replay use the same exposure
vector. Existing offset and retained prediction SE tests passed.
The local audit accepts the checked scope. Integrated signoff is open.

## 9. What Did Not Go Smoothly

The first paired check used a vector norm for an elementwise
tolerance. That made the threshold depend on the number of rows.
The current checks take the maximum cell error at the same
numerical tolerances and report that error for each fit.

## 10. Known Residuals

This report does NOT cover AGHQ, weighted long diagnostics,
pinned fresh simulation, or a full run of the integrated packages.
The paired inference check applies to complete fits.

## 11. Team Learning

Test exposure by changing it on a repeated key with the rest of the
row held fixed. Likelihood agreement alone misses a fresh predictor
that silently reuses the old exposure.

## 12. Cross-Product Coverage

The R oracle exercises ordinary gllvmTMB in its pinned native and
response-naming runtimes. Julia uses ordinary GLLVModels methods.
The Poisson exposure contract here is specific to GLLVM.
The paired check does NOT cover other families or compiler and
optimizer equivalence between R/TMB and the R JuliaCall bridge.
