# Fitted missing-response reports for Poisson

## 1. Goal

Match pinned R's keyed point predictions for missing counts under
ordinary Poisson log-link Laplace fits in both data layouts.

## 2. Implemented

Wide `gllvm` retains the fitted grid when given a missing-response policy.
Long `gllvm` retains it with `keep_data = true`. The measured counts are
fitted with the native Poisson likelihood. The point report follows the
input's source row order and uses its wide stack for the model row.
`predict_missing` defaults to the log mean and can return expected counts.
An explicit drop policy gives a typed empty report. A request for standard
errors is refused on either policy.

## 3a. Decisions and Rejected Alternatives

A new private formula fit carries labels and row order around the native
Poisson fit. The existing native constructor stays available, including
its positional callers. Draft #2259 changes count storage on that type.
Established calls return the same type and use the same fitter as before.

The new report follows Julia's native response vocabulary. For wide data,
`format = :r_table` selects R's `trait` report column. It keeps Julia's
label types. Long output reuses the label column supplied by the caller.

## 4. Files Touched

The ordinary formula methods are in `src/formula.jl` and `src/r_api.jl`.
The retained fit and report are in `src/r_api_poisson_missing.jl`.
The paired oracle is `tools/r_oracle/poisson_missing_report`. The local
parity guide teaches both formulas and uses the existing count table.

## 5. Checks Run

All 206 paired Julia checks and 48 neighboring Gaussian checks passed.
Pinned and naming-candidate R fixtures are byte-identical. The exact
paired guide ran in clean sessions, with R absent from the Julia PATH.
The two guide predictions agree within 3e-7 and both fits count 118
measured cells.

The Julia site rendered 39 pages, and all 25 navigation targets passed.
The local R naming candidate passed its existing 369-page audit.

R oracle `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
Julia base `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.

## 6. Tests of the Tests

All eight fitted combinations use the same source data. Checks distinguish
the 355 counted cells, including 82 measured zeroes, from five missing
cells. One unit has no measurements. The report compares source and
model row keys separately. The fixed-only fit also matches the exact
likelihood and satisfies the stopping tolerance at the fitted point.
Pinned R and Julia both refuse standard errors under both response policies.

## 7a. Issue Ledger

Added scoped fitting and missing-response report cases. The inventory has
940 cases across 178 of 284 keys. Both deletion controls passed.

## 8. Consistency Audit

Wide and shuffled long fits match in likelihood and report the same
predictions by key. The neighboring Gaussian missing-response routes
still pass their regression. Read-only checks show the active draft's
Poisson storage is outside the changed code. The full Julia core and
package suites remain open.

## 9. What Did Not Go Smoothly

The first Julia run used an environment without the resolved dependencies.
The lane's existing test environment loaded them. A first comparison to the
analytic rank-zero means assumed optimizer precision below 1e-12. A direct
likelihood calculation and a score check against the optimizer's 1e-5
tolerance verify the intended result.

## 10. Known Residuals

This route is checked on unweighted ordinary Poisson intercept models
with loadings only. Post-fit label columns keep their Julia types.
A 32-check pilot verified the native masked NB2 predictor, with one
dispersion per response. Its public formula report remains open.

## 11. Team Learning

One fitted model can have row numbers from the input table and row numbers
from its rectangular response grid. Match both keys independently and
include an observed zero in the missing-response fixture.

Memory receipt: D-392 and the GLLVM route manifest.
Golden Set: both input layouts, both response policies, rank zero and
rank one, a measured zero and a fully unmeasured unit.

## 12. Cross-Product Coverage

The tested scope covers retained and dropped points on the log and
expected-count scales for both ordinary Poisson formula layouts.

`does NOT cover`

Weighted or offset Poisson response reports, structured fits, AGHQ, other
count families, or uncertainty intervals.
