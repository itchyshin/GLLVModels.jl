# Named confirmatory loading intervals and flags

## 1. Goal

Match pinned R's confirmatory Gaussian loading Wald intervals and
reliability flags without changing the existing Julia positional calls.

## 2. Implemented

The ordinary Julia fit accepts a named loading report with the fitted
response grid supplied as `y`. It exposes raw symmetric Wald,
unit-standardized symmetric Wald, and unit-standardized Fisher-z
intervals. The flag report accepts a confirmatory fit or a named
interval table and records overlap with the supplied null region.

## 3a. Decisions and Rejected Alternatives

Standardized estimates divide by the fitted unit SD. Their denominator
excludes the observation residual. A raw pinned loading has zero
standard error when the fitted information is positive definite.
On the standardized scale its uncertainty can still depend on
other loadings. A pinned row has a missing reliability flag.

## 4. Files Touched

The named public methods are in `src/r_api_extractors.jl`. Paired
tests are in `tools/r_oracle/loading_intervals.R` and `.jl`. The
parity guide adds a centered confirmatory fit and flagging example.

## 5. Checks Run

The pinned R and naming candidate packages produced ten
byte-identical files. All 114 paired and 224 native checks passed.
The centered confirmatory fit matched the R likelihood, and both
raw and standardized interval reports matched the pinned table.

Both tutorial code blocks ran and rendered. They matched eight
named rows, every flag, and 48 numeric values. The largest
difference was 1.30e-5.

The local Julia site passed 53 source hashes, 39 pages, 25 navigation
targets, the paired guide and the two existing R reference pages.

The R pin is `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
The Julia base is `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.
Reference main is `36dde4a1a6b024b360dea3f23d1d3f5eb97668bd`.

## 6. Tests of the Tests

The fixture tests intervals separately from point estimates and
checks both flag entry points. It distinguishes a missing bound
with a known non-overlap from one where overlap remains unknown.
It also exercises pinned rows, method and scale conflicts, and
zero fitted unit variance.

## 7a. Issue Ledger

Two new cases bring the ledger to 829 scoped cases across 142 of
284 entries. Another 142 have no scoped case. Both inventory
deletion controls passed.

## 8. Consistency Audit

The guide uses ordinary `gllvm` for the centered confirmatory
fit. The named report uses the R unit-variance convention.
The positional Julia report keeps its historical standardization
and integer indices.

## 9. What Did Not Go Smoothly

The first zero-variance test looked for a literal R phrase that
spanned a formatted line break. It now checks the substantive
standardization refusal. The Julia guard is checked separately.

## 10. Known Residuals

The named API is verified for the ordinary Gaussian confirmatory
unit tier. Profile intervals, mixed families and within-unit
named intervals remain open.

## 11. Team Learning

Compare the denominator independently of raw interval agreement.
Distinguish a pinned loading from a derived standardized quantity
that can vary with other loadings in the same response row.

Memory receipt: D-392 and the paired confirmatory loading evidence.
Golden Set: pinned and free entries, symmetric and Fisher-z endpoints,
unknown bounds and the zero-unit-variance refusal.

## 12. Cross-Product Coverage

Confirmatory Gaussian unit Wald intervals and reliability flags
on the verified raw and standardized scales.

`does NOT cover`

Profile coverage, other families, named within-unit intervals
or the full parity inventory.
