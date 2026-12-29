# Wide Gaussian loading constraint suggestions

## 1. Goal

Match pinned R's single and multi-method constraint suggestions through
the ordinary wide Gaussian fit. Compute Wald retention with the
same fixed-effect design used for estimation.

## 2. Implemented

Julia's wide Gaussian fit now supports the checked structural,
varimax threshold and Wald-retention suggestions. The named matrix
preserves response and factor labels. The comparison reports pin
counts and recommends the highest-ranked requested method.

## 3a. Decisions and Rejected Alternatives

Centering the responses alone left the observed information
non-positive-definite in the existing no-design calculation.
Passing the retained fixed-effect design produces positive-definite
information and matches the four R pins. Existing native Julia
calls retain their historical inputs and defaults.

## 4. Files Touched

The retained design reaches the Wald helper in
`src/confirmatory_lambda.jl`. The wide methods are in
`src/r_api_extractors.jl`. Paired tests and the guide examples
exercise the public calls.

## 5. Checks Run

Both R installs produced 19 byte-identical output files. All 113
paired and 169 native assertions passed. The paired test checks
the fitted likelihood, complete pin matrices, status notes and
recommendations. A centered, zero-mean Julia refit with the
default structural suggestion matched the R exploratory likelihood.

Both tutorial examples ran and rendered. They matched eight
constraint cells on four response rows and recommended
`wald_retention`.

The local Julia site passed 53 source hashes, 39 pages, 25 navigation
targets, the paired guide and the existing R reference.

R pin `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
Julia base `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.
Reference main `36dde4a1a6b024b360dea3f23d1d3f5eb97668bd`.

## 6. Tests of the Tests

The fixture compares the positions and values of pins, independently
of pin counts. It changes the Wald threshold and retention probability,
and requests a method twice to check summary order and duplicate
elimination. The refit checks that the named matrix can be used.

## 7a. Issue Ledger

Two new cases bring the ledger to 827 scoped cases across 140 of
284 entries. Another 144 have no scoped case. Both deletion controls
passed.

## 8. Consistency Audit

Both worked examples use a wide exploratory fit before requesting
suggestions. The guide records the free-entry representation,
`NA` in R and `NaN` in Julia. The Julia usage hint uses its ordinary
matrix entry point for a centered, zero-mean refit.

## 9. What Did Not Go Smoothly

The first refit passed uncentered responses into the confirmatory
route. The resulting likelihood comparison mixed a fixed-mean fit
with a zero-mean fit. The verified refit uses the exploratory fit's
centered response matrix.

## 10. Known Residuals

The named suggestion is verified for a complete shared Gaussian
unit tier. Wide profile-retention refits with a fixed design,
within-unit suggestions and formula-only R arguments remain open.

## 11. Team Learning

Use the fitted design when reconstructing an observed-information
matrix. A harmless-looking centering step cannot recover covariance
for fixed-effect coordinates omitted from the objective.

Memory receipt: D-392 and retained-design Wald suggestion evidence.
Golden Set: nonalphabetical labels, an exact structural pin,
custom retention, and agreement on the recommended method.

## 12. Cross-Product Coverage

Wide structural and point suggestions, the checked Wald report and
its default recommendation, plus the native regression tests.

`does NOT cover`

Wide profile refits, other response families or full-inventory parity.
