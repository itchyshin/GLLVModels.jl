# Named Gaussian loading rotations and tables

## 1. Goal

Match R's loading rotations and rotated tables for ordinary wide
Gaussian fits through the public Julia workflow.

## 2. Implemented

The fitted wide object now supplies its responses and design to
`rotate_loadings` and `extract_rotated_loadings_table`. Their
report uses named responses, unit rows and latent axes. A shorter
anchor vector or a missing entry selects the default sign anchor
for the remaining axis. The unrotated report preserves its
fitted axis order and signs.

## 3a. Decisions and Rejected Alternatives

The native Julia matrix calls still use their positional contracts.
The named fit methods share that rotation calculation. Standardized
tables divide the rotated loadings by the fitted unit-level
response standard deviations. Axis variance and shares still
come from the raw rotated loadings.

## 4. Files Touched

The shared calculation and ordinary wide methods are in
`src/postfit_tables.jl` and `src/r_api_extractors.jl`.
The paired fixtures are `tools/r_oracle/loadings_rotation.R`
and `.jl`. The parity guide includes a partial-anchor example.

## 5. Checks Run

The R pin and naming candidate produced 26 identical files.
257 paired assertions passed on rank-one and rank-two fits.
They compare likelihood, raw and standardized loading tables,
unit scores, anchor names, refusals and preservation of the
product of scores and loadings. The native rotation and post-fit
suite passed 812 checks.

The paired tutorial ran in fresh sessions and rendered. It checked
eight named rows and 32 numeric values, with a largest gap of 6.19e-6.

The local Julia site verified 52 source hashes, 39 pages,
25 navigation targets, the paired guide and the existing R reference.

The R pin is `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
The Julia base is `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`
and reference main is `36dde4a1a6b024b360dea3f23d1d3f5eb97668bd`.

## 6. Tests of the Tests

The rank-two input puts responses in nonalphabetical order.
An explicit second-axis anchor and a missing first-axis anchor
check that signs belong to the returned axes. An oblique rotation
keeps the score-loading product even though its rotation matrix
is nonorthogonal. Default options cannot reorder the output for
the unrotated wide call.

## 7a. Issue Ledger

Two new cases bring the ledger to 825 scoped cases across 138 of
284 entries. Another 146 have no scoped case. Both inventory
deletion controls passed.

## 8. Consistency Audit

The tutorial uses the ordinary Julia fit and supplies a short vector
of response names. The R example uses the same responses and latent
rank. The native Julia tests still check explicit positional anchors
and their original integer-index output.

## 9. What Did Not Go Smoothly

A rank-one test first read Julia unit IDs as floating-point numbers.
The R table labeled those integer IDs without a decimal point.
The paired fixtures now use integer IDs on both sides.

## 10. Known Residuals

This named report covers the verified one-tier Gaussian fits.
Named rotation of within-unit axes and non-Gaussian fits remains open.
The reports cover point estimates.

## 11. Team Learning

Test both the rotated loadings and the inverse transformation on
scores. For an oblique rotation, comparing implied covariance as
a raw loading Gram can give the wrong conclusion.

Memory receipt: D-392 and the paired Gaussian rotation evidence.
Golden Set: nonalphabetical labels, partial anchors, an oblique
score transformation and raw versus standardized loadings.

## 12. Cross-Product Coverage

Named wide Gaussian unit rotations and tables for ranks one and two.

`does NOT cover`

Within-unit or non-Gaussian named rotation reports, rotation uncertainty
or the full parity inventory.
