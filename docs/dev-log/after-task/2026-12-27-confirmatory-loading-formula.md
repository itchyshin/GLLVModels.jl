# Confirmatory Gaussian loading profiles through the formula interface

## 1. Goal

Match the pinned R loading-profile workflow on a fitted, zero-mean
Gaussian model, using ordinary Julia calls with both data layouts.

## 2. Implemented

Julia's ordinary `gllvm` accepts an explicit unit-loading constraint
on the checked formula. Ordinary `loading_profile` profiles free
loadings and returns an SVG with the fitted estimate, likelihood-ratio
cutoff and available bounds. The formula fit exposes its zero-column
fixed design and the names of the fitted responses.

## 3a. Decisions and Rejected Alternatives

The formula method interprets `grid_extent` as the full width, in line
with R. Existing matrix calls keep their half-width convention.
All constrained refits use the existing matrix fitter. A pin that is
incompatible with a structurally zero loading is refused explicitly.

## 4. Files Touched

The public formula dispatch and its new confirmatory helper, shared
profile rendering, paired local scripts, native regression tests,
the parity guide, and the evidence ledger.

## 5. Checks Run

102 paired checks, 12 native checks, six legacy matrix checks and
797 adjacent Gaussian inspection checks passed. Separately generated
R and Julia grid coordinates differed by at most 4.1e-8. Profile
deviances differed by at most 3.0e-6 across those grids.

The R and Julia guide snippets each ran seven refits in clean
processes. Julia ran without R on PATH. The local audit checked the
source hashes, 39 Julia pages, 25 navigation targets and the existing
369-page R naming candidate.

R pin `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
Julia base `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.

## 6. Tests of the Tests

The fixed anchor and inadmissible strict-upper pin are explicit
negative controls. A failed middle refit splits the plotted curve.
A narrow grid gives no false bound, and a shared axis spans both
wide-grid panels.

## 7a. Issue Ledger

Added scoped cases for the `loading_profile` export and the profile
plot method. Deleting either an expected export or S3 registration
failed the inventory check. The ledger has 988 cases on 190 of 284
keys, leaving 94 without a scoped case.

## 8. Consistency Audit

Compared the plotted likelihood-ratio curves and bound locations
with pinned R. Rendered previews confirm the response and axis
labels, a shared vertical scale, and the omission of unavailable
bound markers. The private rendering changes also passed the
previous Gaussian inspection suite.

## 9. What Did Not Go Smoothly

Independent review caught a structural-zero pin that could be
accepted and an intercept label on the zero-mean design. Both are
now covered by native assertions. The formula profile also uses R's
per-entry likelihood baseline and axis-first selection.

## 10. Known Residuals

The public profile interval table is a separate task. The sorted
long fit grid still needs an explicit original-row check before
claiming prediction parity. Broader models and full package tests
remain open.

## 11. Team Learning

The same grid argument can mean total width or distance from the
center. Check actual sample coordinates before comparing curve
values. The interval marks need a bracketed crossing on each side.

Memory receipt: D-392 and the GLLVM route manifest.
Golden Set: equivalent layouts, retained fitted names, fixed anchor,
strict-upper refusal, clipped range and failed refit.

## 12. Cross-Product Coverage

Complete unweighted Gaussian unit fits with a single confirmatory
latent block, zero fixed mean and no diagonal unit term.

Does NOT cover formula prediction, loading interval tables, missing
data, other likelihoods, or unrelated matrix-profile PR work.
