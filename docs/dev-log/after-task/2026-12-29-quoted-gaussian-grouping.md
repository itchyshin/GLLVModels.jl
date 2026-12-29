# Quoted wide Gaussian unit and cluster models

## 1. Goal

Fit the same supported grouped Gaussian models from long data and quoted
wide `responses(...)` formulas. Keep the matrix grouping interface and
make the prediction defaults clear in the paired guide.

## 2. Implemented

The ordinary Julia wide formula accepts one rank-one latent unit effect
and one or two independent cluster terms on complete, unweighted
Gaussian data. It uses explicit group selectors and passes the
response matrix and unit labels into the existing Gaussian grouping
fitter. The guide shows both layouts in R and Julia with a shared
downloadable example.

The README quick start puts both layouts in one executable example.
Its regression now reads convergence, rank, counts, likelihood,
variance shares and covariance from the ordinary fitted calls.

## 3a. Decisions and Rejected Alternatives

Require an explicit intercept and a loading-only unit term
`latent(..., d = 1, unique = false)` for this route. Cluster terms
must name distinct data columns. Leave the existing standalone
independent formula and matrix grouping entry points available.

## 4. Files Touched

`src/r_api.jl` and `src/r_api_independent_gaussian.jl` admit the
formula. The focused grouping test and paired R and Julia oracle
scripts check it. The Julia guide, API help, README and site navigation
link the worked example and CSV.

## 5. Checks Run

The initial scratch proof passed 55 assertions. The repository regression
passed 78 assertions in scratch, including the reordered response
columns, grouping terms and reversed unit rows. On the 192-cell fixture,
quoted Julia and native matrix grouping produce identical fits for the
checked response order and design. The Julia likelihood differs from
pinned R by 2.15e-9, and the largest gap in keyed conditional predictions
is 1.60e-6. Both Julia guide calls and both R guide calls report about
-271.9940.

The live Julia checks passed 244 assertions, including the 24 README
checks and the pinned one- and two-cluster oracle checks. Both pinned R
and R naming-candidate oracles verified the exact wide formulas.

The local Julia site passed 39 pages, 26 navigation routes, the public
help link and the byte-identical CSV download. Its 679 input hashes
matched. The R site remains at 369 HTML pages with 382 matched inputs.

The repaired candidate before this addition ran all four package shards in
96.8 minutes on 3,043 exact source and test inputs. The outer suites reported
335,698 passes, nine failures and 100 broken assertions. A separate README
test reached four stale field assertions. The README repair passed 24
checks in scratch and 24 on the live candidate. The remaining failures are the reproduced numerical
assertions and the matrix ridge-path case owned by draft #2282.

At exact newer Julia main `ae8e5ac76c5cae24b661974f7d1194ac09e6ab59`,
the phylogenetic Poisson canary passes. Seven other numerical assertions
still fail on Julia 1.13.5. The exact main comparison passed 506 assertions.

## 6. Tests of the Tests

Reorder the responses, data rows and independent terms, then compare
against the native matrix fit with the same input order. Check named
group incidences before comparing fitted means. Invalid selectors,
duplicates, missing values and unsupported controls must fail at
the ordinary formula call. Verify the download through the rendered
link.

## 7a. Issue Ledger

The pinned R reference remains
`217a2e6b3408e050da44018af4387ef4a8a3dc96`. The local Julia base is
`f2655ddc089f1619e3d5a03acbbef1c1f2571f16` plus the parity changes.
The package and grouped receipts are in
`../gllvm-runtime/package-postrepair-final-1228/` and
`../gllvm-runtime/paired-gaussian-clusters-1228/`.

## 8. Consistency Audit

Independent review checked dispatch specificity and asked for a fit
with nonalphabetical responses and reversed rows. The new regression
covers those cases. The guide describes the R conditional default and
Julia's explicit `re_form = :all` for the fitted group effects.

## 9. What Did Not Go Smoothly

R's formula update rewrote the intercept when the third grouping term
was appended. The oracle now preserves the exact wide formula structure.
The original README regression read implementation fields from a
matrix fit. The revised test checks the current public result.

## 10. Known Residuals

The new route covers the verified complete Gaussian intercept model.
Other ranks, offsets, weights, predictor terms and omitted group selectors
are outside this formula route. The package and parity gates remain open. The grouped route and README
changes follow the frozen package snapshot. Seven snapshot inputs changed,
one fixture was added and 3,036 inputs still match. The newer-main Poisson fix was checked separately from the local
parity base.

## 11. Team Learning

A matching fit likelihood alone does not check response order or tier
identity. Compare named incidence vectors and the keyed fitted grid as
well. In R, test any proposed transformation of a formula's algebraic
syntax through the public fitter.

Golden Set: the three-tier Gaussian fixture, the one-cluster admission
test, the reversed-layout regression, and the clean paired README fits.

## 12. Cross-Product Coverage

The label `does NOT cover` applies to interval calibration, unsupported
group formulas and DRM models.
