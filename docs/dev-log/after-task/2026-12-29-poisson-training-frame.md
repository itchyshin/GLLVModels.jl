# Retained Poisson training data and paired reader layouts

## 1. Goal

Recover the measured training frame, fixed-effect design and terms from
ordinary retained Poisson fits in both layouts. Show both layouts in the
Julia community vignette and the R insect-count article.

## 2. Implemented

The Poisson methods read the existing retained fit. They restore
original long input order and preserve wide response column order.
The frame and terms retain the long measurement name. For wide data,
`format = :r_table` returns the legacy names at the R pin.

## 3a. Decisions and Rejected Alternatives

The measured frame excludes unmeasured cells under both missing
policies. It keeps measured zeros. Retention continues to be opt-in
for the ordinary wide and long examples. No additional data are
retained by the plain Poisson fitter.

## 4. Files Touched

The retained fit and long constructor are in
`src/r_api_count_missing.jl` and `src/formula.jl`. The paired test is
`tools/r_oracle/poisson_training_frame.{R,jl}`. Reader changes are in
`docs/src/gllvmtmb-parity.md`, `docs/src/vignettes/community-abundance.md`,
and the naming candidate's `vignettes/articles/response-families.Rmd`.
The parity ledger, check log and lane checkpoint record the evidence.

## 5. Checks Run

The R pin `217a2e6b3408e050da44018af4387ef4a8a3dc96` matches 297
source and installation files and the archived shared library.
Pinned and naming-candidate R reproduced 18 byte-identical files.
Julia 1.13.5 passed 89 paired checks on the shuffled fixture on explicit drop and include
and the tested omitted-retention call. The 206 neighboring
missing-response checks passed. The clean training guide examples
agree in log likelihood within 6.37e-10.

The community page's seven exact code blocks passed 17 checks.
The R count article ran Poisson and NB2 in both layouts on 600
observations per model. The fitted designs, predictions and
likelihoods match within each family. Pinned R reproduces the
output using the compatibility spellings.

Documenter ran locally with deployment disabled. The audit passed 39
Julia pages, 26 navigation targets and 679 source hashes. The paired
guide, the community vignette and all three help entries appear in the
HTML. The R candidate site has 369 pages and matches all 382 source
inputs. The rebuilt article keeps its earlier NB2 heading link. Logs
are in `../gllvm-runtime/poisson-training-frame-1229/` and
`../gllvm-runtime/r-poisson-layout-1229/`.

## 6. Tests of the Tests

The paired inputs contain 355 measured cells, including 82 zeros,
plus five missing cells. One unit has no measurements. The reversed
wide response order tests design columns. Independently shuffled
wide units and permuted long rows check each layout's row order. Mutating the returned frame or matrix
leaves the next result intact.

## 7a. Issue Ledger

Six scoped cases extend existing frame, matrix and terms registrations.
The validated inventory now has 1,235 scoped cases on 273 of 284
keys. TF3, DOC97 and the full acceptance gate remain open.

## 8. Consistency Audit

The R numeric matrix matches the Julia fitted design entry for entry.
On the same fit, the new Julia matrix projects the response intercepts
back to the selected observations. The guide separates row order from
response column order. The legacy non-retained Poisson fit still
refuses the three training-data accessors.

## 9. What Did Not Go Smoothly

The first Julia regression used a rank-zero wide formula without
retention in the legacy control. That interface requires a latent term.
The corrected control uses the supported rank-one plain fit.

## 10. Known Residuals

The broader fitted class inventory and remaining worked layouts still
need verification. The full package sweep has not been run on this
candidate.

## 11. Team Learning

A frame with the right number of rows can still have the wrong order.
Permute input rows and response columns independently before checking
reported designs. ReproGraph carried the unchanged R site pages
forward and checked the changed article independently. D-392 and the
lane preflights guided the public spelling and ownership.

## 12. Cross-Product Coverage

This checkpoint covers retained unweighted Poisson likelihood fits
with response intercepts and the worked layout pairs. It does NOT cover
weighted or predictor-dependent Poisson training frames, missing
predictors, variational fits, embedded JuliaCall admission, or
confidence interval calibration.
