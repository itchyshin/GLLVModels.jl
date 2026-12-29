# Zero-inflated family links and wide fitting

## 1. Goal

Match pinned R link spelling and fit admission for the three
zero-inflated families. Fit the same complete wide data through
ordinary Julia `gllvm` and R `gllvmTMB()`.

## 2. Implemented

The Julia family constructors accept exact R link names as strings and
Julia symbols. The native link objects and defaults still work. A
recognized link that the model cannot fit is carried in a descriptor
until ordinary `gllvm` checks admission. The quoted formula accepts
`responses(...)` with one loadings-only latent term. The binomial route
uses success/failure pairs and the fitted per-cell trial counts.

## 3a. Decisions and Rejected Alternatives

Pinned R permits nine recognized link names when constructing a family.
The model fits Poisson and NB2 with log and binomial with logit.
Preserving this distinction lets a constructor record a link without
ever routing it to a different likelihood. Existing Julia link objects
still check admission at construction.

## 4. Files Touched

The family name and link handling live in `src/families/zi_twin.jl`.
The ordinary formula and matrix entry points validate fit admission.
`src/r_api.jl` routes complete wide panels through the existing fitters.
The paired oracle is `tools/r_oracle/zi_current_pin.R` and `.jl`.
The parity guide, API page, response-family guide and README show the
supported calls.

## 5. Checks Run

Both R builds returned byte-identical reference files. All 158 focused
checks passed. The checks cover constructor and fit refusals, six wide
and matrix formula fits, structural-zero probabilities, NB2 dispersion,
and loading covariance independent of column sign.

All 220 existing zero-inflated, post-fit and formula checks passed. Another
42 grouped-binomial checks passed on the complete pinned fixture bundle,
including mixed trial counts with missing measurements.

The exact R and Julia guide blocks executed in fresh processes and
rendered locally. Their three likelihoods matched within 1.1e-8 and
their structural-zero probabilities within 4.5e-6. Julia's tutorial
process had neither R nor Rscript on its search path.

The local Julia site verified 46 exact source hashes, 39 HTML pages and
25 navigation targets. The new paired guide, its API and family-guide links,
and the existing R family references passed.

The R pin was `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
The Julia base was `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.
Reference main was `36dde4a1a6b024b360dea3f23d1d3f5eb97668bd`.

## 6. Tests of the Tests

The wide and matrix Julia calls return the same fit on each fixture.
The paired check also evaluates the Julia likelihood at the exact
R fitted coordinates. Unfit descriptors are checked through both
formula entry points. Missing cells and incomplete binomial count pairs
are refused by the complete wide route.

## 7a. Issue Ledger

Six new cases bring the ledger to 777 scoped cases across 132 of 284
inventory keys. The export and S3 deletion controls passed. Another
152 keys have no scoped case.

## 8. Consistency Audit

The examples use `responses(...)`, a `unit` column, and an explicit
`unique = false` in both packages. The R oracle verifies the earlier
`traits(...)` spelling on the clean pin and the preferred spelling
on the local candidate. Separate trial-alias and curvature work stayed
in its own lineage.

## 9. What Did Not Go Smoothly

A follow-up prediction probe exposed two distinct problems. For grouped
binomial, pinned R reports the structural-zero-adjusted success
probability while Julia's ordinary response prediction reports expected
successes. The largest difference was 5.15 and fell below 5.3e-6 on
the same scale. NB2 used the same count scale in both packages but the
independently fitted means differed by up to 3.90e-4, exceeding the
pilot's 2e-4 absolute tolerance.

## 10. Known Residuals

The verified fitting route uses complete panels and a single latent
dimension on the paired fixtures. Masked fits and post-fit prediction
differences need separate coverage. At the same fitted R parameters,
the Julia conditional means agree with R to within 6.4e-9 after using
the same scale for grouped binomial. The NB2 shared-point response gap
was 8.6e-10. This locates the larger NB2 gap in the independently fitted
points rather than the response transformation on these data.

## 11. Team Learning

Constructor acceptance and fitness for a specific likelihood are
separate checks. Compare the fitted link and likelihood after
verifying the name.

Memory receipt: D-392 and the zero-inflated link and wide fit evidence.
Golden Set: string and symbol links, an accepted descriptor with an
unfit link, grouped trials, and covariance under equivalent loadings.

## 12. Cross-Product Coverage

Complete rank-one Poisson, NB2 and grouped binomial zero-inflation fits
with an intercept-only structural-zero component.

`does NOT cover`

Masked panels, new-data prediction, or interval calibration.
