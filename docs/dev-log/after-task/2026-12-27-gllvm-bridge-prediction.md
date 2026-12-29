# Training prediction and residual views for the R Julia engine

## 1. Goal

Match the pinned R Julia-engine training predictions, fitted
values and response and Pearson residuals for the checked
Gaussian and Poisson fits.

## 2. Implemented

`predict(fit; type = :link, format = :r_table)` gives the R
training table. `fitted(fit; format = :r_matrix)` labels
both axes of the fitted matrix. The explicit
`rule = :gllvmtmb_julia` on `residuals` requests response
residuals by default and also accepts Pearson residuals.
The Poisson calls take the original `y` and its mask.
Numeric and string Poisson unit labels are accepted.

## 3a. Decisions and Rejected Alternatives

The R-style layouts are opt-in. The native matrix and
randomized-quantile interfaces remain the defaults.
The R table keeps its historical column names and cell order.
The residual view keeps all cell positions and uses Julia
`missing` wherever the R method returns `NA`.

## 4. Files Touched

`src/r_api.jl` adds the public formats and Gaussian residual
rule. `src/r_api_diagnostics.jl` extends the existing Poisson
keyword residual method. The paired scripts are
`tools/r_oracle/bridge_postfit.R` and `.jl`. The API page,
README, paired guide and ledgers record the checked calls.
`tools/r_oracle/bridge_juliacall.R` runs the real embedding check.

## 5. Checks Run

The paired scripts passed 117 assertions. The largest
prediction and residual differences were 4.98e-14 and 1.51e-14. The
native Poisson diagnostics and Gaussian checks passed
59 and 75 assertions. Both exact tutorial blocks
rendered and matched on 400 cell keys and 1,200 values.
The largest difference was 4.45e-16.

The strict local Julia build verified 27 file hashes, 39 HTML
pages, 25 navigation targets, and the new API link. The
existing R Julia-engine reference passed.

Both R versions ran actual formula fits through JuliaCall
0.17.6 with RCall 0.14.15 and Suppressor 0.2.8 in a separate
resolved project. The clean pin and response-naming candidate
passed coefficient, likelihood, prediction, fitted value, and
residual checks on all three fits. The largest embedded
prediction difference was 1.40e-12.

The clean R pin was `217a2e6b3408e050da44018af4387ef4a8a3dc96`,
the Julia base was `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`,
and reference main was `36dde4a1a6b024b360dea3f23d1d3f5eb97668bd`.

## 6. Tests of the Tests

The paired checks compare ordered table keys, label-based
matrix lookup and the numerical values separately. The
Poisson mask includes two individual cells and one wholly
unmeasured unit. The native regression compares the contents
of the residual report through `diagnostic_table`.

## 7a. Issue Ledger

Nine cases bring the local ledger to 647 cases across
117 of 284 keys. The export and S3 deletion controls
passed. Another 167 keys have no scoped case.

## 8. Consistency Audit

The guide keeps `responses(...)` and `unit` in formulas.
It describes the pinned `trait` column only when reading
the explicit R table. The Poisson code shows where to
supply response and unit labels and the training matrix.

## 9. What Did Not Go Smoothly

The first residual method collided with the existing Poisson
keyword dispatch during precompilation. The R rule now uses
that existing dispatch. The first native regression compared
wrapper identities, so it now compares public tables. The
R naming candidate still prints `traits()` in the masked-fit
information message when called through `responses()`.

## 10. Known Residuals

Other families and structured fits still need checks.
The simulation-rank residual route remains open. A pilot
matched 1,185 seeded Gaussian draws within 9.33e-15,
then matched uniform rank residuals for 395 measured cells
within 5.56e-16.

## 11. Team Learning

Check input and fitted row order independently. The R
formula parser can reorder units by factor level. The
matched predictions can be compared after joining on both
unit and response labels.

Memory receipt: D-392 and the GLLVM Julia-engine training predictions agent log.
Golden Set: link and response scales, numeric and string
unit labels, complete Gaussian and Poisson, masked Poisson
and a wholly unmeasured unit.

## 12. Cross-Product Coverage

Wide single-axis Gaussian and Poisson training predictions
and fitted matrices, plus conditional response and Pearson
residuals. The paired Gaussian fit is complete and uses a
synthetic output mask for the residual check. The masked
Poisson fit uses the mask during fitting.

`does NOT cover`

Fresh prediction for the R Julia engine, other families,
or final full-inventory two-site acceptance.
