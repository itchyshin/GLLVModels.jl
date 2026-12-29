# Use response for predictions from wide fits

## 1. Goal

Use `response` in both languages when predicting from a wide fit.
Keep the fitted label spelling available for existing R calls.

## 2. Implemented

The local R candidate accepts `response` on a long new-data table
after a wide fit. It uses the fitted label column to build the design
and returns the requested column name. The paired tutorial now
passes the same `unit` and `response` keys to both packages.

## 3a. Decisions and Rejected Alternatives

The fitted label takes precedence when the caller supplies both names.
If a fitted predictor is already called `response`, the caller uses
the fitted label as a separate column. This preserves the meaning of
existing inputs and allows that predictor to pass through unchanged.

## 4. Files Touched

R method and help changes are in the naming candidate's
`R/methods-gllvmTMB.R` and `man/predict.gllvmTMB_multi.Rd`.
`tools/r_oracle/zi_prediction.R` adds comparisons of the two aliases
on the same fitted model. The parity guide replaces the old R
prediction column in the paired example.

## 5. Checks Run

The R candidate passes 116 local tests for prediction and naming.
The only warning concerns the legacy implicit `site` unit in an
existing test. The paired oracle checks all three zero-inflated
families on both scales, with and without fitted random effects.
Its 11 legacy projections are byte-identical to the clean R pin.
The R help page was rebuilt locally and documents the preferred label.

The R and Julia examples ran from clean sessions and rendered.
Three requested keys match exactly. Observed and fixed-only
probabilities agree within 6.4e-7 and 5.6e-7, respectively.
The Julia process had neither R nor Rscript on its search path.

The local Julia site passed all 47 source hashes, 39 HTML pages and
25 navigation targets. It renders the preferred label in both
examples and maintains both guide links.

The R source pin and candidate base are
`217a2e6b3408e050da44018af4387ef4a8a3dc96`.
The Julia base is `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.
Julia reference main is `36dde4a1a6b024b360dea3f23d1d3f5eb97668bd`.

## 6. Tests of the Tests

The alias comparison uses the same fitted parameters and checks whole tables.
This verifies scale, keys, duplicates and row order independently of the
two engines' fitted estimates. The refusal test also changes the response
label to one absent from training.

## 7a. Issue Ledger

The naming case brings the ledger to 789 scoped cases across 132
of 284 inventory keys. Another 152 keys have no scoped case. The
pin and both deletion controls passed.

## 8. Consistency Audit

The paired guide uses `responses(...)` to fit and `response` to
predict. It identifies the old spelling for users of the pinned R
version. The renamed response label has no effect on fit admission
or the default training return layout.

## 9. What Did Not Go Smoothly

The first adjacent test run did not load the package test environment.
Two tests that call a private helper could not find it. With the
installed package's test environment loaded and the local tests
enabled, the regression selection passed.

## 10. Known Residuals

The exact R reference rebuild covered the affected help topic.
Full site verification remains an inventory-wide gate. A separate
scratch test reproduced pinned R's residual CDF bounds at shared
parameters within 4.6e-10 and seeded uniforms within 4e-10.
The public Julia residual method remains open.

## 11. Team Learning

Check aliases on the same fit before comparing independently fitted
models. Include a collision test when a label can also be a predictor.

Memory receipt: D-392 and the matched wide prediction label.
Golden Set: fresh response alias, fitted-label precedence, and predictor collision.

## 12. Cross-Product Coverage

R native Gaussian prediction and the paired Poisson, NB2 and grouped
binomial zero-inflated wide prediction fixtures.

`does NOT cover`

Other model tiers, prediction uncertainty, Julia residual parity or
the final full-inventory site builds.
