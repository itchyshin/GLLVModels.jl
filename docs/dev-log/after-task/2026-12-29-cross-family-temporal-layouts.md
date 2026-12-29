# Wide and long mixed-family and temporal examples

## 1. Goal

Run both layouts in the existing gllvmTMB articles on mixed-family
correlations and temporal covariance. Use the same observations,
controls and scientific targets in each pair.

## 2. Implemented

The mixed-family article now fits both the five-family model and its
non-ordinal summary subset in wide and long data. The temporal
article now runs wide companions for the independent and
full-covariance AR1 fits and for OU. The existing rank-one AR1 pair
still uses the same 27 measured cells.

## 3a. Decisions and Rejected Alternatives

The mixed-family wide formula names its family for each column.
The long formula keeps the family column and the `response` and
`unit` selectors. The guide still uses the non-ordinal subset for
the residual-augmented multiple correlations. The pinned ordinal
refusal is a support limit. The wide OU call takes the same elapsed
values as the long formula.

## 4. Files Touched

Local R response-naming commit `4868b13e` changes
`vignettes/articles/cross-family-correlations.Rmd` and
`vignettes/articles/temporal-ar1.Rmd`. The Julia project's DOC97
ledger and this report carry the verification receipt.

## 5. Checks Run

The exact mixed-family examples compare 15,000 original responses
for the full model and 12,000 for the subset. The fitted grids
contain 18,000 and 15,000 likelihood rows because each nominal
response has two contrast rows. Both pairs converged.
The largest likelihood gap was 5.61e-9, fitted link gap 6.13e-6,
shared covariance gap 4.57e-6 and predictor-effect gap 1.73e-6.
The subset's multiple correlations agree within 1.55e-7 and the
contrast correlations within 4.61e-7.

The four temporal pairs agree on all 27 measured cells and nine
time states per pair. Likelihood, fitted response, intercepts,
time parameters and covariance agreed within 1.51e-10. The same
time points appear under their original series labels. The archived
R run with legacy spelling reproduced the same comparison values.
The R article render check matched 382 inputs and all 369 HTML
paths. The figures on both pages match their previous versions
byte for byte.

## 6. Tests of the Tests

The temporal report preserves the series and actual time values.
The first comparison saw different data-frame row names. Joining
by series and time checks the state identities while allowing each
layout to retain its own display order. The mixed-family comparison
checks the original categorical observations before expanding the
fit to contrast rows. Both five-family fits give the same typed
ordinal refusal for the automatic summary.

## 7a. Issue Ledger

These are two DOC97 article receipts. The remaining site-wide
examples and final builds retain their original acceptance gates.

## 8. Consistency Audit

Rose checked the article claims, canonical formulas and rendered
links against the fitted reports. The historical temporal refs
already carry earlier reader edits, with no new matching companions.
The actual time states, row identities and invariant covariance
provide stronger evidence than formula spelling alone.

## 9. What Did Not Go Smoothly

The shared likelihoods could have concealed a swapped nominal
contrast or an incorrectly spaced temporal fit. The comparison
needed keyed response and time records. A stale ordinal explanation
also survived in a later paragraph and required a prose correction
and a final rerender.

## 10. Known Residuals

This work does NOT cover the remaining spatial or structured
worked models, broader inference calibration or the integrated
package release check.

## 11. Team Learning

Repeated observations can give a larger contrast grid than the
input response grid. Record both counts for nominal models. For
time models, compare fitted keys and elapsed values before
interpreting agreement between temporal parameters.

## 12. Cross-Product Coverage

The clean examples use the gllvmTMB naming runtime. The legacy
call replay uses the archived gllvmTMB pin. This report
does NOT cover new GLLVModels or DRM model behavior.
