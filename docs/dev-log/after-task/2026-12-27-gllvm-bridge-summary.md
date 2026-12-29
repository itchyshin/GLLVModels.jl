# Summary and tidy reports for the R Julia engine

## 1. Goal

Read the checked R Julia-engine summary and point-estimate tables
through ordinary Julia calls on the same fitted models.

## 2. Implemented

The explicit `rule = :gllvmtmb_julia` supplies a structured
`summary` and named-column `tidy` results for the checked complete
wide Gaussian and complete or masked Poisson fits. The report
prints the header, means, loadings and correlation at a chosen
precision.

## 3a. Decisions and Rejected Alternatives

Count measured cells for the Poisson summary and BIC. The
latent SD rows use only the shared loadings. The Gaussian report's
covariance includes observation residual variance, and the Poisson
report uses the link scale. The fixed-effect table represents
unavailable standard errors using Julia's numeric `NaN`.

## 4. Files Touched

The ordinary API, two paired oracle scripts and a Julia
regression test cover the new option. The API reference, paired
guide, README and inventory document the checked models.

## 5. Checks Run

The pinned R build and response-naming candidate each fitted
three models through JuliaCall and produced 33 identical
reference files. The Julia comparison passed 150 assertions.
The complete fixtures have 400 measured cells each. The masked
Poisson fixture has 394.

The 12 new Julia regressions and 794 neighboring post-fit checks
passed. Both exact tutorial blocks ran in fresh R and Julia sessions
and matched point estimates within 9.4e-14. The local Julia build
rendered 39 pages, passed 25 navigation targets, and showed the
paired examples and Poisson help entries. The two changed R help
pages also rendered in a targeted pkgdown check.

R pin `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
Julia base `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.
Reference main `36dde4a1a6b024b360dea3f23d1d3f5eb97668bd`.

## 6. Tests of the Tests

The two Poisson tables compare explicit training masks with the
same missing rows represented as Julia `missing`. The printed
report was tested at two and three digits. Fixed effects, latent
SDs and the empty cutpoint table have distinct column checks.

## 7a. Issue Ledger

The inventory gained nine cases across three keys and now has
878 cases across 164 of 284 keys. Both deletion controls passed.
The remaining fit classes and previously untested methods stay open.

## 8. Consistency Audit

The Gaussian summary remains available without a rule. The
ordinary Poisson summary still returns its concise string. The
explicit R Julia-engine `tidy` rule directs interval requests to
the documented Wald call.

## 9. What Did Not Go Smoothly

The exploratory reader flattened the R header matrix, which
repeats scalar fields once per fitted response. The final
comparison reads those scalar values from the first row and
checks the full family column separately.

## 10. Known Residuals

The tests cover the displayed sections and values with spacing
normalized. The opt-in report covers the three fixtures above.
Additional model classes and fit-time interval payloads
need their own evidence.

## 11. Team Learning

Compare the count in the report to the fitted response mask.
Counting the matrix dimensions would give 400 instead of 394
and change BIC on the measured Poisson likelihood.

Memory receipt: D-392 and the ordinary Julia workflow decision.
Golden Set: three genuine JuliaCall summaries with paired tables.

## 12. Cross-Product Coverage

This verifies the checked Gaussian and Poisson report routes.

`does NOT cover`

Other Julia-engine fit classes, all R summary variants or
the full parity inventory.
