# Wald reports for retained long Gaussian fits

## 1. Goal

Show the R Julia-engine Wald reports on both layouts and expose
the same labeled Gaussian report from an ordinary long Julia fit.

## 2. Implemented

The retained complete Gaussian formula accepts
`confint(fit; rule = :gllvmtmb_julia)`. It uses the fitted responses
and design and returns the residual SD and latent loading intervals.
The guide shows direct long Gaussian and Poisson fits in both
packages.

## 3a. Decisions and Rejected Alternatives

The Gaussian rule reuses the existing Wald calculation and bridge
selector. It keeps the report limited to complete ordinary
loadings-only fits with retained training data. Poisson still uses
the explicit response-by-unit matrix in fitted order.

## 4. Files Touched

The new rule is in `src/confint.jl` and `src/r_api.jl`. The paired
guide and confidence-interval reference describe data retention
and selector order. The regression is in
`tools/r_oracle/bridge_wald_long.jl`.

## 5. Checks Run

The live pinned R bridge probe reproduced the wide likelihoods
and all Wald bounds when the long factor levels used the same
response order as the wide formula. The final exact guides used
sorted response names. Both R builds produced the same tables.
All 22 focused and 35 neighboring Julia assertions passed. The
Julia interval bounds agree with the R reference within 5e-5.

## 6. Tests of the Tests

The wide example deliberately orders responses differently from
the sorted long formula. The guide specifies which response
each positional selector names. The tests preserve repeated names,
compare all interval bounds and verify the native fixed-effect rows.
A masked long Gaussian fit uses a numeric response placeholder,
so the bridge eligibility check reads the fitted measurement mask.

## 7a. Issue Ledger

The nine assigned keys remain open. The retained long Gaussian and Poisson checks add two verified
scopes to the existing Wald report and examples to DOC97.

## 8. Consistency Audit

The reader guide uses the exported fitting and interval methods.
The compatibility rule uses the existing Julia engine's Wald
matrix fields. The native Gaussian result continues to expose its
fixed-effect intervals.

## 9. What Did Not Go Smoothly

The wide fixture uses the order r3, r1, r4, r2. Long Julia formulas
sort the response labels, so the fourth loading refers to a
different response. The paired long checks use the same sorted
order in both runtimes. R carries the bridge method and status
as attributes. Writing those attributes into a table repeats the
same values on each row. The final test checks the Julia report's
single method and status against the distinct values in that table.

## 10. Known Residuals

The final integrated package checks and site builds remain pending.

## 11. Team Learning

A repeated numeric selector tests traversal and multiplicity. Use
the fitted response order to interpret positional loading labels.

## 12. Cross-Product Coverage

This checks complete long Gaussian and Poisson Wald reports. The
new Gaussian rule does NOT cover masked responses or other CI methods.
