# Training design across fitted R Julia-engine families

## 1. Goal

Check the remaining family classes for the training frame, fixed-effect
matrix and fitted terms on real R JuliaCall fits.

## 2. Implemented

Bare Beta, NB1, NB2, Gamma, ordinal and complete mixed-family fits now
use the existing training-design rule. The explicit bridge option
reproduces R's missing-training-data refusal. Native calls still raise
`MethodError` on these bare fits. Retained fits supply their measured
training design through the native accessors.

## 3a. Decisions and Rejected Alternatives

The R bridge returns a response input and mask, while the S3 accessors
require the outer object's formula and data. Check the absence of
those exact fields and the public condition on the returned object.
This applies independently of fit health and response-row count.

## 4. Files Touched

The ordinary Julia accessors, their two R oracles and Julia regressions,
the public guide and API help, and the parity records document the
verified family classes.

## 5. Checks Run

Both genuine R JuliaCall builds returned 21 identical condition records.
The Beta and ordinal fits measured 714 cells, the two grouped-binomial
links measured 394 cells, and the two complete mixed layouts measured
240 cells. All 88 additional Julia assertions and 516 retained scalar
regressions passed. The ledger and
both deletion controls passed with 1,311 verified cases across 275 of
284 API keys.

## 6. Tests of the Tests

The R oracles verify the actual JuliaCall source, measured count and
specific training-data error. The Julia regression compares the error
and separately checks the default call. Each pair uses the same source fixture and its saved input can be
compared across the two R builds. The source reader check passed.

## 7a. Issue Ledger

DS70 has actual fit evidence for each admitted scalar family and a
complete mixed-family model. The nine assigned API keys keep their
existing owners.

## 8. Consistency Audit

Rose approved closure of the bridge family gate and found no competing
package methods on the added fitted types. All three accessors use the
shared validator. The package
input comparison binds the 22 paths changed since the frozen suite to
matching focused or reader receipts. The final integrated verification
remains open.

## 9. What Did Not Go Smoothly

The first R probe passed the internal label `"ordinal"` to
`gllvmTMB()`. Replacing it with the public constructor
`ordinal_logit()` reached fitting and gave the expected report.

## 10. Known Residuals

The new Julia methods change method introspection on bare types.
The default calls still give the same exception. Broader native
training-frame and replay gates remain open.

## 11. Team Learning

A returned object can predict using a saved input matrix even when it
cannot answer a training-design query. Check each public access point
on the same object.

## 12. Cross-Product Coverage

The five new scalar cases use rank one and response include. The mixed
model uses complete data in both layouts. The scope label
`does NOT cover` applies to mixed-family response masks, structured
predictor variants, and native replay.
