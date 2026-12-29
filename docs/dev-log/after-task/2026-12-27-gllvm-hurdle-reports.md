# Family and display for fitted hurdle models

## 1. Goal

Read the fitted family and display from ordinary Julia for the
checked R hurdle Poisson, NB2 and Beta rank fits.

## 2. Implemented

Fitted hurdle models expose `family(fit)` and a concise display.
The family report gives names and links in occurrence and
positive-response order. The display shows the measured cells,
measured groups, positive cells and joint log likelihood.

## 3a. Decisions and Rejected Alternatives

Count a group when it has at least one measured response.
Derive that count from the fitted mask rather than the positive
component or the supplied kernel labels. The Beta family report
returns the declarative delta metadata and omits R's embedded
family functions.

## 4. Files Touched

The formula fit and its reporting methods, paired R and Julia
oracle scripts, native Poisson regression, reference, paired guide
and README record the added behavior.

## 5. Checks Run

The pinned R build and the response-naming R candidate produced
36 identical files. The Julia oracle passed 99 checks and the
native hurdle batch passed 80 checks. The edge case returned
189 measured cells, 19 groups and 128 positive counts.

The exact R and Julia tutorial examples ran and displayed the
same 198 measured cells, 20 groups, 144 positive counts and
joint likelihood. The local Julia build rendered 39 pages,
passed 25 navigation targets and showed the paired reports
and family help.

R pin `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
Julia base `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.
Reference main `36dde4a1a6b024b360dea3f23d1d3f5eb97668bd`.

## 6. Tests of the Tests

One Poisson group has only measured zeros. Another is entirely
unmeasured. The display must retain the first group and drop the
second. The test also exercises the selected fit from blocked
cross-validation and the ordinary fit entry point.

## 7a. Issue Ledger

The six pinned family and print keys gained scoped evidence,
including an additional Poisson display edge case. The inventory
has 885 cases across 170 of 284 keys. Both deletion controls passed.

## 8. Consistency Audit

The display uses the joint likelihood, while its positive count
comes from the positive-response fit. Beta reports positive
proportions. The count families report positive counts.
The occurrence link remains first in each descriptor.

## 9. What Did Not Go Smoothly

The fit stored measured and positive counts but had no separate
measured-group count. Inferring groups from the positive fit would
miss a group with observed zeros. The wrapper now retains that
count at the public formula entry point.

## 10. Known Residuals

The tested structured fits use rank zero. The broader parity
inventory and other hurdle model classes remain open.

## 11. Team Learning

Use zero-only and entirely missing groups in the same fixture.
A shared row count can hide confusion about which groups entered
the occurrence and positive likelihoods.

Memory receipt: D-392 and the ordinary Julia workflow decision.
Golden Set: three hurdle family reports and five paired display cases.

## 12. Cross-Product Coverage

This verifies the checked structured hurdle fits and the
display of the selected Poisson blocked-CV fit.

`does NOT cover`

Higher-rank empirical validation, other hurdle model classes,
or stand-alone Beta family functions.
