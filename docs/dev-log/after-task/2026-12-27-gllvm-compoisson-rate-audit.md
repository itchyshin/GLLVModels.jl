# High-rate COM-Poisson fold audit

## 1. Goal

Determine whether the incomplete Julia fold reflects a different
COM-Poisson objective or a failure to find an eligible fitted point.

## 2. Implemented

The paired test now saves the pinned R training likelihood and evaluates
the saved R parameters on both the training rows and the joint rows.
The Julia audit sums the count mass over finite support, checks the
omitted tail through the fourth count moment, solves for the conditional
mode, and rechecks the probability normalizer. The paired guide reports
the fixed-coordinate agreement and the incomplete Julia selection.

## 3a. Decisions and Rejected Alternatives

Keep the evaluator in the oracle tests. The data-only search did not
certify a high-rate fit. Some starts found higher likelihoods and then
failed the curvature or variance-boundary score checks. A run started
beside the saved R point confirmed positive free curvature, but it
cannot verify that a Julia fit finds that point independently.

## 4. Files Touched

The audit is in `tools/r_oracle/compoisson_finite_audit.jl`, and
`tools/r_oracle/compoisson_formula.R` and `.jl` supply and check the
fixture. The parity guide, inventory and acceptance ledger record
the measured scope.

## 5. Checks Run

The pinned R and naming-candidate libraries produced 13 byte-identical
tables. All 68 paired Julia checks passed. The high-rate training
likelihood agreed within 5.00e-8 and the held score within 8.34e-10.
The prior replicated guides ran in separate clean R and Julia
sessions. They checked 70 counts and both named estimates.

All 600 native regression checks passed. The local Julia site passed
65 source hashes, 39 rendered pages and 25 navigation checks.
The rendered guide states that the fixed-point objective agrees and
the fitted selection is still incomplete.

The R oracle is `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
The Julia base is `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.
Reference main is `36dde4a1a6b024b360dea3f23d1d3f5eb97668bd`.

## 6. Tests of the Tests

The fixture first checks that the standard Julia evaluation refuses
the high log rates. The finite-support audit must count exactly 12
training measurements and 11 held measurements. It compares the
training likelihood and held score separately and checks the
conditional score, probability normalizer and tail.

## 7a. Issue Ledger

The new case records the objective audit on an existing `select_lv`
key. The inventory has 854 scoped cases across 150 of 284 keys.
The other 134 have no scoped case. Both deletion controls passed.

## 8. Consistency Audit

The fitting entry points and defaults retain their existing behavior.
The public selector still exposes the successful fold and the
unavailable second fold. The guide and ledger describe these separately.

## 9. What Did Not Go Smoothly

The independent search could not certify a fit. Holding both variances
of a source at zero simplified the search, but the checked endpoints
still failed a free score, boundary score or curvature test.

## 10. Known Residuals

Independent optimization of the high-rate fold and the rank-one
comparison are open. The entire inventory and full package test suites
remain pending for the overall goal.

## 11. Team Learning

A high rate and a high dispersion exponent can yield a moderate mode
for the count distribution. Check the objective at the same parameters
and report the optimizer's score and curvature independently.

Memory receipt: D-392 and the GLLVM parity handoff.
Golden Set: a high-rate training fold, its held rows and the retained
replicated examples.

## 12. Cross-Product Coverage

The fixed-coordinate audit applies to the checked two-source,
rank-zero COM-Poisson example.

`does NOT cover`

Independent optimizer agreement, rank-one fitting, interval coverage
or publication.
