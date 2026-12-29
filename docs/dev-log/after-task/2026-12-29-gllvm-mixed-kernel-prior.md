# Mixed Gaussian kernel prior tables

## 1. Goal

Use the same named kernel SD and fixed-effect targets in ordinary
wide and long R and Julia Gaussian formula fits.

## 2. Implemented

Julia resolves `traita` and `responsea` against the fitted response
order when they appear in the Gaussian source control table. The
checked table combines two Gamma unique-SD priors, a Normal response
intercept and a Student-t shared slope.

## 3a. Decisions and Rejected Alternatives

Resolve aliases after building the design. Wide response columns
follow the formula. Long response labels follow the existing sorted
order. An exact Julia coefficient name takes precedence. Direct
native prior tables keep their existing interpretation.

## 4. Files Touched

The quoted source adapter and source fitter route the prior table
through the fitted coefficient names. The pinned oracle scripts,
paired guide, API reference, workflow scope, inventory and check log
record the comparison.

## 5. Checks Run

The two mixed fits passed 18 checks, alongside 34 named-prior checks,
17 formula checks and 30 source prior-table checks. The paired
criterion totals agreed within 1.02e-7 and the largest gap between the
separate components was 1.08e-6. The maximum keyed prediction gap was
4.09e-7. The copied mixed-prior guides ran and rendered in both
languages. Their six criterion quantities matched within 5.41e-7.
The reader source and inventory deletion checks passed. Receipts are in `../gllvm-runtime/mixed-kernel-prior-1229/`.

## 6. Tests of the Tests

The wide fixture puts response `a` second. Its prior must follow that
response while the shared slope keeps its fitted name. The oracle
calculates both fixed prior densities and both Gamma densities
independently. A separate assertion checks native-name precedence
and the formula rejects two names targeting one coefficient.

## 7a. Issue Ledger

The two new cases cover control-table admission and the mixed
Gaussian fit. The scoped ledger has 1,300 cases across 275 of 284
keys. The still-assigned nine keys remain open.

## 8. Consistency Audit

Rose checked the response-intercept slots, native-name precedence
and the unchanged direct table. Both formulas use the existing
Gaussian source optimizer and fixed observation SD.

## 9. What Did Not Go Smoothly

In the paired R naming candidate the wide fit uses the internal
`trait` column. The canonical long fit uses `response`. The guide
supplies the matching coefficient label for each.

## 10. Known Residuals

This comparison uses complete Gaussian responses and fixed residual
SD. Masked data, free residual scale, and other source structures
remain outside the checked route. The final integrated suite and
both documentation sites remain pending.

## 11. Team Learning

Reorder the wide formula to test label targeting. Similar total
objectives can conceal differences in the individual penalty terms.

## 12. Cross-Product Coverage

The pinned R and ordinary Julia comparison verifies the mixed prior
point fit and its training predictions. The scope does NOT cover
interval calibration, other family fits, or MSPL development.
