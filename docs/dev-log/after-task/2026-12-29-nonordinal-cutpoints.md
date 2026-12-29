# Empty cutpoint table on nonordinal fits

## 1. Goal

Expose the typed empty R cutpoint result on the checked ordinary
Gaussian and Poisson fits.

## 2. Implemented

`extract_cutpoints(fit; format = :r)` returns five typed empty columns
for the checked nonordinal fits. The column order and types follow the
R report. The omitted Julia format keeps its existing method error.
The empty table needs no covariance calculation.

## 3a. Decisions and Rejected Alternatives

Check eligibility before returning an empty table. A fixed-prior
Gaussian or actively weighted Poisson fit follows the checked inference
refusal. The ordinary rank-one Poisson AGHQ fit returns the same empty
table. Pinned R refuses the independently tested nested fit before it
checks whether any fitted response is ordinal.

## 4. Files Touched

The ordinary method is in `src/r_api_fit_display.jl`. The paired
cutpoint scripts, Gaussian interval and retained Poisson tests,
post-fit reference, and paired guide cover the verified routes.

## 5. Checks Run

Pinned R verified the ordered empty schema, retained unmeasured
responses, neutral and active weights, and a fixed prior. The ordinary
and nested R AGHQ fits both used the expected route. Julia passed 90
focused assertions, including the actual 15-node ordinary fit.
The 107 neighboring Poisson and Gaussian checks passed.

## 6. Tests of the Tests

Check every column name, type and length. Require silence for both
quiet settings, and check active weights independently of the table
shape. For the quadrature comparison verify the retained integration
method and node count on the fitted objects.

## 7a. Issue Ledger

This adds two scoped cases to the `extract_cutpoints` export. OC5
continues to track other ordinal classes and nonordinal routes.

## 8. Consistency Audit

Complete Poisson fits with explicit unit or near-unit weights still
return the empty table. Retained unweighted Poisson drops the missing
observations from its likelihood. Neither case requests cutpoint
standard errors.

## 9. What Did Not Go Smoothly

The attempted weighted retained Julia fit was refused at fitting.
Pinned R admits that fixture and returns an empty table. The Julia
check now verifies its existing fit-time refusal separately.

## 10. Known Residuals

The scope label `does NOT cover` applies to the separate Julia nested
AGHQ proposal, unsupported response families and missing-policy weights
on bare fits where the stored zero cannot identify its origin.

## 11. Team Learning

An empty report can still have a fitted-model eligibility rule. Check
that rule before inspecting a response's family or table shape.

## 12. Cross-Product Coverage

The schema is compared on genuine pinned R/TMB fits and ordinary
Julia fits. The scope label `does NOT cover` applies to the R Julia
bridge or uncertain cutpoints from other ordinal models.
