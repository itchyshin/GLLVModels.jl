# Unified Gaussian spatial formulas

## 1. Goal

Fit the checked pinned R unified spatial formulas through ordinary Julia
gllvm using the labelled mesh and either wide or long input.

## 2. Implemented

An intercept-only bar selects the scalar model when mode is omitted. The
responses have independent fields with a shared variance and range. A
response-wise bar names the independent, dependent or latent mode explicitly. Julia accepts
either a symbol or a string for the mode. The direct Julia spatial formulas
remain available.

## 3a. Decisions and Rejected Alternatives

The unified marker dispatches to the existing complete Gaussian spatial
fitters. It uses the supplied mesh for coordinates. The coordinate argument
is a literal hint, as in the pinned wrapper. The checked legacy diag
spelling forwards to the independent model and emits a compatibility
warning. Scalar dispatch ties the precision parameters for independent
fields on the same mesh.

## 4. Files Touched

The existing Julia spatial formula adapter recognizes the unified marker.
The R and Julia oracle scripts compare its fit and post-fit behavior.
The Julia guide and reference and the R naming candidate article give
the scalar and response-wise formulas.

## 5. Checks Run

The paired suite passed 595 checks and the separate rank-two test
passed 13. The 71 prior output files reproduced byte for byte in both
R runtimes after adding the rank override. Another 62 native SPDE checks
passed. The rank-two fit uses two loading columns and ten fitted coordinates.

The two clean examples agree within 5.8e-8 across 22 point predictions,
uncertainties and scalar likelihoods.

The Julia site passed 39 rendered pages and 25 navigation targets, with the
unified formula in the API reference. The R build updated the changed
article and verified 369 rendered pages. The two rendered tutorials show
the wide and long formulas.

R pin 217a2e6b3408e050da44018af4387ef4a8a3dc96.
Julia base f2655ddc089f1619e3d5a03acbbef1c1f2571f16.

## 6. Tests of the Tests

The inputs reverse long rows and mesh labels. The comparison verifies keyed
training predictions and the fitted covariance. An informative simulated
scalar panel checks the fitted variance and range in both engines. The
intercept-only bar refuses the three response-wise modes, and a response-wise
bar without a mode refuses. An augmented spatial bar also refuses.

## 7a. Issue Ledger

The unified spatial spelling gained one new scoped case. The inventory has
1,117 verified cases on 221 of 284 pinned keys. The deletion controls passed.

## 8. Consistency Audit

The three response-wise modes agree with the corresponding explicit Julia
model and the matched R predictions. The informative scalar route agrees
on fixed effects, measured count, parameter count, implied covariance and
keyed conditional means. A separate pinned model with unique spatial fields
has both diagonal field variances and rank-one shared loadings. The independent
dense calculation matches the fitted likelihood within 1.1e-12 and the
conditional means within 1.6e-15. On a five-response panel the dense
likelihood agrees within 3.4e-13 at four interior points. Moving the range,
one diagonal variance or one loading changes the likelihood at these points.

## 9. What Did Not Go Smoothly

The original scalar panel admits fits with essentially zero field covariance.
The engines can report very different ranges there while agreeing on the
likelihood. That panel remains a boundary control, and the added finite-range
panel checks the shared spatial covariance away from the flat direction.
The separate five-response exploratory fit reached its time limit. The
bounded coordinate comparison established the likelihood contract without
requiring two independently converged estimates.

## 10. Known Residuals

Additional spatial route checks remain open, including uniquely varying
spatial fields, estimated attenuation, augmented bars, missing outcomes, and
non-Gaussian responses through ordinary Julia gllvm. The current milestone
ran focused suites. Full package test suites remain a goal-level check.

## 11. Team Learning

Test a shared variance model on a panel with a nonzero field covariance.
Agreement on likelihood at an effectively zero variance cannot verify the
range or the tied spatial variance.

Memory receipt: D-392.
Golden Set: shared labelled mesh, complete wide and long panels, informative
scalar covariance, keyed predictions, and mode-specific refusals.

## 12. Cross-Product Coverage

The checked unified formulas are the standalone complete Gaussian models
at fixed spatial strength. This case does NOT cover jointly fitted spatial
and other structured sources, estimated attenuation, unique spatial fields,
incomplete data or non-Gaussian fitting.
