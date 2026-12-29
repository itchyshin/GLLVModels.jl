# Binary prior targets in long and wide data

## 1. Goal

Show the ordinary gllvmTMB logit and probit workflow with explicit
`response` and `unit` labels. Keep the same model and prior targets
in wide data, and verify the five-node probit companion.

## 2. Implemented

The binary-priors article uses the new long response label.
The wide formula keeps its fitted `traita`-style coefficient names.
The example translates the coefficient keys in the prior table
before fitting wide data. It prints AGHQ admission and convergence
for both layouts.

## 3a. Decisions and Rejected Alternatives

Translate the target labels without changing their numeric prior
scales. The legacy wide coefficient names come from the fitted
design. The example uses both fitted conventions and keeps the
unpenalized and loading-only sensitivity comparisons.

## 4. Files Touched

The R naming candidate changes
`vignettes/articles/binary-priors.Rmd` at local commit `6195ebdd`.
The Julia documentation checklist records the paired execution and
local pkgdown verification.

## 5. Checks Run

The pinned native R run at
`217a2e6b3408e050da44018af4387ef4a8a3dc96` ran the old formula
spellings. The naming candidate ran the revised article from a fresh
session. Each Laplace pair has 270 measured outcomes and six
matched prior targets. Likelihood, coefficients, prior SDs,
objective components, covariance and 540 keyed probabilities
agree exactly within each pair. The new wide probit AGHQ fit was
used and converged. Its points and reported covariance agree within
the checked tolerance of 1e-7. The local pkgdown stage matches 382
source inputs and preserves all 369 HTML paths. Both the binary
priors and previously verified GBIF article render at their original URLs.

## 6. Tests of the Tests

Supplying the long prior labels directly to the wide fit produces
the coefficient-selection error. The check compares the three
intercept and three slope widths to their expected link-specific
values and aligns fitted covariance by coefficient names.

## 7a. Issue Ledger

DOC97 now records the completed binary-prior article and updated
local R stage. The API ledger remains at 1,368 cases across 275
pinned keys. The four referenced owner PR heads are unchanged.

## 8. Consistency Audit

The two layout calls retain the generating data, link, one latent
axis and loading ridge. The article distinguishes posterior
curvature at a MAP estimate from calibrated sampling uncertainty.
The local audit accepts the checked article scope.

## 9. What Did Not Go Smoothly

The first oracle treated the reported prior specification as a flat
table. The public fit nests it under `specification`. The verifier
now reads that table and checks each target after fitting.

## 10. Known Residuals

This report does NOT cover Julia support for the specific article
model, interval coverage, or the final integrated package run.

## 11. Team Learning

A formula vocabulary migration can change coefficient keys used
by a prior while keeping the design identical. Check the resolved
prior table alongside the fitted design and covariance.

## 12. Cross-Product Coverage

The checks compare two R runtimes and an incremental local pkgdown
stage. This report does NOT cover R JuliaCall or a package release.
