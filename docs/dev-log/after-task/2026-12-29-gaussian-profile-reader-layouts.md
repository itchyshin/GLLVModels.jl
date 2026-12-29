# Gaussian coefficient profiles and standard errors in both layouts

## 1. Goal

Show how to profile the second response intercept, the residual
standard deviation and a contrast on the same Gaussian model
stored in either layout.

## 2. Implemented

The paired guide now includes the long formula and profile calls
in R and Julia. The standard-error section reads the fixed effects
from both fits.

## 3a. Decisions and Rejected Alternatives

Use the existing rank-one fixture and preserve the three response
levels. That keeps coefficient indices and the contrast weights
meaningful in the long fit. The Julia fit retains the response grid
so that the profile can reuse it.

## 4. Files Touched

The examples are in `docs/src/gllvmtmb-parity.md`. The executed
snippets, numerical comparison and standalone render are in
`../gllvm-runtime/gaussian-profile-reader-layouts-1230/`.

## 5. Checks Run

Both R builds give the same numeric reference. The largest
within-R layout gap is 7.32e-11 across the three profile rows
and the three fixed-effect standard errors. All 10 Julia checks
passed. The two Julia layouts match exactly and the largest
difference from pinned R is 2.77e-7. The local preview checks
both headings and all six code blocks.

## 6. Tests of the Tests

The example selects a nonfirst intercept, transforms the residual
log-SD to SD and contrasts two means. The comparison checks
each resulting row independently of the fixed-effect standard
errors.

## 7a. Issue Ledger

This adds evidence to DOC97. Nine assigned API keys remain open.

## 8. Consistency Audit

Both languages show the retained model that the report consumes.
The contrast uses the same response order in both layouts.

## 9. What Did Not Go Smoothly

The R pin uses the historical helper and argument names. The
pinned execution uses those spellings. The candidate executes
the guide verbatim.

## 10. Known Residuals

The final integrated Documenter and pkgdown checks remain pending.

## 11. Team Learning

Repeat the contrast and residual-scale request in both layouts.
A matching profile for one intercept alone leaves the ordering
of the contrast and the residual transformation untested.

## 12. Cross-Product Coverage

This checks the complete Gaussian rank-one example. It does NOT cover
masking, group-specific residual scales or a different fixed design.
