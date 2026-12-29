# Gaussian reports and model comparison from either data shape

## 1. Goal

Run the ordinary Gaussian summaries, fixed-effect intervals and
rank comparison from both data layouts in the paired tutorial.

## 2. Implemented

The paired guide fits ranks one and two from the same three
simulated responses. It shows retained long Julia fits for
`summary(fit; report = true)`, `tidy` and `anova`. The site
copies both the Gaussian and earlier ordinal downloads to their
linked locations.

## 3a. Decisions and Rejected Alternatives

The long recipes use `response` and `unit` selectors.
Retain the Julia data so model comparison can verify the measured
rows and fitted designs. Keep the existing wide formulas and default
reference law. In this example a second axis adds two loading
coordinates. The chi-bar-square approximation assumes independent
boundary contributions.

## 4. Files Touched

The paired example and its simulated CSV are in `docs/src/`.
The fixture reproduces `tools/r_oracle/matched_gaussian.py` byte
for byte. `docs/make.jl` copies the two relevant downloads into
the local or deployed site.

## 5. Checks Run

Both R builds retain the same 180 keyed measurements and report
the same coefficient and model comparison tables. Within each
R build the layout gap is below 9.57e-11 for fixed estimates
and interval entries. The likelihood-ratio statistic is
0.1122178644 and the approximate p-value is 0.6051755956.
The copied Julia examples pass all 33 assertions against both
layouts and the R reference.
The local Julia site passed with 39 rendered pages and 26
navigation targets from 482 checked inputs. Both rendered CSV
links resolve to files with the exact source bytes.

## 6. Tests of the Tests

The probe compares all fixed-effect estimates, SEs and 90 percent
Wald bounds. It checks rank, fitted parameter count, likelihood,
degrees of freedom and the reference-law result separately.
The download is regenerated from its original seed before checking
the delivered bytes.

## 7a. Issue Ledger

DOC97 gains a scoped comparison and download receipt. This slice
changes reader examples and assets. The nine owned API keys and
the final integrated builds retain their original gates.

## 8. Consistency Audit

Rose verified the copied calls and fixture provenance. The long
summary and comparison use the stored data, and the article
describes the assumption in the chi-bar-square calculation.

## 9. What Did Not Go Smoothly

The review found that the new Gaussian and earlier ordinal
downloads were absent from the copy list. Adding both entries
keeps the exact fixtures available from the rendered tutorial.

## 10. Known Residuals

This evidence does NOT cover model selection under different
observations, broader rank-inference calibration or untouched
worked examples elsewhere on the site.

## 11. Team Learning

Checking an example source and executing its copied calls still
leaves the site asset path to verify. Follow the rendered link
and compare the served bytes with the checked input.

## 12. Cross-Product Coverage

The comparison uses ordinary Julia and both native R runtimes.
It does NOT cover the R JuliaCall report or DRM.
