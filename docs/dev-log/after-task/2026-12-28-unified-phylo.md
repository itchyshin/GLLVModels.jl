# Unified phylogenetic formulas and response labels

## 1. Goal

Match ordinary Julia phylo formula modes to pinned gllvmTMB and use the selected
response label in the R candidate's unified phylogenetic and spatial wrappers.

## 2. Implemented

Julia accepts the unified phylo intercept formula, an explicit covariance mode
for a response-intercept bar, and the checked legacy grouping spellings. The
wrapper forwards to the existing independent, dependent or reduced-rank
Gaussian fit. The scalar and unique compatibility markers also accept the
checked legacy bar form. In R the unified wrappers pass the selected response
label through to the existing formula classifier.

## 3a. Decisions and Rejected Alternatives

The bar's intercept shape determines which modes are valid. A plain intercept
selects one shared variance. The response bar requires an explicit mode. R's
legacy trait spelling remains accepted alongside the selected column. The R
label fix leaves the fitted engine and compiled library in place.

## 4. Files Touched

The Julia relationship formula parser, its help, the paired guide and the
ordinary public tests. The R candidate's formula parser and its regression
test cover the label fix. The structured-source article uses response in the
spatial data and formula. The ledger records the unified phylo route and
the legacy bar cases.

## 5. Checks Run

All 265 paired and 36 native Julia checks passed. Thirteen R formula pairs
and three mode refusals passed on the pin and both R naming paths. The
eleven R parser assertions pass with the fix and detect the old preference
gap. A fitted spatial check matches the preferred wrapper, legacy wrapper
and current independent formula under the same inputs. Eight clean tutorial checks passed. The Julia local site verified 39 pages
and 25 navigation targets. The 369-page R audit verified the unified
phylogenetic mode and the spatial formula using response.

R pin 217a2e6b3408e050da44018af4387ef4a8a3dc96.
Julia base f2655ddc089f1619e3d5a03acbbef1c1f2571f16.

## 6. Tests of the Tests

The R test uses the ordinary response label, a custom endpoint label and
the legacy trait spelling. It checks the lowered formula and separate
refusals for a missing mode and an unrelated label. The Julia fixture
matches coefficients, implied covariance and conditional means across the
tested modes, including a reduced-rank fit with separate variances.

## 7a. Issue Ledger

One new pinned export has scoped coverage, and four existing alias keys
gain checked long bar forms. The ledger contains 1,098 cases on 211 of
284 keys. Its export and S3 deletion controls still pass.

## 8. Consistency Audit

The preferred response label reaches both the unified spatial wrapper and
the spatial orientation check. The test against the original R candidate
reproduces its old refusal. Julia uses the same ordinary fit method for
its explicit and unified relationship formulas.

## 9. What Did Not Go Smoothly

The first R classifier repair admitted the phylogenetic fit. The spatial
fit reached a second classifier that also assumed the old trait label.
Passing the selected label through that classifier restored the matching
spatial fit.

## 10. Known Residuals

The ordinary Julia spatial wrapper and the legacy R top-level phylo_vcv
argument have separate coverage work. The full package suite, remaining
model variants and release-level review remain open.

## 11. Team Learning

Follow the response label through every formula rewrite. A parser test
and a live fit answer different questions when more than one classifier
checks the same formula term.

Memory receipt: D-392.
Golden Set: response, custom and legacy labels, mode presence, independent
and dependent modes, latent rank and unique effects, and fitted spatial equality.

## 12. Cross-Product Coverage

Complete Gaussian phylogenetic intercept formulas and the R response-label
rewrite with a checked spatial Gaussian formula and supplied mesh.
<!-- check-after-task.R scope marker: does NOT cover -->
