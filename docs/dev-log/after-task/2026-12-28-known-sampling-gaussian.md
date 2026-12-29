# Known sampling covariance through the Gaussian formula interface

## 1. Goal

Fit the checked pinned R Gaussian models with known sampling
covariance through ordinary Julia `gllvm` in wide and long data.

## 2. Implemented

Quoted `meta_V` formulas take the covariance as `known_V` and use
the existing Gaussian marginal fitter. The formula retains the
observed design and row labels. The ordinary methods report fixed
coefficients, observed covariance, likelihood and information
criteria. Training predictions use the conditional sampling-effect
modes. New data use the fitted fixed effects and the fitted design.

## 3a. Decisions and Rejected Alternatives

Follow the fitted observation order on both covariance axes.
In wide data that means each input unit in turn with its responses in
formula order. Long data follow the input row order. With missing
responses, the caller supplies the covariance of retained rows.
Pinned R refuses a full pre-drop matrix on this route.
The explicit fixed-only prediction uses `re_form = :zero`.

## 4. Files Touched

The ordinary formula dispatch, a separate fitting and post-fit
wrapper, marker help, paired scripts, native controls, README,
structured-dependence guide and API reference. The numerical
Gaussian solver source remains with the owner of its boundary fix.

## 5. Checks Run

295 paired checks, 11 native checks, 225 neighboring checks and 11
clean guide checks passed. Training predictions differ from pinned
R by at most 4.01e-9 on the seven reference fits. In the clean guide
the largest fitted prediction gap is 8.17e-7. Both wide and long
examples ran in clean sessions. The final local build audited 39
Julia pages and 25 navigation targets, and the existing 369-page R
candidate passed its audit.

R pin `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
Julia base `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.

## 6. Tests of the Tests

The alignment control supplies a valid covariance in the wrong
order and detects a likelihood difference. The missing cases
remove a different measured cell in each layout. A fresh table
omits the baseline response and still uses the fitted contrasts.
Independent dense calculations check both conditional training
means and the fixed-only prediction.

## 7a. Issue Ledger

Added scoped cases for `meta_V`, `meta_known_V` and `meta`.
The ledger now has 993 cases on 193 of 284 pinned keys. Both
deletion controls still fail when their rows are removed.

## 8. Consistency Audit

Checked both matrix axes, retained keys, fitted design columns,
off-diagonal coefficient covariance and availability of predictions.
The guide shows both formulas and the permutation from long data
to wide data. The rendered help links point to the actual section.

## 9. What Did Not Go Smoothly

The first adjacent test process used the documentation environment,
which does not expose ForwardDiff as a direct dependency.
The resolved test environment already had the dependency and
reproduced the native checks.

## 10. Known Residuals

The public fit is scoped to ordinary unweighted Gaussian ML.
Fresh long input can use the retained fixed design. Its known
sampling modes cover only the fitted measurements. Other likelihoods,
joint structured effects, and the complete package suite remain open.

## 11. Team Learning

Give each measurement a distinct sampling variance when checking a
reshape. An equal diagonal would hide the wrong ordering.
Separate predictions at fitted modes from fixed means at new rows.

Memory receipt: D-392 and the GLLVM route manifest.
Golden Set: two layouts, reordered covariance, dropped cells,
fixed covariance, conditional predictions and fresh fallback.

## 12. Cross-Product Coverage

Checked complete and dropped-response Gaussian ML with two
public formula layouts, covariance block, covariate and legacy
markers. Independent Gaussian and Poisson engines passed nearby
native regressions.

Does NOT cover public Poisson known-covariance fits, REML,
weighted likelihoods or structured random components.
