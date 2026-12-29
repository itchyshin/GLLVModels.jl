# Legacy relationship intercept formula aliases

## 1. Goal

Give the checked legacy scalar and unique relationship formulas the same fit
through the ordinary Julia entry point, and teach the current independent
formulas in wide and long data.

## 2. Implemented

The quoted Julia fitter accepts phylo_scalar, phylo_unique, animal_scalar
and animal_unique. Scalar terms estimate one shared response variance.
Unique terms estimate a separate variance for each response. Each legacy
marker warns once and points to its independent replacement.

## 3a. Decisions and Rejected Alternatives

The parser forwards to the existing independent Gaussian source model.
It keeps the grouping column and relationship input and selects the
shared variance only for the scalar spelling. The compatibility marker
accepts the original bare grouping argument and its named form.

## 4. Files Touched

The quoted relationship parser and its help, the README, the paired
guide and the R structured-source article. The paired fixture, native
admission tests and ledger record the model, warning and parameter checks.

## 5. Checks Run

All 184 paired and 33 native checks passed. Three R runs returned identical
references for likelihood, estimates, stored covariance and fitted means.
Each run compared eight legacy and current fit pairs and checked the
scalar covariance accessor refusal in both layouts. Eight clean guide checks passed.
Julia verified 39 rendered pages and 25 navigation targets. The R article
printed equal wide and long likelihoods and passed the 369-page audit.

R pin 217a2e6b3408e050da44018af4387ef4a8a3dc96.
Julia base f2655ddc089f1619e3d5a03acbbef1c1f2571f16.

## 6. Tests of the Tests

The Julia check uses a positional group in wide data and a named group
in long data. It checks the warning text, shared variance flag, likelihood,
fitted coefficients, covariance and predictions. A bar-form rejection,
unsupported attenuation argument and missing animal provider exercise
the formula admission separately.

## 7a. Issue Ledger

Four new keys now have tested compatibility cases. The ledger has
1,093 scoped cases on 210 of 284 keys. The export and S3 deletion controls
still detect missing entries.

## 8. Consistency Audit

The current wide and long examples use responses and response, and
keep unit distinct from cluster. The examples use the ordinary fitting
verb and the common option on the independent term.

## 9. What Did Not Go Smoothly

Pinned R refuses extract_Omega at the phy tier for the standalone scalar
model when source strength is omitted. Both model spellings retain the
same fitted scalar variance in the report. The oracle checks the explicit
refusal and compares that stored variance with Julia's fitted covariance.

## 10. Known Residuals

Bar-form compatibility markers, paired explicit unique effects,
non-Gaussian fits and the scalar report have separate coverage work. The full package suite
and the remaining inventory are open.

## 11. Team Learning

Test a compatibility formula against its replacement as a fitted model.
Treat the variance report and each post-fit method as separate evidence.

Memory receipt: D-392.
Golden Set: scalar and unique modes, both formula layouts, named and
positional grouping, warnings, invalid inputs and the scalar accessor refusal.

## 12. Cross-Product Coverage

Standalone, complete Gaussian phylogenetic and animal intercepts with
one source and the four checked R compatibility spellings.
<!-- check-after-task.R scope marker: does NOT cover -->
