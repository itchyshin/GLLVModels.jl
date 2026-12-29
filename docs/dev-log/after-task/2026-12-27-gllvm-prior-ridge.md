# Coefficient ridge and disabled prior rows

## 1. Goal

Match pinned R coefficient ridge, Normal and Student-t rows through
ordinary Julia Gaussian and Binomial formulas. Check what a disabled row
does to the fitted objective and information criteria.

## 2. Implemented

With `gllvmTMBcontrol(fixed_effect_priors = prior, rule = :gllvmtmb)`,
a ridge row adds half the squared coefficient divided by its variance.
Normal and Student-t rows still contribute their normalized densities.
The rule validates targets before dropping infinite-SD rows. An empty
table or a table of valid inactive rows uses the ordinary unpenalized fit.

## 3a. Decisions and Rejected Alternatives

The ridge is a distinct penalty kind in the fitted model. Substituting a
Normal would give the same optimum and a different reported objective.
Literal prior targets use the fitted design. A predictor named `all`
receives its own penalty, and overlapping or ambiguous targets are
refused. The native prior-table rules retain their existing behavior.

## 4. Files Touched

`src/fixed_effect_priors.jl` validates the supplied rows.
`src/prior_table.jl` and `src/families/covariates.jl` evaluate the new
penalty on the ordinary Gaussian and Binomial paths. Paired fixtures
are in `tools/r_oracle/fixed_prior_ridge.R` and `.jl`. The parity guide,
API page and README describe the option.

## 5. Checks Run

Both R builds produced ten byte-identical fixture files. The 81 focused
checks cover the mixed prior tables, literal selectors, disabled-table
AIC, 1,320 prediction keys and the Gaussian replay.

The 193 adjacent constructor and fitter checks and the 29 prior-target
checks also passed.

The exact Gaussian guide blocks ran in fresh processes and rendered
locally. The three intercepts agreed within 2.4e-9. The minimized objectives
agreed at printed precision, and the reported prior penalties agreed within
4.5e-10. R and Julia ran in separate processes with Julia's search path
excluding R and Rscript.

The local Julia site verified 43 source hashes, 39 HTML pages and 25
navigation targets. The guide, API link and existing R prior reference passed.

The R pin was `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
The Julia base was `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.
Reference main was `36dde4a1a6b024b360dea3f23d1d3f5eb97668bd`.

## 6. Tests of the Tests

The check evaluates all three prior densities or penalties at the exact R
fitted coordinates. Refitting with a Normal in place of the ridge shifts
the objective by 0.488155617112 at SD 0.65. The Gaussian refit carries the
same ridge kind, estimates and objective through the saved call, and the
local Wald SEs match those from the Normal replacement.

## 7a. Issue Ledger

Eight prior cases and four zero-inflated cases bring the ledger to 771
scoped cases across 132 of 284 keys. The export and S3 deletion controls
passed. Another 152 keys have no scoped case.

## 8. Consistency Audit

The guide uses the preferred `response` and `unit` labels on both sides.
The tests exercise ordinary formulas and report predictions on paired
response and unit keys. The separate AGHQ prior and direct-Y Gaussian
refit changes in the other lanes were left in their own lineages.

## 9. What Did Not Go Smoothly

The native prior parser can treat an exact string as a selector. The R
option now preserves the fitted label literally. It also rejects an
ambiguous disabled target before removing its penalty, so dropping a row
cannot hide an invalid selection.

## 10. Known Residuals

The checked fits are complete rank-zero Gaussian and Binomial models.
The ordinary Julia rule for other prior routes needs separate evidence.
The zero-inflation replay passed 37 checks on the current R pin with
frozen P1 input files. Ordinary Julia agreed on the three default-link
fits within 1.1e-8 in likelihood. Text links are accepted by the R family
constructors. Julia's supported native link objects match, and R string
and symbol spellings remain a separate case.

## 11. Team Learning

An optimizer can return the same coefficients for two penalties whose
objectives differ by a constant. Compare both the reported value and a
calculation at a shared coefficient vector.

Memory receipt: D-392 and the coefficient ridge and inactive-row evidence.
Golden Set: mixed prior shapes, a literal `all` predictor, typed refusals,
an unknown disabled row, and the replayed Gaussian ridge fit.

## 12. Cross-Product Coverage

Complete rank-zero Gaussian and Binomial formula fits using a generalized
R coefficient prior table, with point predictions and unpenalized AIC for
inactive priors.

`does NOT cover`

Ridge rows on AGHQ or other untested routes, or calibrated sampling
intervals for penalized fits.
