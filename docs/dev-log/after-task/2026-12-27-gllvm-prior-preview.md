# Fixed-effect prior preview and fitting

## 1. Goal

Use the ordinary Julia prior preview with an explicit option for pinned R
input validation. Verify that the resulting table can target a response
intercept and a shared slope in a fitted model.

## 2. Implemented

`fixed_effect_priors(...; rule = :gllvmtmb)` checks text labels, numeric scales,
and representable prior precision. It returns the same coefficient, mean,
and SD table as the native rule on valid comparable inputs. The default
still admits Julia symbols and preserves its existing handling of Boolean
scales and keyword `nothing`. The preview and fitter remain separate calls.

## 3a. Decisions and Rejected Alternatives

The R calibration rule is opt-in. A Boolean is a subtype of an integer in
Julia, but pinned R refuses it as a scale. The strict rule also checks that
the reported SD yields finite positive precision before passing the table
to the fitter. Both checks run only when requested.

The paired example sets `response_names` to the exact intercept names used
in the R response formula. This avoids inferring a coefficient mapping
from arbitrary strings.

## 4. Files Touched

The constructor and help example are in `src/fixed_effect_priors.jl`. The
paired fixture is `tools/r_oracle/fixed_prior_preview.R` and `.jl`. The
Julia parity guide, API page, and README link the fit example.

## 5. Checks Run

The clean R pin and the R response-naming candidate produced 15
byte-identical files after normalization of the legacy formula prefix.
The 77 focused Julia checks cover 20 R refusals, both calibration
records, logit and probit rank-zero fits, and paired fitted predictions.
Another 116 prior checks passed for existing Gaussian and binomial fits,
including rank-one fits and refusals.

The exact R and Julia guide examples ran in fresh processes and rendered
locally. The two prior rows matched within 2.0e-15 and the four fitted
coefficients within 3.05e-6. Julia ran without R or Rscript on its search path.

The local Julia site verified 40 exact source hashes, 39 HTML pages, and
25 navigation targets. The rendered help and guide link and the previously
built R prior reference passed.

The R pin was `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
The Julia base was `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.
Reference main was `36dde4a1a6b024b360dea3f23d1d3f5eb97668bd`.

## 6. Tests of the Tests

The paired check evaluates the prior at the exact R coefficient vector.
It separately compares the likelihood, prior contribution and combined
objective at the two independently fitted points. Response probabilities
are matched by unit and response rather than by output order.

## 7a. Issue Ledger

Five cases bring the ledger to 756 scoped cases across 129 of 284 inventory
keys. The deletion controls passed. Another 155 keys have no scoped case.

## 8. Consistency Audit

The guide and help example use `responseb` and `x` as the two targets.
The R example uses `response` and `unit` for the long columns. The legacy
R pin still uses `trait`, and its fitted intercept labels are tested
through that spelling. Both use the same link calibration and penalty.

## 9. What Did Not Go Smoothly

The first fit comparison missed the likelihood and prior tolerances by
about 4.1e-5 in opposite directions while the combined objective agreed.
Tightening R too far returned its singular-convergence code. The verified
relative tolerance of 1e-11 gives code zero on both links and meets the
original comparison tolerances.

## 10. Known Residuals

A paired factor pilot isolated a label difference. R's
`habitatdense canopy` is refused by the Julia fitter. Its native label
`habitat: dense canopy` fits the same data, with coefficient differences
below 2.17e-5. Five columns in a second design probe match exactly,
including two factor-by-numeric interactions whose labels differ.
Resolving those aliases and verifying the resulting fits remain open.
Pinned R refuses fixed-effect priors on its Julia-engine route. The checked
guide fit uses the native R/TMB engine.

## 11. Team Learning

When fitting the same prior in different engines, check the penalty at
one shared coefficient vector before comparing it at the two optima.
This distinguishes a different prior from a different stopping point.

Memory receipt: D-392 and the fixed-effect prior validation checkpoint.
Golden Set: logit and probit, Boolean and NULL scale inputs, finite SD
with unrepresentable precision, and named intercept and slope targets.

## 12. Cross-Product Coverage

Complete rank-zero binomial logit and probit models with one response
intercept prior and one shared-slope prior.

`does NOT cover`

Factor or interaction term aliases, untested model classes, or uncertainty
statements for the penalized fit.
