# Wide binomial response pairs in R and Julia

## 1. Goal

Fit grouped binomial data with the same wide response formulas in R and
Julia. Keep the Julia wide Bernoulli call and the long trial-count
interface working.

## 2. Implemented

The quoted Julia `responses(...)` helper supports success/failure pairs.
A pair can name the response, and its failure count can come from a
column or a trial-minus-success expression. A single-trial column can
share a formula with grouped counts. The fitter passes the trial matrix
and observation mask to the established binomial likelihood.

## 3a. Decisions and Rejected Alternatives

The parser interprets column names and the supported subtraction
expression directly. The result remains a BinomialFit, so the ordinary
Julia post-fit functions accept the same response, trial and mask
arguments as on the long route. Shinichi confirmed the two uses of
`response`: the fit selects the response-label column and
`miss_control` sets the missing-data policy.

## 4. Files Touched

The program changes are in `src/r_api.jl`. The README, API reference
and parity guide explain the formula and post-fit matrices. The paired
scripts are `tools/r_oracle/binomial_trials.R` and
`tools/r_oracle/binomial_trials.jl`. Evidence is recorded in the case
ledger and the binomial acceptance leaf.

## 5. Checks Run

The pinned gllvmTMB checkout is
`217a2e6b3408e050da44018af4387ef4a8a3dc96`. Both the pinned R library
and the R naming candidate ran the paired scripts. Julia passed 20
long-model, 13 complete wide and 9 mixed wide assertions. The native
Gaussian variance partition and rank checks passed 141 assertions, and
the single-trial paired fixture passed 40. The weighted Poisson regression passed 42 assertions. Both documented
wide binomial examples and both Gaussian tutorials ran and rendered.
The strict Julia site rendered 39 pages and passed its reader audit.

## 6. Tests of the Tests

The complete fixture has 3 to 10 trials per measured cell, so a
single-trial fallback changes both the likelihood and conditional
predictions. The mixed fixture has two missing counts and two
zero-trial pairs. Its explicit observation mask retains exactly 296
cells. The validation calls reject fractional or negative counts,
impossible trial totals, duplicate response names and integer overflow.

## 7a. Issue Ledger

The goal remains active. The ledger has 155 scoped cases across 29
of 284 inventory keys. The native masked-residual output difference
is tracked under BE6, pending PR #2194. The D-394 plot hold and the
closing-run PRs stay in their own lanes.

## 8. Consistency Audit

The mixed R and Julia fits use the same 296 cells, and agree on the
conditional links and residual probability bounds at those cells.
The probability gap on the exact guide example is at most 5.36e-7.
The binomial trial matrix is passed explicitly in Julia post-fit calls.

## 9. What Did Not Go Smoothly

The first residual check expected Julia's native result to mask
unmeasured positions. The existing method uses the mask in the
latent mode calculation and still computes draws at those positions.
PR #2194 changes that method. The checked comparison selects measured
cells and records the native-output gap for later verification.

## 10. Known Residuals

Recheck binomial masked residual output once the native fix is on main.
The full inventory and the package-level test suite remain open.
The next post-fit contract is residual degrees of freedom. On the
grouped binomial fixture pinned R returns 294 for 300 measured cells
and six fitted parameters. On the weighted Poisson fixture it refuses
ordinary likelihood reporting. The unweighted wide Gaussian model
returns 173. Its 180 by 3 fitted design agrees exactly with the retained
Julia design once reshaped by measured cell.

## 11. Team Learning

Use a fixture with both grouped and single trials to verify that
formula order, denominators and masks reach the same likelihood.
Check output masking separately from masking inside the mode search.

Memory receipt: D-392 covers supported R names and Julia compatibility.
Golden Set: mixed trial counts, missing counts, zero trials and paired
prediction at measured cells all exercised.

## 12. Cross-Product Coverage

The comparison covers rank-one binomial logit, complete and mixed
wide tables, likelihood, measured-cell estimates and quantile bounds.

`does NOT cover`

Other links, differently structured models, or masked residual output
on every native method remain open.
