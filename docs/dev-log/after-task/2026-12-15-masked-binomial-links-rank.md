# After Task | Measured probit and complementary log-log ranks

## 1. Goal

Extend structured binomial rank selection for the probit and
complementary log-log links to measured single-trial and grouped
success–trial pairs.

## 2. Implemented

Information criteria, whole-group blocked CV and the fitted shortcut
accept a Boolean mask or missing successes or trial counts. Each
measured pair retains its denominator, including pairs at zero
successes or zero failures. The fitted object keeps the measurement
shape and records omitted cells as missing. Fold diagnostics report
measured cell, group, success and trial totals.

The likelihood gathers rows of the original source factor. Its
adjoint uses the measured design and contracts the covariance score
on the same cells. Each training response needs observed successes
and failures. The single-trial prevalence and saturation checks
evaluate the fitted link. A missing required score withholds the
selected rank and shortcut refit.

## 3a. Decisions and Rejected Alternatives

The two links reuse the existing masked binomial support checks,
source-diagonal identification, fold bookkeeping and optimizer.
The starting predictor and saturation diagnostic apply the selected
link. Inference from missing data omits a pair when either member is
missing. An explicit mask flags the cells it considers measured and
requires a success count and denominator there. The grouped cloglog
tutorial uses the same synthetic measurements and mask as the
paired R tutorial.

## 4. Files Touched

- `src/poisson_rank_sources.jl`
- `src/structured_binomial_rank.jl`
- `src/structured_rank_selection.jl`
- `test/auto/test_structured_binomial_links_rank.jl`
- `test/auto/test_structured_masked_binomial_rank.jl`
- `docs/src/rank-selection.md`
- `docs/src/assets/structured-rank-cloglog.csv`
- `docs/src/assets/structured-rank-cloglog-trials.csv`
- `docs/dev-log/check-log.md`
- `docs/dev-log/after-task/2026-12-15-masked-binomial-links-rank.md`

## 5. Checks Run

On Julia 1.13.4 with one Julia and one BLAS thread, the two-link
test file passed 482 assertions in 44.72 s. The adjacent masked logit
and Bernoulli files passed 66 assertions in 24.87 s and 28 assertions
in 5.82 s. Timings are Julia elapsed times and include compilation.

The extracted grouped cloglog tutorial ran the four measured BIC
fits in 4.27 s and all 16 held-fold fits in 7.08 s. Both criteria chose
`(phy = 0, tip = 0)`. Every candidate used 424 measured cells.
Each fold used 318 training and 106 held cells, with held trial totals
950, 951, 952 and 960. The explicit-mask and missing-data examples used
the same cells. The reader source check passed for 24 files.
`git diff --check` passed.

## 6. Tests of the Tests

For each link, finite differences check all ragged-cell derivative
coordinates in both covariance-factor layouts. A separate group
factorization checks the measured likelihood. Masking the only
correlated unit for one trait exposes confounded source diagonals.
The saturation test uses predictors whose probit or complementary
log-log probabilities pass the saturation threshold.

For both trial modes an explicit mask and missing-value inference
give the same estimated parameters. Changing a measured held success
or a grouped denominator changes the held score and preserves the
training pair inputs, parameters and likelihood. Removing a required
outcome or all held measurements leaves the result without a selected
rank.

## 7a. Issue Ledger

This is the Julia implementation part of G21b. G21a supplies the
common-parameter checks. The coordinating lane owns the paired
production fits and the replay of their saved training points.

## 8. Consistency Audit

The complete probit and complementary log-log paths share the same
conditional probability and curvature calculations. Measured group
totals use the existing masked binomial fields. The tutorial uses
the grouped cloglog fixture with the same variable denominators and
omits the same eight cells as the paired comparison.

## 9. What Did Not Go Smoothly

The first gradient check tried to Cholesky-factor a covariance over
replicate measurement rows. That matrix was singular by construction.
The corrected check factors the independent group covariance before
gathering the measured rows. The adjacent masked logit test also
had a refusal check for probit. Its replacement checks that the
selector still refuses an unsupported link.

The closeout report passed the structure check. The acceptance-ledger
checker stopped on the existing `.unlazy/totoro-t4-p6-grid/GATES.md`,
where a gate lacks an explicit ID.

## 10. Known Residuals

The full package suite and rendered Documenter build remain pending.
The paired fitted comparison and independent review are separate from
these focused checks.

## 11. Team Learning

When repeated measurement rows share one latent group predictor, a
dense reference should factor the group covariance before extracting
measured rows. The saturation check also needs the actual inverse
link when the measured prevalence approaches zero or one.

Memory receipt: Julia routing and the validation harness informed the
one-core focused checks. Golden Set: complete binomial link, Bernoulli
and masked logit regressions were included in the check.

## 12. Cross-Product Coverage

This checkpoint covers measured structured probit and complementary
log-log information criteria, whole-group CV and the fitted shortcut
for single-trial and grouped counts. It does NOT cover separate
zero-inflation models, calibrated rank-selection performance or
release validation.
