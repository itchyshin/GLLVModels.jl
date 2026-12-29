# Communality and repeated-Gaussian variance shares

## 1. Goal

Match the pinned R point communalities and grouped Gaussian ICC and Wald
repeatability using ordinary Julia calls.

## 2. Implemented

The communality accessor reports the fitted share of tier variance from the
reduced-rank loadings. Wide Gaussian and grouped Beta fits return vectors
named by response. A grouped Gaussian tier without a reduced-rank term
returns no report.

The grouped Gaussian ICC uses the fitted covariance at `unit` and
`unit_obs` and the estimated observation variance. The repeatability report
adds log-odds Wald intervals using the full marginal objective and the fit's
retained data and grouping incidence.

## 3a. Decisions and Rejected Alternatives

Between-unit variance is the numerator of the ICC. The denominator is its
sum with the within-unit variance and the separately fitted observation
variance. The same terms enter the repeatability Wald target, including
the change in observation variance as the fitted parameters vary.

Native R/TMB averages the fitted Beta probabilities over the full retained
response grid. The new native-R communality report uses that convention,
including masked positions when averaging. The existing Julia-engine
covariance report keeps its fitted-measured-cell convention.

## 4. Files Touched

The new methods are in `src/r_api_derived_reports.jl`, included by the
ordinary extractor layer. The paired fixtures are
`tools/r_oracle/bridge_derived_reports.R` and `.jl`. The Julia parity guide,
API page, and README link the paired examples.

## 5. Checks Run

The comparison uses the native R/TMB repeated Gaussian fit, two one-tier
Gaussian loading fits, and a native masked Beta fit. The repeated fixture
checks 90% and 95% Wald endpoints. A genuine JuliaCall Beta fixture checks
pinned R's separate admission refusal. Both R builds produced byte-identical
references. All 46 focused and 1,185 adjacent assertions passed. The largest observed
differences were 2.89e-6 for point communality, 2.37e-6 for ICC, and
2.09e-6 for the Wald bounds.

The local Julia site verified 39 source hashes, 39 HTML pages and 25
navigation targets. The guide, API link and existing R references passed.

Both exact examples ran in clean processes and rendered locally. The labels
agreed on all four communality entries, three ICC entries, and three Wald
rows. Julia's tutorial process had neither R nor Rscript on its search path.

The R source pin was `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
The Julia base was `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.
Reference main was `36dde4a1a6b024b360dea3f23d1d3f5eb97668bd`.

## 6. Tests of the Tests

The repeated fixture checks both fitted diagonal variances and the
observation SD before comparing ICC and its intervals. Leaving observation
variance out changes an ICC by more than 0.2 on this fixture. The Beta check
compares the fitted grid average directly and shows a measurable difference
when the average uses measured cells alone.

## 7a. Issue Ledger

Seven cases bring the ledger to 751 scoped cases across 129 of 284 keys.
Both inventory deletion controls passed. Another 155 keys have no scoped case.
Other interval methods and fit classes retain their own acceptance gates.

## 8. Consistency Audit

The paired examples use ordinary fitting and extractor calls in both
packages and keep the response labels in the fitted order. The repeated
Gaussian example uses separate site and within-site record identifiers.

## 9. What Did Not Go Smoothly

The first masked Beta point comparison differed by 0.000264. The fitted
probabilities agreed once both calculations averaged the full grid.
The corrected report applies the native R convention at the averaging
step without changing the earlier Julia-engine covariance results.

## 10. Known Residuals

Communality intervals, repeatability bootstrap, and other family or tier
combinations require separate evidence. Pinned R withdraws the historical
profile interval for this repeatability definition.

The next prior-preview pilot matched the coefficient labels and calibrated
SDs on both links, including spaces in a coefficient label. Pinned R refuses
Boolean input for its three numeric scale fields. The current Julia helper
accepts it. That validation difference stays open. Fresh logit and probit
constructor references matched the stored preview files byte for byte.
The refreshed constructor and fitting suites passed 80 checks and the
rank-one prior suite passed another 36.

## 11. Team Learning

Masks can change a reported estimand even when both fits use the same
likelihood. Verify which fitted predictions enter a derived average.

Memory receipt: D-392 and the point covariance and repeated ICC verification.
Golden Set: both confidence levels, fitted observation variance, masked Beta
grid, and Gaussian fits with and without a separate diagonal.

## 12. Cross-Product Coverage

Native one-tier Gaussian and masked Beta point communality, plus estimated
observation variance in the native two-tier grouped Gaussian ICC and its
checked Wald repeatability report.

`does NOT cover`

Communality intervals, repeatability bootstrap, temporal fits, and Wald
repeatability for other model classes.
