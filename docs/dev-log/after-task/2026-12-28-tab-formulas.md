# Tail-adjusted beta cover formulas

## 1. Goal

Fit the pinned R tail-adjusted beta models through the ordinary Julia
formula entry point. Compare the likelihood, recorded cover and seeded
post-fit results on shared data.

## 2. Implemented

The ordinary `gllvm` accepts `tab` and `zi_tab` with fixed effects and a
logit link. Wide data use `responses(...)` and long data use the response
label and unit selectors. Precision is estimated for each response.
The zero-inflated family also estimates one extra-zero probability per
response. `zitab` is the same constructor as `zi_tab`.

The response predictions integrate over both rounded tails. The
quantile residual reports its CDF bounds, and seeded simulation
reproduces the checked R draw order.

## 3a. Decisions and Rejected Alternatives

The observation density uses endpoint masses for zeros and ones and a
beta density for interior values. The ordinary beta mean describes the
underlying measurement. It does not give the mean after rounding.

Non-unit likelihood weights retain the fit and point predictions.
The checked R calls refuse ordinary likelihood and fixed-effect
covariance reports. The Julia route applies the same guards.

## 4. Files Touched

The likelihood is in `src/families/tab.jl`. The fixed-effect formula,
prediction and residual methods are in `src/r_api_tab.jl`. The paired
guide and family reference introduce the constructors, and the guide
runs both formula layouts on the same observations.

## 5. Checks Run

The R pin and the naming candidate produced identical oracle files.
All 79 paired Julia assertions and 36 package recovery assertions passed.
The deterministic 16-replicate cells had 15 and 16 recorded-mean
intervals covering the generating mean. These are smoke-size recovery
checks. The paired tutorial agreed on the two likelihoods and the
expected recorded cover. The local Julia site passed 39 rendered pages and 25 navigation targets. Both fixture downloads and the R and Julia family references were checked.

R oracle 217a2e6b3408e050da44018af4387ef4a8a3dc96.
Julia branch codex/api-ledger-1226 at
f2655ddc089f1619e3d5a03acbbef1c1f2571f16 plus local changes.

## 6. Tests of the Tests

Match predictions by unit and response before comparing values.
Reverse the long input order, keep four missing cells, and include
zero and fractional weights. Compare simulation zeros and ones
exactly before comparing the continuous draws. Check missingness
separately from the measured response count.

## 7a. Issue Ledger

Three new cases bring the ledger to 1,173 scoped cases on 247 of 284
pinned keys. The export and S3 registration deletion controls passed.

## 8. Consistency Audit

The independent recorded-mean check uses a shifted beta distribution
for the interior moment. At ordinary fit coordinates the likelihoods
match within the 1e-8 test bound. On a separate 450-point numerical
probe the log-tail discrepancy against base R reached 3.5e-6 in an
extreme tail. Repeating the recurrence at 192-bit precision reproduced
the Julia float calculation within 1e-11 at those four points.

## 9. What Did Not Go Smoothly

The naming candidate still uses a legacy trait key in its internal
wide data frame. The oracle reads the observed retained key and then
compares the same public wide and long predictions. The paired long
Julia formula uses StatsModels interaction syntax `response & x`.

## 10. Known Residuals

The checked Julia route uses fixed effects. Latent and structured
effects, offsets, a combined mixed-family model and other cover
encodings still need separate work. The full package suite was not
run for this checkpoint.

## 11. Team Learning

Use an observed mean and its inverse-link predictor as separate
targets for a rounded response family. Key predictions before
comparing arrays with different row orderings.

Memory receipt: D-392 and the local 2026-12-28 AGENT_LOG entry.
Golden Set: fixed-effect cover, the extra-zero alias, fresh data,
seeded endpoints, and weighted missing wide and long data.

## 12. Cross-Product Coverage

The gate label `does NOT cover` applies to the latent routes,
formula offsets, mixed families and general interval coverage.
