# Truncated-count link descriptors and ordinary Beta update

## 1. Goal

Match the pinned R distinction between constructing a zero-truncated
family descriptor and admitting the requested link to fitting. Verify
the ordinary retained Beta update behavior against the same reference.

## 2. Implemented

`truncated_poisson()` and `truncated_nbinom2()` accept
`rule = :gllvmtmb` for descriptor inspection. Choose the log link for
a fit. The default Julia rule still checks the fitting link when
constructing the family.

## 3a. Decisions and Rejected Alternatives

The explicit option reuses the constructor-only family representation.
It records the requested link and the forward and inverse functions
observed in pinned R. In the R descriptors, the truncated-count mean
uses the log-rate transformation even when the stored link is identity
or another recognized name.

Pinned R refuses ordinary Beta `update()`, including calls with
evaluation disabled. The retained Julia Beta fit gives the same refusal.

## 4. Files Touched

The ordinary Julia constructors, descriptor helpers and fit admission
paths implement the explicit rule. The paired oracles, API help,
guide and parity inventory record the checked behavior.

## 5. Checks Run

The archived and naming R builds produced identical values for 16
descriptors and refused all 32 corresponding wide and long fits.
Both builds refused four ordinary Beta update requests after fitting
355 measured cells in each layout. The Julia tests check those cases
and the default constructor behavior. All 161 focused and 99
neighboring Julia checks passed.

## 6. Tests of the Tests

The R oracle fits valid log-link controls using the same count data.
It checks the reason for each non-log refusal. Julia checks the stored
link, forward value and conditional mean independently and verifies
that quoted and StatsModels formulas reject the descriptor.

## 7a. Issue Ledger

PF6 records verified constructor and fitting admission. The native
Beta case records an update refusal separately from training-design
retention. The ledger now has 1,320 verified cases across 275 of 284
API keys. Broader native replay remains in TF3.

## 8. Consistency Audit

Rose approved the verified constructor and admission scope. The explicit
option uses the published `family(descriptor)` accessor.
Existing log-link calls continue to construct their original native
types. The source reader and inventory checks passed.

## 9. What Did Not Go Smoothly

The first matrix test used the `gllvm(Y)` spelling, which refuses
matrix-first fitting before reading the family. The corrected test
uses the public `fit_gllvm(Y)` route. The first neighboring NB2 run
read the older three-column probe. The full pinned fixture includes
the two prediction columns and passes the replay.

## 10. Known Residuals

Inference on the broader zero-truncated model classes remains under
the existing inference gates.

## 11. Team Learning

Check constructor fields and fitting admission separately. Test
forward and inverse functions independently when the reference
descriptor computes the inverse from the underlying rate.

## 12. Cross-Product Coverage

This verifies zero-truncated Poisson and NB2 link selection and the
ordinary retained Beta update refusal. The scope label `does NOT cover`
applies to a non-log fitted likelihood, prior-table Beta replay and
other truncated model inference.
