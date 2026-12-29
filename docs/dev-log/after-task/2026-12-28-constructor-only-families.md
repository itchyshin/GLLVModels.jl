# Constructor-only family parity

## 1. Goal

Match pinned R family construction and multivariate fit admission for
the remaining mixture, truncated NB1 and Delta descriptors in this group.

## 2. Implemented

Ten constructors are available in the ordinary Julia namespace. Their
reports expose the family and component names, links, Delta type and any
fixed mixture weight. The link helpers cover both components of a Delta
descriptor. The truncated NB1 inverse mean uses a supplied dispersion
and conditions the count on being positive.

## 3a. Decisions and Rejected Alternatives

Keep constructor admission and fit admission separate. The pinned R
fitter refuses these families. Julia returns a family descriptor and
reports the corresponding refusal on the checked fitting routes.
The two deprecated R Poisson-link wrappers correspond to the existing
`delta_gamma` and `delta_lognormal` options with explicit logit occurrence
and Poisson-link type. Native `BetaHurdle` keeps its existing behavior.

## 4. Files Touched

The descriptors are in `src/r_api_family_descriptors.jl`. The ordinary
formula entry checks their eligibility before fitting. The paired oracle,
package tests, family reference and README cover the new ordinary calls.
The paired guide exercises the same request on wide and long tables.

## 5. Checks Run

The pinned R and naming candidate generated identical outputs for 248
constructor cases and two deprecated-wrapper comparisons. All 2,006
paired Julia assertions and 13 package checks passed. Both tutorial
code blocks ran in fresh sessions. Three additional StatsModels
intercept-formula probes reached the same family refusal. The local Julia site passed 39 rendered pages and 25 navigation targets. The constructor help and both layout examples render.

R oracle 217a2e6b3408e050da44018af4387ef4a8a3dc96.
Julia branch codex/api-ledger-1226 at
f2655ddc089f1619e3d5a03acbbef1c1f2571f16 plus local changes.

## 6. Tests of the Tests

Check link calls separately from fit refusal. Try quoted links from R's
full accepted set, invalid links, fixed probabilities, degenerate
probabilities, and explicit Delta types. Compare long and wide refusal
classes. Recover truncated NB1 and NB2 conditional means from the
supplied dispersion and compare with R's link functions.

## 7a. Issue Ledger

Twelve scoped cases bring the inventory to 1,170 cases on 244 of 284
keys. The current-export name audit finds ten new Julia spellings.
The pinned inventory deletion controls passed.

## 8. Consistency Audit

The default logit/log `delta_gamma` and `delta_lognormal` calls still
return their existing native family markers. Wide and long descriptor
requests reach the matching family or Delta-type check. The Julia
representation exposes R's separately recorded nested component name
for the lognormal mixture.

## 9. What Did Not Go Smoothly

The R helpers accept more quoted links than their unquoted spelling
lists suggest. The full set of link probes caught the narrower Julia
constructor validation. The corrected fixture compares actual calls
and the resulting transformations.

## 10. Known Residuals

This slice covers constructor metadata, regular link checks at fixture
values and fit admission. Boundary behavior of every link transform,
the full package suite and other families remain open.

## 11. Team Learning

Probe a constructor and the public fitting call independently. An
accepted link spelling describes the request, while fit admission
determines whether the model can be estimated on that route.

Memory receipt: D-392 and the local 2026-12-28 AGENT_LOG entry.
Golden Set: ten constructor families, two deprecated R replacements,
ordinary wide and long fits, and link and probability checks.

## 12. Cross-Product Coverage

The gate label `does NOT cover` applies to fit implementation for the
unsupported models, extreme link coordinates and family recovery.
