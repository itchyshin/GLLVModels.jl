# Public Gaussian phylogenetic missing-predictor fits

## 1. Goal

Fit the checked Gaussian phylogenetic missing-predictor model through
ordinary Julia `gllvm`. Match the pinned R likelihood, signal report,
imputed values and standard errors.

## 2. Implemented

The long formula accepts a named imputation formula with
`phylo(1 | response, tree = tree)`. The predictor is constant within a
response tip and can be missing. The outcome uses a shared intercept
and slope and a latent unit term without unique variances. The existing
nugget likelihood estimates phylogenetic and independent predictor
variance. Ordinary `phylo_signal_mi` and `imputed` read the fitted model.

## 3a. Decisions and Rejected Alternatives

The declared tree supplies the identity of each tip. The public
front end aligns the response table, predictor and tree covariance
by those labels. The imputation report uses tree tip order and retains
the measured and imputed values under their respective labels.
Imputation uncertainty combines the conditional variance and the
propagation of fitted-parameter uncertainty.

## 4. Files Touched

The public formula dispatcher routes the phylogenetic case to the
existing Julia likelihood. The additional public adapter lives in
`src/r_api_phylo_imputed.jl`. The two oracle scripts test the public calls
with pinned gllvmTMB and ordinary Julia. The paired report guide and
the formula and uncertainty decision note describe the supported model.

## 5. Checks Run

Rank-one and rank-two cases passed 59 checks each. The pinned R and
response-naming candidate outputs matched. The largest difference in
a reported imputation standard error was 7.31e-8. The native fit and
signal tests, Gaussian imputation and discrete imputation tests
passed 1,879 additional assertions. Both exact guide examples ran
with the public defaults. The local R reference pages for `imputed`
and `phylo_signal_mi` were available.
The local Julia site passed 39 rendered pages and 25 navigation targets. The generated parity page displays the paired ordinary formula example.

R oracle 217a2e6b3408e050da44018af4387ef4a8a3dc96.
Julia branch codex/api-ledger-1226 at f2655ddc089f1619e3d5a03acbbef1c1f2571f16 plus local changes.

## 6. Tests of the Tests

Reverse the observation rows and rotate the tree to change tip
encounter order without changing the covariance. Check imputed values
by tip label in both runs. Refuse duplicate or absent response-unit
cells, a changing predictor within a tip and a tree attached to the
wrong grouping column. Compare the standard errors separately from
the conditional modes.

## 7a. Issue Ledger

Four scoped cases were added, including the previously open
`phylo_signal_mi` export. The inventory has 1,147 scoped cases across
225 of 284 entries. The name checker and deletion controls passed.

## 8. Consistency Audit

The ordinary fit recovers the pinned likelihood, predictor variance
partition and imputation diagnostics on one and two latent axes. The information calculation
removes rotation directions through the leading loading block.
A separate suppressed-uncertainty run verifies that the fitted
conditional modes remain usable when standard errors are skipped.

## 9. What Did Not Go Smoothly

Pinned R treats `cluster` and the response label as separate inputs.
The first probe used the response label alone and R looked for a
group named `species`. The paired example names the cluster explicitly.
The lower-level preflight also needed a tighter R optimizer run to
clear the existing tolerance on the fitted predictor SD.

## 10. Known Residuals

The checked route needs a complete measurement grid and a shared
outcome intercept and slope. Other outcome families, response masks
and several phylogenetic predictor models in the same fit remain open.

## 11. Team Learning

Check the axis that owns the missing predictor before fitting.
A phylogenetic predictor can repeat across units, while the ordinary
Gaussian imputation helper repeats a predictor across responses.

Memory receipt: D-392.
Golden Set: one and two latent axes, permuted tree tips, shuffled
measurement rows, and imputation with and without standard errors.

## 12. Cross-Product Coverage

This result does NOT cover non-Gaussian outcomes, other predictor
covariances, incomplete measurement grids, or coverage of the reported
standard errors.
