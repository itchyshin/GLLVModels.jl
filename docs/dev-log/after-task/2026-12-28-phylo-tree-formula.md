# Tree input for Gaussian phylogenetic intercepts

## 1. Goal

Fit the checked phylogenetic intercept models from the same tree
in R and Julia. Include both input layouts and test one unmeasured
tip so source labels are checked separately from observed rows.

## 2. Implemented

Ordinary Julia gllvm accepts tree inputs for phylo_indep and
phylo_dep. A Newick string can be bound in kernel_env. The fitted
source follows the normalized covariance of the tree tips.
The term can use the default strength or fixed rho.

## 3a. Decisions and Rejected Alternatives

Reuse the existing normalized phylogenetic precision and
marginalize internal nodes before mapping measured groups. Pinned R
gives a tree precedence when it fits separate variances or a full
response covariance. The common-variance fit uses the supplied matrix
when both sources are given. On a tree alone, that shared fit applies
the small diagonal adjustment after marginalization.

## 4. Files Touched

Julia formula parsing and covariance resolution, help, README, paired
tutorial, a downloadable Newick file, native and paired tests, and
the API ledger. The R naming candidate adds the matching wide and
long tree calls to its structured-source article.

## 5. Checks Run

Pinned R and the two R naming spellings each passed 16 tree fits and
six refusals. The two candidate fixture sets are byte identical.
All 400 paired checks, 54 native regressions and 11 clean tutorial
checks passed. The Julia site rendered 39 pages and passed 25
navigation targets, including both layouts and the Newick download.
The updated R local site verified 369 pages.

Pinned R is 217a2e6b3408e050da44018af4387ef4a8a3dc96.
The local Julia candidate is based on f2655ddc089f1619e3d5a03acbbef1c1f2571f16.

## 6. Tests of the Tests

The root height is 2.9, so raw Brownian covariance differs from
the fitted normalized covariance. The tree has 17 tips, including
one unmeasured tip. Pinned R retains 27 non-root precision nodes,
while the Julia fit retains a 17-tip covariance. The model uses
16 measured groups and 256 response cells. The tests compare
the effective covariance on the measured groups. Non-ultrametric
trees, missing tip labels and conflicting matrix aliases exercise
separate refusal paths.

## 7a. Issue Ledger

Three cases add tree-based evidence for phylo_indep, phylo_dep and
extract_Omega. The ledger has 1,079 scoped cases on 204 of 284 keys.
The export and S3 deletion controls passed.

## 8. Consistency Audit

Both layouts use the same tree, response order, fixed predictor
and attenuation. The paired tests check the estimated response
covariance separately from the tree covariance and compare the
reported observation count with measured cells.

## 9. What Did Not Go Smoothly

The first tree reference expected the same normalized covariance
under all modes. The pinned shared-variance route resolved its
marginal tree covariance through a separate precision path and
added 1e-8 to the diagonal. The expanded fixtures check that route
and verify matrix precedence separately.

## 10. Known Residuals

These checks cover complete Gaussian intercepts with a fixed
strength. Estimated source strength, random slopes, broader
families, the full package suite and the wider inventory remain open.

## 11. Team Learning

Use a nonunit-height tree and include a tip without measurements.
Compare the provider, normalized measured covariance and fitted
response covariance as three separate records. A check of likelihood
alone can miss a source-scale difference that the estimated
response variance absorbs.

Memory receipt: D-392.
Golden Set: both formula layouts, normalized and attenuated
trees, an unmeasured tip, shared and dependent covariance modes,
competing matrix inputs and invalid tree controls.

## 12. Cross-Product Coverage

Ordinary Gaussian independent, shared and dependent phylogenetic
intercept cases from a single ultrametric source.
<!-- check-after-task.R scope marker: does NOT cover -->
