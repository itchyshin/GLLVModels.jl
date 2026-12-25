# After task: a fit at a limit keeps its numbers and is not reported as converged

Date: 2026-12-25. Branch `claude/item5-20261225`, on `a53f03564`. Decision D-388, item 5.
Refs #1027 #1297 #1379 #1381 #1469 #1470 #1634 #1749 #1761 #1837 #2003 #2015 #2016 #2017 #2022 #2026
and issues #736 #1451 #1464 #1645 #1750.

## What changed

- Merged as they are: #1027, #1761, #1837, #2003, #2015, #2016, #2017, #2022. The branch that joined them also holds #1881, #1903, #1905 and #1956 (identity links).
- Gaussian fits (#1297, #1634 with #1379): a trait with communality above 0.999, and a phylogenetic effect that ended at zero, give `converged = false` and one warning. New public functions `convergence_status`, `boundary_params`, `heywood_traits`. A phylogenetic SD that ends at zero is tried once more from a start on the scale of the data and the tree.
- EM phylogenetic fits (#1381): the same second start, and a new field `sigma_phy_boundary`.
- Non-Gaussian phylogenetic fits (#1749) and the Poisson fit with predictors of the latent variables (#2026): a variance that ended at zero is `:boundary`.
- ZIP, ZINB (#1469) and hurdle Poisson (that part of #1470): an all-zero species is not converged.
- `fit_gaussian_pervar_gllvm` (#736): a unique variance at zero is not converged.
- Per-group Gamma shapes and Beta precisions (#1451): above 1e12 the fit is not converged. The check is made on the kept fit, so it does not change which start is kept.
- Ordinal fits with cutpoints for each trait (#1750): a failed search for the latent scores keeps the last good point and is reported.
- Bootstrap refits at a limit are kept, so no replicate is lost by these rules.

## Left out

- #1381: its new default start for every fit. The second start is used only after a fit ends at zero.
- #1470: everything except the hurdle Poisson part, by the ruling.
- #2026 for Beta: the same change sits in #1816, which is held.
- #2138 (restart for #1451): it keeps a fit with a lower log-likelihood.
- #1623: it has to be measured first.
- The label of the R kernel example: it is not in this repository.

## Evidence

@@EVIDENCE@@

## Limits

- `fit_phylo_glm` will nearly always end at zero. Each species has its own intercept, which takes up the shared species effect. In 90 simulated Poisson data sets (10 species, 40 sites, an effect of SD 0, 0.1 or 0.5) it happened 90 times. The docstring says so. The model needs a different design to estimate this variance.
- Gaussian fits with `has_phy_unique = true` (90 data sets, same three sizes) were all converged and none was flagged; the smallest ratio of the phylogenetic SD to the other scales was 0.056 against the cut of 1e-4.
- The 12 cells of #1179: the gradient route is converged and away from zero in all 12. EM is converged in 8, up to 5.7 log-likelihood units below the gradient route (it can stop at a worse optimum, as its docstring says); in the other 4 it is 54 to 57 units lower and reports `converged = false`. The random numbers differ from those in the issue (another Julia version).
- The cuts 1e-4 (Gaussian phylogenetic SD), 1e-6 (variances) and 1e12 (shape, precision) are choices of this branch, not of the ruling. Only 0.999 was ruled.
- A Gamma shape between 1e5 and 1e12 still gives only the earlier warning.
- Not screened for a Heywood case: REML fits, fits with per-trait variances, fits with a phylogenetic block, and fits with as many latent variables as traits. ZIP and ZINB with covariates and hurdle NB are not flagged for an all-zero species.
- The ordinal functions report a cutpoint at its limit through `convergence_status`; `fit.converged` of those fits is unchanged.
- The full suite, the documentation build and the parity scorecard were not run on this branch.
