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
- After an independent review: `select_lv` keeps a finished fit at a limit as a candidate. The first version of this branch compared `converged = true` fits only, so data with an all-zero species (ZIP, ZINB, hurdle Poisson) or a Heywood trait stopped with an error, and some `pervar = true` sweeps chose another `K`. The rules that judge a limit now leave a note that the sweep reads (`_with_limit_note`). A limit at which the likelihood has no upper bound (a constant trait with its own variance) leaves no note, and such a fit cannot be chosen.
- After the review too: ZIP and ZINB fits with covariates are flagged for an all-zero species; Gaussian fits with a finite `loading_ridge` are checked for a Heywood case; `convergence_status(fit; y)` takes `X` and `Σ_phy`, and a missing one or a `y` of the wrong size is an error.
- Quadratic fits with an identity link run again; only Exponential responses are refused there. The refusal came with the identity-link pull requests and was older than the repair on `main`.
- Bootstrap refits at a limit are kept, so no replicate is lost by these rules. The exception is a beta-binomial fit with one trial per cell: its refits are flagged too, so its bootstrap intervals are NaN (#2016).

## Left out

- #1381: its new default start for every fit. The second start is used only after a fit ends at zero.
- #1470: everything except the hurdle Poisson part, by the ruling.
- #2026 for Beta: the same change sits in #1816, which is held.
- #2138 (restart for #1451): it keeps a fit with a lower log-likelihood.
- #1623: no code change; see the measurement below.
- The label of the R kernel example: it is not in this repository.

## Evidence

Linux x86_64, Julia 1.13.1 and 1.10.12, `--check-bounds=yes`, one thread, one process per file.

- 209 test files on each version: every changed or new test, `test_diagnostics.jl`, `test_postfit_tables.jl`, and the files that name a changed function and check a verdict or a warning. The files were run in three rounds as the branch grew (`e6aa084e0`, `b676f3f33`, `35521a2d8`); each file that failed was run again after its repair.
- On 1.10.12 the last run of every file passes. On 1.13.1 one fails: `test_phylo_latent_twin.jl:93` (`fh.converged`). It fails at the same line on the base commit `a53f03564`.
- The new tests hold the issue data for #1451 as numbers. With the check switched off that fit gives the same estimates and says `converged = true`.
- Older tests changed because their data end at a limit: `test_gaussian_pervar.jl`, `test_gaussian_pervar_design.jl`, `test_gaussian_pervar_heywood_736.jl`, `test_phylo_beta_xlv.jl`, `test_phylo_poisson_xlv.jl`, `test_phylo_gamma_xlv.jl`, `test_phylo_ordinal_xlv.jl`, `test_phylo_glm_families.jl`, `test/auto/test_bootstrap_ci_inputs_1214.jl`. No tolerance was widened.
- `test/auto/test_poisson_identity_eta_clamp_f824.jl` is the file of the item 4 branch: 1500 sites in place of 300, so that the loadings are identified.
- The curvature check from #1634 took a full Hessian in every fit with phylogenetic loadings. It now stops at 100 parameters, the limit the stop check already has because of that cost. How much time the check took above 100 parameters was not measured. On 1.13.1, one timing each, check off and on: 80 species (240 parameters) 618 and 603 s; 32 species (96 parameters) 12 and 15 s.
- #1623, not part of this branch, was measured on it: seeds 1 to 500 at `sigma2_init = 1e8`. No fit is reported as converged with a large gradient on either version. Seeds 145 and 235 end at zero variance (`:boundary`) with gradients of at most 0.016.

- `select_lv` with `pervar = true` on the same four designs, K chosen 1, 2, 3 (Julia 1.13.1): 40, 0, 0; 8, 32, 0; 5, 35, 0; 0, 40, 0, with no error. These are the counts that the reviewer measured on the base commit. The first version of this branch gave 37, 0, 1; 16, 20, 3; 7, 32, 0; 1, 38, 1 and four errors.
- Tests after the review, one process per file on both versions, 418 different files: 185 files on a working copy that differs from commit `7487d4922` only in the place of one constant and one comment, 194 on `519034f8c`, and 65 on `8c558503c` (some files more than once). Two files failed and were put right: `test_formula_pervar.jl` expected a converged fit where one unique variance is zero, and `auto/test_quadratic_identity_eta_clamp_f8_12.jl` found that this branch refused quadratic fits with an identity link, which `main` can fit since #1154. Both pass at `8c558503c`. One file does not finish: `test_destination_b_a4_s4_tree_julia_own_optimum.jl` stops at the 25-minute limit on both versions while it waits for `git status`, because the copy on the server is not a git repository. It stopped at the same limit on the server copy of the base commit that another task used. Its later checks were therefore not run.

## Limits

- `fit_phylo_glm` will nearly always end at zero. Each species has its own intercept, which takes up the shared species effect. In 90 simulated Poisson data sets (10 species, 40 sites, an effect of SD 0, 0.1 or 0.5) it happened 90 times. The docstring says so. The model needs a different design to estimate this variance.
- Gaussian fits with `has_phy_unique = true` (90 data sets, same three sizes) were all converged and none was flagged; the smallest ratio of the phylogenetic SD to the other scales was 0.056 against the cut of 1e-4.
- The 12 cells of #1179: the gradient route is converged and away from zero in all 12. EM is converged in 8, up to 5.7 log-likelihood units below the gradient route (it can stop at a worse optimum, as its docstring says); in the other 4 it is 54 to 57 units lower and reports `converged = false`. The random numbers differ from those in the issue (another Julia version).
- The cuts 1e-4 (Gaussian phylogenetic SD), 1e-6 (variances) and 1e12 (shape, precision) are choices of this branch, not of the ruling. Only 0.999 was ruled.
- A Gamma shape between 1e5 and 1e12 still gives only the earlier warning.
- A fit with phylogenetic loadings and more than 100 parameters is not checked for parameters that the data do not identify.
- Per-trait Gaussian fits (`pervar = true`) often end with a unique variance at zero, and now say so. Not converged at K = 1, 2, 3, out of 40 simulated data sets each: 6 traits, 60 sites, one true factor: 3, 30, 31; 6 traits, 100 sites, two factors: 4, 16, 31; 8 traits, 60 sites, two factors: 8, 4, 30; 10 traits, 100 sites, two factors: 3, 2, 22.
- Not screened for a Heywood case: REML fits, fits with per-trait variances, fits with a phylogenetic block, and fits with as many latent variables as traits. Hurdle NB is not flagged for an all-zero species.
- The ordinal functions report a cutpoint at its limit through `convergence_status`; `fit.converged` of those fits is unchanged.
- The full suite, the documentation build and the parity scorecard were not run on this branch.
