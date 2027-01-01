# AI-REML for every exactly Gaussian model: plan

30 December 2026. Status: **approved by Shinichi on 30 December 2026, with the three recommendations in section 7.**

```
🎯 GOAL
Solo platform: Claude
Deliverable: REML, searched by AI-REML, for every Gaussian fitter where REML has a meaning, in small draft PRs.
HEADLINE: one shared engine that takes loadings of any size, checked against a dense calculation.
IN PARALLEL: tests, docs and timing within a PR. The PRs run in order.
DEFER: non-Gaussian REML, the R bridge, observation weights, mi() predictors, predictors of the latent scores.
DISCIPLINE: verify = dense check that shares no code · compute = Mac up to 4 cores, Totoro for the full test
  suite · closure = every model below is built, or has a written reason why not.
```

ML stays the default estimator everywhere. AI-REML only changes how the REML answer is found.

## 1. What was tested before planning

Small simulated data. Scripts and timings are in `gllvm-aireml-checks/` in the shared notes folder.

- **The method works for loadings that are not square.** With 5 traits, 2 axes, a relatedness matrix, a second term, per-trait
  residual SDs and missing cells, the likelihood matches a dense calculation to 1e-14, and the score and AI matrix to about 3e-9.
- **One part of the DRModels.jl engine cannot be copied.** The search steps with AI + T/2, and DRModels.jl gets T by a shortcut that needs
  square loadings. Here T must come from the full trait-by-trait derivative. That version is right to 2e-10. The shortcut is
  wrong, but only slows the search: all versions reached the same likelihood in all 40 test data sets.

  | Steps, median (maximum) | Correct T | DRModels.jl shortcut | No T |
  |:--|--:|--:|--:|
  | loadings, one residual SD | 9 (13) | 13 (44) | 18 (146) |
  | loadings, per-trait residual SD | 14 (19) | 19.5 (22) | 23 (112) |
  | two-level | 17 (19) | 21 (26) | 36 (65) |
  | relatedness matrix | 12 (22) | 29.5 (37) | 43 (85) |
  | two crossed groupings | 10 (15) | 26 (33) | 34 (58) |

- **An estimated spatial range works too**: 6 to 9 steps from three far-apart starts, same optimum (a one-dimensional test version).
- **The gain is large where fits are slow.** 5 traits x 60 units with a relatedness matrix: prototype 0.23 s, `fit_gaussian_sources` 38 s. Not a
  strict comparison, since the prototype does REML with no standard errors and the fitter does ML.
- **The model list was derived from the source and then checked.** The covariance formulas were rebuilt densely and
  compared with the package's own log-likelihoods; where run, they agree to about 1e-15. The checks also found the cases in section 3.

## 2. Models that get REML with AI-REML

Seconds are today's ML fit, one core, for 5 traits x 60 units, then 10 x 120. `*` = that fit did not converge. "R" is REML in gllvmTMB: **tested** = it
has named tests; **runs** = the code accepts it but its register says it is not certified; **?** = not checked.

| Model | Seconds today | R | PR |
|:--|:--|:--|:--|
| `fit_gaussian_reml` (has REML already) | 0.0024, 0.016; with AI-REML 0.0004, 0.0012 | tested | 1 |
| `fit_gaussian_gllvm`, same model | 0.0002, 0.0012 | tested | 4 |
| `fit_gaussian_pervar_gllvm`, per-trait variance | 0.014*, 0.003 | tested | 4 |
| `fit_latent_unique_unit_gaussian` | 0.013*, 0.77* | tested | 4 |
| `fit_dep_gllvm`, `fit_indep_gllvm` with units | not timed | tested | 4 |
| `fit_twolevel_gaussian` | 1.6, 13.6 | runs | 4 |
| `fit_grouped_gaussian`, up to four groupings | 0.34, 4.7* | runs | 5 |
| `fit_per_trait_random_slope_gaussian` | 0.08, 1.5 | runs | 5 |
| `fit_gaussian_column_coef` | 0.001, 0.002 | ? | 5 |
| `fit_gaussian_sources`, `fit_gaussian_structured`, `fit_kernel_latent/dep/indep_gllvm` | 38, stopped after 2 min or more | runs | 6 |
| `fit_coevolution_gaussian` (turns into the PR 1 model after a rotation) | 0.001, not run | ? | 6 |
| Known sampling variance (`meta_V`, internal) | not timed | runs | 6 |
| `fit_phylo_gaussian`, `fit_branch_re`, one trait | 0.006 (100 species), 0.08 (1000) | runs | 7 |
| `fit_phylo_latent_gllvm`, `fit_gllvm(phylo = ...)`, with groupings | 0.13 (3 x 60, with one grouping) | runs | 7 |
| `fit_spde_gaussian`, `spatial_indep/scalar/latent/dep` | 0.09 (100 sites), 0.09 (1000) | runs | 8 |
| `fit_temporal_gllvm` (AR1, OU) | not timed | ? | 8 |

## 3. Models that do not

| Model | Why |
|:--|:--|
| **Tree or pedigree across the traits, one effect shared by all sites**: `fit_phylo_dep_gllvm`, `fit_animal_dep_gllvm`, `fit_animal_latent_gllvm`, `K_phy` in `fit_gaussian_gllvm`, `fit_phylo_glm` | Trait intercepts absorb this variance completely. The restricted likelihood was identical for a variance of 0, 1 or 10. REML must refuse and say so |
| `fit_gaussian_random_slope`; any fit with a zero mean | No mean coefficients, so REML is the same as ML. It would need trait means first |
| Predictors of the latent scores (`X_lv`), `mi()` predictors | A mean coefficient is multiplied by a loading or by an unknown predictor, so it is not a plain linear mean. gllvmTMB refuses both |
| Observation weights, priors, ridge | The objective is not a plain Gaussian likelihood. gllvmTMB refuses weights |
| `fit_coevolution_blockna`, exact kernel pair | Exact, but with no independent residual, which the engine divides by. Left out for now |
| Any non-Gaussian family | Approximate; issue 1281 has its own plan |

**REML sees less than ML, so every fit needs a check.** The same loss happens in models of section 2 with some data: a grouping with one level, a trait observed
once, covariates that span the groups, or a tree whose species are all equally related. Today such fits can say "converged" with a variance near zero.
Before searching, the engine tests whether the restricted likelihood changes with each variance, alone and in combination. If not, it stops and names the term.

## 4. Design

- **One engine.** Mean + any number of terms + residual. A term has levels (sites, units, species or traits), a known relatedness between levels, and
  loadings of any size, a diagonal, or one common SD. Later PRs add a relatedness that depends on one estimated number (spatial range, AR1, OU).
- **Keep the speed.** Independent units use small matrices per unit; groupings and trees use sparse ones. A relatedness matrix is dense in levels x axes,
  not in traits x units. For crossed groupings and trees the exact T needs extra solves; if it costs more than it saves, a cheaper T is used. The answer is the same.
- **Zero edges.** At a zero loading or variance the slope is zero even if the point is not best. The engine looks at the trait-by-trait derivative
  there and moves off if it can. An edge is reported as an edge, never as ordinary convergence.
- **Safe search.** A step is kept only if the likelihood rises. If the search cannot finish, L-BFGS takes over, and the fit records which one finished.
- **Standard errors** come from the restricted likelihood's own second derivatives, never from the AI matrix.
- **For users.** Existing fitters gain `reml = false` and `algorithm = :ai_reml` (or `:lbfgs`). REML fits say so; AIC and BIC warn, and fits are compared only with the
  same mean and rows.
- **Provenance.** Both packages are MIT and Shinichi's. Copied code is recorded with its commit. The DRModels.jl branch is still under review, so it is re-read before each PR.

## 5. Pull requests, in order

All drafts. Times are Claude's working time and are rough guesses.

| PR | Content | Main check | Time |
|:--|:--|:--|--:|
| 1 | AI-REML becomes the default of `fit_gaussian_reml` | 1,000 random designs: at least 99% finish without L-BFGS, none lower than L-BFGS by over 1e-6, slope zero at the end | 1 h |
| 2 | General REML value, an L-BFGS reference, the "can REML see it" test, and the dense check. Internal | matches dense to 1e-8 on 200 designs; refuses every known lost-variance case | 2 h |
| 3 | The engine. Internal | score, AI, T and standard errors match dense; finishes without L-BFGS in at least 99% of 500 designs; deliberate faults, a wrong T included, make tests fail | 3 h |
| 4 | Per-trait variance, unit models, two-level, `fit_gaussian_gllvm(reml = true)` | stored gllvmTMB REML values agree | 2 h |
| 5 | Groupings, per-trait slopes, column coefficients | same, where gllvmTMB fits the model | 1.5 h |
| 6 | Relatedness matrices, coevolution, known sampling variance | same, plus DRModels.jl for one trait | 2 h |
| 7 | Trees across sites or species | dense check on small trees; speed on 1,000 species | 2 h |
| 8 | Spatial fields and time series | dense check; a range or AR1 at its limit is reported as an edge | 3 h |

About 16 to 17 h in all, plus your reviews. PRs 5 to 8 need PR 3 but not each other, so any can be dropped or moved.

**Done, for each model:** REML value, score and AI match a dense calculation that shares no code; same answer as L-BFGS or better; zero loadings, zero variances, ranks near
the limit, lost variances and unit changes tested; timings before and after; help page, news, check-log, after-task report; draft PR.

**Runs.** Each check should take under 30 minutes. The full test suite goes to Totoro and is timed in PR 1. Nothing should need more than 3 hours; if it does, a small trial and your OK come first.

**Who does what.** Sonnet: wiring, tests, docs, timings, gllvmTMB comparisons. Opus: the engine maths (PR 3) and one independent maths review per PR.

## 6. Overlaps

- PR 2299 (Codex, draft) rewrites the closed-form part of `src/aireml.jl`. PR 1 changes only `src/reml.jl` and the new engine is a new file. Its idea also helps
  per-trait variances, so it should be settled before PR 4.
- PRs 2014 and 2282 edit files that PRs 1, 4 and 5 touch. Whichever lands second is updated.
- Two files behind `fit_gllvm(phylo = ...)` are locked by a stored hash that a test checks. PR 7 works around them, or asks first.

## 7. Questions for Shinichi

1. **Scope.** Issue 1281 stops at what gllvmTMB has validated, which is about PRs 1 to 4. Go on to PRs 5 to 8? *Recommended: yes*, labelled experimental until each agrees with
   gllvmTMB or, where that has no such model, with the dense calculation.
2. **Missing responses.** Julia refuses them under REML. gllvmTMB now accepts and tests them. *Recommended: allow them in the new engine.*
3. **Default.** *Recommended: PR 1 first*, as you have said AI-REML should be the default.
