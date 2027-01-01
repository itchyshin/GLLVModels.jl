# After task: `reml = true` for trees, pedigrees and sparse precisions (#2172)

Date: 2026-12-31. Branch `claude/gaussian-aireml-trees`, built on `claude/gaussian-aireml-relatedness` (PR 6) at `36fe47a6aa`.
PR 7 of the plan in `docs/dev-log/plans/2026-12-30-aireml-general.md`.

## 1. Goal

REML for Gaussian models with a tree, pedigree or sparse precision between the columns of `Y`. It is experimental. Maximum
likelihood (ML) stays the default.

## 2. What changed

- `fit_phylo_latent_gllvm`, `fit_phylo_latent_keyword`, `fit_gllvm(Y; phylo = ...)`, the `gllvm` formula with `phylo`,
  `fit_precision_multivariate`, `fit_joint_phylo_grouped_gaussian`, `fit_phylo_gaussian` and `fit_branch_re` take `reml = true`
  and `algorithm`. The result is a `GaussianREMLTermsFit` with model `:phylo`.
- The residual SD is shared or one per trait. Missing responses are allowed in the multi-trait fitters.
- The engine accepts a sparse factor `F` with `C = F F'`, made from the precision of the tree. With complete data, where
  rotating the columns pays, the dense matrix is used instead.
- `extract_Sigma` and `extract_phylo_signal` read the new fits. Readers made for ML fits now give an `ArgumentError` on any
  REML variance fit, including those of earlier PRs.
- Fixed: a search could end with log-likelihood `-Inf` and `:failed`. L-BFGS had driven a residual SD to where no point can be
  computed. This also happened in factor models with missing cells.
- A start that keeps rising below every maximum found now gives `:no_maximum`.
- Corrected the reasons given where REML is refused for a tree or pedigree effect shared by all sites. `fit_phylo_dep_gllvm`
  and the animal twins fit no mean. `fit_gllvm` with `Σ_phy` has one common intercept, where REML is possible but not offered.

No new exported names. The three hash-locked files are unchanged.

## 3. Method

- A tree precision is factored in an order that keeps the factor sparse for any tree shape, including comb trees.
- Only species with data enter the model. Other tips are integrated out.
- Every tree fit is run from several starts, one-trait fits too.
- The short-branch refusal of `fit_phylo_latent_gllvm` runs before the covariance is built, under REML as under ML.

## 4. Reviews and what was fixed

A review of the first build raised seven findings. All were handled:

- The `-Inf` failure (see section 2).
- Likelihoods with no highest value. The rule for `:no_maximum` was added, and the help page warns where it does not fire.
- The choice between rotation and sparse factor was slow for few traits and many species. With 3 traits, 5 observations and
  1,000 species it took 26 to 27 seconds rotated against under 1 second with the factor.
- Ignored or unknown keywords are now `ArgumentError`s that name the public function.
- Readers that gave a `MethodError` or a wrong-looking result on a REML fit now refuse.
- Three error messages and one comment were corrected.
- `reml = true` is documented for the two internal precision fitters.

Two fresh reviews followed. The numerical one compared about 750 fits with its own dense likelihood and found no wrong value
reported as converged. Of 640 fits of the earlier REML models, 639 were identical before and after, and the other is the `-Inf`
fix. Fixed after these reviews:

- More readers of ML fits gave a `MethodError` on a REML fit (`bootstrap_ci`, `confint(fit, Y)`, the profile and Wald interval
  functions and others). They now give an `ArgumentError`.
- A Poisson fit with `Σ_phy` and `reml = true` was told the reason was its intercept. The reason is the family.
- `fit_gllvm(phylo = ...)` errors now name `fit_gllvm`, not the internal fitter.
- The help no longer says that a tree is always used in sparse form.

## 5. Checks

On one Mac, Julia 1.13.5, one thread, with `--check-bounds=yes`. The test counts are from the final run.

- New or extended tests: `test_gaussian_reml_phylo.jl` 521, `test_gaussian_reml_tree1.jl` 231, `test_gaussian_reml_factor.jl`
  178, `test_gaussian_reml_sources.jl` 409. All pass. All 27 deliberate faults that change a result make a test fail.
- All 11 REML test files and 78 other test files that name the touched functions or source files pass. The 11 were run
  again after the last review fixes; the 78 were not.
- gllvmTMB 0.9.3 with `REML = TRUE`: stored values for tree, dense matrix, pedigree, precision and grouping fits agree, within
  1e-6 or better. The script that makes the reference values is `test/fixtures/gllvmTMB_reml_phylo.R`. At one boundary fit R stopped 3.7e-4 below the Julia value.
- DRModels.jl (`main`, `05c664577`): one stored one-trait tree fit agrees.
- Dense likelihoods written without package code agree with the fits in the tests.
- 20,000 one-trait tree fits against a grid search of the dense likelihood: 19,999 within 2e-4. One (seed 4449) reports
  `:interior` 2.3e-4 below a second maximum that L-BFGS finds.
- ML: 250 cases give results identical to the bit before and after.
- `Test.detect_ambiguities` reports nothing.
- The help pages build.

Full suite on Totoro at `5a30597820`, Julia 1.10 and 1.13. One failure came from this branch: the L-BFGS test in
`test_gaussian_reml_tree1.jl`, on Julia 1.10. The others fail on `main` too: `test_news_fragments.jl:14` on both versions and
seven checks on 1.13 (`test_spdekappa_1215.jl`, `test_bridge_gaussian_offset.jl:73`, `test_studentt_n_init_1153.jl:112-113`).

The cause was in the optional L-BFGS search. It could stop with the residual SD just below its lower limit, where rounding
hides the slope, and its restart began from that same point. The fit ended as `:failed`. The restart now begins at the limit
or above it. For the data of that test, 286 of 400 units of `y` failed on 1.10 and 259 on 1.13 before the repair, and none
after it. AI-REML was right in all 400. The test now tries 41 units. On 1,500 random small data sets, no L-BFGS or AI-REML fit
that converged before the repair changed, and one more L-BFGS fit converges on 1.10 and two more on 1.13.

After the repair all 11 REML test files were run on both versions and pass. `test_gaussian_reml_sources.jl` first failed when
run alone, because the test used a name it did not load; that is corrected. The full suite was not run again after the repair.
`test/parity` (needs R) and the GitHub checks have not been run.

- 300 small simulated data sets, AI-REML against L-BFGS REML: the same log-likelihood within 1e-5 in 297. AI-REML was higher
  in two. In the third, L-BFGS reported `:no_maximum` and AI-REML reported `:boundary` at a maximum that is only local.

Seconds per fit, compilation excluded, median of 3, one thread, on a busy 20-core Mac (load 9 to 21). Simulated data. Fits that
took over 60 s were run once. The slowest measured had 1,000 species, 5 traits, a part per trait and 10% missing cells: 52 s
for AI-REML and 98 s for L-BFGS. It is not in the table.

| Model | Species | Traits | Records | Missing | ML | AI-REML | L-BFGS REML |
|:--|--:|--:|--:|--:|--:|--:|--:|
| one trait, tree | 100 | 1 | 1 | 0% | 0.00 | 0.05 | 0.11 |
| one trait, tree | 1,000 | 1 | 1 | 0% | 0.06 | 0.71 | 1.59 |
| one trait, tree | 10,000 | 1 | 1 | 0% | 0.64 | 10 | 25 |
| tree, shared residual | 100 | 3 | 1 | 0% | 0.04 | 0.05 | 0.06 |
| tree, shared residual | 1,000 | 3 | 1 | 0% | 0.59 | 1.98 | 4.20 |
| tree, shared residual | 100 | 3 | 1 | 10% | - | 0.16 | 0.21 |
| tree, shared residual | 1,000 | 3 | 1 | 10% | - | 1.90 | 4.05 |
| tree, shared residual | 100 | 5 | 3 | 0% | 0.08 | 0.16 | 0.26 |
| tree, shared residual | 1,000 | 5 | 3 | 0% | 1.84 | 15 | 16 |
| tree, one residual per trait | 100 | 3 | 1 | 0% | 0.04 | 0.05 | 0.07 |
| tree, one residual per trait | 1,000 | 3 | 1 | 0% | 0.45 | 2.50 | 4.65 |
| tree, plus a part per trait | 100 | 3 | 1 | 0% | 0.26 | 0.11 | 0.22 |
| tree, plus a part per trait | 1,000 | 3 | 1 | 0% | 5.74 | 1.27 | 2.02 |
| tree, plus a part per trait | 100 | 3 | 1 | 10% | - | 1.08 | 2.03 |
| tree, plus a part per trait | 1,000 | 3 | 1 | 10% | - | 21 | 40 |
| tree and 30 crossed sites | 100 | 3 | 3 | 0% | 0.59 | 1.63 | 3.23 |
| tree and 30 crossed sites | 1,000 | 3 | 3 | 0% | 13 (not converged) | 32 | 61 |
| dense matrix | 300 | 3 | 1 | 0% | 1.04 | 0.11 | 0.18 |
| dense matrix | 300 | 3 | 1 | 10% | - | 9.11 | 21 |
| dense matrix | 300 | 5 | 1 | 10% | - | 19 | 39 |

gllvmTMB 0.9.3 with `REML = TRUE` on the same data took 0.13 s (100 species, 3 traits, 3 records), 0.86 s (1,000 species,
3 traits, 1 record) and 1.7 s (dense matrix, 300, 3 traits), against 0.07, 2.0 and 0.11 s for AI-REML. The log-likelihoods
agree to the six decimals stored. So R was faster in the 1,000-species case.

## 6. Limits

- Experimental. Several starts do not guarantee the highest maximum.
- With very few columns there may be no highest restricted likelihood. Some such fits still report `:boundary` at a local
  maximum (probe seed 72; seeds 3285 and 2028).
- Sites crossed with species can be slow, and a sparse factor does not help there. With 30 sites, 1,000 species, 3 traits and
  3 records, AI-REML took 32 s and L-BFGS 61 s.
- Missing cells, and a part per trait on the tree, also make large fits slower (see the table). One-trait REML fits were
  13 to 16 times slower than ML at 1,000 and 10,000 species.
- Tip lengths near zero lose accuracy. With 40 species and half the tips at `1e-10`, `1e-12` and `1e-14`, the log-likelihood
  was off by about 6e-6, 9e-5 and 0.03 against a dense calculation, and the status was `:interior`.
- `vcv`, `A` and `Ainv` inputs stay dense.
- With only a few more species than traits, the rotated route can end `:failed` where the unrotated one certifies the same
  boundary maximum. In 1,200 hard random designs (3 to 5 traits, up to 5 more species than traits), 153 failed rotated and 138
  unrotated. In 200 designs with 20 to 50 species none failed.
- Some multi-trait fits end `:failed` with a finite log-likelihood. In 900 random designs, 16 did so with AI-REML and 24 with L-BFGS. In a
  deliberately extreme design of 1,500 per-trait slope fits with one start there were about 140 (AI-REML) and 270 (L-BFGS).
  They were not investigated.

## 7. Found, not changed

These concern ML and were there before:

- `fit_phylo_latent_gllvm` with `d = 1, unique = true` stopped at -310.8186 with `converged = true` on one data set. Other
  routes, gllvmTMB and random starts reach -310.3302.
- `fit_phylo_gaussian` and `fit_branch_re` use one start. Of 1,000 small designs, `fit_phylo_gaussian` ended more than 1e-3
  below the best grid value in 16, all reported converged. `fit_branch_re` did so in 21.
- So an ML fit and a REML fit of the same data can differ for this reason too.
- In the timing runs ML reported not converged in 6 of the larger cases (grouping, and one residual SD per trait).

## 8. Not done

No REML for these:

- `em_fit_phylo`, `em_fit_phylo_squarem` and their `fit_` aliases: the model has no mean, so REML equals ML. With trait
  intercepts, these would explain the shared effect completely.
- `fit_relaxed_clock`: it has no response mean, and its random per-branch variances make the model not exactly Gaussian.
- `fit_branch_re_dense`: REML would be possible, but it exists only as a speed contrast for `fit_branch_re`.
- Phylogenetic contrasts: there is no fitter and no variance is estimated.

Also not done: spatial and time-series models (PR 8). Aqua and JET were not run on their own. No Rose audit.
