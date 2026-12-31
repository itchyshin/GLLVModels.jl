# After task: `reml = true` for relatedness matrices, coevolution and known sampling variances (#2172)

Date: 2026-12-31. Branch `claude/gaussian-aireml-relatedness`, built on `claude/gaussian-aireml-groupings` (PR 5) at `23436bc271`.
PR 6 of the plan in `docs/dev-log/plans/2026-12-30-aireml-general.md`.

## 1. Goal

REML for Gaussian models with a known relatedness matrix between the columns of `Y`, for the coevolution model, and for known
sampling variances. It is experimental. Maximum likelihood (ML) stays the default.

## 2. What changed

- `fit_gaussian_sources`, `fit_gaussian_structured`, `fit_kernel_latent_gllvm`, `fit_kernel_dep_gllvm`, `fit_kernel_indep_gllvm`
  and the `gllvm` formula routes to them take `reml = true` and `algorithm`. The result is a `GaussianREMLTermsFit` with model
  `:sources`. Missing responses are allowed.
- `fit_coevolution_gaussian` takes the same keywords and uses `fit_gaussian_reml` on whitened data.
- The internal `_fit_gaussian_known_v` and `_fit_gaussian_known_v_latent` take them too.
- The general engine accepts a known covariance matrix of the errors.
- `extract_Sigma`, `extract_Gamma`, the other cross-lineage extractors and `profile_cross_rho` read the new fits.
- Clear refusals: a tree or pedigree effect on the rows of `Y` shared by all sites (`fit_phylo_dep_gllvm`,
  `fit_animal_dep_gllvm`, `fit_animal_latent_gllvm`, `fit_phylo_glm`), and rank selection over sources.

No code was copied from another package. DRModels.jl (MIT) was run to make a test fixture.

## 3. Method

- With complete data and relatedness matrices that share eigenvectors, the columns of `Y` are rotated by those eigenvectors. The
  restricted likelihood is the same number and the levels become independent. An unstructured fit with 10 traits and 120 levels
  fell from about 174 to about 5 seconds. Without this, the engine works on the full covariance.
- Known sampling variances: the likelihood can have several maxima, so 60 values of the residual SD are tried first.
- REML adds `1e-8` of each sampling variance to `V`, not `1e-8` as ML and gllvmTMB do. The answer then does not depend on units.
- Every source model uses 10 extra starts. With none, 1 of 280 small data sets stopped 0.49 below the best maximum.

## 4. Reviews and what was fixed

Two independent reviews, mathematics and code. The mathematics review compared fits with its own dense calculation and found no wrong
result except the first one below. Fixed after the reviews and the timing study:

- Sampling variances near `1e-8` gave answers that depended on units.
- One small data set stopped at a lower maximum without a warning.
- `profile_cross_rho` could not read a REML source fit.
- Quoted formulas with a fixed relatedness term refused missing cells under REML.
- Rank selection over sources and `fit_phylo_glm` gave a raw `MethodError`.
- L-BFGS could report `:failed` next to a maximum on a flat likelihood. It now continues with a tighter tolerance.
- With many columns per level the rotation cost more than it saved. It is now skipped there.
- 9 of 27 deliberate faults passed the first tests, among them a projection matrix that was ignored. With more tests all 27 are caught.

## 5. Checks

On one Mac, Julia 1.13.5, one thread, unless a line says otherwise.

- New tests: `test_gaussian_reml_sources.jl` 403, `test_gaussian_reml_known_v.jl` 2,648, `test_gaussian_reml_known_cov.jl` 125,
  `test_coevolution_reml.jl` 199. All pass, as do 22 older test files of the changed functions.
- Log-likelihood, means and standard errors match dense calculations that share no code with the package.
- gllvmTMB 0.9.3 with `REML = TRUE`: 9 source fits and 7 fits with known sampling variances agree, log-likelihoods within 1e-6.
- DRModels.jl (`claude/aireml-general`, `2c96b9ad`): one-trait fits with a relatedness matrix and with known sampling variances agree.
- `bench/gaussian_reml_sources/compare.jl`, 280 small data sets: AI-REML and L-BFGS both reach the best of 40 more starts every
  time. So does AI-REML on 400 simulated data sets for the latent sampling-variance model.
- The help pages build.
- Full suite on Totoro at `7b757a7b8f`, Julia 1.10 and 1.13: no failure from this branch. Only tests, timings and text changed after it;
  the four new test files, in their final form, pass there on both versions. The failures are all present on `main`:
  `test_news_fragments.jl:14` on both versions, and on 1.13 `test_spdekappa_1215.jl` lines 45, 47, 50 and 51,
  `test_bridge_gaussian_offset.jl:73` and `test_studentt_n_init_1153.jl` lines 112 and 113.

Seconds per fit, compilation excluded, on a busy machine, one observation per level:

| Traits | Levels | Model | ML | AI-REML | L-BFGS REML |
|--:|--:|:--|--:|--:|--:|
| 5 | 60 | latent, rank 2 | 14.0 | 0.13 | 0.15 |
| 5 | 60 | unstructured | 32.3 | 0.27 | 0.47 |
| 5 | 60 | two matrices | 42.5 | 12.2 | 17.2 |
| 10 | 120 | latent, rank 2 | over 300 | 0.98 | 0.80 |
| 10 | 120 | unstructured | over 300 | 4.8 | 7.4 |
| 10 | 120 | two matrices | over 300 | over 300 | over 300 |

## 6. Limits

- Two or more matrices without common eigenvectors, or missing cells, use the slow route. An unstructured fit with missing cells at
  10 traits and 120 levels did not finish in five minutes.
- An exactly singular relatedness matrix is refused, as for ML. gllvmTMB accepts it because it adds `1e-8` to the diagonal.
- A given residual SD below 1e-5 of the spread of `Y` is refused.
- With one observation per trait and study, the latent sampling-variance model holds the residual SD at 0.001 of `sd(y)`. Two
  traits with `d = 1, unique = true` are refused; `d = 2, unique = false` fits them.
- Standard errors of the means are conditional on the estimated variances. gllvmTMB and DRModels.jl can report larger ones that
  include the uncertainty of the variances.

## 7. Found, not changed

These concern ML and were there before:

- `fit_coevolution_gaussian` stopped with an internal error on 2 of 200 ordinary data sets.
- `fit_gaussian_reml(algorithm = :lbfgs)` can stop short when `y` is in very large or very small units.
- `_fit_gaussian_known_v_latent` can report convergence for a rank that the data do not identify.

## 8. Not done

- Trees (PR 7), spatial and time-series models (PR 8). `fit_phylo_latent_gllvm` belongs to PR 7.
- Aqua and JET were not run on their own. No Rose audit.
